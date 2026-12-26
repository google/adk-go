// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package skilltool

import (
	"cmp"
	"context"
	"fmt"
	"io"
	"mime"
	"net/http"
	"path"
	"strings"
	"unicode/utf8"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/telemetry/errortype"
	"google.golang.org/adk/v2/internal/telemetry/toolscope"
	"google.golang.org/adk/v2/internal/telemetry/tooltype"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/skilltoolset/skill"
	"google.golang.org/adk/v2/tool/toolutils"
)

const maxResourceSize = 10 * 1024 * 1024 // 10 MiB

// binaryAttachedStatus is the status of a binary resource that ProcessRequest
// attaches to the next request. Later requests do not carry the resource, so
// the text tells the model how to get it back.
const binaryAttachedStatus = "Binary file detected. Its content is attached after the tool responses, for this step only. Call load_skill_resource again to see it later."

// LoadSkillResourceArgs represents the input for retrieving a resource out of a skill's resources.
type LoadSkillResourceArgs struct {
	SkillName    string `json:"skill_name" jsonschema:"The name of the skill."`
	ResourcePath string `json:"resource_path" jsonschema:"The relative path to the resource (e.g., 'references/my_doc.md', 'assets/template.txt', or 'scripts/setup.sh')."`
}

// LoadSkillResourceResult encapsulates the resource content.
type LoadSkillResourceResult struct {
	SkillName string `json:"skill_name,omitempty"`
	Path      string `json:"path,omitempty"`
	Content   string `json:"content,omitempty"`
	// Status replaces Content for a binary resource, which a JSON string
	// cannot carry: encoding/json replaces every invalid UTF-8 byte.
	Status string `json:"status,omitempty"`
}

// LoadSkillResource creates a tool.Tool to load a resource file for a skill.
func LoadSkillResource(source skill.Source) (tool.Tool, error) {
	inner, err := functiontool.New(
		functiontool.Config{
			Name:        "load_skill_resource",
			Description: "Loads a resource file (e.g., from references/ or assets/) associated with the specified skill.",
		},
		func(ctx agent.Context, args LoadSkillResourceArgs) (*LoadSkillResourceResult, error) {
			return loadSkillResource(ctx, args, source)
		},
	)
	if err != nil {
		return nil, err
	}
	return &loadSkillResourceTool{FunctionTool: inner.(toolinternal.FunctionTool), source: source}, nil
}

// loadSkillResourceTool adds the binary resources the model loaded to the
// request that answers its call.
type loadSkillResourceTool struct {
	toolinternal.FunctionTool
	source skill.Source
}

var _ tooltype.Reporter = (*loadSkillResourceTool)(nil)

// GenAIToolType reports the tool's semantic convention type.
func (t *loadSkillResourceTool) GenAIToolType() tooltype.Type {
	return tooltype.Resolve(t.FunctionTool)
}

// ProcessRequest packs the tool's declaration into the request, and appends the
// binary resources that the calls it answers loaded as inline data.
func (t *loadSkillResourceTool) ProcessRequest(ctx agent.Context, req *model.LLMRequest) error {
	if err := toolutils.PackTool(req, t); err != nil {
		return err
	}
	for _, response := range toolinternal.FunctionResponses(ctx, req, t.Name()) {
		if response.Response["status"] != binaryAttachedStatus {
			continue
		}
		skillName, _ := response.Response["skill_name"].(string)
		resourcePath, _ := response.Response["path"].(string)
		req.Contents = append(req.Contents, t.binaryContent(ctx, skillName, resourcePath))
	}
	return nil
}

// binaryContent returns the content that shows a binary resource to the model.
// Run has just read the resource, so one that is gone or has changed by now is
// reported to the model instead of ending the turn.
func (t *loadSkillResourceTool) binaryContent(ctx context.Context, skillName, resourcePath string) *genai.Content {
	content, err := readResource(ctx, t.source, skillName, resourcePath)
	mimeType := binaryMIMEType(resourcePath, content)
	if err != nil || len(content) > maxResourceSize || !utils.IsGeminiInlineMIMEType(mimeType) {
		return genai.NewContentFromText(fmt.Sprintf("The content of binary file '%s' could not be read.", resourcePath), genai.RoleUser)
	}
	return genai.NewContentFromParts([]*genai.Part{
		genai.NewPartFromText(fmt.Sprintf("The content of binary file '%s' is:", resourcePath)),
		genai.NewPartFromBytes(content, mimeType),
	}, genai.RoleUser)
}

func loadSkillResource(ctx agent.Context, args LoadSkillResourceArgs, source skill.Source) (*LoadSkillResourceResult, error) {
	if args.SkillName == "" {
		return nil, errortype.With(fmt.Errorf("skill name is required to load a resource"), errTypeInvalidArguments)
	}
	if args.ResourcePath == "" {
		return nil, errortype.With(fmt.Errorf("resource path is required to load a resource for skill %q", args.SkillName), errTypeInvalidArguments)
	}
	scope := toolscope.FromContext(ctx)
	scope.TrackSkillResourceLoad(args.SkillName, args.ResourcePath)
	content, err := readResource(ctx, source, args.SkillName, args.ResourcePath)
	if err != nil {
		return nil, wrapSkillError(err)
	}
	scope.ConfirmSkillResourceLoad()
	if len(content) > maxResourceSize {
		return nil, fmt.Errorf("resource '%s' from skill '%s' is too large (limit: %d bytes)", args.ResourcePath, args.SkillName, maxResourceSize)
	}
	result := &LoadSkillResourceResult{SkillName: args.SkillName, Path: args.ResourcePath}
	switch mimeType := binaryMIMEType(args.ResourcePath, content); {
	case mimeType == "":
		result.Content = string(content)
	case utils.IsGeminiInlineMIMEType(mimeType):
		result.Status = binaryAttachedStatus
	default:
		result.Status = fmt.Sprintf("Binary file detected. Files of type %s cannot be displayed.", mimeType)
	}
	return result, nil
}

// readResource reads a resource up to one byte past maxResourceSize, so that
// callers can tell a resource that is too large.
func readResource(ctx context.Context, source skill.Source, skillName, resourcePath string) ([]byte, error) {
	reader, err := source.LoadResource(ctx, skillName, resourcePath)
	if err != nil {
		return nil, fmt.Errorf("load resource '%s' from skill '%s': %w", resourcePath, skillName, err)
	}
	defer func() {
		_ = reader.Close()
	}()

	content, err := io.ReadAll(io.LimitReader(reader, maxResourceSize+1))
	if err != nil {
		return nil, fmt.Errorf("read resource '%s' from skill '%s': %w", resourcePath, skillName, err)
	}
	return content, nil
}

// mimeTypes holds the extensions that [mime.TypeByExtension] knows only on a
// host with a MIME table, and .webm, which it can report as audio.
var mimeTypes = map[string]string{
	".aac":  "audio/aac",
	".heic": "image/heic",
	".heif": "image/heif",
	".md":   "text/markdown",
	".mov":  "video/quicktime",
	".mpeg": "video/mpeg",
	".mpg":  "video/mpeg",
	".py":   "text/x-python",
	".sh":   "text/x-sh",
	".webm": "video/webm",
	".yaml": "text/yaml",
	".yml":  "text/yaml",
}

// binaryMIMEType returns the MIME type of a binary resource, or "" for text.
// Text in another encoding, such as Latin-1, still counts as text, because most
// of it stays readable. An image's signature is preferred to its extension,
// since some models reject an image sent as another type. For audio the
// signature can name just the container, so there the extension decides.
func binaryMIMEType(resourcePath string, content []byte) string {
	if utf8.Valid(content) {
		return ""
	}
	bySignature := http.DetectContentType(content)
	extension := strings.ToLower(path.Ext(resourcePath))
	byExtension := cmp.Or(mimeTypes[extension], mime.TypeByExtension(extension))
	switch {
	case utils.IsTextLikeMIMEType(bySignature), utils.IsTextLikeMIMEType(byExtension):
		return ""
	case byExtension == "", strings.HasPrefix(bySignature, "image/"):
		return bySignature
	default:
		return byExtension
	}
}
