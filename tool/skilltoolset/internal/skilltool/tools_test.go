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

package skilltool_test

import (
	"context"
	"errors"
	"io"
	"maps"
	"mime"
	"slices"
	"strings"
	"testing"
	"testing/iotest"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool/skilltoolset/internal/skilltool"
	"google.golang.org/adk/v2/tool/skilltoolset/skill"
)

type mockSource struct {
	frontmatters []*skill.Frontmatter
	resources    map[string]map[string]string
	instructions map[string]string
}

func (m *mockSource) ListFrontmatters(ctx context.Context) ([]*skill.Frontmatter, error) {
	return m.frontmatters, nil
}

func (m *mockSource) ListResources(ctx context.Context, name, subpath string) ([]string, error) {
	var res []string
	for p := range m.resources[name] {
		if strings.HasPrefix(p, subpath) {
			res = append(res, p)
		}
	}
	return res, nil
}

func (m *mockSource) LoadFrontmatter(ctx context.Context, name string) (*skill.Frontmatter, error) {
	for _, fm := range m.frontmatters {
		if fm.Name == name {
			return fm, nil
		}
	}
	return nil, skill.ErrSkillNotFound
}

func (m *mockSource) LoadInstructions(ctx context.Context, name string) (string, error) {
	inst, ok := m.instructions[name]
	if !ok {
		return "", skill.ErrSkillNotFound
	}
	return inst, nil
}

func (m *mockSource) LoadResource(ctx context.Context, name, resourcePath string) (io.ReadCloser, error) {
	res, ok := m.resources[name][resourcePath]
	if !ok {
		return nil, skill.ErrResourceNotFound
	}
	return io.NopCloser(strings.NewReader(res)), nil
}

func createToolContext(t *testing.T) agent.Context {
	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	return agent.NewToolContext(invCtx, "", nil, nil)
}

func TestListSkills(t *testing.T) {
	source := &mockSource{
		frontmatters: []*skill.Frontmatter{
			{Name: "skill1", Description: "description1"},
			{Name: "skill2", Description: "description2"},
		},
	}

	tTool, err := skilltool.ListSkills(source)
	if err != nil {
		t.Fatalf("ListSkills failed: %v", err)
	}

	funcTool, ok := tTool.(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("tool does not implement toolinternal.FunctionTool")
	}

	result, err := funcTool.Run(createToolContext(t), map[string]any{})
	if err != nil {
		t.Fatalf("tool.Run failed: %v", err)
	}

	want := map[string]any{
		"result": "<available_skills>\n<skill>\n<name>\nskill1\n</name>\n<description>\ndescription1\n</description>\n</skill>\n<skill>\n<name>\nskill2\n</name>\n<description>\ndescription2\n</description>\n</skill>\n</available_skills>",
	}

	if diff := cmp.Diff(want, result); diff != "" {
		t.Errorf("result mismatch (-want +got):\n%s", diff)
	}
}

func TestLoadSkill(t *testing.T) {
	source := &mockSource{
		frontmatters: []*skill.Frontmatter{
			{
				Name:        "skill1",
				Description: "description1",
				Metadata: map[string]string{
					"key1": "value1",
				},
			},
		},
		instructions: map[string]string{
			"skill1": "instructions1",
		},
	}
	tool, err := skilltool.LoadSkill(source)
	if err != nil {
		t.Fatalf("LoadSkill failed: %v", err)
	}
	functionTool, ok := tool.(toolinternal.FunctionTool)
	if !ok {
		t.Fatal("LoadSkill tool does not implement toolinternal.FunctionTool")
	}

	got, err := functionTool.Run(createToolContext(t), map[string]any{"name": "skill1"})
	if err != nil {
		t.Fatalf("LoadSkill tool.Run failed: %v", err)
	}
	want := map[string]any{
		"skill_name":   "skill1",
		"instructions": "instructions1",
		"frontmatter": map[string]any{
			"name":        "skill1",
			"description": "description1",
			"metadata": map[string]any{
				"key1": "value1",
			},
		},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("LoadSkill result mismatch (-want +got):\n%s", diff)
	}
}

func TestLoadSkillResource(t *testing.T) {
	source := &mockSource{
		resources: map[string]map[string]string{
			"skill1": {"assets/data.txt": "content1"},
		},
	}
	tool, err := skilltool.LoadSkillResource(source)
	if err != nil {
		t.Fatalf("LoadSkillResource: %v", err)
	}
	functionTool, ok := tool.(toolinternal.FunctionTool)
	if !ok {
		t.Fatalf("LoadSkillResource: tool does not implement toolinternal.FunctionTool")
	}
	result, err := functionTool.Run(createToolContext(t), map[string]any{
		"skill_name":    "skill1",
		"resource_path": "assets/data.txt",
	})
	if err != nil {
		t.Fatalf("tool.Run failed: %v", err)
	}
	want := map[string]any{
		"skill_name": "skill1",
		"path":       "assets/data.txt",
		"content":    "content1",
	}
	if diff := cmp.Diff(want, result); diff != "" {
		t.Errorf("result mismatch (-want +got):\n%s", diff)
	}
}

// pngHeader starts every PNG file. Its first byte is not valid UTF-8.
const pngHeader = "\x89PNG\r\n\x1a\n"

func TestLoadSkillResource_NonUTF8(t *testing.T) {
	const attached = "Binary file detected. Its content is attached after the tool responses, for this step only. Call load_skill_resource again to see it later."

	tests := []struct {
		name         string
		resourcePath string
		content      string
		want         map[string]any
	}{
		{
			name:         "image",
			resourcePath: "assets/logo.png",
			content:      pngHeader,
			want:         map[string]any{"status": attached},
		},
		{
			name:         "PDF",
			resourcePath: "references/guide.pdf",
			content:      "%PDF-1.7\n%\xe2\xe3\xcf\xd3\n",
			want:         map[string]any{"status": attached},
		},
		{
			name:         "audio",
			resourcePath: "assets/jingle.mp3",
			content:      "ID3\x03\x00\xff",
			want:         map[string]any{"status": attached},
		},
		{
			name:         "video",
			resourcePath: "assets/intro.mp4",
			content:      "\x00\x00\x00\x14ftypmp42\x00\x00\x00\x00\xff",
			want:         map[string]any{"status": attached},
		},
		{
			name:         "other binary type",
			resourcePath: "assets/template.zip",
			content:      "PK\x03\x04\xff",
			want:         map[string]any{"status": "Binary file detected. Files of type application/zip cannot be displayed."},
		},
		{
			name:         "binary without an extension",
			resourcePath: "scripts/convert",
			content:      "\x7fELF\x02\xff",
			want:         map[string]any{"status": "Binary file detected. Files of type application/octet-stream cannot be displayed."},
		},
		{
			name:         "Latin-1 text",
			resourcePath: "references/menu",
			content:      "caf\xe9",
			want:         map[string]any{"content": "caf\uFFFD"},
		},
		{
			name:         "Latin-1 text with an image's signature",
			resourcePath: "references/bmi.csv",
			content:      "BMI;Gr\xf6\xdfe",
			want:         map[string]any{"content": "BMI;Gr\uFFFD\uFFFDe"},
		},
		{
			name:         "UTF-8 text with an image's signature",
			resourcePath: "references/bmi",
			content:      "BMI;Größe",
			want:         map[string]any{"content": "BMI;Größe"},
		},
		{
			name:         "Latin-1 Markdown with an image's signature",
			resourcePath: "references/bmi.md",
			content:      "BMI Gr\xf6\xdfe",
			want:         map[string]any{"content": "BMI Gr\uFFFD\uFFFDe"},
		},
		{
			name:         "text with a control character",
			resourcePath: "references/menu.txt",
			content:      "caf\xe9\x1a",
			want:         map[string]any{"content": "caf\uFFFD\x1a"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			functionTool := newLoadSkillResourceTool(t, &mockSource{
				resources: map[string]map[string]string{"skill1": {tc.resourcePath: tc.content}},
			})

			got, err := functionTool.Run(createToolContext(t), map[string]any{
				"skill_name":    "skill1",
				"resource_path": tc.resourcePath,
			})
			if err != nil {
				t.Fatalf("tool.Run failed: %v", err)
			}

			want := map[string]any{"skill_name": "skill1", "path": tc.resourcePath}
			maps.Copy(want, tc.want)
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("result mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestLoadSkillResource_ProcessRequest(t *testing.T) {
	// Make every host answer like one whose MIME table lacks or misreports
	// these types. The extensions are looked up before that table.
	for extension, mimeType := range map[string]string{".webm": "audio/webm", ".heic": "application/octet-stream"} {
		if err := mime.AddExtensionType(extension, mimeType); err != nil {
			t.Fatal(err)
		}
	}
	source := &mockSource{
		resources: map[string]map[string]string{
			"skill1": {
				"assets/logo.png":      pngHeader,
				"assets/icon.png":      pngHeader + "icon",
				"assets/photo.png":     "\xff\xd8\xff\xe0",
				"assets/photo.avif":    "\x00\x00\x00\x1cftypavif\x00\xff",
				"assets/jingle.ogg":    "OggS\x00\x02\xff",
				"assets/intro.webm":    "\x1a\x45\xdf\xa3\xff",
				"assets/IMG_0001.HEIC": "\x00\x00\x00\x18ftypheic\xff",
				"assets/template.zip":  "PK\x03\x04\xff",
				"assets/grown.png":     pngHeader + strings.Repeat("a", 10<<20),
				"references/guide.txt": "guide",
			},
		},
	}
	functionTool := newLoadSkillResourceTool(t, source)
	respond := func(resourcePath string) *genai.Part {
		t.Helper()
		result, err := functionTool.Run(createToolContext(t), map[string]any{
			"skill_name":    "skill1",
			"resource_path": resourcePath,
		})
		if err != nil {
			t.Fatalf("tool.Run failed: %v", err)
		}
		return genai.NewPartFromFunctionResponse("load_skill_resource", result)
	}
	file := func(resourcePath, mimeType, content string) *genai.Content {
		return genai.NewContentFromParts([]*genai.Part{
			genai.NewPartFromText("The content of binary file '" + resourcePath + "' is:"),
			genai.NewPartFromBytes([]byte(content), mimeType),
		}, genai.RoleUser)
	}
	logo, icon := respond("assets/logo.png"), respond("assets/icon.png")
	// wasBinary is the response for a resource that has changed since the call.
	wasBinary := func(resourcePath string) *genai.Part {
		return genai.NewPartFromFunctionResponse("load_skill_resource", map[string]any{
			"skill_name": "skill1",
			"path":       resourcePath,
			"status":     logo.FunctionResponse.Response["status"],
		})
	}
	unreadable := func(resourcePath string) *genai.Content {
		return genai.NewContentFromText("The content of binary file '"+resourcePath+"' could not be read.", genai.RoleUser)
	}
	otherTool := genai.NewPartFromFunctionResponse("other_tool", logo.FunctionResponse.Response)

	tests := []struct {
		name     string
		contents []*genai.Content
		want     []*genai.Content // appended to contents
	}{
		{
			name: "no contents",
		},
		{
			name:     "image",
			contents: []*genai.Content{genai.NewContentFromParts([]*genai.Part{logo}, genai.RoleUser)},
			want:     []*genai.Content{file("assets/logo.png", "image/png", pngHeader)},
		},
		{
			name:     "parallel calls",
			contents: []*genai.Content{genai.NewContentFromParts([]*genai.Part{logo, otherTool, icon}, genai.RoleUser)},
			want: []*genai.Content{
				file("assets/logo.png", "image/png", pngHeader),
				file("assets/icon.png", "image/png", pngHeader+"icon"),
			},
		},
		{
			name:     "image with another image's extension",
			contents: []*genai.Content{genai.NewContentFromParts([]*genai.Part{respond("assets/photo.png")}, genai.RoleUser)},
			want:     []*genai.Content{file("assets/photo.png", "image/jpeg", "\xff\xd8\xff\xe0")},
		},
		{
			name:     "image type known by its extension",
			contents: []*genai.Content{genai.NewContentFromParts([]*genai.Part{respond("assets/photo.avif")}, genai.RoleUser)},
			want:     []*genai.Content{file("assets/photo.avif", "image/avif", "\x00\x00\x00\x1cftypavif\x00\xff")},
		},
		{
			name:     "audio in a container",
			contents: []*genai.Content{genai.NewContentFromParts([]*genai.Part{respond("assets/jingle.ogg")}, genai.RoleUser)},
			want:     []*genai.Content{file("assets/jingle.ogg", "audio/ogg", "OggS\x00\x02\xff")},
		},
		{
			name:     "video type that hosts report as audio",
			contents: []*genai.Content{genai.NewContentFromParts([]*genai.Part{respond("assets/intro.webm")}, genai.RoleUser)},
			want:     []*genai.Content{file("assets/intro.webm", "video/webm", "\x1a\x45\xdf\xa3\xff")},
		},
		{
			name:     "image type that some hosts do not know",
			contents: []*genai.Content{genai.NewContentFromParts([]*genai.Part{respond("assets/IMG_0001.HEIC")}, genai.RoleUser)},
			want:     []*genai.Content{file("assets/IMG_0001.HEIC", "image/heic", "\x00\x00\x00\x18ftypheic\xff")},
		},
		{
			name: "text and another binary type",
			contents: []*genai.Content{
				genai.NewContentFromParts([]*genai.Part{respond("references/guide.txt"), respond("assets/template.zip"), logo}, genai.RoleUser),
			},
			want: []*genai.Content{file("assets/logo.png", "image/png", pngHeader)},
		},
		{
			name: "response the model has answered",
			contents: []*genai.Content{
				genai.NewContentFromParts([]*genai.Part{logo}, genai.RoleUser),
				genai.NewContentFromText("It is a logo.", genai.RoleModel),
			},
		},
		{
			name: "resources that changed after the call",
			contents: []*genai.Content{
				genai.NewContentFromParts([]*genai.Part{
					wasBinary("assets/removed.png"), wasBinary("assets/grown.png"), wasBinary("references/guide.txt"),
				}, genai.RoleUser),
			},
			want: []*genai.Content{unreadable("assets/removed.png"), unreadable("assets/grown.png"), unreadable("references/guide.txt")},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := &model.LLMRequest{Contents: slices.Clone(tc.contents)}
			if err := functionTool.(toolinternal.RequestProcessor).ProcessRequest(createToolContext(t), req); err != nil {
				t.Fatalf("ProcessRequest failed: %v", err)
			}

			if diff := cmp.Diff(slices.Concat(tc.contents, tc.want), req.Contents); diff != "" {
				t.Errorf("contents mismatch (-want +got):\n%s", diff)
			}
			if got := req.Tools["load_skill_resource"]; got != functionTool {
				t.Errorf("registered tool = %T, want the tool itself", got)
			}
		})
	}
}

func TestLoadSkillResource_ProcessRequestDuplicateTool(t *testing.T) {
	functionTool := newLoadSkillResourceTool(t, &mockSource{})
	req := &model.LLMRequest{Tools: map[string]any{"load_skill_resource": functionTool}}
	if err := functionTool.(toolinternal.RequestProcessor).ProcessRequest(createToolContext(t), req); err == nil {
		t.Error("ProcessRequest succeeded with a tool of the same name in the request, want an error")
	}
}

// readerSource serves itself as every resource.
type readerSource struct {
	mockSource
	io.Reader
	closed bool
}

func (s *readerSource) LoadResource(context.Context, string, string) (io.ReadCloser, error) {
	return s, nil
}

func (s *readerSource) Close() error {
	s.closed = true
	return nil
}

func TestLoadSkillResource_Read(t *testing.T) {
	const maxSize = 10 << 20
	tests := []struct {
		name    string
		reader  io.Reader
		wantErr string
	}{
		{name: "largest size", reader: strings.NewReader(strings.Repeat("a", maxSize))},
		{name: "too large", reader: strings.NewReader(strings.Repeat("a", maxSize+1)), wantErr: "too large"},
		{name: "read error", reader: iotest.ErrReader(io.ErrUnexpectedEOF), wantErr: io.ErrUnexpectedEOF.Error()},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			source := &readerSource{Reader: tc.reader}
			_, err := newLoadSkillResourceTool(t, source).Run(createToolContext(t), map[string]any{
				"skill_name":    "skill1",
				"resource_path": "references/guide.txt",
			})
			if tc.wantErr == "" && err != nil {
				t.Errorf("tool.Run failed: %v", err)
			}
			if tc.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tc.wantErr)) {
				t.Errorf("tool.Run error = %v, want it to contain %q", err, tc.wantErr)
			}
			if tc.name == "read error" && !errors.Is(err, io.ErrUnexpectedEOF) {
				t.Errorf("tool.Run error = %v, want it to wrap the reader's error", err)
			}
			if !source.closed {
				t.Error("resource was not closed")
			}
		})
	}
}

func newLoadSkillResourceTool(t *testing.T, source skill.Source) toolinternal.FunctionTool {
	t.Helper()
	tool, err := skilltool.LoadSkillResource(source)
	if err != nil {
		t.Fatalf("LoadSkillResource: %v", err)
	}
	functionTool, ok := tool.(toolinternal.FunctionTool)
	if !ok {
		t.Fatalf("LoadSkillResource: tool does not implement toolinternal.FunctionTool")
	}
	return functionTool
}
