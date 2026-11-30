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

// Package interactionsutil converts ADK content and tool configurations to
// GenAI Interactions API types.
package interactionsutil

import (
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"

	"google.golang.org/genai"
	"google.golang.org/genai/interactions/models/interactions"
)

// ConvertContentToSteps converts a single genai.Content into an ordered slice
// of Interactions API steps. It always returns a non-nil slice on success so
// InteractionsInput marshals an empty step list as JSON [] rather than null.
// Empty or nil parts are skipped, and an empty Role defaults to "user". It
// returns an error if a non-nil FunctionResponse.Response map cannot be
// marshaled to JSON.
func ConvertContentToSteps(content *genai.Content) ([]interactions.Step, error) {
	steps := make([]interactions.Step, 0)
	if content == nil || len(content.Parts) == 0 {
		return steps, nil
	}
	role := content.Role
	if role == "" {
		role = genai.RoleUser
	}
	for _, part := range content.Parts {
		if part == nil {
			continue
		}
		step, ok, err := convertPartToStep(part, role)
		if err != nil {
			return nil, err
		}
		if ok {
			steps = append(steps, step)
		}
	}
	return steps, nil
}

// ConvertContentsToSteps converts a slice of genai.Content values into a flat,
// non-nil slice of Interactions API steps in order. It stops and returns the
// first error encountered by ConvertContentToSteps.
func ConvertContentsToSteps(contents []*genai.Content) ([]interactions.Step, error) {
	steps := make([]interactions.Step, 0)
	for _, content := range contents {
		partSteps, err := ConvertContentToSteps(content)
		if err != nil {
			return nil, err
		}
		steps = append(steps, partSteps...)
	}
	return steps, nil
}

// ConvertToolsConfigToInteractions converts server-side built-in Gemini tools
// on cfg (GoogleSearch, CodeExecution, URLContext, and ComputerUse) into
// Interactions API Tool values. It returns nil when cfg is nil or carries no
// convertible server-side built-in tools.
func ConvertToolsConfigToInteractions(cfg *genai.GenerateContentConfig) []interactions.Tool {
	if cfg == nil || len(cfg.Tools) == 0 {
		return nil
	}
	var out []interactions.Tool
	for _, t := range cfg.Tools {
		if t == nil {
			continue
		}
		if t.GoogleSearch != nil {
			out = append(out, interactions.NewTool(interactions.GoogleSearch{}))
		}
		if t.CodeExecution != nil {
			out = append(out, interactions.NewTool(interactions.CodeExecution{}))
		}
		if t.URLContext != nil {
			out = append(out, interactions.NewTool(interactions.URLContext{}))
		}
		if t.ComputerUse != nil {
			out = append(out, interactions.NewTool(interactions.ComputerUse{}))
		}
	}
	return out
}

func convertPartToStep(part *genai.Part, role string) (interactions.Step, bool, error) {
	switch {
	case part.Text != "":
		c := interactions.NewContent(interactions.TextContent{Text: part.Text})
		return wrapContentInStep(c, role), true, nil
	case part.FunctionCall != nil:
		args := part.FunctionCall.Args
		if args == nil {
			args = map[string]any{}
		}
		step := interactions.NewStep(interactions.FunctionCallStep{
			ID:        part.FunctionCall.ID,
			Name:      part.FunctionCall.Name,
			Arguments: args,
		})
		return step, true, nil
	case part.FunctionResponse != nil:
		step, err := convertFunctionResponseStep(part.FunctionResponse)
		if err != nil {
			return interactions.Step{}, false, err
		}
		return step, true, nil
	case part.InlineData != nil:
		encoded := base64.StdEncoding.EncodeToString(part.InlineData.Data)
		c := mediaContent(&encoded, nil, part.InlineData.MIMEType)
		return wrapContentInStep(c, role), true, nil
	case part.FileData != nil:
		uri := part.FileData.FileURI
		c := mediaContent(nil, &uri, part.FileData.MIMEType)
		return wrapContentInStep(c, role), true, nil
	case part.Thought:
		ts := interactions.ThoughtStep{}
		if len(part.ThoughtSignature) > 0 {
			sig := base64.StdEncoding.EncodeToString(part.ThoughtSignature)
			ts.Signature = &sig
		}
		return interactions.NewStep(ts), true, nil
	case part.CodeExecutionResult != nil:
		isErr := part.CodeExecutionResult.Outcome == genai.OutcomeFailed ||
			part.CodeExecutionResult.Outcome == genai.OutcomeDeadlineExceeded
		step := interactions.NewStep(interactions.CodeExecutionResultStep{
			CallID:  "",
			Result:  part.CodeExecutionResult.Output,
			IsError: &isErr,
		})
		return step, true, nil
	case part.ExecutableCode != nil:
		code := part.ExecutableCode.Code
		lang := interactions.Language(part.ExecutableCode.Language)
		step := interactions.NewStep(interactions.CodeExecutionCallStep{
			ID: "",
			Arguments: interactions.CodeExecutionCallArguments{
				Code:     &code,
				Language: &lang,
			},
		})
		return step, true, nil
	default:
		return interactions.Step{}, false, nil
	}
}

func convertFunctionResponseStep(fr *genai.FunctionResponse) (interactions.Step, error) {
	name := fr.Name
	isErr := false
	var result interactions.FunctionResultStepResultUnion
	if fr.Response == nil {
		result = interactions.NewFunctionResultStepResultUnion("None")
	} else {
		if _, hasErr := fr.Response["error"]; hasErr {
			isErr = true
		}
		raw, err := json.Marshal(fr.Response)
		if err != nil {
			return interactions.Step{}, fmt.Errorf("marshal function response for tool %q: %w", name, err)
		}
		result = interactions.NewFunctionResultStepResultUnionUnknown(raw)
	}
	return interactions.NewStep(interactions.FunctionResultStep{
		CallID:  fr.ID,
		Name:    &name,
		IsError: &isErr,
		Result:  result,
	}), nil
}

func mediaContent(data, uri *string, mimeType string) interactions.Content {
	switch {
	case strings.HasPrefix(mimeType, "image/"):
		mt := interactions.ImageContentMimeType(mimeType)
		return interactions.NewContent(interactions.ImageContent{Data: data, URI: uri, MimeType: &mt})
	case strings.HasPrefix(mimeType, "audio/"):
		mt := interactions.AudioContentMimeType(mimeType)
		return interactions.NewContent(interactions.AudioContent{Data: data, URI: uri, MimeType: &mt})
	case strings.HasPrefix(mimeType, "video/"):
		mt := interactions.VideoContentMimeType(mimeType)
		return interactions.NewContent(interactions.VideoContent{Data: data, URI: uri, MimeType: &mt})
	default:
		mt := interactions.DocumentContentMimeType(mimeType)
		return interactions.NewContent(interactions.DocumentContent{Data: data, URI: uri, MimeType: &mt})
	}
}

func wrapContentInStep(c interactions.Content, role string) interactions.Step {
	if role == genai.RoleModel {
		return interactions.NewStep(interactions.ModelOutputStep{Content: []interactions.Content{c}})
	}
	return interactions.NewStep(interactions.UserInputStep{Content: []interactions.Content{c}})
}
