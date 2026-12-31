// Copyright 2025 Google LLC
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

package adka2a

import (
	"bytes"
	"context"
	"encoding/gob"
	"encoding/json"
	"fmt"
	"maps"
	"slices"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/internal/fileuriinternal"
	"google.golang.org/adk/v2/server/fileuri"
)

var (
	a2aDataPartMetaTypeKey        = ToA2AMetaKey("type")
	a2aDataPartMetaLongRunningKey = ToA2AMetaKey("is_long_running")
	a2aPartMetaVideoMetadataKey   = ToA2AMetaKey("video_metadata")
)

const (
	a2aDataPartTypeFunctionCall       = "function_call"
	a2aDataPartTypeFunctionResponse   = "function_response"
	a2aDataPartTypeCodeExecResult     = "code_execution_result"
	a2aDataPartTypeCodeExecutableCode = "executable_code"
)

func init() {
	// [converters.ToMapStructure] leaves an integer a float64 would round in a
	// data part as a json.Number. The A2A server copies tasks with gob, which
	// fails on a value in an interface whose type is not registered.
	gob.Register(json.Number(""))
}

// IsPartial takes metadata of an A2A object (eg. a2a.Part, a2a.Artifact) and returns true if
// it was marked as partial based on the ADK partial flag set on the original ADK object.
func IsPartial(meta map[string]any) bool {
	if meta == nil {
		return false
	}
	isPartial, _ := meta[metadataPartialKey].(bool)
	return isPartial
}

// IsPartialFlagSet takes metadata of an A2A object (eg. a2a.Part, a2a.Artifact) and returns true if
// the ADK partial flag was set on it.
func IsPartialFlagSet(meta map[string]any) bool {
	if meta == nil {
		return false
	}
	_, isSet := meta[metadataPartialKey].(bool)
	return isSet
}

func validateDataPartJSON(d *genai.Part) ([]byte, bool) {
	if d.InlineData == nil || d.InlineData.MIMEType != "text/plain" {
		return nil, false
	}
	if noPrefix, ok := bytes.CutPrefix(d.InlineData.Data, []byte("<a2a_datapart_json>")); ok {
		if result, ok := bytes.CutSuffix(noPrefix, []byte("</a2a_datapart_json>")); ok {
			return result, true
		}
	}
	return nil, false
}

// ToA2APart converts the provided genai part to A2A equivalent. Long running tool IDs are used for attaching metadata to
// the relevant data parts.
func ToA2APart(part *genai.Part, longRunningToolIDs []string) (*a2a.Part, error) {
	parts, err := ToA2AParts([]*genai.Part{part}, longRunningToolIDs)
	if err != nil {
		return nil, err
	}
	return parts[0], nil
}

// ToA2AParts converts the provided genai parts to A2A equivalents. Long running tool IDs are used for attaching metadata to
// the relevant data parts.
func ToA2AParts(parts []*genai.Part, longRunningToolIDs []string) ([]*a2a.Part, error) {
	result := make([]*a2a.Part, len(parts))
	for i, part := range parts {
		if part.Text != "" {
			r := a2a.NewTextPart(part.Text)
			if part.Thought {
				r.SetMeta(ToA2AMetaKey("thought"), true)
			}
			result[i] = r
		} else if jsonBytes, ok := validateDataPartJSON(part); ok {
			var data any
			if err := json.Unmarshal(jsonBytes, &data); err != nil {
				return nil, err
			}
			result[i] = a2a.NewDataPart(data)
		} else if part.InlineData != nil || part.FileData != nil {
			r, err := toA2AFilePart(part)
			if err != nil {
				return nil, err
			}
			result[i] = r
		} else {
			r, err := toA2ADataPart(part, longRunningToolIDs)
			if err != nil {
				return nil, err
			}
			result[i] = r
		}
	}
	return result, nil
}

func updatePartsMetadata(parts []*a2a.Part, update map[string]any) {
	for _, part := range parts {
		if part.Metadata == nil {
			part.Metadata = make(map[string]any)
		}
		maps.Copy(part.Metadata, update)
	}
}

func toA2AFilePart(v *genai.Part) (*a2a.Part, error) {
	if v == nil || (v.FileData == nil && v.InlineData == nil) {
		return nil, fmt.Errorf("not a file part: %v", v)
	}

	if v.FileData != nil {
		r := a2a.NewFileURLPart(a2a.URL(v.FileData.FileURI), v.FileData.MIMEType)
		r.Filename = v.FileData.DisplayName
		if err := writeVideoMetadata(r, v); err != nil {
			return nil, err
		}
		return r, nil
	}

	r := a2a.NewRawPart(v.InlineData.Data)
	r.MediaType = v.InlineData.MIMEType
	r.Filename = v.InlineData.DisplayName
	if err := writeVideoMetadata(r, v); err != nil {
		return nil, err
	}

	return r, nil
}

// writeVideoMetadata carries src's video metadata on dst, the A2A part holding
// src's media. genai documents the field for a part whose video is in either
// inline_data or file_data, and adk-python writes it on both, one
// _media_control_metadata call per branch (part_converter.py:429-439 and
// :460-470, at adk-python main in December 2026), so a URI part carries it
// too. The offsets reach the wire rounded to whole seconds, since that is how
// genai marshals a VideoMetadata duration.
func writeVideoMetadata(dst *a2a.Part, src *genai.Part) error {
	if src.VideoMetadata == nil {
		return nil
	}
	data, err := converters.ToMapStructure(src.VideoMetadata)
	if err != nil {
		return err
	}
	dst.SetMeta(a2aPartMetaVideoMetadataKey, data)
	return nil
}

// readVideoMetadata reads back onto dst what writeVideoMetadata put on src.
func readVideoMetadata(dst *genai.Part, src *a2a.Part) error {
	vm, ok := src.Metadata[a2aPartMetaVideoMetadataKey]
	if !ok {
		return nil
	}
	vmJSON, err := json.Marshal(vm)
	if err != nil {
		return fmt.Errorf("encode %s part metadata: %w", a2aPartMetaVideoMetadataKey, err)
	}
	// genai's offsets are durations and its fps is a number, so a value
	// that does not fit is rejected rather than dropped. The decode
	// error can quote the peer's value, so it is not wrapped.
	if err := json.Unmarshal(vmJSON, &dst.VideoMetadata); err != nil {
		return fmt.Errorf("decode %s part metadata: want an object whose offsets are durations such as \"1.5s\" and whose fps is a number", a2aPartMetaVideoMetadataKey)
	}
	return nil
}

func toA2ADataPart(part *genai.Part, longRunningToolIDs []string) (*a2a.Part, error) {
	if part.CodeExecutionResult != nil {
		data, err := converters.ToMapStructure(part.CodeExecutionResult)
		if err != nil {
			return nil, err
		}
		r := a2a.NewDataPart(data)
		r.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeCodeExecResult)
		return r, nil
	}

	if part.FunctionResponse != nil {
		data, err := converters.ToMapStructure(part.FunctionResponse)
		if err != nil {
			return nil, err
		}
		r := a2a.NewDataPart(data)
		r.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeFunctionResponse)
		return r, nil
	}

	if part.ExecutableCode != nil {
		data, err := converters.ToMapStructure(part.ExecutableCode)
		if err != nil {
			return nil, err
		}
		r := a2a.NewDataPart(data)
		r.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeCodeExecutableCode)
		return r, nil
	}

	if part.FunctionCall != nil {
		data, err := converters.ToMapStructure(part.FunctionCall)
		if err != nil {
			return nil, err
		}
		r := a2a.NewDataPart(data)
		r.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeFunctionCall)
		r.SetMeta(a2aDataPartMetaLongRunningKey, slices.Contains(longRunningToolIDs, part.FunctionCall.ID))
		return r, nil
	}

	mapStruct, err := converters.ToMapStructure(part)
	if err != nil {
		return nil, err
	}
	return a2a.NewDataPart(mapStruct), nil
}

// convertMessage converts a caller's message, with the converter if one is
// set. File URIs are left as converted: the result must go through
// checkContent before it reaches a model.
func convertMessage(ctx context.Context, msg *a2a.Message, converter A2APartConverter) (*genai.Content, error) {
	var parts []*genai.Part
	if converter == nil {
		var err error
		if parts, err = toGenAIPartsUnchecked(msg.Parts); err != nil {
			return nil, err
		}
	} else {
		parts = make([]*genai.Part, 0, len(msg.Parts))
		for _, part := range msg.Parts {
			cp, err := converter(ctx, a2a.Event(msg), part)
			if err != nil {
				return nil, err
			}
			if cp != nil {
				parts = append(parts, cp)
			}
		}
	}
	return genai.NewContentFromParts(parts, toGenAIRole(msg.Role)), nil
}

// checkContent applies policy (nil for the default) to the parts of content,
// which convertMessage returned, replacing them in place. With a converter,
// only a policy set by the operator checks the converter's parts.
func checkContent(ctx context.Context, content *genai.Content, converter A2APartConverter, policy *fileuri.Policy) {
	if converter != nil && policy == nil {
		return
	}
	for i, part := range content.Parts {
		content.Parts[i] = policy.CheckPart(ctx, part)
	}
}

// ToGenAIPart converts the provided A2A part to a genai equivalent.
//
// File URIs go through the default [google.golang.org/adk/v2/server/fileuri.Policy]: unless the
// ADK_ALLOW_ALL_FILE_URIS environment variable allows them, a file part
// with a URI becomes a placeholder text part. A denial is neither logged nor
// recorded as a span event, because there is no context to do it in. Use
// [ToGenAIPartWithPolicy] to convert under another policy, or to record
// denials.
func ToGenAIPart(part *a2a.Part) (*genai.Part, error) {
	parts, err := ToGenAIParts([]*a2a.Part{part})
	if err != nil {
		return nil, err
	}
	return parts[0], nil
}

// ToGenAIParts converts the provided A2A parts to genai equivalents. File URIs
// go through the default [google.golang.org/adk/v2/server/fileuri.Policy], as in [ToGenAIPart].
func ToGenAIParts(parts []*a2a.Part) ([]*genai.Part, error) {
	result, err := toGenAIPartsUnchecked(parts)
	if err != nil {
		return nil, err
	}
	for i, part := range result {
		result[i] = fileuriinternal.Filter(part, fileuriinternal.AdmitDefault, nil)
	}
	return result, nil
}

// toGenAIPartsUnchecked converts parts with every file URI copied as is. Its
// result must go through a fileuri.Policy before it reaches a model.
func toGenAIPartsUnchecked(parts []*a2a.Part) ([]*genai.Part, error) {
	result := make([]*genai.Part, len(parts))
	for i, part := range parts {
		// Match the content type, not non-empty text: an empty text part is
		// still a text part, as in adk-python's part_converter.
		if text, ok := part.Content.(a2a.Text); ok {
			r := genai.NewPartFromText(string(text))
			if thought, ok := part.Meta()[ToA2AMetaKey("thought")].(bool); ok {
				r.Thought = thought
			}
			result[i] = r
		} else if _, ok := part.Content.(a2a.Data); ok {
			// Match the content type: a data part may hold any JSON value, null included.
			r, err := toGenAIDataPart(part)
			if err != nil {
				return nil, err
			}
			result[i] = r
		} else if raw := part.Raw(); raw != nil {
			r, err := toGenAIFilePart(part)
			if err != nil {
				return nil, err
			}
			result[i] = r
		} else if url := part.URL(); url != "" {
			r, err := toGenAIFilePart(part)
			if err != nil {
				return nil, err
			}
			result[i] = r
		} else {
			return nil, fmt.Errorf("unknown part type: %v", part)
		}
	}
	return result, nil
}

func toGenAIFilePart(part *a2a.Part) (*genai.Part, error) {
	if raw := part.Raw(); raw != nil {
		data := &genai.Blob{Data: raw, MIMEType: part.MediaType, DisplayName: part.Filename}
		r := &genai.Part{InlineData: data}
		if err := readVideoMetadata(r, part); err != nil {
			return nil, err
		}
		return r, nil
	}

	if url := part.URL(); url != "" {
		data := &genai.FileData{FileURI: string(url), MIMEType: part.MediaType, DisplayName: part.Filename}
		r := &genai.Part{FileData: data}
		if err := readVideoMetadata(r, part); err != nil {
			return nil, err
		}
		return r, nil
	}

	return nil, fmt.Errorf("no file content in part")
}

func toGenAIDataPart(part *a2a.Part) (*genai.Part, error) {
	data := part.Data()
	bytes, err := json.Marshal(data)
	if err != nil {
		return nil, err
	}

	adkMetaType := part.Metadata[a2aDataPartMetaTypeKey]
	switch adkMetaType {
	case a2aDataPartTypeCodeExecResult:
		var val genai.CodeExecutionResult
		if err := json.Unmarshal(bytes, &val); err != nil {
			return nil, err
		}
		return &genai.Part{CodeExecutionResult: &val}, nil

	case a2aDataPartTypeFunctionCall:
		var val genai.FunctionCall
		if err := json.Unmarshal(bytes, &val); err != nil {
			return nil, err
		}
		return &genai.Part{FunctionCall: &val}, nil

	case a2aDataPartTypeCodeExecutableCode:
		var val genai.ExecutableCode
		if err := json.Unmarshal(bytes, &val); err != nil {
			return nil, err
		}
		return &genai.Part{ExecutableCode: &val}, nil

	case a2aDataPartTypeFunctionResponse:
		var val genai.FunctionResponse
		if err := json.Unmarshal(bytes, &val); err != nil {
			return nil, err
		}
		return &genai.Part{FunctionResponse: &val}, nil

	default:
		var jsonData []byte
		prefix, suffix := []byte("<a2a_datapart_json>"), []byte("</a2a_datapart_json>")
		jsonData = make([]byte, 0, len(prefix)+len(bytes)+len(suffix))
		jsonData = append(jsonData, prefix...)
		jsonData = append(jsonData, bytes...)
		jsonData = append(jsonData, suffix...)

		return &genai.Part{InlineData: &genai.Blob{Data: jsonData, MIMEType: "text/plain"}}, nil
	}
}
