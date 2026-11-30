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
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"reflect"
	"slices"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/converters"
)

var (
	a2aDataPartMetaTypeKey        = ToA2AMetaKey("type")
	a2aDataPartMetaLongRunningKey = ToA2AMetaKey("is_long_running")
)

const (
	a2aDataPartTypeFunctionCall       = "function_call"
	a2aDataPartTypeFunctionResponse   = "function_response"
	a2aDataPartTypeCodeExecResult     = "code_execution_result"
	a2aDataPartTypeCodeExecutableCode = "executable_code"
)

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

// ToA2APart converts the provided genai part to its A2A equivalent. Long
// running tool IDs are used for attaching metadata to the relevant data parts.
//
// The result is nil, with a nil error, when the part is dropped: an inline
// blob whose Data is nil. A blob whose Data is empty but not nil is kept.
// Callers must check the result for nil before using it. It returns a
// non-nil error for a nil part or a malformed media control value or data
// blob.
func ToA2APart(part *genai.Part, longRunningToolIDs []string) (*a2a.Part, error) {
	return toA2APart(part, longRunningToolIDs)
}

// ToA2AParts converts the provided genai parts to A2A equivalents. Long
// running tool IDs are used for attaching metadata to the relevant data
// parts. A dropped part (see ToA2APart) is left out of the result, so the
// result can be shorter than parts; it never contains nil. When every part
// is dropped, the result is empty and not nil.
func ToA2AParts(parts []*genai.Part, longRunningToolIDs []string) ([]*a2a.Part, error) {
	result := make([]*a2a.Part, 0, len(parts))
	for i, part := range parts {
		r, err := toA2APart(part, longRunningToolIDs)
		if err != nil {
			return nil, fmt.Errorf("part %d: %w", i, err)
		}
		if r == nil {
			continue
		}
		result = append(result, r)
	}
	return result, nil
}

// toA2APart converts one genai part. It returns (nil, nil) for a dropped part.
func toA2APart(part *genai.Part, longRunningToolIDs []string) (*a2a.Part, error) {
	if part == nil {
		return nil, errors.New("nil part")
	}
	if part.Text != "" || isContentless(part) {
		var adk map[string]any
		if part.Thought {
			adk = map[string]any{ToA2AMetaKey("thought"): true}
		}
		r := a2a.NewTextPart(part.Text)
		r.Metadata = a2aPartMetadata(adk, part.PartMetadata)
		return r, nil
	}
	if jsonBytes, ok := validateDataPartJSON(part); ok {
		data, embedded, err := decodeDataPartBlob(jsonBytes)
		if err != nil {
			return nil, err
		}
		r := a2a.NewDataPart(data)
		r.Metadata = a2aPartMetadata(embedded, part.PartMetadata)
		return r, nil
	}
	if part.FileData != nil || part.InlineData != nil {
		// A blob with no payload has nothing to convert, so it is dropped.
		if part.FileData == nil && part.InlineData.Data == nil {
			return nil, nil
		}
		return toA2AFilePart(part)
	}
	return toA2ADataPart(part, longRunningToolIDs)
}

// isContentless reports whether p has no content field set. It names the
// fields that only qualify content, so that a content field genai adds later
// counts as content.
func isContentless(p *genai.Part) bool {
	c := *p
	c.Thought, c.ThoughtSignature, c.PartMetadata = false, nil, nil
	c.VideoMetadata, c.MediaResolution = nil, nil
	return reflect.ValueOf(c).IsZero()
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

	var r *a2a.Part
	if v.FileData != nil {
		r = a2a.NewFileURLPart(a2a.URL(v.FileData.FileURI), v.FileData.MIMEType)
		r.Filename = v.FileData.DisplayName
	} else {
		r = a2a.NewRawPart(v.InlineData.Data)
		r.MediaType = v.InlineData.MIMEType
		r.Filename = v.InlineData.DisplayName
	}

	media, err := mediaControlMetadata(v)
	if err != nil {
		return nil, err
	}
	r.Metadata = a2aPartMetadata(media, v.PartMetadata)
	return r, nil
}

func toA2ADataPart(part *genai.Part, longRunningToolIDs []string) (*a2a.Part, error) {
	if part.CodeExecutionResult != nil {
		data, err := converters.ToMapStructure(part.CodeExecutionResult)
		if err != nil {
			return nil, err
		}
		r := a2a.NewDataPart(data)
		r.Metadata = a2aPartMetadata(map[string]any{a2aDataPartMetaTypeKey: a2aDataPartTypeCodeExecResult}, part.PartMetadata)
		return r, nil
	}

	if part.FunctionResponse != nil {
		data, err := converters.ToMapStructure(part.FunctionResponse)
		if err != nil {
			return nil, err
		}
		r := a2a.NewDataPart(data)
		r.Metadata = a2aPartMetadata(map[string]any{a2aDataPartMetaTypeKey: a2aDataPartTypeFunctionResponse}, part.PartMetadata)
		return r, nil
	}

	if part.ExecutableCode != nil {
		data, err := converters.ToMapStructure(part.ExecutableCode)
		if err != nil {
			return nil, err
		}
		r := a2a.NewDataPart(data)
		r.Metadata = a2aPartMetadata(map[string]any{a2aDataPartMetaTypeKey: a2aDataPartTypeCodeExecutableCode}, part.PartMetadata)
		return r, nil
	}

	if part.FunctionCall != nil {
		data, err := converters.ToMapStructure(part.FunctionCall)
		if err != nil {
			return nil, err
		}
		r := a2a.NewDataPart(data)
		r.Metadata = a2aPartMetadata(map[string]any{
			a2aDataPartMetaTypeKey:        a2aDataPartTypeFunctionCall,
			a2aDataPartMetaLongRunningKey: slices.Contains(longRunningToolIDs, part.FunctionCall.ID),
		}, part.PartMetadata)
		return r, nil
	}

	mapStruct, err := converters.ToMapStructure(part)
	if err != nil {
		return nil, err
	}
	r := a2a.NewDataPart(mapStruct)
	r.Metadata = a2aPartMetadata(nil, part.PartMetadata)
	return r, nil
}

func toGenAIContent(ctx context.Context, msg *a2a.Message, converter A2APartConverter) (*genai.Content, error) {
	if converter == nil {
		parts, err := ToGenAIParts(msg.Parts)
		if err != nil {
			return nil, err
		}
		return genai.NewContentFromParts(parts, toGenAIRole(msg.Role)), nil
	}

	parts := make([]*genai.Part, 0, len(msg.Parts))
	for _, part := range msg.Parts {
		cp, err := converter(ctx, a2a.Event(msg), part)
		if err != nil {
			return nil, err
		}
		if cp == nil {
			continue
		}
		parts = append(parts, cp)
	}
	return genai.NewContentFromParts(parts, toGenAIRole(msg.Role)), nil
}

// ToGenAIPart converts the provided A2A part to a genai equivalent. The
// result is nil, with a nil error, when the A2A part carries nothing to
// convert: no file bytes and no URL, no data value, or no content at all.
// Callers must check the result for nil before using it. A nil part is an
// error. The result has no PartMetadata, as for the zero ToGenAIConfig; use
// ToGenAIPartsWithConfig to keep it for the Gemini API.
func ToGenAIPart(part *a2a.Part) (*genai.Part, error) {
	return toGenAIPart(part, isVertexBackend(genai.BackendUnspecified))
}

// ToGenAIParts converts the provided A2A parts to genai equivalents. Parts
// that carry nothing to convert (see ToGenAIPart) are left out of the result,
// which never contains nil. When every part is dropped, the result is empty
// and not nil.
func ToGenAIParts(parts []*a2a.Part) ([]*genai.Part, error) {
	return ToGenAIPartsWithConfig(parts, ToGenAIConfig{})
}

// toGenAIPart converts one A2A part for a Vertex AI backend when vertex is
// true. It returns (nil, nil) for a part with nothing to convert.
func toGenAIPart(part *a2a.Part, vertex bool) (*genai.Part, error) {
	if part == nil {
		return nil, errors.New("nil part")
	}
	// Match the content type, not non-empty text: an empty text part is
	// still a text part.
	if text, ok := part.Content.(a2a.Text); ok {
		r := genai.NewPartFromText(string(text))
		if thought, ok := part.Meta()[ToA2AMetaKey("thought")].(bool); ok {
			r.Thought = thought
		}
		r.PartMetadata = genAIPartMetadata(part.Metadata, vertex)
		return r, nil
	}
	if !isNilData(part.Data()) {
		return toGenAIDataPart(part, vertex)
	}
	if part.Raw() != nil || part.URL() != "" {
		return toGenAIFilePart(part, vertex)
	}
	return nil, nil
}

// isNilData reports whether v is nil or a typed nil (such as a nil map or
// slice wrapped in an interface value).
func isNilData(v any) bool {
	if v == nil {
		return true
	}
	rv := reflect.ValueOf(v)
	switch rv.Kind() {
	case reflect.Chan, reflect.Func, reflect.Interface, reflect.Map, reflect.Pointer, reflect.Slice:
		return rv.IsNil()
	default:
		return false
	}
}

// ToGenAIConfig configures ToGenAIPartsWithConfig.
//
// The zero value converts parts that either backend accepts, which is what
// ToGenAIPart and ToGenAIParts do. Set Backend to genai.BackendGeminiAPI to
// keep each A2A part's metadata in PartMetadata.
//
// EXPERIMENTAL: ToGenAIConfig is experimental; its API and behavior may change or be removed in a later version.
type ToGenAIConfig struct {
	// Backend is the Google LLM backend the converted parts will be sent to.
	// genai.BackendGeminiAPI keeps each A2A part's metadata in PartMetadata.
	// Every other value, including genai.BackendUnspecified, drops it,
	// because the genai client rejects PartMetadata for Vertex AI, and
	// carries a generic data part's metadata inside its data blob instead.
	Backend genai.Backend
}

// ToGenAIPartsWithConfig is ToGenAIParts with an explicit configuration.
//
// Post: result holds one genai part per convertible input part, in order;
// a part that has no content is left out. When the backend is Vertex AI, no
// result part has PartMetadata.
// Failure: returns a nil slice and a non-nil error, naming the part index,
// when a part is nil or a media control value or a data blob is malformed.
// No part of a failed call is returned.
// Deterministic given parts and cfg. Safe for concurrent use.
//
// EXPERIMENTAL: ToGenAIPartsWithConfig is experimental; its API and behavior may change or be removed in a later version.
func ToGenAIPartsWithConfig(parts []*a2a.Part, cfg ToGenAIConfig) ([]*genai.Part, error) {
	vertex := isVertexBackend(cfg.Backend)
	result := make([]*genai.Part, 0, len(parts))
	for i, part := range parts {
		r, err := toGenAIPart(part, vertex)
		if err != nil {
			return nil, fmt.Errorf("part %d: %w", i, err)
		}
		if r == nil {
			continue
		}
		result = append(result, r)
	}
	return result, nil
}

// toGenAIFilePart converts a part holding file bytes or a URL. It returns
// (nil, nil) for a part with neither.
func toGenAIFilePart(part *a2a.Part, vertex bool) (*genai.Part, error) {
	var r *genai.Part
	if raw := part.Raw(); raw != nil {
		r = &genai.Part{InlineData: &genai.Blob{Data: raw, MIMEType: part.MediaType, DisplayName: part.Filename}}
	} else if url := part.URL(); url != "" {
		r = &genai.Part{FileData: &genai.FileData{FileURI: string(url), MIMEType: part.MediaType, DisplayName: part.Filename}}
	} else {
		return nil, nil
	}

	// The media control fields convert under Vertex AI too; only the
	// remaining metadata is dropped there.
	rest, err := restoreMediaControl(part.Metadata, r)
	if err != nil {
		return nil, err
	}
	r.PartMetadata = genAIPartMetadata(rest, vertex)
	return r, nil
}

// toGenAIDataPart converts a part holding a data value. Under Vertex AI a
// generic data part's metadata travels inside its data blob, because the
// part cannot carry PartMetadata there.
func toGenAIDataPart(part *a2a.Part, vertex bool) (*genai.Part, error) {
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
		return &genai.Part{
			CodeExecutionResult: &val,
			PartMetadata:        genAIPartMetadata(part.Metadata, vertex),
		}, nil

	case a2aDataPartTypeFunctionCall:
		var val genai.FunctionCall
		if err := json.Unmarshal(bytes, &val); err != nil {
			return nil, err
		}
		return &genai.Part{
			FunctionCall: &val,
			PartMetadata: genAIPartMetadata(part.Metadata, vertex),
		}, nil

	case a2aDataPartTypeCodeExecutableCode:
		var val genai.ExecutableCode
		if err := json.Unmarshal(bytes, &val); err != nil {
			return nil, err
		}
		return &genai.Part{
			ExecutableCode: &val,
			PartMetadata:   genAIPartMetadata(part.Metadata, vertex),
		}, nil

	case a2aDataPartTypeFunctionResponse:
		var val genai.FunctionResponse
		if err := json.Unmarshal(bytes, &val); err != nil {
			return nil, err
		}
		return &genai.Part{
			FunctionResponse: &val,
			PartMetadata:     genAIPartMetadata(part.Metadata, vertex),
		}, nil

	default:
		var embedded map[string]any
		if vertex {
			embedded = part.Metadata
		}
		blob, err := encodeDataPartBlob(data, embedded)
		if err != nil {
			return nil, err
		}

		var jsonData []byte
		prefix, suffix := []byte("<a2a_datapart_json>"), []byte("</a2a_datapart_json>")
		jsonData = make([]byte, 0, len(prefix)+len(blob)+len(suffix))
		jsonData = append(jsonData, prefix...)
		jsonData = append(jsonData, blob...)
		jsonData = append(jsonData, suffix...)

		return &genai.Part{
			InlineData:   &genai.Blob{Data: jsonData, MIMEType: "text/plain"},
			PartMetadata: genAIPartMetadata(part.Metadata, vertex),
		}, nil
	}
}
