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
	"errors"
	"fmt"
	"maps"
	"reflect"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/internal/utils"
)

var (
	a2aDataPartMetaTypeKey             = ToA2AMetaKey("type")
	a2aDataPartMetaLongRunningKey      = ToA2AMetaKey("is_long_running")
	a2aDataPartMetaThoughtSignatureKey = ToA2AMetaKey("thought_signature")
)

const (
	a2aDataPartTypeFunctionCall       = "function_call"
	a2aDataPartTypeFunctionResponse   = "function_response"
	a2aDataPartTypeCodeExecResult     = "code_execution_result"
	a2aDataPartTypeCodeExecutableCode = "executable_code"
	a2aDataPartTypeToolCall           = "tool_call"
	a2aDataPartTypeToolResponse       = "tool_response"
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
//
// A part that sets a function call, function response, code execution
// result, executable code, tool call or tool response, and no text, file or
// inline data, becomes a typed data part. Its data is the genai struct as
// JSON, with genai's field names and without empty fields, except that a
// non-nil empty Args or Response map is written as {}. Its metadata holds
// adk_type, naming the kind, and adk_thought_signature, the ThoughtSignature
// in standard padded base64, when ThoughtSignature is non-nil; a function
// call also gets adk_is_long_running, true iff its ID is in
// longRunningToolIDs; then every PartMetadata entry, which replaces an ADK
// key of the same name. When a part sets several of these fields, which genai
// calls invalid, only the first in the order above is converted. A payload
// that cannot be encoded as JSON is an error naming the kind.
func ToA2APart(part *genai.Part, longRunningToolIDs []string) (*a2a.Part, error) {
	return toA2APart(part, longRunningToolIDs)
}

// ToA2AParts converts the provided genai parts to A2A equivalents. Long
// running tool IDs are used for attaching metadata to the relevant data
// parts. A dropped part (see ToA2APart) is left out of the result, so the
// result can be shorter than parts; it never contains nil. When every part
// is dropped, the result is empty and not nil. Each part converts as
// ToA2APart describes, typed data parts included; when one fails, the result
// is nil and the error names the part's index.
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
	if utils.IsTextPart(part) {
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
	if r, handled, err := typedPartToA2A(part, longRunningToolIDs); handled {
		return r, err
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
	for i, part := range msg.Parts {
		converted, err := converter(ctx, a2a.Event(msg), part)
		if err != nil {
			return nil, err
		}
		if parts, err = converters.AppendConverted(parts, converted); err != nil {
			return nil, fmt.Errorf("part %d: %w", i, err)
		}
	}
	return genai.NewContentFromParts(parts, toGenAIRole(msg.Role)), nil
}

// ToGenAIPart converts the provided A2A part to a genai equivalent. The
// result is nil, with a nil error, when the A2A part carries nothing to
// convert: no file bytes and no URL, no data value, or no content at all.
// Callers must check the result for nil before using it. A nil part is an
// error. The result has no PartMetadata, as for the zero ToGenAIConfig; use
// ToGenAIPartsWithConfig to keep it for the Gemini API.
//
// A data part whose adk_type metadata names a typed kind (see ToA2APart)
// becomes a part with that field set. Its data is read with genai's field
// names or their snake_case form at any depth, with bytes in either base64
// alphabet; keys inside args, response and partMetadata are user data and
// keep their spelling, and keys genai does not know are ignored.
// adk_thought_signature sets ThoughtSignature: a string is decoded as strict
// standard base64 and leaves it nil when it does not decode, a []byte is used
// as is, and any other value leaves it nil; the part converts in every case.
// adk_is_long_running is not read. Data that does not fit the genai type (for
// example args holding a string) is an error naming the kind.
func ToGenAIPart(part *a2a.Part) (*genai.Part, error) {
	return toGenAIPart(part, isVertexBackend(genai.BackendUnspecified))
}

// ToGenAIParts converts the provided A2A parts to genai equivalents. Parts
// that carry nothing to convert (see ToGenAIPart) are left out of the result,
// which never contains nil. When every part is dropped, the result is empty
// and not nil. Each part converts as ToGenAIPart describes, typed data parts
// included.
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
// when a part is nil, a media control value or a data blob is malformed, or
// a typed data part's data does not fit its genai type (see ToGenAIPart).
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
	if r, handled, err := typedPartToGenAI(part, vertex); handled {
		return r, err
	}
	data := part.Data()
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
