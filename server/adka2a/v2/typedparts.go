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

package adka2a

import (
	"encoding/base64"
	"fmt"
	"slices"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/converters"
)

// typedKind describes one genai.Part field that crosses A2A as a typed data
// part: a data part whose data is the field's JSON and whose adk_type
// metadata names the kind.
type typedKind struct {
	// typeKey is the adk_type value.
	typeKey string
	// payload returns the field's value, or a nil interface when it is unset.
	payload func(*genai.Part) any
	// decode sets the field from a data-part payload.
	decode func(*genai.Part, any) error
}

// typedKinds is read-only after package init. For a part that sets several
// of the fields, which genai calls invalid, only the first one in this order
// is converted.
var typedKinds = [...]typedKind{
	kind(a2aDataPartTypeFunctionCall, func(p *genai.Part) **genai.FunctionCall { return &p.FunctionCall }),
	kind(a2aDataPartTypeFunctionResponse, func(p *genai.Part) **genai.FunctionResponse { return &p.FunctionResponse }),
	kind(a2aDataPartTypeCodeExecResult, func(p *genai.Part) **genai.CodeExecutionResult { return &p.CodeExecutionResult }),
	kind(a2aDataPartTypeCodeExecutableCode, func(p *genai.Part) **genai.ExecutableCode { return &p.ExecutableCode }),
	kind(a2aDataPartTypeToolCall, func(p *genai.Part) **genai.ToolCall { return &p.ToolCall }),
	kind(a2aDataPartTypeToolResponse, func(p *genai.Part) **genai.ToolResponse { return &p.ToolResponse }),
}

// kind builds a typedKind from the address of the genai.Part field it maps to.
func kind[T any](typeKey string, field func(*genai.Part) **T) typedKind {
	return typedKind{
		typeKey: typeKey,
		payload: func(p *genai.Part) any {
			v := *field(p)
			if v == nil {
				// A nil *T in an interface would not compare equal to nil.
				return nil
			}
			return v
		},
		decode: func(p *genai.Part, data any) error {
			v, err := decodeData[T](data)
			if err != nil {
				return err
			}
			*field(p) = v
			return nil
		},
	}
}

// typedPartToA2A converts part when it sets one of the typed fields. handled
// is true iff a field was set; then exactly one of r and err is non-nil.
//
// The metadata holds adk_type, adk_thought_signature (standard padded base64)
// when part has a ThoughtSignature, then every PartMetadata entry, which
// replaces an ADK key of the same name. A function call also gets
// adk_is_long_running.
func typedPartToA2A(part *genai.Part, longRunningToolIDs []string) (r *a2a.Part, handled bool, err error) {
	for _, k := range typedKinds {
		v := k.payload(part)
		if v == nil {
			continue
		}
		data, err := converters.ToMapStructure(v)
		if err != nil {
			return nil, true, fmt.Errorf("encode %s data part: %w", k.typeKey, err)
		}
		keepEmptyUserMaps(v, data)

		adk := map[string]any{a2aDataPartMetaTypeKey: k.typeKey}
		if part.ThoughtSignature != nil {
			adk[a2aDataPartMetaThoughtSignatureKey] = base64.StdEncoding.EncodeToString(part.ThoughtSignature)
		}
		if part.FunctionCall != nil {
			adk[a2aDataPartMetaLongRunningKey] = slices.Contains(longRunningToolIDs, part.FunctionCall.ID)
		}
		out := a2a.NewDataPart(data)
		out.Metadata = a2aPartMetadata(adk, part.PartMetadata)
		return out, true, nil
	}
	return nil, false, nil
}

// keepEmptyUserMaps writes "args": {} or "response": {} into data when v, the
// payload typedPartToA2A converted, holds a non-nil empty Args or Response
// map, which converters.ToMapStructure drops under genai's omitempty tags.
// A nil map writes no key.
func keepEmptyUserMaps(v any, data map[string]any) {
	switch v := v.(type) {
	case *genai.FunctionCall:
		if v.Args != nil && len(v.Args) == 0 {
			data["args"] = map[string]any{}
		}
	case *genai.ToolCall:
		if v.Args != nil && len(v.Args) == 0 {
			data["args"] = map[string]any{}
		}
	case *genai.FunctionResponse:
		if v.Response != nil && len(v.Response) == 0 {
			data["response"] = map[string]any{}
		}
	case *genai.ToolResponse:
		if v.Response != nil && len(v.Response) == 0 {
			data["response"] = map[string]any{}
		}
	}
}

// typedPartToGenAI converts part when its adk_type names a typed kind.
// handled is false for any other data part, which takes the generic data-part
// path; when handled is true, exactly one of r and err is non-nil.
//
// The result's PartMetadata is the part's metadata as genAIPartMetadata gives
// it for vertex; adk_is_long_running is not read here.
func typedPartToGenAI(part *a2a.Part, vertex bool) (r *genai.Part, handled bool, err error) {
	typ, _ := part.Meta()[a2aDataPartMetaTypeKey].(string)
	for _, k := range typedKinds {
		if k.typeKey != typ {
			continue
		}
		out := &genai.Part{
			ThoughtSignature: thoughtSignature(part.Metadata),
			PartMetadata:     genAIPartMetadata(part.Metadata, vertex),
		}
		if err := k.decode(out, part.Data()); err != nil {
			return nil, true, fmt.Errorf("decode %s data part: %w", k.typeKey, err)
		}
		return out, true, nil
	}
	return nil, false, nil
}

// decodeData fills a T from a data-part payload. Keys are accepted in their
// genai JSON spelling or in snake_case at every depth, except inside args,
// response and partMetadata, and bytes fields in either base64 alphabet (see
// converters.CamelizeKeys). Keys no field of T has are ignored. data is not
// modified. A payload that is not a map[string]any (a struct a custom
// converter put in the part) is read through its JSON form.
func decodeData[T any](data any) (*T, error) {
	m, ok := data.(map[string]any)
	if !ok {
		var err error
		if m, err = converters.ToMapStructure(data); err != nil {
			return nil, err
		}
	}
	n := converters.CamelizeKeys(m)
	c, ok := n.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("normalized payload is %T, want map[string]any", n)
	}
	converters.StdBase64Fields(c)
	return converters.FromMapStructure[T](c)
}

// thoughtSignature reads adk_thought_signature from meta: a []byte value is
// used as is, a string is decoded with strict standard base64, and the result
// is nil when the key is absent, the string does not decode, or the value has
// any other type.
func thoughtSignature(meta map[string]any) []byte {
	switch v := meta[a2aDataPartMetaThoughtSignatureKey].(type) {
	case []byte:
		return v
	case string:
		b, err := base64.StdEncoding.DecodeString(v)
		if err != nil {
			// DecodeString returns the bytes before the bad input too;
			// a partial signature is never used.
			return nil
		}
		return b
	default:
		return nil
	}
}
