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
	"encoding/json"
	"fmt"
)

// A data blob is the inline blob a generic A2A data part becomes. Between the
// data-part tags it holds JSON in one of two forms: the bare form, the data
// value alone (adk-go's form and a2a-sdk 1.x's), or the wrapper form, a
// serialized a2a-sdk 0.3 DataPart {"data": ..., "metadata": ..., "kind":
// "data"}. Both forms are read. The wrapper form is written only where the
// bare form would lose something: for a data object that itself looks like a
// wrapper, and for metadata that cannot travel in PartMetadata.

const dataPartWrapperKind = "data"

// dataPartWrapper is the wrapper form as this package writes it. Always
// emitting "kind": "data" matches a2a-sdk 0.3 DataPart JSON and disambiguates
// wrapper blobs from bare payloads whose keys happen to be "data" and
// "metadata".
type dataPartWrapper struct {
	Data     any            `json:"data"`
	Metadata map[string]any `json:"metadata,omitempty"`
	Kind     string         `json:"kind"`
}

// encodeDataPartBlob returns the JSON between the data-part tags for an A2A
// data part holding data. With embedded empty and data not of wrapper shape
// it is the bare form: json.Marshal(data). Otherwise it is the wrapper form
// {"data": data, "metadata": embedded, "kind": "data"} ("metadata" omitted
// when embedded is empty).
func encodeDataPartBlob(data any, embedded map[string]any) ([]byte, error) {
	bare, err := json.Marshal(data)
	if err != nil {
		return nil, fmt.Errorf("encode data part blob: %w", err)
	}
	if len(embedded) == 0 && !isWrapperShapedJSON(bare) {
		return bare, nil
	}
	wrapped, err := json.Marshal(dataPartWrapper{
		Data:     json.RawMessage(bare),
		Metadata: embedded,
		Kind:     dataPartWrapperKind,
	})
	if err != nil {
		return nil, fmt.Errorf("encode data part blob: %w", err)
	}
	return wrapped, nil
}

// isWrapperShapedJSON reports whether the JSON value raw is an object of
// wrapper shape. The check runs on the JSON, not on the Go value, so that a
// struct marshaling to a wrapper-shaped object is escaped too.
func isWrapperShapedJSON(raw []byte) bool {
	var obj map[string]any
	if err := json.Unmarshal(raw, &obj); err != nil {
		// Not an object (an array, a string, a number or null): it cannot
		// be mistaken for a wrapper.
		return false
	}
	_, _, ok := wrapperShape(obj)
	return ok
}

// decodeDataPartBlob parses the JSON between the data-part tags. If it has
// wrapper shape it returns the wrapped data and metadata; otherwise it
// returns the decoded JSON value as data and nil metadata. A bare JSON null
// decodes to a nil map[string]any so persisted null data blobs stay valid.
func decodeDataPartBlob(raw []byte) (data any, meta map[string]any, err error) {
	var v any
	if err := json.Unmarshal(raw, &v); err != nil {
		return nil, nil, fmt.Errorf("decode data part blob: %w", err)
	}
	if v == nil {
		return map[string]any(nil), nil, nil
	}
	if obj, ok := v.(map[string]any); ok {
		if data, meta, ok := wrapperShape(obj); ok {
			return data, meta, nil
		}
	}
	return v, nil, nil
}

// wrapperShape reports whether obj is a wrapper-form data blob and returns
// its data value and metadata. It is: every key is "data", "metadata" or
// "kind"; "kind" is present and the string "data"; "data" is present; and
// "metadata" is absent, null or an object.
func wrapperShape(obj map[string]any) (data any, meta map[string]any, ok bool) {
	for k := range obj {
		if k != "data" && k != "metadata" && k != "kind" {
			return nil, nil, false
		}
	}
	if k, ok := obj["kind"].(string); !ok || k != dataPartWrapperKind {
		return nil, nil, false
	}
	data, present := obj["data"]
	if !present {
		return nil, nil, false
	}
	if m, present := obj["metadata"]; present && m != nil {
		if meta, ok = m.(map[string]any); !ok {
			return nil, nil, false
		}
	}
	return data, meta, true
}
