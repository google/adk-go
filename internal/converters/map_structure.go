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

package converters

import (
	"bytes"
	"encoding/json"
	"strconv"
	"strings"
)

// ToMapStructure converts any to map[string]any.
//
// Every number is a float64, except an integer a float64 does not write back
// digit for digit, such as one beyond 2^53, which is a [json.Number] holding
// the digits it arrived with. Decoding those to a float64 too would round
// them, and the rounded value is what server/adka2a puts on the wire, since
// this map is the data part it sends. Fractions are unchanged: a float64
// writes back as the same JSON a fraction arrived as.
//
// We can't use mapstructure library in a way compatible with ADK-python, because genai type fields
// don't have proper field tags.
// TODO(yarolegovich): field annotation PR for genai types.
func ToMapStructure(data any) (map[string]any, error) {
	raw, err := json.Marshal(data)
	if err != nil {
		return nil, err
	}

	exact, err := decodeKeepingLargeIntegers(raw)
	if result, ok := exact.(map[string]any); ok && err == nil {
		return result, nil
	}
	// Either err is a number no float64 holds, or the document is not an
	// object, including the nil a JSON null decodes to. Decoding straight
	// into a map rejects and accepts exactly the same documents, and its
	// message is the one callers have always seen, so let it answer rather
	// than report a strconv error here.
	var plain map[string]any
	if err := json.Unmarshal(raw, &plain); err != nil {
		return nil, err
	}
	return plain, nil
}

// decodeKeepingLargeIntegers decodes one JSON value, giving each number the
// float64 it parses as, except an integer that float64 does not write back
// digit for digit, which stays a [json.Number]. It reports an error for a
// number outside the float64 range.
func decodeKeepingLargeIntegers(raw []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	return NarrowNumbers(v)
}

// NarrowNumbers converts [json.Number] values in JSON maps and slices in place
// to float64, except for integers that would not round-trip digit for digit.
func NarrowNumbers(v any) (any, error) {
	switch t := v.(type) {
	case map[string]any:
		for k, member := range t {
			narrowed, err := NarrowNumbers(member)
			if err != nil {
				return nil, err
			}
			t[k] = narrowed
		}
		return t, nil
	case []any:
		for i, member := range t {
			narrowed, err := NarrowNumbers(member)
			if err != nil {
				return nil, err
			}
			t[i] = narrowed
		}
		return t, nil
	case json.Number:
		return narrowNumber(t)
	default:
		return v, nil
	}
}

// narrowNumber returns the float64 n parses as, or n itself when n is an
// integer that float64 does not write back digit for digit.
func narrowNumber(n json.Number) (any, error) {
	f, err := n.Float64()
	if err != nil {
		return nil, err
	}
	// Only an integer is weighed, because only an integer is what this is
	// about: 2^53+1 writes back as 2^53, losing the ID a tool returned. A
	// fraction is left narrowed the way it always was, since the comparison
	// below would not mean the same thing for one -- "2.50" and "2.5" are
	// the same number spelled two ways, and keeping digits for every such
	// spelling would change the type of values no float64 ever lost.
	literal := n.String()
	if !strings.ContainsAny(literal, ".eE") && strconv.FormatFloat(f, 'f', -1, 64) != literal {
		return n, nil
	}
	return f, nil
}

// FromMapStructure converts map[string]any to the type parameter T.
// We can't use mapstructure library in a way compatible with ADK-python, because genai type fields
// don't have proper field tags.
// TODO(yarolegovich): field annotation PR for genai types.
func FromMapStructure[T any](data map[string]any) (*T, error) {
	bytes, err := json.Marshal(data)
	if err != nil {
		return nil, err
	}

	var zero T
	if err := json.Unmarshal(bytes, &zero); err != nil {
		return nil, err
	}
	return &zero, nil
}
