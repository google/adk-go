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

package converters

import (
	"bytes"
	"encoding/json"
	"slices"
	"strings"

	"google.golang.org/genai"
)

const dataPartMIMEType = "text/plain"

var dataPartStart, dataPartEnd = []byte("<a2a_datapart_json>"), []byte("</a2a_datapart_json>")

// DataPartBlob returns the inline data that stands for an A2A data part holding
// the given JSON. It is plain text, so a model can read it. adk-python uses the
// same form (src/google/adk/a2a/converters/part_converter.py, A2A_DATA_PART_START_TAG).
func DataPartBlob(data []byte) *genai.Blob {
	return &genai.Blob{Data: slices.Concat(dataPartStart, data, dataPartEnd), MIMEType: dataPartMIMEType}
}

// DataPartJSON returns the JSON of the A2A data part that blob stands for. ok is
// false if blob is nil or anything else.
func DataPartJSON(blob *genai.Blob) (data []byte, ok bool) {
	if blob == nil || blob.MIMEType != dataPartMIMEType {
		return nil, false
	}
	data, ok = bytes.CutPrefix(blob.Data, dataPartStart)
	if !ok {
		return nil, false
	}
	return bytes.CutSuffix(data, dataPartEnd)
}

// DataPartsText returns the JSON of the A2A data parts among parts, one per
// line. Thoughts, files and data without an answer in it are left out.
func DataPartsText(parts []*genai.Part) string {
	var lines []string
	for _, part := range parts {
		if part == nil || part.Thought {
			continue
		}
		if data, ok := DataPartJSON(part.InlineData); ok && hasAnswer(data) {
			lines = append(lines, string(data))
		}
	}
	return strings.Join(lines, "\n")
}

// hasAnswer reports whether the JSON of a data part answers anything. An ADK Go
// server sends a part that it has no other form for as data, such as a thought
// without text or a tool that the model ran on its own side, and an empty
// object to clear a streamed draft.
func hasAnswer(data []byte) bool {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return json.Valid(data) // A list, a string, a number or a bool.
	}
	for name, value := range fields {
		if !isInternalField(name, value) {
			return true
		}
	}
	return false
}

// isInternalField reports whether a field of a data part is one that carries no
// answer in a [genai.Part]. A value that a part cannot have there belongs to the
// answer of an agent that uses the same name.
func isInternalField(name string, value json.RawMessage) bool {
	switch name {
	case "thought":
		return string(value) == "true"
	case "thoughtSignature":
		return bytes.HasPrefix(value, []byte(`"`))
	case "partMetadata", "toolCall", "toolResponse":
		return bytes.HasPrefix(value, []byte("{"))
	default:
		return false
	}
}
