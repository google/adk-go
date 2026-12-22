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
	"fmt"
	"strconv"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"
)

// toUserParts returns the parts of a caller's message that a user can send.
// Thoughts, thought signatures, code execution and server-side tool parts come
// from a model, so a caller's copies are dropped or turned into text, as in
// adk-python's a2a/converters/_user_parts.py. A function call is refused.
func toUserParts(parts []*genai.Part) ([]*genai.Part, error) {
	result := make([]*genai.Part, 0, len(parts))
	for _, part := range parts {
		switch {
		case part == nil:
			continue
		case part.FunctionCall != nil:
			return nil, fmt.Errorf("%w: an A2A request cannot contain a function call", a2a.ErrInvalidParams)
		case part.Thought || part.ToolCall != nil || part.ToolResponse != nil:
			continue
		case part.ExecutableCode != nil:
			result = append(result, genai.NewPartFromText("Executed code:\n"+strconv.Quote(part.ExecutableCode.Code)))
		case part.CodeExecutionResult != nil:
			result = append(result, genai.NewPartFromText("Code execution result:\n"+strconv.Quote(part.CodeExecutionResult.Output)))
		case part.ThoughtSignature != nil:
			if part.Text == "" && part.InlineData == nil && part.FileData == nil && part.FunctionResponse == nil {
				continue
			}
			unsigned := *part
			unsigned.ThoughtSignature = nil
			result = append(result, &unsigned)
		default:
			result = append(result, part)
		}
	}
	return result, nil
}
