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

package llminternal_test

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/tool"
)

// The arguments of set_model_response are always a JSON object, so an output
// schema of any other type is declared under a "result" argument, and the
// final answer is the bare value.
func TestSetModelResponse_NonObjectOutputSchema(t *testing.T) {
	str := &genai.Schema{Type: genai.TypeString}
	obj := &genai.Schema{Type: genai.TypeObject, Properties: map[string]*genai.Schema{"name": str}, Required: []string{"name"}}
	cases := []struct {
		name     string
		schema   *genai.Schema
		rejected map[string]any // arguments of an earlier call, if any
		args     map[string]any
		wantText string
		wantOut  any
	}{
		{"array", &genai.Schema{Type: genai.TypeArray, Items: str}, nil, map[string]any{"result": []any{"Paris", "Rome"}}, `["Paris","Rome"]`, []any{"Paris", "Rome"}},
		{"array after a rejected answer", &genai.Schema{Type: genai.TypeArray, Items: str}, map[string]any{"result": "Paris"}, map[string]any{"result": []any{"Paris"}}, `["Paris"]`, []any{"Paris"}},
		{"string", str, nil, map[string]any{"result": "Paris"}, `"Paris"`, "Paris"},
		{"anyOf", &genai.Schema{AnyOf: []*genai.Schema{obj, str}}, nil, map[string]any{"result": map[string]any{"name": "Paris"}}, `{"name":"Paris"}`, map[string]any{"name": "Paris"}},
		{"object", obj, nil, map[string]any{"name": "Paris"}, `{"name":"Paris"}`, map[string]any{"name": "Paris"}},
		{"object with a result property", &genai.Schema{Type: genai.TypeObject, Properties: map[string]*genai.Schema{"result": str}}, nil, map[string]any{"result": "Paris"}, `{"result":"Paris"}`, map[string]any{"result": "Paris"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var replies []*genai.Content
			if tc.rejected != nil {
				replies = append(replies, genai.NewContentFromFunctionCall("set_model_response", tc.rejected, genai.RoleModel))
			}
			replies = append(replies, genai.NewContentFromFunctionCall("set_model_response", tc.args, genai.RoleModel))
			llm := &testutil.MockModel{Responses: replies}
			a, err := llmagent.New(llmagent.Config{
				Name: "tester", Model: llm, OutputSchema: tc.schema, OutputKey: "out",
				Tools: []tool.Tool{&argsRecordingTool{}},
			})
			if err != nil {
				t.Fatal(err)
			}

			var text string
			var out any
			for ev, err := range testutil.NewTestAgentRunner(t, a).Run(t, "s", "go") {
				if err != nil {
					t.Errorf("run error = %v", err)
					break
				}
				for _, part := range ev.Content.Parts {
					text += part.Text
				}
				if v, ok := ev.Actions.StateDelta["out"]; ok {
					out = v
				}
			}
			if text != tc.wantText {
				t.Errorf("final answer = %s, want %s", text, tc.wantText)
			}
			if diff := cmp.Diff(tc.wantOut, out); diff != "" {
				t.Errorf("state[out] mismatch (-want +got):\n%s", diff)
			}

			for _, gt := range llm.Requests[0].Config.Tools {
				for _, d := range gt.FunctionDeclarations {
					if d.Name != "set_model_response" {
						continue
					}
					if s, ok := d.ParametersJsonSchema.(*genai.Schema); !ok || s.Type != genai.TypeObject {
						t.Errorf("set_model_response parameters are not an object schema: %+v", d.ParametersJsonSchema)
					}
				}
			}
		})
	}
}
