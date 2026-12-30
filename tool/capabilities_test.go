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

package tool_test

import (
	"iter"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolutils"
)

// The execution-only types satisfy the callable contracts independently of
// the request processors that register them with an LLM agent.
var (
	_ tool.FunctionTool          = echoFunction{}
	_ tool.StreamingFunctionTool = echoStream{}
	_ tool.RequestProcessor      = registeredEchoFunction{}
	_ tool.RequestProcessor      = registeredEchoStream{}
)

type echoTool struct{}

func (echoTool) Name() string        { return "echo" }
func (echoTool) Description() string { return "Echo text." }
func (echoTool) IsLongRunning() bool { return false }
func (t echoTool) Declaration() *genai.FunctionDeclaration {
	return &genai.FunctionDeclaration{
		Name:        t.Name(),
		Description: t.Description(),
		Parameters: &genai.Schema{
			Type:       genai.TypeObject,
			Properties: map[string]*genai.Schema{"text": {Type: genai.TypeString}},
			Required:   []string{"text"},
		},
	}
}

type echoFunction struct{ echoTool }

func (echoFunction) Run(_ agent.Context, args any) (map[string]any, error) {
	return map[string]any{"result": args.(map[string]any)["text"]}, nil
}

type echoStream struct{ echoTool }

func (echoStream) RunStream(_ agent.Context, args any) iter.Seq2[string, error] {
	text := args.(map[string]any)["text"].(string)
	return func(yield func(string, error) bool) {
		if yield("Echo: ", nil) {
			yield(text, nil)
		}
	}
}

type registeredEchoFunction struct{ echoFunction }

func (t registeredEchoFunction) ProcessRequest(_ agent.Context, req *model.LLMRequest) error {
	return toolutils.PackTool(req, t)
}

type registeredEchoStream struct{ echoStream }

func (t registeredEchoStream) ProcessRequest(_ agent.Context, req *model.LLMRequest) error {
	return toolutils.PackTool(req, t)
}

func TestCustomCallableTools(t *testing.T) {
	for _, tc := range []struct {
		name string
		tool tool.Tool
		want string
	}{
		{name: "function", tool: registeredEchoFunction{}, want: "hello"},
		{name: "streaming", tool: registeredEchoStream{}, want: "Echo: hello"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := &testutil.MockModel{Responses: []*genai.Content{
				genai.NewContentFromFunctionCall(tc.tool.Name(), map[string]any{"text": "hello"}, genai.RoleModel),
				genai.NewContentFromText("Done.", genai.RoleModel),
			}}
			a, err := llmagent.New(llmagent.Config{
				Name:  "echo_agent",
				Model: model,
				Tools: []tool.Tool{tc.tool},
			})
			if err != nil {
				t.Fatalf("llmagent.New() failed: %v", err)
			}

			var responses int
			r := testutil.NewTestAgentRunner(t, a)
			for event, err := range r.Run(t, "echo_session", "Echo hello.") {
				if err != nil {
					t.Fatalf("agent run failed: %v", err)
				}
				if event.Content == nil {
					continue
				}
				for _, part := range event.Content.Parts {
					if resp := part.FunctionResponse; resp != nil {
						responses++
						if resp.Name != tc.tool.Name() || resp.Response["result"] != tc.want {
							t.Error("agent returned the wrong function response")
						}
					}
				}
			}
			if responses != 1 {
				t.Errorf("agent produced %d function responses, want one", responses)
			}
			if len(model.Requests) != 2 {
				t.Fatalf("agent made %d model requests, want two", len(model.Requests))
			}
			config := model.Requests[0].Config
			if config == nil || len(config.Tools) != 1 || len(config.Tools[0].FunctionDeclarations) != 1 ||
				config.Tools[0].FunctionDeclarations[0].Name != tc.tool.Name() {
				t.Error("first model request should advertise the custom tool")
			}
		})
	}
}
