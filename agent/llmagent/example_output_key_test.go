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

package llmagent_test

import (
	"context"
	"fmt"
	"iter"
	"log"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// docModel stands in for a real model. It answers each request with the next
// content of its script.
type docModel struct {
	name   string
	script []*genai.Content
	turn   int
}

func (m *docModel) Name() string { return m.name }

func (*docModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *docModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	content := m.script[m.turn]
	m.turn++
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(&model.LLMResponse{Content: content, FinishReason: genai.FinishReasonStop}, nil)
	}
}

func docTool(name string) tool.Tool {
	t, err := functiontool.New(functiontool.Config{Name: name, Description: "Does " + name + "."},
		func(agent.Context, struct{}) (map[string]any, error) { return map[string]any{}, nil })
	if err != nil {
		log.Fatal(err)
	}
	return t
}

// OutputKey stores the agent's text in session state. Text the model gives
// before a tool call is kept: the stored value joins the text of every
// non-partial event of the agent in the run.
func ExampleConfig_outputKey() {
	llm := &docModel{name: "scripted", script: []*genai.Content{
		{Role: genai.RoleModel, Parts: []*genai.Part{
			genai.NewPartFromText("Let me check the forecast. "),
			genai.NewPartFromFunctionCall("get_forecast", map[string]any{}),
		}},
		genai.NewContentFromText("It will be sunny.", genai.RoleModel),
	}}
	a, err := llmagent.New(llmagent.Config{
		Name:      "forecaster",
		Model:     llm,
		Tools:     []tool.Tool{docTool("get_forecast")},
		OutputKey: "forecast",
	})
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()
	sessions := session.InMemoryService()
	r, err := runner.New(runner.Config{AppName: "app", Agent: a, SessionService: sessions, AutoCreateSession: true})
	if err != nil {
		log.Fatal(err)
	}
	msg := genai.NewContentFromText("Will it rain?", genai.RoleUser)
	for _, err := range r.Run(ctx, "user", "s1", msg, agent.RunConfig{}) {
		if err != nil {
			log.Fatal(err)
		}
	}
	got, err := sessions.Get(ctx, &session.GetRequest{AppName: "app", UserID: "user", SessionID: "s1"})
	if err != nil {
		log.Fatal(err)
	}
	v, err := got.Session.State().Get("forecast")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%q\n", v)
	// Output:
	// "Let me check the forecast. It will be sunny."
}
