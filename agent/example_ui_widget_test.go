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

package agent_test

import (
	"context"
	"errors"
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

// docToolModel stands in for a real model. Its first answer calls the tool
// "act" and every later answer is the text "done".
type docToolModel struct{ calls int }

func (*docToolModel) Name() string { return "scripted" }

func (*docToolModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *docToolModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	m.calls++
	content := genai.NewContentFromText("done", genai.RoleModel)
	if m.calls == 1 {
		content = genai.NewContentFromFunctionCall("act", map[string]any{}, genai.RoleModel)
	}
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(&model.LLMResponse{Content: content, FinishReason: genai.FinishReasonStop}, nil)
	}
}

// docRunTool runs an agent whose model calls one tool, "act", which runs
// handler with the tool's Context, and returns the events of the run.
func docRunTool(handler func(agent.Context)) []*session.Event {
	act, err := functiontool.New(functiontool.Config{Name: "act", Description: "Acts."},
		func(ctx agent.Context, _ struct{}) (map[string]any, error) {
			handler(ctx)
			return map[string]any{}, nil
		})
	if err != nil {
		log.Fatal(err)
	}
	a, err := llmagent.New(llmagent.Config{Name: "helper", Model: &docToolModel{}, Tools: []tool.Tool{act}})
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             a,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		log.Fatal(err)
	}
	var events []*session.Event
	msg := genai.NewContentFromText("Show the status.", genai.RoleUser)
	for ev, err := range r.Run(context.Background(), "user", "s1", msg, agent.RunConfig{}) {
		if err != nil {
			log.Fatal(err)
		}
		events = append(events, ev)
	}
	return events
}

// A tool asks the UI host to render a widget beside its function response
// event. A second widget with the same ID in that event is refused.
func ExampleRenderUIWidget() {
	widget := session.UIWidget{
		ID:       "status_dashboard",
		Provider: "mcp",
		Payload:  map[string]any{"resource_uri": "ui://analytics/status"},
	}
	events := docRunTool(func(ctx agent.Context) {
		fmt.Println(agent.RenderUIWidget(ctx, widget))
		fmt.Println(agent.RenderUIWidget(ctx, widget))
	})
	for _, ev := range events {
		for _, w := range ev.Actions.RenderUIWidgets {
			fmt.Printf("event of %s carries widget %s from %s: %v\n", ev.Author, w.ID, w.Provider, w.Payload)
		}
	}
	// Output:
	// <nil>
	// UI widget with ID 'status_dashboard' already exists in the current event actions.
	// event of helper carries widget status_dashboard from mcp: map[resource_uri:ui://analytics/status]
}

// docPlainContext is a Context of the caller's own that does not implement
// agent.UIWidgetRenderer.
type docPlainContext struct{ agent.Context }

// RenderUIWidget returns ErrUnsupportedContext for a context that cannot
// render widgets. It matches errors.ErrUnsupported too.
func ExampleErrUnsupportedContext() {
	err := agent.RenderUIWidget(docPlainContext{}, session.UIWidget{ID: "w"})
	fmt.Println(errors.Is(err, agent.ErrUnsupportedContext))
	fmt.Println(errors.Is(err, errors.ErrUnsupported))
	// Output:
	// true
	// true
}
