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
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// memToolModel stands in for a real model. Its first answer calls the tool
// "remember" and every later answer is the text "done".
type memToolModel struct{ calls int }

func (*memToolModel) Name() string { return "scripted" }

func (*memToolModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *memToolModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	m.calls++
	content := genai.NewContentFromText("done", genai.RoleModel)
	if m.calls == 1 {
		content = genai.NewContentFromFunctionCall("remember", map[string]any{}, genai.RoleModel)
	}
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(&model.LLMResponse{Content: content, FinishReason: genai.FinishReasonStop}, nil)
	}
}

// memRunTool runs an agent whose model calls one tool, "remember", which runs
// handler with the tool's Context. The runner gets memories as its memory
// service when it is not nil.
func memRunTool(memories memory.Service, handler func(agent.Context)) {
	remember, err := functiontool.New(functiontool.Config{Name: "remember", Description: "Remembers."},
		func(ctx agent.Context, _ struct{}) (map[string]any, error) {
			handler(ctx)
			return map[string]any{}, nil
		})
	if err != nil {
		log.Fatal(err)
	}
	a, err := llmagent.New(llmagent.Config{Name: "helper", Model: &memToolModel{}, Tools: []tool.Tool{remember}})
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             a,
		SessionService:    session.InMemoryService(),
		MemoryService:     memories,
		AutoCreateSession: true,
	})
	if err != nil {
		log.Fatal(err)
	}
	msg := genai.NewContentFromText("My favorite color is teal.", genai.RoleUser)
	for _, err := range r.Run(context.Background(), "user", "s1", msg, agent.RunConfig{}) {
		if err != nil {
			log.Fatal(err)
		}
	}
}

// A tool adds the session it runs in to memory with AddSessionToMemory, even
// though a tool's Context reports no session. Without a memory service the
// call returns an error and does nothing.
func ExampleAddSessionToMemory() {
	memories := memory.InMemoryService()
	memRunTool(memories, func(ctx agent.Context) {
		fmt.Println("with a memory service:", agent.AddSessionToMemory(ctx))
	})
	resp, err := memories.SearchMemory(context.Background(), &memory.SearchRequest{
		AppName: "app", UserID: "user", Query: "favorite color",
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("found:", resp.Memories[0].Content.Parts[0].Text)

	memRunTool(nil, func(ctx agent.Context) {
		fmt.Println("without one:", agent.AddSessionToMemory(ctx))
	})
	// Output:
	// with a memory service: <nil>
	// found: My favorite color is teal.
	// without one: cannot add session to memory: memory service is not available
}

// AddMemory writes memories directly, which only a service that implements
// memory.MemoryAdder accepts. The in-memory service does not, so the error
// matches memory.ErrAddMemoryUnsupported and errors.ErrUnsupported.
func ExampleAddMemory() {
	memRunTool(memory.InMemoryService(), func(ctx agent.Context) {
		err := agent.AddMemory(ctx, []*memory.Entry{{
			Content: genai.NewContentFromText("Prefers teal.", genai.RoleUser),
		}}, nil)
		fmt.Println(errors.Is(err, memory.ErrAddMemoryUnsupported))
		fmt.Println(errors.Is(err, errors.ErrUnsupported))
	})
	// Output:
	// true
	// true
}
