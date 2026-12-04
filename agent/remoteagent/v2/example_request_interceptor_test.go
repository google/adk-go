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

package remoteagent_test

import (
	"context"
	"fmt"
	"iter"
	"net/http/httptest"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/remoteagent/v2"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

func ExampleRequestInterceptor() {
	served, _ := agent.New(agent.Config{
		Name: "currency_agent",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Content = genai.NewContentFromText("10 USD is 9 EUR", genai.RoleModel)
				yield(ev, nil)
			}
		},
	})
	executor := adka2a.NewExecutor(adka2a.ExecutorConfig{RunnerConfig: runner.Config{
		AppName: "currency", Agent: served, SessionService: session.InMemoryService(),
	}})
	server := httptest.NewServer(a2asrv.NewJSONRPCHandler(a2asrv.NewHandler(executor)))
	defer server.Close()

	appendTag := func(tag string) remoteagent.AfterA2ARequestInterceptor {
		return func(_ agent.Context, _ *a2a.SendMessageRequest, _ a2a.Event, resp *session.Event) (*session.Event, error) {
			if resp.Content == nil || len(resp.Content.Parts) == 0 || resp.Content.Parts[0].Text == "" {
				return nil, nil
			}
			out := *resp
			out.Content = genai.NewContentFromText(resp.Content.Parts[0].Text+tag, genai.Role(resp.Content.Role))
			return &out, nil
		}
	}

	remote, err := remoteagent.NewA2A(remoteagent.A2AConfig{
		Name: "currency_agent",
		AgentCard: &a2a.AgentCard{
			Name:                "currency_agent",
			SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(server.URL, a2a.TransportProtocolJSONRPC)},
		},
		RequestInterceptors: []remoteagent.RequestInterceptor{
			{
				BeforeRequest: func(_ agent.Context, req *a2a.SendMessageRequest) (*session.Event, error) {
					fmt.Println("before[0] parts:", len(req.Message.Parts))
					return nil, nil
				},
				AfterRequest: appendTag(" [outer]"),
			},
			{
				BeforeRequest: func(_ agent.Context, _ *a2a.SendMessageRequest) (*session.Event, error) {
					fmt.Println("before[1]")
					return nil, nil
				},
				AfterRequest: appendTag(" [inner]"),
			},
		},
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             remote,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	for ev, err := range r.Run(context.Background(), "user", "s1", genai.NewContentFromText("Convert 10 USD to EUR", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		if ev.Content != nil && len(ev.Content.Parts) > 0 {
			fmt.Println(ev.Author+":", ev.Content.Parts[0].Text)
		}
	}

	// Output:
	// before[0] parts: 1
	// before[1]
	// currency_agent: 10 USD is 9 EUR [inner] [outer]
}
