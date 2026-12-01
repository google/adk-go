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

func ExampleA2AConfig_contextBuilderAndForwarding() {
	var seenContextID string
	var seenTexts []string

	served, _ := agent.New(agent.Config{
		Name: "echo_agent",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				seenContextID = ctx.Session().ID()
				if uc := ctx.UserContent(); uc != nil {
					for _, p := range uc.Parts {
						if p.Text != "" {
							seenTexts = append(seenTexts, p.Text)
						}
					}
				}
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Content = genai.NewContentFromText("ack", genai.RoleModel)
				yield(ev, nil)
			}
		},
	})
	executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
		RunnerConfig: runner.Config{
			AppName:        "echo",
			Agent:          served,
			SessionService: session.InMemoryService(),
		},
	})
	server := httptest.NewServer(a2asrv.NewJSONRPCHandler(a2asrv.NewHandler(executor)))
	defer server.Close()

	remote, err := remoteagent.NewA2A(remoteagent.A2AConfig{
		Name: "echo_agent",
		AgentCard: &a2a.AgentCard{
			Name:                "echo_agent",
			SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(server.URL, a2a.TransportProtocolJSONRPC)},
		},
		SessionContextIDForwarding: remoteagent.SessionContextIDNamespaced,
		ContextBuilder: func(ctx agent.InvocationContext, agentName string, partConverter adka2a.GenAIPartConverter) ([]*a2a.Part, string, error) {
			parts, err := partConverter(ctx, nil, genai.NewPartFromText("summary for "+agentName))
			if err != nil {
				return nil, "", err
			}
			// Returning an empty contextID falls back to SessionContextIDNamespaced.
			return parts, "", nil
		},
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	r, err := runner.New(runner.Config{
		AppName:           "billing-app",
		Agent:             remote,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	for _, err := range r.Run(context.Background(), "alice", "sess-42", genai.NewContentFromText("raw input", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			fmt.Println("error:", err)
			return
		}
	}
	fmt.Println("parts:", seenTexts)
	fmt.Println("namespaced len:", len(seenContextID), "differs from raw:", seenContextID != "sess-42")

	// Output:
	// parts: [summary for echo_agent]
	// namespaced len: 64 differs from raw: true
}

func ExampleClientCallContextFrom() {
	var seenTenant any
	customProvider := func(ctx context.Context, card *a2a.AgentCard) (remoteagent.A2AClient, error) {
		defaultClient, err := remoteagent.NewA2AClientProvider(nil)(ctx, card)
		if err != nil {
			return nil, err
		}
		return &callContextInspectingClient{inner: defaultClient, onSend: func(sendCtx context.Context) {
			if cc := remoteagent.ClientCallContextFrom(sendCtx); cc != nil {
				seenTenant = cc.State["tenant"]
			}
		}}, nil
	}

	served, _ := agent.New(agent.Config{
		Name: "echo_agent",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Content = genai.NewContentFromText("done", genai.RoleModel)
				yield(ev, nil)
			}
		},
	})
	executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
		RunnerConfig: runner.Config{
			AppName:        "echo",
			Agent:          served,
			SessionService: session.InMemoryService(),
		},
	})
	server := httptest.NewServer(a2asrv.NewJSONRPCHandler(a2asrv.NewHandler(executor)))
	defer server.Close()

	remote, err := remoteagent.NewA2A(remoteagent.A2AConfig{
		Name: "echo_agent",
		AgentCard: &a2a.AgentCard{
			Name:                "echo_agent",
			SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(server.URL, a2a.TransportProtocolJSONRPC)},
		},
		ClientProvider: customProvider,
		BeforeRequestCallbacks: []remoteagent.BeforeA2ARequestCallback{
			func(ctx agent.Context, _ *a2a.SendMessageRequest) (*session.Event, error) {
				if cc := remoteagent.ClientCallContextFrom(ctx); cc != nil {
					cc.State["tenant"] = "acme"
				}
				return nil, nil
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
	for ev, err := range r.Run(context.Background(), "user", "s1", genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		if ev.Content != nil && len(ev.Content.Parts) > 0 {
			fmt.Println("tenant:", seenTenant, "reply:", ev.Content.Parts[0].Text)
		}
	}

	// Output:
	// tenant: acme reply: done
}

type callContextInspectingClient struct {
	inner  remoteagent.A2AClient
	onSend func(context.Context)
}

func (c *callContextInspectingClient) SendMessage(ctx context.Context, req *a2a.SendMessageRequest) (a2a.SendMessageResult, error) {
	c.onSend(ctx)
	return c.inner.SendMessage(ctx, req)
}

func (c *callContextInspectingClient) SendStreamingMessage(ctx context.Context, req *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error] {
	c.onSend(ctx)
	return c.inner.SendStreamingMessage(ctx, req)
}

func (c *callContextInspectingClient) CancelTask(ctx context.Context, req *a2a.CancelTaskRequest) (*a2a.Task, error) {
	return c.inner.CancelTask(ctx, req)
}

func (c *callContextInspectingClient) Destroy() error {
	return c.inner.Destroy()
}
