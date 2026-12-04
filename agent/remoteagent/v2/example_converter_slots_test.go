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

func ExampleA2AConfig_inboundConverters() {
	served, _ := agent.New(agent.Config{
		Name: "quote_agent",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Content = genai.NewContentFromText("42 CAD", genai.RoleModel)
				yield(ev, nil)
			}
		},
	})
	// The converter slots read responses that carry adka2a.ADKExtensionURI, which the server writes on its new stream.
	executor := adka2a.NewExecutor(adka2a.ExecutorConfig{RunnerConfig: runner.Config{
		AppName: "quotes", Agent: served, SessionService: session.InMemoryService(),
	}, Stream: adka2a.StreamNew})
	server := httptest.NewServer(a2asrv.NewJSONRPCHandler(a2asrv.NewHandler(executor)))
	defer server.Close()

	remote, err := remoteagent.NewA2A(remoteagent.A2AConfig{
		Name: "quote_agent",
		AgentCard: &a2a.AgentCard{
			Name:                "quote_agent",
			Capabilities:        a2a.AgentCapabilities{Streaming: true},
			SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(server.URL, a2a.TransportProtocolJSONRPC)},
		},
		SessionContextIDForwarding: remoteagent.SessionContextIDRaw,
		ArtifactUpdateConverter: func(ctx agent.InvocationContext, update *a2a.TaskArtifactUpdateEvent, pc adka2a.A2APartConverter) (*session.Event, error) {
			ev, err := adka2a.ToSessionEventWithParts(ctx, update, pc)
			if err != nil || ev == nil || ev.Content == nil {
				return ev, err
			}
			for _, part := range ev.Content.Parts {
				if part != nil && part.Text != "" {
					part.Text = "[quote] " + part.Text
				}
			}
			return ev, nil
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
	for ev, err := range r.Run(context.Background(), "user", "session-1", genai.NewContentFromText("Price?", genai.RoleUser), agent.RunConfig{StreamingMode: agent.StreamingModeSSE}) {
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		if ev.Content != nil && len(ev.Content.Parts) > 0 && ev.Content.Parts[0].Text != "" {
			fmt.Println(ev.Author+":", ev.Content.Parts[0].Text, "ctx="+fmt.Sprint(ev.CustomMetadata["a2a:context_id"]))
		}
	}

	// Output:
	// quote_agent: [quote] 42 CAD ctx=session-1
}
