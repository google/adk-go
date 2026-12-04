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
	"encoding/json"
	"fmt"
	"iter"
	"net/http"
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

func ExampleCardRequestInterceptor() {
	// A peer on a loopback address serves an ADK agent over A2A and publishes
	// its card at the well-known path. Its card service wants an API key.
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
	server := httptest.NewUnstartedServer(nil)
	base := "http://" + server.Listener.Addr().String()
	mux := http.NewServeMux()
	mux.Handle("/invoke", a2asrv.NewJSONRPCHandler(a2asrv.NewHandler(executor)))
	mux.HandleFunc("/.well-known/agent-card.json", func(w http.ResponseWriter, r *http.Request) {
		fmt.Println("card request X-Api-Key:", r.Header.Get("X-Api-Key"))
		_ = json.NewEncoder(w).Encode(&a2a.AgentCard{
			Name:                "currency_agent",
			SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(base+"/invoke", a2a.TransportProtocolJSONRPC)},
		})
	})
	server.Config.Handler = mux
	server.Start()
	defer server.Close()

	// The interceptor reads the key from the session state of the invocation
	// that fetches the card.
	apiKey := func(ctx agent.Context) (http.Header, error) {
		key, err := ctx.ReadonlyState().Get("api_key")
		if err != nil {
			return nil, err
		}
		return http.Header{"X-Api-Key": {fmt.Sprint(key)}}, nil
	}
	remote, err := remoteagent.NewA2A(remoteagent.A2AConfig{
		Name:                    "currency_agent",
		AgentCardProvider:       remoteagent.NewAgentCardProvider(server.URL),
		CardRequestInterceptors: []remoteagent.CardRequestInterceptor{apiKey},
	})
	if err != nil {
		fmt.Println("error:", err)
		return
	}

	ctx := context.Background()
	sessions := session.InMemoryService()
	if _, err := sessions.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "user", SessionID: "s1", State: map[string]any{"api_key": "key-123"}}); err != nil {
		fmt.Println("error:", err)
		return
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: remote, SessionService: sessions})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	for ev, err := range r.Run(ctx, "user", "s1", genai.NewContentFromText("Convert 10 USD to EUR", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		if ev.Content != nil && len(ev.Content.Parts) > 0 && ev.Content.Parts[0].Text != "" {
			fmt.Println(ev.Author+":", ev.Content.Parts[0].Text)
		}
	}

	// Output:
	// card request X-Api-Key: key-123
	// currency_agent: 10 USD is 9 EUR
}
