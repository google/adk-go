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

package a2aserve_test

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"log"
	"net/http"
	"net/http/httptest"
	"time"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/remoteagent/v2"
	"google.golang.org/adk/v2/exp/a2aserve"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

func ExampleNewHandler() {
	a, err := agent.New(agent.Config{Name: "analysis_agent", Description: "Analyzes data."})
	if err != nil {
		log.Fatal(err)
	}
	h, err := a2aserve.NewHandler(context.Background(), a2aserve.Config{
		Agent:   a,
		RPCPath: "analysis-agent",
	})
	if err != nil {
		log.Fatal(err)
	}
	// The card advertises port 8000 by default, so the server listens there.
	// A program would now call srv.ListenAndServe.
	srv := &http.Server{Addr: ":8000", Handler: h, ReadHeaderTimeout: 10 * time.Second}

	rec := httptest.NewRecorder()
	srv.Handler.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/analysis-agent/.well-known/agent-card.json", nil))
	var card struct {
		Name string `json:"name"`
		URL  string `json:"url"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &card); err != nil {
		log.Fatal(err)
	}
	fmt.Println(rec.Code, card.Name, card.URL)
	// Output: 200 analysis_agent http://localhost:8000/analysis-agent
}

func ExampleNewHandler_jsonRPCAndExecutorFactory() {
	echo, err := agent.New(agent.Config{
		Name:        "echo_agent",
		Description: "Echoes messages over A2A.",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				var text string
				if uc := ctx.UserContent(); uc != nil && len(uc.Parts) > 0 {
					text = uc.Parts[0].Text
				}
				ev := session.NewEvent(ctx, ctx.InvocationID())
				ev.Author = "echo_agent"
				ev.Content = genai.NewContentFromText("echo: "+text, genai.RoleModel)
				yield(ev, nil)
			}
		},
	})
	if err != nil {
		log.Fatal(err)
	}

	h, err := a2aserve.NewHandler(context.Background(), a2aserve.Config{
		Agent: echo,
		ExecutorFactory: func(rc runner.Config) (a2asrv.AgentExecutor, error) {
			return adka2a.NewExecutor(adka2a.ExecutorConfig{
				RunnerConfig: rc,
				ExecuteInterceptors: []adka2a.ExecuteInterceptor{
					adka2a.NewIncludeArtifactsInA2AEventInterceptor(),
				},
			}), nil
		},
	})
	if err != nil {
		log.Fatal(err)
	}
	srv := httptest.NewServer(h)
	defer srv.Close()

	// Send an A2A 1.0 JSON-RPC request via remoteagent.NewA2A.
	remote, err := remoteagent.NewA2A(remoteagent.A2AConfig{
		Name: "echo_agent",
		AgentCard: &a2a.AgentCard{
			Name:                "echo_agent",
			SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(srv.URL, a2a.TransportProtocolJSONRPC)},
		},
	})
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "client",
		Agent:             remote,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		log.Fatal(err)
	}
	for ev, err := range r.Run(context.Background(), "u1", "s1", genai.NewContentFromText("ping", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			log.Fatal(err)
		}
		if ev.Content != nil && len(ev.Content.Parts) > 0 {
			fmt.Println(ev.Author+":", ev.Content.Parts[0].Text)
		}
	}
	// Output: echo_agent: echo: ping
}
