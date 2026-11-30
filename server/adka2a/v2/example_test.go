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

package adka2a_test

import (
	"fmt"
	"net/http"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

func ExampleNewExecutor_jsonRPCHandler() {
	var rootAgent agent.Agent // Build or load your ADK agent here.

	agentCard := &a2a.AgentCard{
		Name: "weather-agent",
		SupportedInterfaces: []*a2a.AgentInterface{
			a2a.NewAgentInterface("http://localhost:8080/invoke", a2a.TransportProtocolJSONRPC),
		},
		Version:            "1.0.0",
		DefaultInputModes:  []string{"text/plain"},
		DefaultOutputModes: []string{"text/plain"},
	}

	executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
		RunnerConfig: runner.Config{
			AppName:        "weather-agent",
			Agent:          rootAgent,
			SessionService: session.InMemoryService(),
		},
	})
	requestHandler := a2asrv.NewHandler(executor)

	mux := http.NewServeMux()
	mux.Handle(a2asrv.WellKnownAgentCardPath, a2asrv.NewStaticAgentCardHandler(agentCard))
	mux.Handle("/invoke", a2asrv.NewJSONRPCHandler(requestHandler))
}

func ExampleToGenAIPartsWithConfig() {
	part := a2a.NewTextPart("Describe this image.")
	part.SetMeta("source", "upload-form")

	// The Gemini API accepts part metadata, so it is kept.
	gemini, err := adka2a.ToGenAIPartsWithConfig([]*a2a.Part{part}, adka2a.ToGenAIConfig{Backend: genai.BackendGeminiAPI})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("Gemini API: %q %v\n", gemini[0].Text, gemini[0].PartMetadata)

	// Vertex AI rejects part metadata, so it is dropped; the text is kept.
	vertex, err := adka2a.ToGenAIPartsWithConfig([]*a2a.Part{part}, adka2a.ToGenAIConfig{Backend: genai.BackendVertexAI})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("Vertex AI: %q %v\n", vertex[0].Text, vertex[0].PartMetadata == nil)

	// Output:
	// Gemini API: "Describe this image." map[source:upload-form]
	// Vertex AI: "Describe this image." true
}
