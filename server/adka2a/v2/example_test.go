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
	"context"
	"fmt"
	"iter"
	"net/http"
	"strings"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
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

func ExampleDefaultRequestConverter() {
	// A converter that runs every request as one tenant and keeps the default
	// conversion of the message, the session id and the run config.
	defaultConverter := adka2a.DefaultRequestConverter(agent.RunConfig{})
	tenantConverter := func(ctx context.Context, execCtx *a2asrv.ExecutorContext, partConverter adka2a.A2APartConverter) (adka2a.RunRequest, error) {
		run, err := defaultConverter(ctx, execCtx, partConverter)
		if err != nil {
			return adka2a.RunRequest{}, err
		}
		run.UserID = "tenant-1"
		return run, nil
	}

	var rootAgent agent.Agent // Build or load your ADK agent here.
	_ = adka2a.NewExecutor(adka2a.ExecutorConfig{
		RunnerConfig: runner.Config{
			AppName:        "weather-agent",
			Agent:          rootAgent,
			SessionService: session.InMemoryService(),
		},
		RequestConverter: tenantConverter,
	})

	// What the executor gets for one request:
	execCtx := &a2asrv.ExecutorContext{
		TaskID:    "task-1",
		ContextID: "ctx-1",
		Message:   a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("What is the weather?")),
	}
	run, err := tenantConverter(context.Background(), execCtx, nil)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Println(run.UserID, run.SessionID, run.Content.Role, run.Content.Parts[0].Text)

	// Output:
	// tenant-1 ctx-1 user What is the weather?
}

// helloRunner is an [adka2a.Runner] that answers every run with the text "hello" from the agent "greeter".
type helloRunner struct{}

func (helloRunner) Run(context.Context, string, string, *genai.Content, agent.RunConfig) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		yield(&session.Event{Author: "greeter", LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("hello", genai.RoleModel)}}, nil)
	}
}

func ExampleExecuteInterceptor() {
	greeter, err := agent.New(agent.Config{Name: "greeter"})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
		RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (adka2a.RunnerConfig, adka2a.Runner, error) {
			cfg := adka2a.RunnerConfig{AppName: "example", Agent: greeter, SessionService: session.InMemoryService()}
			return cfg, helloRunner{}, nil
		},
		ExecuteInterceptors: []adka2a.ExecuteInterceptor{{
			BeforeAgent: func(ctx context.Context, reqCtx *a2asrv.ExecutorContext) (*a2asrv.ExecutorContext, error) {
				fmt.Println("before agent:", reqCtx.TaskID)
				return reqCtx, nil
			},
			AfterEvent: func(ctx adka2a.InterceptorContext, event a2a.Event, adkEvent *session.Event) ([]a2a.Event, error) {
				if update, ok := event.(*a2a.TaskArtifactUpdateEvent); ok {
					for i, part := range update.Artifact.Parts {
						update.Artifact.Parts[i] = a2a.NewTextPart(strings.ToUpper(part.Text()))
					}
				}
				return []a2a.Event{event}, nil
			},
			AfterAgent: func(ctx adka2a.InterceptorContext, final *a2a.TaskStatusUpdateEvent) (*a2a.TaskStatusUpdateEvent, error) {
				final.Metadata["reviewed"] = true
				return final, nil
			},
		}},
	})

	task := a2a.TaskInfo{TaskID: "task-1", ContextID: "ctx-1"}
	execCtx := &a2asrv.ExecutorContext{
		TaskID:    task.TaskID,
		ContextID: task.ContextID,
		Message:   a2a.NewMessageForTask(a2a.MessageRoleUser, task, a2a.NewTextPart("hi")),
	}
	for event, err := range executor.Execute(context.Background(), execCtx) {
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		switch v := event.(type) {
		case *a2a.Task:
			fmt.Println("task", v.Status.State)
		case *a2a.TaskArtifactUpdateEvent:
			fmt.Println("artifact:", v.Artifact.Parts[0].Text())
		case *a2a.TaskStatusUpdateEvent:
			if reviewed, ok := v.Metadata["reviewed"]; ok {
				fmt.Printf("%s reviewed=%v\n", v.Status.State, reviewed)
				continue
			}
			fmt.Println(v.Status.State)
		}
	}

	// Output:
	// before agent: task-1
	// task TASK_STATE_SUBMITTED
	// TASK_STATE_WORKING
	// TASK_STATE_WORKING
	// artifact: hello
	// TASK_STATE_COMPLETED reviewed=true
}

type summaryRunner struct{}

func (summaryRunner) Run(context.Context, string, string, *genai.Content, agent.RunConfig) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		yield(&session.Event{
			Author:      "reporter",
			LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("Here is the summary", genai.RoleModel)},
			Actions:     session.EventActions{ArtifactDelta: map[string]int64{"summary.txt": 0}},
		}, nil)
	}
}

func ExampleNewIncludeArtifactsInA2AEventInterceptor() {
	ctx := context.Background()
	artifacts := artifact.InMemoryService()
	if _, err := artifacts.Save(ctx, &artifact.SaveRequest{
		AppName:   "example",
		UserID:    "A2A_USER_ctx-1",
		SessionID: "ctx-1",
		FileName:  "summary.txt",
		Part:      genai.NewPartFromText("Q4 revenue up 12%"),
	}); err != nil {
		fmt.Println("error:", err)
		return
	}

	reporter, err := agent.New(agent.Config{Name: "reporter"})
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
		RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (adka2a.RunnerConfig, adka2a.Runner, error) {
			cfg := adka2a.RunnerConfig{
				AppName:         "example",
				Agent:           reporter,
				SessionService:  session.InMemoryService(),
				ArtifactService: artifacts,
			}
			return cfg, summaryRunner{}, nil
		},
		ExecuteInterceptors: []adka2a.ExecuteInterceptor{adka2a.NewIncludeArtifactsInA2AEventInterceptor()},
	})

	task := a2a.TaskInfo{TaskID: "task-1", ContextID: "ctx-1"}
	execCtx := &a2asrv.ExecutorContext{
		TaskID:    task.TaskID,
		ContextID: task.ContextID,
		Message:   a2a.NewMessageForTask(a2a.MessageRoleUser, task, a2a.NewTextPart("summarize")),
	}
	// A client that requests the ADK extension gets the stream of artifact updates the interceptor attaches to.
	ctx, _ = a2asrv.NewCallContext(ctx, a2asrv.NewServiceParams(map[string][]string{a2a.SvcParamExtensions: {adka2a.ADKExtensionURI}}))
	for event, err := range executor.Execute(ctx, execCtx) {
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		switch v := event.(type) {
		case *a2a.Task:
			fmt.Println("task", v.Status.State)
		case *a2a.TaskArtifactUpdateEvent:
			if v.Artifact.Name == "" {
				fmt.Println("artifact:", v.Artifact.Parts[0].Text())
			} else {
				fmt.Printf("attached %s: %s\n", v.Artifact.ID, v.Artifact.Parts[0].Text())
			}
		case *a2a.TaskStatusUpdateEvent:
			fmt.Println(v.Status.State)
		}
	}

	// Output:
	// task TASK_STATE_SUBMITTED
	// TASK_STATE_WORKING
	// artifact: Here is the summary
	// attached summary.txt_0: Q4 revenue up 12%
	// TASK_STATE_COMPLETED
}
