// Copyright 2025 Google LLC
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

package remoteagent

import (
	"context"
	"iter"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	legacyA2A "github.com/a2aproject/a2a-go/a2a"
	legacyAClient "github.com/a2aproject/a2a-go/a2aclient"
	legacyASrv "github.com/a2aproject/a2a-go/a2asrv"
	legacyEQ "github.com/a2aproject/a2a-go/a2asrv/eventqueue"
	v2a2a "github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2acompat/a2av0"
	v2asrv "github.com/a2aproject/a2a-go/v2/a2asrv"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a"
	"google.golang.org/adk/v2/session"
)

func TestCompat_OldExecutor_Direct(t *testing.T) {
	agentName := "test-agent"
	agentObj := utils.Must(agent.New(agent.Config{
		Name: agentName,
		Run: func(ic agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				yield(&session.Event{
					LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("hello", genai.RoleModel)},
					Author:      agentName,
				}, nil)
			}
		},
	}))

	// AfterEventCallback receives the artifact update of each event on the new stream only.
	executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
		Stream:     adka2a.StreamNew,
		OutputMode: adka2a.OutputArtifactPerEvent,
		RunnerConfig: runner.Config{
			AppName:        "TestApp",
			Agent:          agentObj,
			SessionService: session.InMemoryService(),
		},
		RunConfig: agent.RunConfig{
			StreamingMode: agent.StreamingModeSSE,
		},
		GenAIPartConverter: func(ctx context.Context, adkEvent *session.Event, part *genai.Part) ([]legacyA2A.Part, error) {
			return []legacyA2A.Part{a2av0.FromV1Part(v2a2a.NewTextPart(part.Text))}, nil
		},
		AfterEventCallback: func(ctx adka2a.ExecutorContext, event *session.Event, processed *legacyA2A.TaskArtifactUpdateEvent) error {
			if processed.Artifact != nil && len(processed.Artifact.Parts) > 0 {
				processed.Artifact.Parts[0] = a2av0.FromV1Part(v2a2a.NewTextPart("modified-by-executor"))
			}
			return nil
		},
	})

	reqCtx := &legacyASrv.RequestContext{
		ContextID: "test-context",
		TaskID:    legacyA2A.NewTaskID(),
		Message:   legacyA2A.NewMessage(legacyA2A.MessageRoleUser, a2av0.FromV1Part(v2a2a.NewTextPart("hi"))),
	}
	queue := &mockQueue{}
	if err := executor.Execute(t.Context(), reqCtx, queue); err != nil {
		t.Fatalf("executor.Execute() error = %v", err)
	}

	found := false
	for _, ev := range queue.events {
		if ae, ok := ev.(*legacyA2A.TaskArtifactUpdateEvent); ok {
			for _, p := range ae.Artifact.Parts {
				gp, _ := adka2a.ToGenAIPart(p)
				if gp != nil && gp.Text == "modified-by-executor" {
					found = true
				}
			}
		}
	}
	if !found {
		t.Error("Did not find modified part in executor output events")
	}
}

func TestCompat_RemoteAgent(t *testing.T) {
	tests := []struct {
		name              string
		executor          *mockV2Executor
		updateConfig      func(config *A2AConfig)
		wantEventWithText string
	}{
		{
			name: "after request callback modifies response",
			executor: &mockV2Executor{
				events: []v2a2a.Event{
					v2a2a.NewMessage(v2a2a.MessageRoleAgent, v2a2a.NewTextPart("hello")),
				},
			},
			updateConfig: func(config *A2AConfig) {
				config.AfterRequestCallbacks = []AfterA2ARequestCallback{
					func(ctx agent.Context, req *legacyA2A.MessageSendParams, resp *session.Event, err error) (*session.Event, error) {
						if resp != nil && resp.Content != nil && len(resp.Content.Parts) > 0 {
							resp.Content.Parts[0].Text = "modified-by-agent-callback"
						}
						return nil, nil
					},
				}
			},
			wantEventWithText: "modified-by-agent-callback",
		},
		{
			name: "before request callback modifies request",
			executor: &mockV2Executor{
				executeFn: func(ctx context.Context, execCtx *v2asrv.ExecutorContext) iter.Seq2[v2a2a.Event, error] {
					return func(yield func(v2a2a.Event, error) bool) {
						text := ""
						if execCtx.Message != nil && len(execCtx.Message.Parts) > 0 {
							text = execCtx.Message.Parts[0].Text()
						}
						yield(v2a2a.NewMessage(v2a2a.MessageRoleAgent, v2a2a.NewTextPart("echo:"+text)), nil)
					}
				},
			},
			updateConfig: func(config *A2AConfig) {
				config.BeforeRequestCallbacks = []BeforeA2ARequestCallback{
					func(ctx agent.Context, req *legacyA2A.MessageSendParams) (*session.Event, error) {
						req.Message = legacyA2A.NewMessage(legacyA2A.MessageRoleUser, legacyA2A.TextPart{Text: "42"})
						return nil, nil
					},
				}
			},
			wantEventWithText: "echo:42",
		},
		{
			name: "before request callback short-circuits",
			executor: &mockV2Executor{
				executeFn: func(ctx context.Context, execCtx *v2asrv.ExecutorContext) iter.Seq2[v2a2a.Event, error] {
					return func(yield func(v2a2a.Event, error) bool) {
						t.Fatal("server should not be called when before callback short-circuits")
					}
				},
			},
			updateConfig: func(config *A2AConfig) {
				config.BeforeRequestCallbacks = []BeforeA2ARequestCallback{
					func(ctx agent.Context, req *legacyA2A.MessageSendParams) (*session.Event, error) {
						return &session.Event{
							LLMResponse: model.LLMResponse{
								Content: genai.NewContentFromText("cached-response", genai.RoleModel),
							},
						}, nil
					},
				}
			},
			wantEventWithText: "cached-response",
		},
		{
			name: "custom converter",
			executor: &mockV2Executor{
				events: []v2a2a.Event{
					v2a2a.NewMessage(v2a2a.MessageRoleAgent, v2a2a.NewTextPart("original")),
				},
			},
			updateConfig: func(config *A2AConfig) {
				config.Converter = func(ctx agent.InvocationContext, req *legacyA2A.MessageSendParams, event legacyA2A.Event, err error) (*session.Event, error) {
					ev := session.NewEvent(ctx, "custom")
					ev.Author = ctx.Agent().Name()
					ev.LLMResponse = model.LLMResponse{
						Content:      genai.NewContentFromText("converted", genai.RoleModel),
						TurnComplete: true,
					}
					return ev, nil
				}
			},
			wantEventWithText: "converted",
		},
		{
			name: "GenAI part converter",
			executor: &mockV2Executor{
				executeFn: func(ctx context.Context, execCtx *v2asrv.ExecutorContext) iter.Seq2[v2a2a.Event, error] {
					return func(yield func(v2a2a.Event, error) bool) {
						if execCtx.Message != nil {
							for _, p := range execCtx.Message.Parts {
								if p.Text() == "custom:hello" {
									yield(v2a2a.NewMessage(v2a2a.MessageRoleAgent, v2a2a.NewTextPart("converter-verified")), nil)
									return
								}
							}
						}
						yield(v2a2a.NewMessage(v2a2a.MessageRoleAgent, v2a2a.NewTextPart("converter-not-applied")), nil)
					}
				},
			},
			updateConfig: func(config *A2AConfig) {
				config.GenAIPartConverter = func(ctx context.Context, adkEvent *session.Event, part *genai.Part) ([]legacyA2A.Part, error) {
					if part.Text != "" {
						return []legacyA2A.Part{a2av0.FromV1Part(v2a2a.NewTextPart("custom:" + part.Text))}, nil
					}
					return adka2a.ToA2AParts([]*genai.Part{part}, nil)
				}
			},
			wantEventWithText: "converter-verified",
		},
		{
			name: "A2A part converter",
			executor: &mockV2Executor{
				events: []v2a2a.Event{
					v2a2a.NewMessage(v2a2a.MessageRoleAgent, v2a2a.NewTextPart("raw-response")),
				},
			},
			updateConfig: func(config *A2AConfig) {
				config.A2APartConverter = func(ctx context.Context, a2aEvent legacyA2A.Event, part legacyA2A.Part) ([]*genai.Part, error) {
					tp, ok := part.(legacyA2A.TextPart)
					if ok {
						return []*genai.Part{genai.NewPartFromText("custom:" + tp.Text)}, nil
					}
					return adka2a.ToGenAIParts([]legacyA2A.Part{part})
				}
			},
			wantEventWithText: "custom:raw-response",
		},
		{
			name: "multiple after request callbacks execute in order",
			executor: &mockV2Executor{
				events: []v2a2a.Event{
					v2a2a.NewMessage(v2a2a.MessageRoleAgent, v2a2a.NewTextPart("hello")),
				},
			},
			updateConfig: func(config *A2AConfig) {
				config.AfterRequestCallbacks = []AfterA2ARequestCallback{
					func(ctx agent.Context, req *legacyA2A.MessageSendParams, resp *session.Event, err error) (*session.Event, error) {
						if resp != nil && resp.Content != nil && len(resp.Content.Parts) > 0 {
							resp.Content.Parts[0].Text += "-first"
						}
						return nil, nil
					},
					func(ctx agent.Context, req *legacyA2A.MessageSendParams, resp *session.Event, err error) (*session.Event, error) {
						if resp != nil && resp.Content != nil && len(resp.Content.Parts) > 0 {
							resp.Content.Parts[0].Text += "-second"
						}
						return nil, nil
					},
				}
			},
			wantEventWithText: "hello-first-second",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			server := startA2AServer(t, tc.executor)
			card := newLegacyCard(server.URL)
			config := A2AConfig{Name: "remote-agent", AgentCard: card}
			tc.updateConfig(&config)
			agnt, err := NewA2A(config)
			if err != nil {
				t.Fatalf("NewA2A() error = %v", err)
			}
			ic := newInvocationContext(t, []*session.Event{newUserHello()})
			events, err := runAndCollect(ic, agnt)
			if err != nil {
				t.Fatalf("agent.Run() error = %v", err)
			}
			foundText := false
			var texts []string
			for _, ev := range events {
				if foundText {
					break
				}
				if ev.Content == nil {
					continue
				}
				for _, p := range ev.Content.Parts {
					if p.Text == tc.wantEventWithText {
						foundText = true
						break
					}
					if p.Text != "" {
						texts = append(texts, p.Text)
					}
				}
			}
			if !foundText {
				t.Errorf("expected text %q in events, got texts: %v", tc.wantEventWithText, texts)
			}
		})
	}
}

func TestCompat_RemoteTaskCleanupCallback(t *testing.T) {
	mockExec := &mockV2Executor{
		executeFn: func(ctx context.Context, execCtx *v2asrv.ExecutorContext) iter.Seq2[v2a2a.Event, error] {
			return func(yield func(v2a2a.Event, error) bool) {
				if !yield(v2a2a.NewSubmittedTask(execCtx, execCtx.Message), nil) {
					return
				}
				for ctx.Err() == nil {
					data := v2a2a.NewDataPart(map[string]any{"tick": true})
					if !yield(v2a2a.NewArtifactEvent(execCtx, data), nil) {
						return
					}
					time.Sleep(1 * time.Millisecond)
				}
				yield(v2a2a.NewStatusUpdateEvent(execCtx, v2a2a.TaskStateCompleted, nil), nil)
			}
		},
	}

	server := startA2AServer(t, mockExec)
	card := newLegacyCard(server.URL)

	cleanupCalled := false
	var cleanupTaskInfo legacyA2A.TaskInfo
	oldAgent := utils.Must(NewA2A(A2AConfig{
		Name:      "remote-agent",
		AgentCard: card,
		RemoteTaskCleanupCallback: func(ctx context.Context, card *legacyA2A.AgentCard, client *legacyAClient.Client, taskInfo legacyA2A.TaskInfo, cause error) {
			cleanupCalled = true
			cleanupTaskInfo = taskInfo
		},
	}))

	// Use a cancelable context so we can trigger cleanup by canceling mid-stream.
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	svc := session.InMemoryService()
	resp, err := svc.Create(ctx, &session.CreateRequest{AppName: t.Name(), UserID: "test"})
	if err != nil {
		t.Fatalf("session.Create() error = %v", err)
	}
	hello := newUserHello()
	if err := svc.AppendEvent(ctx, resp.Session, hello); err != nil {
		t.Fatalf("AppendEvent() error = %v", err)
	}
	ic := icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{
		Session:   resp.Session,
		RunConfig: &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
	})

	// Break out of the run after receiving a couple events to trigger cleanup.
	count := 0
	for _, err := range oldAgent.Run(ic) {
		if err != nil {
			break
		}
		count++
		if count >= 2 {
			cancel()
		}
	}

	if !cleanupCalled {
		t.Error("RemoteTaskCleanupCallback was not called")
	}
	if cleanupTaskInfo.TaskID == "" {
		t.Error("RemoteTaskCleanupCallback received empty TaskID")
	}
}

func TestCompat_ContextPropagation(t *testing.T) {
	appName := "yesapp"
	sessionService := session.InMemoryService()
	agnt := utils.Must(agent.New(agent.Config{
		Name: appName,
		Run: func(ic agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				yield(&session.Event{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("Yes", genai.RoleModel)}}, nil)
			}
		},
	}))
	executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
		RunnerConfig: runner.Config{
			AppName:        appName,
			Agent:          agnt,
			SessionService: sessionService,
		},
	})

	handler := legacyASrv.NewHandler(
		executor,
		legacyASrv.WithCallInterceptor(&testSrvAuthInterceptor{
			BeforeFunc: func(ctx context.Context, callCtx *legacyASrv.CallContext, req *legacyASrv.Request) (context.Context, error) {
				if headers, _ := callCtx.RequestMeta().Get("authorization"); len(headers) > 0 {
					callCtx.User = &legacyASrv.AuthenticatedUser{UserName: headers[0]}
				}
				return ctx, nil
			},
		}),
	)
	server := httptest.NewServer(legacyASrv.NewJSONRPCHandler(handler))
	t.Cleanup(server.Close)

	userID := "user123"
	remote, err := NewA2A(A2AConfig{
		Name:      "yes-client",
		AgentCard: newLegacyCard(server.URL),
		ClientFactory: legacyAClient.NewFactory(legacyAClient.WithInterceptors(
			&testClientAuthInterceptor{
				BeforeFunc: func(ctx context.Context, req *legacyAClient.Request) (context.Context, error) {
					req.Meta["Authorization"] = []string{userID}
					return ctx, nil
				},
			},
		)),
	})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}
	_, err = runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), remote)
	if err != nil {
		t.Fatalf("agent.Run() error = %v", err)
	}

	sessions, err := sessionService.List(t.Context(), &session.ListRequest{
		AppName: appName,
		UserID:  userID,
	})
	if err != nil {
		t.Fatalf("sessionService.List() error = %v", err)
	}
	if len(sessions.Sessions) != 1 {
		t.Fatalf("len(sessions.Sessions) = %d, want 1", len(sessions.Sessions))
	}
}

type testSrvAuthInterceptor struct {
	legacyASrv.PassthroughCallInterceptor
	BeforeFunc func(ctx context.Context, callCtx *legacyASrv.CallContext, req *legacyASrv.Request) (context.Context, error)
}

func (i *testSrvAuthInterceptor) Before(ctx context.Context, callCtx *legacyASrv.CallContext, req *legacyASrv.Request) (context.Context, error) {
	if i.BeforeFunc != nil {
		return i.BeforeFunc(ctx, callCtx, req)
	}
	return ctx, nil
}

type testClientAuthInterceptor struct {
	legacyAClient.PassthroughInterceptor
	BeforeFunc func(ctx context.Context, req *legacyAClient.Request) (context.Context, error)
}

func (i *testClientAuthInterceptor) Before(ctx context.Context, req *legacyAClient.Request) (context.Context, error) {
	if i.BeforeFunc != nil {
		return i.BeforeFunc(ctx, req)
	}
	return ctx, nil
}

type mockQueue struct {
	events []legacyA2A.Event
}

func (q *mockQueue) Write(ctx context.Context, event legacyA2A.Event) error {
	q.events = append(q.events, event)
	return nil
}

func (q *mockQueue) WriteVersioned(ctx context.Context, event legacyA2A.Event, version legacyA2A.TaskVersion) error {
	return q.Write(ctx, event)
}

func (q *mockQueue) Read(ctx context.Context) (legacyA2A.Event, legacyA2A.TaskVersion, error) {
	var v legacyA2A.TaskVersion
	return nil, v, nil
}

func (q *mockQueue) Close() error { return nil }

type mockV2Executor struct {
	events    []v2a2a.Event
	executeFn func(ctx context.Context, execCtx *v2asrv.ExecutorContext) iter.Seq2[v2a2a.Event, error]
}

func (e *mockV2Executor) Execute(ctx context.Context, execCtx *v2asrv.ExecutorContext) iter.Seq2[v2a2a.Event, error] {
	if e.executeFn != nil {
		return e.executeFn(ctx, execCtx)
	}
	return func(yield func(v2a2a.Event, error) bool) {
		for _, ev := range e.events {
			if !yield(ev, nil) {
				return
			}
		}
	}
}

func (e *mockV2Executor) Cancel(ctx context.Context, execCtx *v2asrv.ExecutorContext) iter.Seq2[v2a2a.Event, error] {
	return func(yield func(v2a2a.Event, error) bool) {
		yield(v2a2a.NewStatusUpdateEvent(execCtx, v2a2a.TaskStateCanceled, nil), nil)
	}
}

func startA2AServer(t *testing.T, executor *mockV2Executor) *httptest.Server {
	t.Helper()
	handler := v2asrv.NewHandler(executor)
	server := httptest.NewServer(v2asrv.NewJSONRPCHandler(handler))
	t.Cleanup(server.Close)
	return server
}

func newLegacyCard(serverURL string) *legacyA2A.AgentCard {
	return a2av0.FromV1AgentCard(&v2a2a.AgentCard{
		SupportedInterfaces: []*v2a2a.AgentInterface{
			v2a2a.NewAgentInterface(serverURL, v2a2a.TransportProtocolJSONRPC),
		},
		Capabilities: v2a2a.AgentCapabilities{Streaming: true},
	})
}

func newV0Card(serverURL string) *legacyA2A.AgentCard {
	return a2av0.FromV1AgentCard(&v2a2a.AgentCard{
		SupportedInterfaces: []*v2a2a.AgentInterface{
			{
				URL:             serverURL,
				ProtocolBinding: v2a2a.TransportProtocolJSONRPC,
				ProtocolVersion: a2av0.Version,
			},
		},
		Capabilities: v2a2a.AgentCapabilities{Streaming: true},
	})
}

func newInvocationContext(t *testing.T, events []*session.Event) agent.InvocationContext {
	t.Helper()
	ctx := t.Context()
	service := session.InMemoryService()
	resp, err := service.Create(ctx, &session.CreateRequest{AppName: t.Name(), UserID: "test"})
	if err != nil {
		t.Fatalf("sessionService.Create() error = %v", err)
	}
	for _, event := range events {
		if err := service.AppendEvent(ctx, resp.Session, event); err != nil {
			t.Fatalf("sessionService.AppendEvent() error = %v", err)
		}
	}

	ic := icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{
		Session: resp.Session,
		RunConfig: &agent.RunConfig{
			StreamingMode: agent.StreamingModeSSE,
		},
	})
	return ic
}

func newUserHello() *session.Event {
	event := session.NewEvent(context.Background(), "invocation")
	event.Author = "user"
	event.LLMResponse = model.LLMResponse{
		Content: genai.NewContentFromText("hello", genai.RoleUser),
	}
	return event
}

func runAndCollect(ic agent.InvocationContext, agnt agent.Agent) ([]*session.Event, error) {
	var collected []*session.Event
	for ev, err := range agnt.Run(ic) {
		if err != nil {
			return collected, err
		}
		collected = append(collected, ev)
	}
	return collected, nil
}

type mockLegacyExecutor struct {
	executeFn func(ctx context.Context, reqCtx *legacyASrv.RequestContext, queue legacyEQ.Queue) error
	cancelFn  func(ctx context.Context, reqCtx *legacyASrv.RequestContext, queue legacyEQ.Queue) error
	cleanupFn func(ctx context.Context, reqCtx *legacyASrv.RequestContext, result legacyA2A.SendMessageResult, err error)
}

var (
	_ legacyASrv.AgentExecutor         = (*mockLegacyExecutor)(nil)
	_ legacyASrv.AgentExecutionCleaner = (*mockLegacyExecutor)(nil)

	transferToolName      = "transfer_to_agent"
	modelTextRootTransfer = "transferring... please hold... beepboop..."
)

type testA2AServer struct {
	*httptest.Server
	handler legacyASrv.RequestHandler
}

func (e *mockLegacyExecutor) Execute(ctx context.Context, reqCtx *legacyASrv.RequestContext, queue legacyEQ.Queue) error {
	if e.executeFn != nil {
		return e.executeFn(ctx, reqCtx, queue)
	}
	return nil
}

func (e *mockLegacyExecutor) Cancel(ctx context.Context, reqCtx *legacyASrv.RequestContext, queue legacyEQ.Queue) error {
	if e.cancelFn != nil {
		return e.cancelFn(ctx, reqCtx, queue)
	}
	return queue.Write(ctx, legacyA2A.NewStatusUpdateEvent(reqCtx, legacyA2A.TaskStateCanceled, nil))
}

func (e *mockLegacyExecutor) Cleanup(ctx context.Context, reqCtx *legacyASrv.RequestContext, result legacyA2A.SendMessageResult, err error) {
	if e.cleanupFn != nil {
		e.cleanupFn(ctx, reqCtx, result, err)
	}
}

func startLegacyA2AServer(t *testing.T, executor legacyASrv.AgentExecutor) *testA2AServer {
	t.Helper()
	handler := legacyASrv.NewHandler(executor)
	server := httptest.NewServer(legacyASrv.NewJSONRPCHandler(handler))
	return &testA2AServer{Server: server, handler: handler}
}

func newLegacyA2AClient(t *testing.T, server *testA2AServer) *legacyAClient.Client {
	t.Helper()
	card := newV0Card(server.Server.URL)
	client, err := legacyAClient.NewFromCard(t.Context(), card)
	if err != nil {
		t.Fatalf("legacyAClient.NewFromCard() error = %v", err)
	}
	return client
}

func newA2ARemoteAgent(t *testing.T, name string, server *testA2AServer) agent.Agent {
	t.Helper()
	card := newV0Card(server.Server.URL)

	return utils.Must(NewA2A(A2AConfig{AgentCard: card, Name: name}))
}

type llmStub struct {
	name            string
	generateContent func(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error]
}

func (d *llmStub) Name() string {
	return d.name
}

func (d *llmStub) Capabilities() model.Capabilities { return model.Capabilities{} }

func (d *llmStub) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return d.generateContent(ctx, req, stream)
}

func newRootAgent(name string, subAgent agent.Agent) agent.Agent {
	return utils.Must(llmagent.New(llmagent.Config{
		Name:      name,
		SubAgents: []agent.Agent{subAgent},
		Model: &llmStub{
			name: name + "-model",
			generateContent: func(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
				return func(yield func(*model.LLMResponse, error) bool) {
					yield(&model.LLMResponse{
						Content: genai.NewContentFromParts([]*genai.Part{
							genai.NewPartFromText(modelTextRootTransfer),
							genai.NewPartFromFunctionCall(transferToolName, map[string]any{"agent_name": subAgent.Name()}),
						}, genai.RoleModel),
					}, nil)
				}
			},
		},
	}))
}

func TestCompat_A2ACleanupPropagation(t *testing.T) {
	remoteTaskIDChan, remoteCleanupCalledChan := make(chan legacyA2A.TaskID, 1), make(chan struct{}, 2)
	// Artifact text the mock subagent streams; the cancel step keys off it.
	const remoteArtifactText = "remote-subagent-working"
	// Remote A2A server publishes a submitted task and start generating artifact updates
	// until it detects a context cancellation
	serverB := startLegacyA2AServer(t, &mockLegacyExecutor{
		cancelFn: func(ctx context.Context, reqCtx *legacyASrv.RequestContext, queue legacyEQ.Queue) error {
			event := legacyA2A.NewStatusUpdateEvent(reqCtx, legacyA2A.TaskStateCanceled, nil)
			event.Final = true
			return queue.Write(ctx, event)
		},
		executeFn: func(ctx context.Context, reqCtx *legacyASrv.RequestContext, queue legacyEQ.Queue) error {
			remoteTaskIDChan <- reqCtx.TaskID
			if err := queue.Write(ctx, legacyA2A.NewSubmittedTask(reqCtx, reqCtx.Message)); err != nil {
				return err
			}
			for ctx.Err() == nil {
				if err := queue.Write(ctx, legacyA2A.NewArtifactEvent(reqCtx, legacyA2A.TextPart{Text: remoteArtifactText})); err != nil {
					return err
				}
				time.Sleep(1 * time.Millisecond)
			}
			return queue.Write(ctx, legacyA2A.NewStatusUpdateEvent(reqCtx, legacyA2A.TaskStateCompleted, nil))
		},
		cleanupFn: func(ctx context.Context, reqCtx *legacyASrv.RequestContext, result legacyA2A.SendMessageResult, cause error) {
			remoteCleanupCalledChan <- struct{}{}
		},
	})
	defer serverB.Close()

	// Root server connects to server B through remote subagent
	remoteAgentB := newA2ARemoteAgent(t, "remote-agent-b", serverB)
	rootA := newRootAgent("agent-b", remoteAgentB)

	// A2A Execution Cleanup callback
	executorCleanupCalledChan := make(chan struct{}, 2)
	executorA := adka2a.NewExecutor(adka2a.ExecutorConfig{
		OutputMode: adka2a.OutputArtifactPerEvent,
		RunnerConfig: runner.Config{
			AppName:        rootA.Name(),
			SessionService: session.InMemoryService(),
			Agent:          rootA,
		},
		A2AExecutionCleanupCallback: func(ctx context.Context, reqCtx *legacyASrv.RequestContext, subAgentCards []*legacyA2A.AgentCard, result legacyA2A.SendMessageResult, cause error) {
			executorCleanupCalledChan <- struct{}{}
		},
		RunConfig: agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
	})

	serverA := startLegacyA2AServer(t, executorA)
	defer serverA.Close()

	client := newLegacyA2AClient(t, serverA)

	// Join the detached streaming/cancel goroutines before teardown; a late
	// t.Errorf from an in-flight RPC on a finished test would panic.
	var wg sync.WaitGroup
	t.Cleanup(wg.Wait)

	// remoteStreamingChan closes when the sub-agent's own output first reaches the client, as the message of a working
	// status update; those updates are not sent to statusUpdateEventChan.
	statusUpdateEventChan := make(chan legacyA2A.Event, 10)
	remoteStreamingChan := make(chan struct{})
	wg.Go(func() {
		defer close(statusUpdateEventChan)
		remoteStreaming := false
		msg := legacyA2A.NewMessage(legacyA2A.MessageRoleUser, legacyA2A.TextPart{Text: "work"})
		for event, err := range client.SendStreamingMessage(t.Context(), &legacyA2A.MessageSendParams{Message: msg}) {
			if err != nil {
				t.Errorf("client.SendStreamingMessage() error = %v", err)
				return
			}
			if tsu, ok := event.(*legacyA2A.TaskStatusUpdateEvent); ok && statusMessageContainsText(tsu, remoteArtifactText) {
				if !remoteStreaming {
					remoteStreaming = true
					close(remoteStreamingChan)
				}
				continue
			}
			statusUpdateEventChan <- event
		}
	})

	// Cancel only after the subagent's output reaches the client: before that the
	// parent doesn't know the subagent task ID, so cancellation can't propagate.
	firstUpdate := testutil.AwaitValue(t, statusUpdateEventChan, "first status update")
	taskID := firstUpdate.TaskInfo().TaskID
	testutil.AwaitN(t, remoteStreamingChan, 1, "remote subagent streaming")
	cancelResultChan := make(chan *legacyA2A.Task, 1)
	wg.Go(func() {
		defer close(cancelResultChan)
		task, err := client.CancelTask(t.Context(), &legacyA2A.TaskIDParams{ID: taskID})
		if err != nil {
			t.Errorf("client.CancelTask() error = %v", err)
			return
		}
		cancelResultChan <- task
	})

	// Check the streaming message sender got a canceled state task in their response
	var lastStreamingUpdate legacyA2A.Event
	for event := range statusUpdateEventChan {
		lastStreamingUpdate = event
	}
	if tu, ok := lastStreamingUpdate.(*legacyA2A.TaskStatusUpdateEvent); ok {
		if tu.Status.State != legacyA2A.TaskStateCanceled {
			t.Errorf("lastStreamingUpdate.Status.State = %q, want %q", tu.Status.State, legacyA2A.TaskStateCanceled)
		}
	} else {
		t.Fatalf("type(lastStreamingUpdate) = %T, want *a2a.TaskStatusUpdateEvent", lastStreamingUpdate)
	}

	// Check subagent task got canceled when the parent task was canceled.
	// Subagent cleanup fires twice: once for cancellation, once for execution.
	// A generous deadline avoids flaking under CPU contention.
	testutil.AwaitN(t, remoteCleanupCalledChan, 2, "remote cleanup")
	remoteTaskID := testutil.AwaitValue(t, remoteTaskIDChan, "server B remote task ID")
	testutil.AwaitN(t, executorCleanupCalledChan, 2, "executor cleanup")

	remoteClient := newLegacyA2AClient(t, serverB)
	remoteTask, err := remoteClient.GetTask(t.Context(), &legacyA2A.TaskQueryParams{ID: remoteTaskID})
	if err != nil {
		t.Fatalf("remoteClient.GetTask() error = %v", err)
	}
	if remoteTask.Status.State != legacyA2A.TaskStateCanceled {
		t.Errorf("remoteTask.Status.State = %q, want %q", remoteTask.Status.State, legacyA2A.TaskStateCanceled)
	}

	// Join the cancel RPC so it can't log on t after the test returns.
	testutil.AwaitN(t, cancelResultChan, 1, "cancel task")
}

func statusMessageContainsText(tsu *legacyA2A.TaskStatusUpdateEvent, substr string) bool {
	if tsu.Status.Message == nil {
		return false
	}
	for _, p := range tsu.Status.Message.Parts {
		if tp, ok := p.(legacyA2A.TextPart); ok && strings.Contains(tp.Text, substr) {
			return true
		}
	}
	return false
}

func TestCompat_RequestInterceptors(t *testing.T) {
	t.Run("before_only_and_empty_after_callbacks_preserve_continuation", func(t *testing.T) {
		var (
			firstTaskID     v2a2a.TaskID
			receivedTaskIDs []v2a2a.TaskID
			receivedTexts   []string
		)
		callIdx := 0
		exec := &mockV2Executor{
			executeFn: func(ctx context.Context, execCtx *v2asrv.ExecutorContext) iter.Seq2[v2a2a.Event, error] {
				return func(yield func(v2a2a.Event, error) bool) {
					callIdx++
					if execCtx.Message != nil {
						receivedTaskIDs = append(receivedTaskIDs, execCtx.Message.TaskID)
						if len(execCtx.Message.Parts) > 0 {
							receivedTexts = append(receivedTexts, execCtx.Message.Parts[0].Text())
						}
					}
					if execCtx.StoredTask == nil {
						firstTaskID = execCtx.TaskID
						if !yield(v2a2a.NewSubmittedTask(execCtx, execCtx.Message), nil) {
							return
						}
					}
					state := v2a2a.TaskStateInputRequired
					text := "need input"
					if callIdx == 2 {
						state = v2a2a.TaskStateCompleted
						text = "done"
					}
					yield(v2a2a.NewStatusUpdateEvent(execCtx, state, v2a2a.NewMessage(v2a2a.MessageRoleAgent, v2a2a.NewTextPart(text))), nil)
				}
			},
		}
		server := startA2AServer(t, exec)
		beforeCalls := 0
		agnt, err := NewA2A(A2AConfig{
			Name:                  "remote-agent",
			AgentCard:             newLegacyCard(server.URL),
			AfterRequestCallbacks: []AfterA2ARequestCallback{},
			RequestInterceptors: []RequestInterceptor{
				{
					BeforeRequest: func(ctx agent.Context, req *legacyA2A.MessageSendParams) (*session.Event, error) {
						beforeCalls++
						if len(req.Message.Parts) > 0 {
							if tp, ok := req.Message.Parts[0].(legacyA2A.TextPart); ok {
								req.Message.Parts[0] = legacyA2A.TextPart{Text: tp.Text + "[before]", Metadata: tp.Metadata}
							}
						}
						return nil, nil
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		svc := session.InMemoryService()
		r, err := runner.New(runner.Config{
			AppName:        t.Name(),
			Agent:          agnt,
			SessionService: svc,
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}
		sessResp, err := svc.Create(t.Context(), &session.CreateRequest{AppName: t.Name(), UserID: "u1"})
		if err != nil {
			t.Fatalf("svc.Create() error = %v", err)
		}
		sid := sessResp.Session.ID()
		for _, text := range []string{"start", "follow-up"} {
			for _, runErr := range r.Run(t.Context(), "u1", sid, genai.NewContentFromText(text, genai.RoleUser), agent.RunConfig{StreamingMode: agent.StreamingModeSSE}) {
				if runErr != nil {
					t.Fatalf("r.Run(%q) error = %v", text, runErr)
				}
			}
		}

		if beforeCalls != 2 {
			t.Errorf("beforeCalls = %d, want 2", beforeCalls)
		}
		if len(receivedTexts) != 2 || receivedTexts[0] != "start[before]" || receivedTexts[1] != "follow-up[before]" {
			t.Errorf("receivedTexts = %v, want [\"start[before]\", \"follow-up[before]\"]", receivedTexts)
		}
		if len(receivedTaskIDs) != 2 {
			t.Fatalf("len(receivedTaskIDs) = %d, want 2", len(receivedTaskIDs))
		}
		if receivedTaskIDs[0] != "" {
			t.Errorf("turn 1 TaskID = %q, want empty", receivedTaskIDs[0])
		}
		if firstTaskID == "" || receivedTaskIDs[1] != firstTaskID {
			t.Errorf("turn 2 TaskID = %q, want %q", receivedTaskIDs[1], firstTaskID)
		}
	})

	t.Run("reverse_after_order_and_nil_a2a_resp_on_reassembled_artifact", func(t *testing.T) {
		exec := &mockV2Executor{
			executeFn: func(ctx context.Context, execCtx *v2asrv.ExecutorContext) iter.Seq2[v2a2a.Event, error] {
				return func(yield func(v2a2a.Event, error) bool) {
					if !yield(v2a2a.NewSubmittedTask(execCtx, execCtx.Message), nil) {
						return
					}
					c1 := v2a2a.NewArtifactEvent(execCtx, v2a2a.NewTextPart("chunk1"))
					c1.Artifact.ID = "art-1"
					c1.Append = false
					c1.LastChunk = false
					if !yield(c1, nil) {
						return
					}
					c2 := v2a2a.NewArtifactEvent(execCtx, v2a2a.NewTextPart("chunk2"))
					c2.Artifact.ID = "art-1"
					c2.Append = true
					c2.LastChunk = false
					if !yield(c2, nil) {
						return
					}
					yield(v2a2a.NewStatusUpdateEvent(execCtx, v2a2a.TaskStateCompleted, nil), nil)
				}
			},
		}
		server := startA2AServer(t, exec)
		seenNilA2AResp := false
		seenConvertedArtifactUpdate := false
		appendSuffix := func(tag string) AfterA2ARequestInterceptor {
			return func(ctx agent.Context, req *legacyA2A.MessageSendParams, a2aResp legacyA2A.Event, resp *session.Event) (*session.Event, error) {
				if a2aResp == nil {
					seenNilA2AResp = true
				} else if _, ok := a2aResp.(*legacyA2A.TaskArtifactUpdateEvent); ok {
					seenConvertedArtifactUpdate = true
				}
				if resp != nil && !resp.Partial && resp.Content != nil && len(resp.Content.Parts) > 0 {
					cp := *resp
					content := *resp.Content
					parts := make([]*genai.Part, len(resp.Content.Parts))
					for i, p := range resp.Content.Parts {
						pCopy := *p
						parts[i] = &pCopy
					}
					parts[0].Text += tag
					content.Parts = parts
					cp.Content = &content
					return &cp, nil
				}
				return resp, nil
			}
		}

		agnt, err := NewA2A(A2AConfig{
			Name:      "remote-agent",
			AgentCard: newLegacyCard(server.URL),
			RequestInterceptors: []RequestInterceptor{
				{AfterRequest: appendSuffix("[i1]")},
				{AfterRequest: appendSuffix("[i2]")},
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		events, err := runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), agnt)
		if err != nil {
			t.Fatalf("agent.Run() error = %v", err)
		}
		if !seenNilA2AResp {
			t.Error("expected seenNilA2AResp == true on synthesized reassembled artifact event")
		}
		if !seenConvertedArtifactUpdate {
			t.Error("expected seenConvertedArtifactUpdate == true for streamed chunk")
		}
		var nonPartialText string
		for _, ev := range events {
			if !ev.Partial && ev.Content != nil && len(ev.Content.Parts) > 0 {
				nonPartialText = ev.Content.Parts[0].Text
			}
		}
		if nonPartialText != "chunk1chunk2[i2][i1]" {
			t.Errorf("nonPartialText = %q, want %q", nonPartialText, "chunk1chunk2[i2][i1]")
		}
	})

	t.Run("after_request_nil_drops_event_and_disables_continuation", func(t *testing.T) {
		var receivedTaskIDs []v2a2a.TaskID
		callIdx := 0
		exec := &mockV2Executor{
			executeFn: func(ctx context.Context, execCtx *v2asrv.ExecutorContext) iter.Seq2[v2a2a.Event, error] {
				return func(yield func(v2a2a.Event, error) bool) {
					callIdx++
					if execCtx.Message != nil {
						receivedTaskIDs = append(receivedTaskIDs, execCtx.Message.TaskID)
					}
					if execCtx.StoredTask == nil {
						if !yield(v2a2a.NewSubmittedTask(execCtx, execCtx.Message), nil) {
							return
						}
					}
					if callIdx == 1 {
						yield(v2a2a.NewStatusUpdateEvent(execCtx, v2a2a.TaskStateInputRequired, v2a2a.NewMessage(v2a2a.MessageRoleAgent, v2a2a.NewTextPart("pause"))), nil)
						return
					}
					yield(v2a2a.NewStatusUpdateEvent(execCtx, v2a2a.TaskStateCompleted, v2a2a.NewMessage(v2a2a.MessageRoleAgent, v2a2a.NewTextPart("drop-this"))), nil)
				}
			},
		}
		server := startA2AServer(t, exec)
		agnt, err := NewA2A(A2AConfig{
			Name:      "remote-agent",
			AgentCard: newLegacyCard(server.URL),
			RequestInterceptors: []RequestInterceptor{
				{
					AfterRequest: func(ctx agent.Context, req *legacyA2A.MessageSendParams, a2aResp legacyA2A.Event, resp *session.Event) (*session.Event, error) {
						if resp != nil && resp.Content != nil && len(resp.Content.Parts) > 0 && resp.Content.Parts[0].Text == "drop-this" {
							return nil, nil
						}
						return resp, nil
					},
				},
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		svc := session.InMemoryService()
		r, err := runner.New(runner.Config{
			AppName:        t.Name(),
			Agent:          agnt,
			SessionService: svc,
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}
		sessResp, err := svc.Create(t.Context(), &session.CreateRequest{AppName: t.Name(), UserID: "u1"})
		if err != nil {
			t.Fatalf("svc.Create() error = %v", err)
		}
		sid := sessResp.Session.ID()

		var turn1Events, turn2Events []*session.Event
		for ev, runErr := range r.Run(t.Context(), "u1", sid, genai.NewContentFromText("turn1", genai.RoleUser), agent.RunConfig{StreamingMode: agent.StreamingModeSSE}) {
			if runErr != nil {
				t.Fatalf("turn 1 error = %v", runErr)
			}
			turn1Events = append(turn1Events, ev)
		}
		for ev, runErr := range r.Run(t.Context(), "u1", sid, genai.NewContentFromText("turn2", genai.RoleUser), agent.RunConfig{StreamingMode: agent.StreamingModeSSE}) {
			if runErr != nil {
				t.Fatalf("turn 2 error = %v", runErr)
			}
			turn2Events = append(turn2Events, ev)
		}

		if len(turn1Events) != 2 {
			t.Errorf("len(turn1Events) = %d, want 2", len(turn1Events))
		}
		if len(turn2Events) != 1 {
			t.Errorf("len(turn2Events) = %d, want 1 (content-less snapshot; completed event dropped)", len(turn2Events))
		}
		if len(receivedTaskIDs) != 2 {
			t.Fatalf("len(receivedTaskIDs) = %d, want 2", len(receivedTaskIDs))
		}
		if receivedTaskIDs[1] != "" {
			t.Errorf("turn 2 TaskID = %q, want empty (continuation disabled by AfterRequest)", receivedTaskIDs[1])
		}
	})
}

func TestLegacyRemoteAgent_ValidationContextBuilderForwardingAndConverters(t *testing.T) {
	dummyCard := newLegacyCard("https://localhost:9999")

	t.Run("validation", func(t *testing.T) {
		invalidConfigs := []struct {
			name string
			cfg  A2AConfig
		}{
			{
				name: "invalid_session_context_id_forwarding",
				cfg:  A2AConfig{Name: "r", AgentCard: dummyCard, SessionContextIDForwarding: SessionContextIDForwarding("bogus")},
			},
			{
				name: "converter_combined_with_task_converter",
				cfg: A2AConfig{
					Name:      "r",
					AgentCard: dummyCard,
					Converter: func(agent.InvocationContext, *legacyA2A.MessageSendParams, legacyA2A.Event, error) (*session.Event, error) {
						return nil, nil
					},
					TaskConverter: func(agent.InvocationContext, *legacyA2A.Task, adka2a.A2APartConverter) (*session.Event, error) {
						return nil, nil
					},
				},
			},
		}
		for _, tc := range invalidConfigs {
			t.Run(tc.name, func(t *testing.T) {
				got, err := NewA2A(tc.cfg)
				if err == nil || got != nil {
					t.Errorf("NewA2A(%s) = (%v, %v), want (nil, non-nil error)", tc.name, got, err)
				}
			})
		}
	})

	t.Run("context_builder_and_session_forwarding_and_v03_wire_serialization", func(t *testing.T) {
		var (
			receivedTexts            []string
			receivedContextIDs       []string
			afterSawEmptyPartsNonNil bool
			callIdx                  int
		)
		exec := &mockV2Executor{
			executeFn: func(ctx context.Context, execCtx *v2asrv.ExecutorContext) iter.Seq2[v2a2a.Event, error] {
				return func(yield func(v2a2a.Event, error) bool) {
					callIdx++
					if execCtx.Message != nil {
						receivedContextIDs = append(receivedContextIDs, execCtx.Message.ContextID)
						for _, p := range execCtx.Message.Parts {
							receivedTexts = append(receivedTexts, p.Text())
						}
					}
					if callIdx == 1 {
						// Return a completed Task with a non-nil 0-part Status.Message
						emptyMsg := v2a2a.NewMessage(v2a2a.MessageRoleAgent)
						emptyMsg.ID = "empty-msg-1"
						yield(&v2a2a.Task{
							ID:        execCtx.TaskID,
							ContextID: execCtx.ContextID,
							Status: v2a2a.TaskStatus{
								State:   v2a2a.TaskStateCompleted,
								Message: emptyMsg,
							},
						}, nil)
						return
					}
					// Call 2: completed Task with Status.Message == nil
					yield(&v2a2a.Task{
						ID:        execCtx.TaskID,
						ContextID: execCtx.ContextID,
						Status: v2a2a.TaskStatus{
							State:   v2a2a.TaskStateCompleted,
							Message: nil,
						},
					}, nil)
				}
			},
		}
		server := startA2AServer(t, exec)

		agnt, err := NewA2A(A2AConfig{
			Name:                       "remote-v03",
			AgentCard:                  newLegacyCard(server.URL),
			SessionContextIDForwarding: SessionContextIDRaw,
			RequestInterceptors: []RequestInterceptor{
				{
					AfterRequest: func(_ agent.Context, _ *legacyA2A.MessageSendParams, a2aResp legacyA2A.Event, resp *session.Event) (*session.Event, error) {
						if task, ok := a2aResp.(*legacyA2A.Task); ok && task.Status.Message != nil && task.Status.Message.ID == "empty-msg-1" {
							afterSawEmptyPartsNonNil = task.Status.Message.Parts != nil && len(task.Status.Message.Parts) == 0
						}
						return resp, nil
					},
				},
			},
			ContextBuilder: func(ctx agent.InvocationContext, agentName string, partConverter adka2a.GenAIPartConverter) (legacyA2A.ContentParts, string, error) {
				parts, convErr := partConverter(ctx, nil, genai.NewPartFromText("built-by-"+agentName))
				if convErr != nil {
					return nil, "", convErr
				}
				return parts, "", nil
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		ic := newInvocationContext(t, []*session.Event{newUserHello()})
		wantSessID := ic.Session().ID()

		evs1, err := runAndCollect(ic, agnt)
		if err != nil {
			t.Fatalf("turn 1 Run() error = %v", err)
		}
		if len(evs1) != 1 {
			t.Fatalf("len(evs1) = %d, want 1", len(evs1))
		}
		if len(receivedTexts) != 1 || receivedTexts[0] != "built-by-remote-v03" {
			t.Errorf("receivedTexts = %v, want [\"built-by-remote-v03\"]", receivedTexts)
		}
		if len(receivedContextIDs) != 1 || receivedContextIDs[0] != wantSessID {
			t.Errorf("receivedContextIDs = %v, want [%q]", receivedContextIDs, wantSessID)
		}

		resp1, _ := evs1[0].CustomMetadata["a2a:response"].(map[string]any)
		status1, _ := resp1["status"].(map[string]any)
		if status1["state"] != "completed" {
			t.Errorf("turn 1 a2a:response.status.state = %v, want \"completed\"", status1["state"])
		}
		msg1, _ := status1["message"].(map[string]any)
		if msg1["role"] != "agent" {
			t.Errorf("turn 1 a2a:response.status.message.role = %v, want \"agent\"", msg1["role"])
		}
		parts1, ok := msg1["parts"].([]any)
		if !ok || parts1 == nil || len(parts1) != 0 {
			t.Errorf("turn 1 a2a:response.status.message.parts = %#v, want non-nil empty []any{}", msg1["parts"])
		}
		if !afterSawEmptyPartsNonNil {
			t.Errorf("AfterRequest saw nil Status.Message.Parts on 0-part legacy Task; want non-nil legacyA2A.ContentParts{}")
		}
		req1, _ := evs1[0].CustomMetadata["a2a:request"].(map[string]any)
		reqMsg1, _ := req1["message"].(map[string]any)
		if reqMsg1["role"] != "user" {
			t.Errorf("turn 1 a2a:request.message.role = %v, want \"user\"", reqMsg1["role"])
		}

		evs2, err := runAndCollect(ic, agnt)
		if err != nil {
			t.Fatalf("turn 2 Run() error = %v", err)
		}
		if len(evs2) != 1 {
			t.Fatalf("len(evs2) = %d, want 1", len(evs2))
		}
		resp2, _ := evs2[0].CustomMetadata["a2a:response"].(map[string]any)
		status2, _ := resp2["status"].(map[string]any)
		if _, hasMsg := status2["message"]; hasMsg {
			t.Errorf("turn 2 a2a:response.status has unexpected message field when Status.Message == nil: %#v", status2["message"])
		}
	})

	t.Run("per_slot_converters", func(t *testing.T) {
		adkExtMeta := map[string]any{"https://google.github.io/adk-docs/a2a/a2a-extension/": true}
		exec := &mockV2Executor{
			executeFn: func(ctx context.Context, execCtx *v2asrv.ExecutorContext) iter.Seq2[v2a2a.Event, error] {
				return func(yield func(v2a2a.Event, error) bool) {
					emptyTaskMsg := v2a2a.NewMessage(v2a2a.MessageRoleAgent)
					emptyTaskMsg.ID = "m-task-empty"
					task := v2a2a.NewSubmittedTask(execCtx, execCtx.Message)
					task.Status.Message = emptyTaskMsg
					task.Metadata = adkExtMeta
					if !yield(task, nil) {
						return
					}
					au := v2a2a.NewArtifactEvent(execCtx, v2a2a.NewTextPart("art-body"))
					au.Metadata = adkExtMeta
					au.LastChunk = true
					if !yield(au, nil) {
						return
					}
					su := v2a2a.NewStatusUpdateEvent(execCtx, v2a2a.TaskStateCompleted, v2a2a.NewMessage(v2a2a.MessageRoleAgent, v2a2a.NewTextPart("status-done")))
					su.Metadata = adkExtMeta
					yield(su, nil)
				}
			},
		}
		server := startA2AServer(t, exec)

		var taskConvCalls, artConvCalls, statusConvCalls int
		var taskSawEmptyPartsNonNil bool
		agnt, err := NewA2A(A2AConfig{
			Name:      "slot-agent",
			AgentCard: newLegacyCard(server.URL),
			TaskConverter: func(ctx agent.InvocationContext, task *legacyA2A.Task, pc adka2a.A2APartConverter) (*session.Event, error) {
				taskConvCalls++
				if task.Status.Message != nil && task.Status.Message.ID == "m-task-empty" {
					taskSawEmptyPartsNonNil = task.Status.Message.Parts != nil && len(task.Status.Message.Parts) == 0
				}
				return adka2a.ToSessionEventWithParts(ctx, task, pc)
			},
			ArtifactUpdateConverter: func(ctx agent.InvocationContext, update *legacyA2A.TaskArtifactUpdateEvent, pc adka2a.A2APartConverter) (*session.Event, error) {
				artConvCalls++
				return adka2a.ToSessionEventWithParts(ctx, update, pc)
			},
			StatusUpdateConverter: func(ctx agent.InvocationContext, update *legacyA2A.TaskStatusUpdateEvent, pc adka2a.A2APartConverter) (*session.Event, error) {
				statusConvCalls++
				return adka2a.ToSessionEventWithParts(ctx, update, pc)
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		evs, err := runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), agnt)
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if taskConvCalls != 1 || artConvCalls != 1 || statusConvCalls != 1 {
			t.Errorf("converter calls = (task:%d, art:%d, status:%d), want (1, 1, 1)", taskConvCalls, artConvCalls, statusConvCalls)
		}
		if !taskSawEmptyPartsNonNil {
			t.Errorf("TaskConverter saw nil Status.Message.Parts on 0-part legacy Task; want non-nil legacyA2A.ContentParts{}")
		}
		if len(evs) != 2 {
			t.Fatalf("len(evs) = %d, want 2 (artifact + completed status)", len(evs))
		}
	})
}

func TestLegacyRemoteAgent_SlotConverterReceivesSeveralParts(t *testing.T) {
	testCases := []struct {
		name      string
		converter adka2a.A2APartConverter
		part      *v2a2a.Part
		wantTexts []string
	}{
		{
			name: "every part the converter returns",
			converter: func(context.Context, legacyA2A.Event, legacyA2A.Part) ([]*genai.Part, error) {
				return []*genai.Part{{Text: "a"}, {Text: "b"}}, nil
			},
			part:      v2a2a.NewTextPart("s"),
			wantTexts: []string{"a", "b"},
		},
		{
			name:      "default conversion drops a data part without a value",
			part:      &v2a2a.Part{Content: v2a2a.Data{}},
			wantTexts: []string{},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			exec := &mockV2Executor{
				executeFn: func(ctx context.Context, execCtx *v2asrv.ExecutorContext) iter.Seq2[v2a2a.Event, error] {
					return func(yield func(v2a2a.Event, error) bool) {
						task := v2a2a.NewSubmittedTask(execCtx, execCtx.Message)
						task.Status = v2a2a.TaskStatus{State: v2a2a.TaskStateCompleted}
						task.Artifacts = []*v2a2a.Artifact{{ID: "art-1", Parts: v2a2a.ContentParts{tc.part}}}
						// The task converter slot runs only for an event the peer marks as ADK's.
						task.Metadata = map[string]any{"https://google.github.io/adk-docs/a2a/a2a-extension/": true}
						yield(task, nil)
					}
				},
			}
			server := startA2AServer(t, exec)
			var (
				called   bool
				gotParts []*genai.Part
				gotErr   error
			)
			agnt, err := NewA2A(A2AConfig{
				Name:             "slot-agent",
				AgentCard:        newLegacyCard(server.URL),
				A2APartConverter: tc.converter,
				TaskConverter: func(ctx agent.InvocationContext, task *legacyA2A.Task, pc adka2a.A2APartConverter) (*session.Event, error) {
					called = true
					gotParts, gotErr = pc(ctx, task, task.Artifacts[0].Parts[0])
					return adka2a.ToSessionEventWithParts(ctx, task, pc)
				},
			})
			if err != nil {
				t.Fatalf("NewA2A() error = %v", err)
			}

			if _, err := runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), agnt); err != nil {
				t.Fatalf("Run() error = %v", err)
			}

			if !called {
				t.Fatal("TaskConverter was not called")
			}
			if gotErr != nil {
				t.Fatalf("pc() error = %v, want nil", gotErr)
			}
			gotTexts := []string{}
			for _, p := range gotParts {
				gotTexts = append(gotTexts, p.Text)
			}
			if !slices.Equal(gotTexts, tc.wantTexts) {
				t.Errorf("pc() part texts = %q, want %q", gotTexts, tc.wantTexts)
			}
		})
	}
}

func TestLegacyRemoteAgent_ContextBuilderReceivesSeveralParts(t *testing.T) {
	t.Run("every part the converter returns", func(t *testing.T) {
		var gotParts []legacyA2A.Part
		agnt, err := NewA2A(A2AConfig{
			Name:      "remote-v03",
			AgentCard: newLegacyCard("https://localhost:9999"),
			GenAIPartConverter: func(context.Context, *session.Event, *genai.Part) ([]legacyA2A.Part, error) {
				return []legacyA2A.Part{legacyA2A.TextPart{Text: "a"}, legacyA2A.TextPart{Text: "b"}}, nil
			},
			ContextBuilder: func(ctx agent.InvocationContext, _ string, partConverter adka2a.GenAIPartConverter) (legacyA2A.ContentParts, string, error) {
				parts, convErr := partConverter(ctx, nil, genai.NewPartFromText("s"))
				if convErr != nil {
					return nil, "", convErr
				}
				gotParts = parts
				return nil, "", nil
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		if _, err := runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), agnt); err != nil {
			t.Fatalf("Run() error = %v", err)
		}

		want := []legacyA2A.Part{legacyA2A.TextPart{Text: "a"}, legacyA2A.TextPart{Text: "b"}}
		if !reflect.DeepEqual(gotParts, want) {
			t.Errorf("partConverter() parts = %#v, want %#v", gotParts, want)
		}
	})

	t.Run("a nil element fails the call", func(t *testing.T) {
		var (
			called bool
			gotErr error
		)
		agnt, err := NewA2A(A2AConfig{
			Name:      "remote-v03",
			AgentCard: newLegacyCard("https://localhost:9999"),
			GenAIPartConverter: func(context.Context, *session.Event, *genai.Part) ([]legacyA2A.Part, error) {
				return []legacyA2A.Part{nil}, nil
			},
			ContextBuilder: func(ctx agent.InvocationContext, _ string, partConverter adka2a.GenAIPartConverter) (legacyA2A.ContentParts, string, error) {
				called = true
				_, gotErr = partConverter(ctx, nil, genai.NewPartFromText("s"))
				return nil, "", nil
			},
		})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		if _, err := runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), agnt); err != nil {
			t.Fatalf("Run() error = %v", err)
		}

		if !called {
			t.Fatal("ContextBuilder was not called")
		}
		if want := "part converter returned a nil part at index 0"; gotErr == nil || gotErr.Error() != want {
			t.Errorf("partConverter() error = %v, want %q", gotErr, want)
		}
	})
}
