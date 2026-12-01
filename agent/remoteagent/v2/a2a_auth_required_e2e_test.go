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

package remoteagent

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"iter"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync"
	"testing"
	"time"

	a2asrvv0 "github.com/a2aproject/a2a-go/a2asrv"
	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2aclient"
	"github.com/a2aproject/a2a-go/v2/a2acompat/a2av0"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/exp/authflow"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/runner"
	adka2av0 "google.golang.org/adk/v2/server/adka2a"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/toolauth"
)

// newSignInAgent returns an agent whose calendar tool asks the user to sign in with OAuth2 before it answers.
func newSignInAgent(t *testing.T) agent.Agent {
	t.Helper()
	cfg := &toolauth.Config{
		AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeOAuth2, Flows: &toolauth.OAuthFlows{
			AuthorizationCode: &toolauth.OAuthFlow{
				AuthorizationURL: "https://idp.example/auth",
				TokenURL:         "https://idp.example/token",
				Scopes:           map[string]string{"calendar": "Read calendar"},
			},
		}},
		RawAuthCredential: &toolauth.Credential{AuthType: toolauth.CredentialTypeOAuth2, OAuth2: &toolauth.OAuth2Auth{
			ClientID: "app", ClientSecret: "client-pw", TokenEndpointAuthMethod: "client_secret_post",
		}},
	}
	calendar, err := functiontool.New(functiontool.Config{Name: "calendar", Description: "Reads the calendar."},
		func(ctx agent.Context, _ struct{}) (map[string]any, error) {
			cred, err := authflow.GetAuthResponse(ctx, cfg)
			if err != nil {
				return nil, err
			}
			if cred == nil {
				if err := authflow.RequestCredential(ctx, cfg); err != nil {
					return nil, err
				}
				return map[string]any{"status": "waiting for sign-in"}, nil
			}
			return map[string]any{"events": "standup"}, nil
		})
	if err != nil {
		t.Fatalf("functiontool.New() error = %v", err)
	}
	return utils.Must(llmagent.New(llmagent.Config{
		Name:  "calendar-agent",
		Tools: []tool.Tool{calendar},
		Model: &testutil.MockModel{Responses: []*genai.Content{
			genai.NewContentFromFunctionCall("calendar", map[string]any{}, genai.RoleModel),
		}},
	}))
}

// signInRunnerConfig is the runner configuration of a server whose agent is newSignInAgent.
func signInRunnerConfig(t *testing.T) runner.Config {
	t.Helper()
	return runner.Config{
		AppName:        "calendar-agent",
		SessionService: session.InMemoryService(),
		Agent:          newSignInAgent(t),
	}
}

// credentialRequestTaskID returns the peer task id of the first event in events that holds a long-running
// adk_request_credential call, or "" when there is none.
func credentialRequestTaskID(events []*session.Event) a2a.TaskID {
	for _, event := range events {
		for _, call := range utils.FunctionCalls(event.Content) {
			if call.Name == toolauth.RequestCredentialFunctionCallName && slices.Contains(event.LongRunningToolIDs, call.ID) {
				taskID, _ := adka2a.GetA2ATaskInfo(event)
				return taskID
			}
		}
	}
	return ""
}

// newNonStreamingRemoteAgent is newA2ARemoteAgent with a card that does not offer streaming. The a2a-go v2 server
// ends a streaming request only at a terminal or input-required event (a2aevent.IsFinal), so a streaming request
// to a task that pauses in auth-required stays open; a non-streaming one returns at auth-required.
func newNonStreamingRemoteAgent(t *testing.T, name string, server *testA2AServer) agent.Agent {
	t.Helper()
	card := &a2a.AgentCard{SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(server.URL, a2a.TransportProtocolJSONRPC)}}
	return utils.Must(NewA2A(A2AConfig{AgentCard: card, Name: name}))
}

// startV03Server serves executor over JSON-RPC with a2a-go's v0.3 server, which ends an execution at the first
// status update marked final.
func startV03Server(executor a2asrvv0.AgentExecutor) *httptest.Server {
	return httptest.NewServer(a2asrvv0.NewJSONRPCHandler(a2asrvv0.NewHandler(executor)))
}

// v03Card describes the A2A v0.3 JSON-RPC server at url, with streaming.
func v03Card(url string) *a2a.AgentCard {
	return &a2a.AgentCard{
		SupportedInterfaces: []*a2a.AgentInterface{{URL: url, ProtocolBinding: a2a.TransportProtocolJSONRPC, ProtocolVersion: a2av0.Version}},
		Capabilities:        a2a.AgentCapabilities{Streaming: true},
	}
}

// newV03ClientFactory makes a2a-go v2 clients that speak A2A v0.3 to a card's v0.3 interface.
func newV03ClientFactory() *a2aclient.Factory {
	return a2aclient.NewFactory(a2av0.WithJSONRPCTransport(a2av0.JSONRPCTransportConfig{}))
}

func newV03Client(t *testing.T, url string) *a2aclient.Client {
	t.Helper()
	client, err := newV03ClientFactory().CreateFromCard(t.Context(), v03Card(url))
	if err != nil {
		t.Fatalf("CreateFromCard(%s) error = %v", url, err)
	}
	return client
}

// newV03RemoteAgent is a remote agent for the A2A v0.3 server at url.
func newV03RemoteAgent(t *testing.T, name, url string) agent.Agent {
	t.Helper()
	return utils.Must(NewA2A(A2AConfig{AgentCard: v03Card(url), Name: name, ClientProvider: NewA2AClientProvider(newV03ClientFactory())}))
}

func getTaskState(t *testing.T, client *a2aclient.Client, id a2a.TaskID) a2a.TaskState {
	t.Helper()
	task, err := client.GetTask(t.Context(), &a2a.GetTaskRequest{ID: id})
	if err != nil {
		t.Fatalf("GetTask(%s) error = %v", id, err)
	}
	return task.Status.State
}

/**
 * a2a-go v2 streaming client -> a2a-go v2 server -> adka2a.Executor -> llmagent with a tool that asks for a sign-in
 */
func TestA2ACredentialRequestEndsStreamingRequest(t *testing.T) {
	server := startA2AServer(adka2a.NewExecutor(adka2a.ExecutorConfig{RunnerConfig: signInRunnerConfig(t)}))
	defer server.Close()
	// The a2a-go v2 server ends a stream only at a terminal or input-required event, so a run that ended in any
	// other state would hold the stream open until this deadline.
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	req := &a2a.SendMessageRequest{Message: a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("what's on my calendar?"))}

	var last a2a.Event
	for event, err := range newA2AClient(t, server).SendStreamingMessage(ctx, req) {
		if err != nil {
			t.Fatalf("SendStreamingMessage() error = %v, want the stream to end at the paused run", err)
		}
		last = event
	}

	final, ok := last.(*a2a.TaskStatusUpdateEvent)
	if !ok || final.Status.State != a2a.TaskStateInputRequired {
		t.Fatalf("last streamed event = %#v, want an input-required status update", last)
	}
	parts, err := adka2a.ToGenAIParts(final.Status.Message.Parts)
	if err != nil {
		t.Fatalf("ToGenAIParts() error = %v", err)
	}
	if !slices.ContainsFunc(parts, func(p *genai.Part) bool {
		return p.FunctionCall != nil && p.FunctionCall.Name == toolauth.RequestCredentialFunctionCallName
	}) {
		t.Errorf("final status parts = %v, want the %s call", parts, toolauth.RequestCredentialFunctionCallName)
	}
}

/**
 * runner -> remote agent -> A2A v0.3 server B -> v0.3 adka2a.Executor B -> llmagent with a tool that asks for a sign-in
 */
func TestA2AAuthRequiredPausesPeerTask(t *testing.T) {
	serverB := startV03Server(adka2av0.NewExecutor(adka2av0.ExecutorConfig{RunnerConfig: signInRunnerConfig(t)}))
	defer serverB.Close()
	client := testutil.NewTestAgentRunner(t, newV03RemoteAgent(t, "calendar-remote", serverB.URL))

	// The client gives an event without content for the peer's submitted task, which CollectEvents rejects.
	var events []*session.Event
	for event, err := range client.Run(t, "s1", "what's on my calendar?") {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		events = append(events, event)
	}

	taskID := credentialRequestTaskID(events)
	if taskID == "" {
		t.Fatalf("client events hold no long-running %s call with a peer task id, want the peer's credential request", toolauth.RequestCredentialFunctionCallName)
	}
	if got := getTaskState(t, newV03Client(t, serverB.URL), taskID); got != a2a.TaskStateAuthRequired {
		t.Errorf("server B task state after the run = %q, want %q", got, a2a.TaskStateAuthRequired)
	}
}

// cancelLog records, in order, the CancelTask requests a test sends to server A and those server B receives.
type cancelLog struct {
	mu      sync.Mutex
	entries []string
}

func (l *cancelLog) add(entry string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.entries = append(l.entries, entry)
}

func (l *cancelLog) list() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return slices.Clone(l.entries)
}

// peekCancelTaskID returns the task id of a JSON-RPC CancelTask request and restores the body.
func peekCancelTaskID(r *http.Request) (string, bool) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		return "", false
	}
	r.Body = io.NopCloser(bytes.NewReader(body))
	var rpc struct {
		Method string `json:"method"`
		Params struct {
			ID string `json:"id"`
		} `json:"params"`
	}
	if err := json.Unmarshal(body, &rpc); err != nil || rpc.Method != "CancelTask" {
		return "", false
	}
	return rpc.Params.ID, true
}

/**
 * client -> A2A v0.3 server A -> v0.3 adka2a.Executor A -> root agent -> remote agent -> server B, which pauses its
 * task in auth-required
 */
func TestA2AMultiHopAuthRequiredCancellation(t *testing.T) {
	log := &cancelLog{}
	remoteTaskIDChan := make(chan a2a.TaskID, 1)
	handlerB := a2asrv.NewHandler(&mockA2AExecutor{
		executeFn: func(ctx context.Context, reqCtx *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
			return func(yield func(a2a.Event, error) bool) {
				remoteTaskIDChan <- reqCtx.TaskID
				if !yield(a2a.NewSubmittedTask(reqCtx, reqCtx.Message), nil) {
					return
				}
				ev := a2a.NewStatusUpdateEvent(reqCtx, a2a.TaskStateAuthRequired, a2a.NewMessage(a2a.MessageRoleAgent, &a2a.Part{
					Content:  a2a.Data{Value: map[string]any{"id": "call-1", "name": toolauth.RequestCredentialFunctionCallName}},
					Metadata: map[string]any{"adk_is_long_running": true, "adk_type": "function_call"},
				}))
				yield(ev, nil)
			}
		},
		cancelFn: func(ctx context.Context, reqCtx *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
			return func(yield func(a2a.Event, error) bool) {
				yield(a2a.NewStatusUpdateEvent(reqCtx, a2a.TaskStateCanceled, nil), nil)
			}
		},
	})
	jsonRPCB := a2asrv.NewJSONRPCHandler(handlerB)
	serverB := &testA2AServer{
		Server: httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if id, ok := peekCancelTaskID(r); ok {
				log.add("B received CancelTask " + id)
			}
			jsonRPCB.ServeHTTP(w, r)
		})),
		handler: handlerB,
	}
	defer serverB.Close()

	// Server A
	rootAgent := newRootAgent("root", newNonStreamingRemoteAgent(t, "remote-agent-B", serverB))
	serverA := startV03Server(adka2av0.NewExecutor(adka2av0.ExecutorConfig{
		RunnerConfig: runner.Config{AppName: rootAgent.Name(), SessionService: session.InMemoryService(), Agent: rootAgent},
		RunConfig:    agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
	}))
	defer serverA.Close()

	clientA := newV03Client(t, serverA.URL)
	task1 := mustSendMessage(t, clientA, a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("Hello")))
	if task1.Status.State != a2a.TaskStateAuthRequired {
		t.Fatalf("task1.Status.State = %q, want %q", task1.Status.State, a2a.TaskStateAuthRequired)
	}
	remoteTaskID := <-remoteTaskIDChan

	log.add("A sent CancelTask")
	if _, err := clientA.CancelTask(t.Context(), &a2a.CancelTaskRequest{ID: task1.ID}); err != nil {
		t.Fatalf("clientA.CancelTask() error = %v", err)
	}

	if got := getTaskState(t, newA2AClient(t, serverB), remoteTaskID); got != a2a.TaskStateCanceled {
		t.Fatalf("server B task state = %q, want %q", got, a2a.TaskStateCanceled)
	}
	want := []string{"A sent CancelTask", "B received CancelTask " + string(remoteTaskID)}
	if diff := cmp.Diff(want, log.list()); diff != "" {
		t.Errorf("CancelTask order mismatch, want one cancel of B's task from A's cleanup (-want +got):\n%s", diff)
	}
}
