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

package adka2a

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2aclient"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	iremoteagent "google.golang.org/adk/v2/internal/agent/remoteagent"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
)

// TestExecutor_Cleanup_CancelsChildTasksForAuthRequired checks that canceling
// a task paused on a credential request also cancels the remote sub-agent's
// task behind the pending call, as canceling an input-required task does.
func TestExecutor_Cleanup_CancelsChildTasksForAuthRequired(t *testing.T) {
	const (
		appName    = "app"
		agentName  = "remote"
		contextID  = "ctx-1"
		peerTaskID = "peer-task-1"
		callID     = "call-1"
	)
	testCases := []struct {
		state       a2a.TaskState
		wantCancels []string
	}{
		{state: a2a.TaskStateAuthRequired, wantCancels: []string{peerTaskID}},
		{state: a2a.TaskStateInputRequired, wantCancels: []string{peerTaskID}},
		{state: a2a.TaskStateWorking, wantCancels: nil},
	}
	for _, tc := range testCases {
		t.Run(stateName(tc.state), func(t *testing.T) {
			var mu sync.Mutex
			var canceled []string
			inner := a2asrv.NewJSONRPCHandler(a2asrv.NewHandler(cancelOnlyExecutor{}))
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if id, ok := peekCancelTaskID(r); ok {
					mu.Lock()
					canceled = append(canceled, id)
					mu.Unlock()
				}
				inner.ServeHTTP(w, r)
			}))
			defer srv.Close()

			card := &a2a.AgentCard{
				Name:                agentName,
				SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(srv.URL, a2a.TransportProtocolJSONRPC)},
			}
			factory := a2aclient.NewFactory()
			remoteCfg := &iremoteagent.A2AServerConfig{
				AgentCard: card,
				ClientProvider: clientProviderFunc(func(ctx context.Context, c *a2a.AgentCard) (iremoteagent.A2AClient, error) {
					return factory.CreateFromCard(ctx, c)
				}),
			}

			ctx := t.Context()
			svc := session.InMemoryService()
			created, err := svc.Create(ctx, &session.CreateRequest{AppName: appName, UserID: "A2A_USER_" + contextID, SessionID: contextID})
			if err != nil {
				t.Fatalf("sessionService.Create() error = %v", err)
			}
			call := &genai.Part{FunctionCall: &genai.FunctionCall{ID: callID, Name: "adk_request_credential"}}
			event := session.NewEvent(ctx, "invocation")
			event.Author = agentName
			event.Content = &genai.Content{Role: string(genai.RoleModel), Parts: []*genai.Part{call}}
			event.CustomMetadata = map[string]any{customMetaTaskIDKey: peerTaskID, customMetaContextIDKey: contextID}
			if err := svc.AppendEvent(ctx, created.Session, event); err != nil {
				t.Fatalf("sessionService.AppendEvent() error = %v", err)
			}
			statusParts, err := ToA2AParts([]*genai.Part{call}, []string{callID})
			if err != nil {
				t.Fatalf("ToA2AParts() error = %v", err)
			}

			cfg := RunnerConfig{AppName: appName, Agent: newRemoteStateAgent(t, agentName, remoteCfg), SessionService: svc}
			executor := NewExecutor(ExecutorConfig{
				RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (RunnerConfig, Runner, error) {
					return cfg, nil, nil
				},
			})
			task := &a2a.Task{ID: "task-1", ContextID: contextID}
			stored := &a2a.Task{
				ID:        task.ID,
				ContextID: contextID,
				Status:    a2a.TaskStatus{State: tc.state, Message: a2a.NewMessageForTask(a2a.MessageRoleAgent, task, statusParts...)},
			}
			result := &a2a.Task{ID: task.ID, ContextID: contextID, Status: a2a.TaskStatus{State: a2a.TaskStateCanceled}}
			reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: contextID, StoredTask: stored}

			executor.Cleanup(ctx, reqCtx, result, nil)

			mu.Lock()
			defer mu.Unlock()
			if diff := cmp.Diff(tc.wantCancels, canceled); diff != "" {
				t.Errorf("CancelTask requests to the sub-agent mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// peekCancelTaskID returns the task id of a JSON-RPC CancelTask request and
// restores the body.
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
