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
	"context"
	"errors"
	"iter"
	"net/http"
	"testing"
	"testing/synctest"
	"time"

	legacyA2A "github.com/a2aproject/a2a-go/a2a"
	v2a2a "github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2acompat/a2av0"
	v2asrv "github.com/a2aproject/a2a-go/v2/a2asrv"

	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/session"
)

// The default client has one transport for each protocol version and binding.
// None of them may limit how long a remote task runs, only how long it is silent.
func TestCompat_LongTask(t *testing.T) {
	const jsonRPC, rest = v2a2a.TransportProtocolJSONRPC, v2a2a.TransportProtocolHTTPJSON
	serve03JSONRPC := func(h v2asrv.RequestHandler) http.Handler { return a2av0.NewJSONRPCHandler(h) }
	serve03REST := func(h v2asrv.RequestHandler) http.Handler { return a2av0.NewRESTHandler(h) }
	serveJSONRPC := func(h v2asrv.RequestHandler) http.Handler { return v2asrv.NewJSONRPCHandler(h) }
	serveREST := func(h v2asrv.RequestHandler) http.Handler { return v2asrv.NewRESTHandler(h) }
	for _, tc := range []struct {
		name    string
		version v2a2a.ProtocolVersion
		binding v2a2a.TransportProtocol
		serve   func(v2asrv.RequestHandler) http.Handler
		// The remote agent reports progress this often, twelve times.
		every    time.Duration
		wantErr  error
		wantTook time.Duration
	}{
		{name: "0.3 JSON-RPC", version: a2av0.Version, binding: jsonRPC, serve: serve03JSONRPC, every: 5 * time.Minute, wantTook: time.Hour},
		{name: "0.3 REST", version: a2av0.Version, binding: rest, serve: serve03REST, every: 5 * time.Minute, wantTook: time.Hour},
		{name: "1.0 JSON-RPC", version: v2a2a.Version, binding: jsonRPC, serve: serveJSONRPC, every: 5 * time.Minute, wantTook: time.Hour},
		{name: "1.0 REST", version: v2a2a.Version, binding: rest, serve: serveREST, every: 5 * time.Minute, wantTook: time.Hour},
		{name: "silent", version: v2a2a.Version, binding: jsonRPC, serve: serveJSONRPC, every: 11 * time.Minute, wantErr: context.DeadlineExceeded, wantTook: 10 * time.Minute},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				// Let a task that the client gave up on finish.
				defer time.Sleep(3 * time.Hour)
				handler := v2asrv.NewHandler(&mockV2Executor{
					executeFn: func(ctx context.Context, execCtx *v2asrv.ExecutorContext) iter.Seq2[v2a2a.Event, error] {
						return func(yield func(v2a2a.Event, error) bool) {
							if !yield(v2a2a.NewSubmittedTask(execCtx, execCtx.Message), nil) {
								return
							}
							for range 12 {
								select {
								case <-ctx.Done():
									return
								case <-time.After(tc.every):
								}
								if !yield(v2a2a.NewStatusUpdateEvent(execCtx, v2a2a.TaskStateWorking, nil), nil) {
									return
								}
							}
							yield(v2a2a.NewStatusUpdateEvent(execCtx, v2a2a.TaskStateCompleted, nil), nil)
						}
					},
				})
				orig := http.DefaultTransport
				http.DefaultTransport = testutil.HandlerTransport{Handler: tc.serve(handler)}
				defer func() { http.DefaultTransport = orig }()

				remote, err := NewA2A(A2AConfig{
					Name: "a2a",
					AgentCard: &legacyA2A.AgentCard{
						URL:                "https://agent.example.test",
						PreferredTransport: legacyA2A.TransportProtocol(tc.binding),
						ProtocolVersion:    string(tc.version),
						Capabilities:       legacyA2A.AgentCapabilities{Streaming: true},
					},
				})
				if err != nil {
					t.Fatalf("NewA2A() error = %v", err)
				}
				start := time.Now()
				if _, err := runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), remote); !errors.Is(err, tc.wantErr) {
					t.Errorf("agent.Run() error = %v, want %v", err, tc.wantErr)
				}
				if took := time.Since(start); took != tc.wantTook {
					t.Errorf("agent.Run() took %v, want %v", took, tc.wantTook)
				}
			})
		})
	}
}
