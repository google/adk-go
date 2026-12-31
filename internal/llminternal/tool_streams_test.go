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

package llminternal

import (
	"context"
	"errors"
	"iter"
	"sync/atomic"
	"testing"
	"testing/synctest"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

func trackedStreamCount(ts *toolStreams) int {
	ts.mu.Lock()
	defer ts.mu.Unlock()
	return len(ts.streams)
}

func trackedStreamCountFor(ts *toolStreams, toolName string) int {
	ts.mu.Lock()
	defer ts.mu.Unlock()
	var n int
	for stream := range ts.streams {
		if stream.toolName == toolName {
			n++
		}
	}
	return n
}

// Parallel instances of the same streaming tool with duplicate or empty call
// IDs must unregister by toolStream pointer identity so one instance finishing
// never removes a still-running sibling.
func TestToolStreamsUnregisterByIdentity(t *testing.T) {
	for _, tc := range []struct {
		name   string
		callID string
	}{
		{name: "empty_call_id", callID: ""},
		{name: "duplicate_call_id", callID: "dup_call"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				var startedCount atomic.Int32
				longStarted, longExited, shortExited := make(chan struct{}), make(chan struct{}), make(chan struct{})
				streamTool, err := functiontool.NewStreaming(functiontool.Config{
					Name:        "dup_stream",
					Description: "first instance stays alive, second exits immediately",
				}, func(ctx agent.Context, args struct {
					Mode string `json:"mode"`
				},
				) iter.Seq2[string, error] {
					return func(yield func(string, error) bool) {
						startedCount.Add(1)
						if args.Mode == "long" {
							close(longStarted)
							<-ctx.Done()
							close(longExited)
							return
						}
						close(shortExited)
					}
				})
				if err != nil {
					t.Fatal(err)
				}

				streams := newToolStreams(nil)
				invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
					InvocationID: "inv_1",
					Agent:        &mockAgent{name: "agent_1"},
				})
				toolsDict := map[string]tool.Tool{"dup_stream": streamTool}
				launch := func(mode string) {
					t.Helper()
					resp := &model.LLMResponse{Content: &genai.Content{
						Role: "model",
						Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
							ID:   tc.callID,
							Name: "dup_stream",
							Args: map[string]any{"mode": mode},
						}}},
					}}
					if _, err := (&Flow{}).handleLiveFunctionCalls(invCtx, toolsDict, resp, streams); err != nil {
						t.Fatalf("handleLiveFunctionCalls(%s) failed: %v", mode, err)
					}
				}

				// Launch long first, then short with the same callID; callID
				// matching would evict long instead of short.
				launch("long")
				<-longStarted
				launch("short")
				<-shortExited
				synctest.Wait()

				if remaining := trackedStreamCountFor(streams, "dup_stream"); remaining != 1 {
					t.Fatalf("trackedStreamCountFor(dup_stream) = %d after short instance exited, want 1", remaining)
				}
				if !streams.cancelAllFor("dup_stream") {
					t.Fatal("cancelAllFor returned false, want true")
				}
				<-longExited
				synctest.Wait()
				if total := trackedStreamCount(streams); total != 0 {
					t.Fatalf("trackedStreamCount = %d after long instance exited, want 0", total)
				}
				if got := startedCount.Load(); got != 2 {
					t.Fatalf("startedCount = %d, want 2", got)
				}
			})
		})
	}
}

func TestToolStreams(t *testing.T) {
	t.Run("run forwards chunks, stops on send error, and skips pre-canceled context", func(t *testing.T) {
		var sent []string
		streams := newToolStreams(func(_ context.Context, req agent.LiveRequest) error {
			sent = append(sent, req.Content.Parts[0].Text)
			if len(sent) == 1 {
				return nil
			}
			return errors.New("pipe closed")
		})
		var yielded int
		st, err := functiontool.NewStreaming(functiontool.Config{
			Name:        "ticker",
			Description: "yields three chunks",
		}, func(agent.Context, struct{}) iter.Seq2[string, error] {
			return func(yield func(string, error) bool) {
				for _, c := range []string{"c1", "c2", "c3"} {
					yielded++
					if !yield(c, nil) {
						return
					}
				}
			}
		})
		if err != nil {
			t.Fatal(err)
		}
		streamTool := st.(toolinternal.StreamingFunctionTool)
		invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			InvocationID: "inv_1",
			Agent:        &mockAgent{name: "agent_1"},
		})
		toolCtx := agent.NewToolContext(invCtx, "call_1", &session.EventActions{StateDelta: make(map[string]any)}, nil)

		cancelCtx, cancel := toolCtx.WithAgentCancel()
		stream := streams.register("ticker", cancel)
		streams.run(stream, &cancelledToolContext{Context: toolCtx, cancelCtx: cancelCtx}, streamTool, map[string]any{})

		if yielded != 2 || len(sent) != 2 || sent[0] != "Function ticker returned: c1" || sent[1] != "Function ticker returned: c2" {
			t.Fatalf("yielded=%d sent=%v, want 2 chunks stopped on send error", yielded, sent)
		}
		if cancelCtx.Err() == nil || trackedStreamCount(streams) != 0 {
			t.Fatalf("stream not cleaned up after run: err=%v count=%d", cancelCtx.Err(), trackedStreamCount(streams))
		}

		// Pre-canceled before run starts: tool body must not execute.
		preCanceledCtx, preCancel := toolCtx.WithAgentCancel()
		preStream := streams.register("ticker", preCancel)
		if !streams.cancelAllFor("ticker") {
			t.Fatal("cancelAllFor returned false, want true")
		}
		yielded = 0
		streams.run(preStream, &cancelledToolContext{Context: toolCtx, cancelCtx: preCanceledCtx}, streamTool, map[string]any{})
		if yielded != 0 {
			t.Fatalf("pre-canceled stream yielded %d chunks, want 0", yielded)
		}
	})

	t.Run("cancelAllFor cancels outside lock, removes immediately, and reports false on repeat", func(t *testing.T) {
		streams := newToolStreams(nil)
		var acquiredLock bool
		stream := streams.register("monitor", func() {
			// Must not deadlock when cancel acquires streams.mu, and the
			// entry is already removed before cancel runs.
			acquiredLock = trackedStreamCount(streams) == 0
		})
		if !streams.cancelAllFor("monitor") {
			t.Fatal("first cancelAllFor returned false, want true")
		}
		if !acquiredLock {
			t.Fatal("cancel callback did not run outside streams.mu after removal")
		}
		if streams.cancelAllFor("monitor") {
			t.Fatal("second cancelAllFor returned true, want false")
		}
		streams.finish(stream) // safe after cancelAllFor already removed it
		streams.finish(nil)    // safe on nil stream
		if total := trackedStreamCount(streams); total != 0 {
			t.Fatalf("trackedStreamCount = %d after finish, want 0", total)
		}
	})

	t.Run("cancelAllFor only cancels matching tool name", func(t *testing.T) {
		streams := newToolStreams(nil)
		ctxA, cancelA := context.WithCancel(t.Context())
		ctxB, cancelB := context.WithCancel(t.Context())
		streamA := streams.register("stream_a", cancelA)
		streamB := streams.register("stream_b", cancelB)

		if !streams.cancelAllFor("stream_a") {
			t.Fatal("cancelAllFor(stream_a) = false, want true")
		}
		if ctxA.Err() == nil {
			t.Error("stream_a context was not canceled")
		}
		if ctxB.Err() != nil {
			t.Error("stream_b context was canceled by cancelAllFor(stream_a)")
		}
		if got := trackedStreamCountFor(streams, "stream_b"); got != 1 {
			t.Fatalf("trackedStreamCountFor(stream_b) = %d, want 1", got)
		}
		if !streams.cancelAllFor("stream_b") {
			t.Fatal("cancelAllFor(stream_b) = false, want true")
		}
		if ctxB.Err() == nil {
			t.Error("stream_b context was not canceled")
		}
		streams.finish(streamA)
		streams.finish(streamB)
	})

	t.Run("finish removes only that stream and cancels outside lock", func(t *testing.T) {
		streams := newToolStreams(nil)
		var unlockedOnCancel bool
		ctxA, cancelA := context.WithCancel(t.Context())
		ctxB, cancelB := context.WithCancel(t.Context())
		streamA := streams.register("stream_a", func() {
			// Must not deadlock when cancel acquires streams.mu, and streamA
			// is already removed while streamB stays registered.
			unlockedOnCancel = trackedStreamCount(streams) == 1
			cancelA()
		})
		streamB := streams.register("stream_b", cancelB)
		nilCancel := streams.register("nil_cancel", nil)

		streams.finish(nilCancel)
		streams.finish(streamA)
		if !unlockedOnCancel {
			t.Fatal("finish did not invoke cancel outside streams.mu after removal")
		}
		if ctxA.Err() == nil {
			t.Error("stream_a context was not canceled by finish")
		}
		if ctxB.Err() != nil {
			t.Error("stream_b context was canceled by finishing stream_a")
		}
		if got := trackedStreamCount(streams); got != 1 {
			t.Fatalf("trackedStreamCount = %d, want 1", got)
		}
		streams.finish(streamA) // idempotent
		streams.finish(streamB)
		streams.finish(nil)
		if got := trackedStreamCount(streams); got != 0 {
			t.Fatalf("trackedStreamCount = %d after finishing all streams, want 0", got)
		}
	})
}
