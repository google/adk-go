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

package runner

import (
	"context"
	"errors"
	"iter"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
)

// heldCallScript streams a partial transcription, a function call of author
// "alpha" that the runner holds back until the transcription ends, and then
// the event after returns.
func heldCallScript(after func(ctx agent.InvocationContext) *session.Event) func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
	return func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) {
			partial := session.NewEvent(ctx, ctx.InvocationID())
			partial.Author = "alpha"
			partial.LLMResponse.Partial = true
			partial.LLMResponse.OutputTranscription = &genai.Transcription{Text: "one moment"}
			if !yield(partial, nil) {
				return
			}
			call := session.NewEvent(ctx, ctx.InvocationID())
			call.Author = "alpha"
			call.LLMResponse.Content = &genai.Content{Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "lookup"}}}}
			if !yield(call, nil) {
				return
			}
			yield(after(ctx), nil)
		}
	}
}

// persistedLabels returns the persisted events of a session as the function
// call name or the text of each.
func persistedLabels(t *testing.T, svc session.Service, sessionID string) []string {
	t.Helper()
	events := getRunLiveTestEvents(t, svc, sessionID)
	var labels []string
	for ev := range events.All() {
		switch {
		case ev.LLMResponse.Content != nil && ev.LLMResponse.Content.Parts[0].FunctionCall != nil:
			labels = append(labels, "call:"+ev.LLMResponse.Content.Parts[0].FunctionCall.Name)
		case ev.LLMResponse.Content != nil:
			labels = append(labels, "text:"+ev.LLMResponse.Content.Parts[0].Text)
		default:
			labels = append(labels, "other")
		}
	}
	return labels
}

func TestRunner_RunLive_EventOfAnotherAuthorPersistsHeldEventsFirst(t *testing.T) {
	const sessionID = "testSessionAuthorChange"
	r, svc := newRunLiveTestRunner(t, sessionID, heldCallScript(func(ctx agent.InvocationContext) *session.Event {
		reply := session.NewEvent(ctx, ctx.InvocationID())
		reply.Author = "beta"
		reply.LLMResponse.Content = genai.NewContentFromText("beta here", genai.RoleModel)
		return reply
	}))

	_, stream, err := r.RunLive(t.Context(), "testUser", sessionID, agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("RunLive() error = %v", err)
	}
	for _, err := range stream {
		if err != nil {
			t.Fatalf("stream error = %v", err)
		}
	}

	want := []string{"call:lookup", "text:beta here"}
	if diff := cmp.Diff(want, persistedLabels(t, svc, sessionID)); diff != "" {
		t.Errorf("persisted events mismatch (-want +got):\n%s", diff)
	}
}

func TestRunner_RunLive_PluginMadeTransferPersistsHeldEventsFirst(t *testing.T) {
	const appName, userID, sessionID = "testApp", "testUser", "testSessionPluginTransfer"
	svc := session.InMemoryService()
	if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: appName, UserID: userID, SessionID: sessionID}); err != nil {
		t.Fatal(err)
	}
	script := heldCallScript(func(ctx agent.InvocationContext) *session.Event {
		reply := session.NewEvent(ctx, ctx.InvocationID())
		reply.Author = "alpha"
		reply.LLMResponse.Content = genai.NewContentFromText("handing over", genai.RoleModel)
		return reply
	})
	p, err := plugin.New(plugin.Config{
		Name: "mark_transfer",
		OnEventCallback: func(_ agent.InvocationContext, ev *session.Event) (*session.Event, error) {
			if ev.LLMResponse.Content != nil && ev.LLMResponse.Content.Parts[0].Text == "handing over" {
				ev.Actions.TransferToAgent = "beta"
				return ev, nil
			}
			return nil, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	r, err := New(Config{
		AppName: appName,
		Agent: &mockLiveAgent{
			Agent: must(agent.New(agent.Config{Name: "test_agent"})),
			runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				return &dummyLiveSession{}, script(ctx), nil
			},
		},
		SessionService: svc,
		PluginConfig:   PluginConfig{Plugins: []*plugin.Plugin{p}},
	})
	if err != nil {
		t.Fatal(err)
	}

	_, stream, err := r.RunLive(t.Context(), userID, sessionID, agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("RunLive() error = %v", err)
	}
	for _, err := range stream {
		if err != nil {
			t.Fatalf("stream error = %v", err)
		}
	}

	want := []string{"call:lookup", "text:handing over"}
	if diff := cmp.Diff(want, persistedLabels(t, svc, sessionID)); diff != "" {
		t.Errorf("persisted events mismatch (-want +got):\n%s", diff)
	}
}

var errCallAppend = errors.New("call append failed")

// callFailingService fails AppendEvent for events that hold a function call.
type callFailingService struct {
	session.Service
}

func (s *callFailingService) AppendEvent(ctx context.Context, sess session.Session, ev *session.Event) error {
	if ev.LLMResponse.Content != nil && ev.LLMResponse.Content.Parts[0].FunctionCall != nil {
		return errCallAppend
	}
	return s.Service.AppendEvent(ctx, sess, ev)
}

func TestRunner_RunLive_HeldEventPersistFailureDoesNotCommitTransfer(t *testing.T) {
	const appName, userID, sessionID = "testApp", "testUser", "testSessionHeldCallFails"
	svc := &callFailingService{Service: session.InMemoryService()}
	if _, err := svc.Create(t.Context(), &session.CreateRequest{AppName: appName, UserID: userID, SessionID: sessionID}); err != nil {
		t.Fatal(err)
	}
	var respID string
	script := heldCallScript(func(ctx agent.InvocationContext) *session.Event {
		resp := session.NewEvent(ctx, ctx.InvocationID())
		resp.Author = "alpha"
		resp.LLMResponse.Content = &genai.Content{Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{Name: "transfer_to_agent"}}}}
		resp.Actions.TransferToAgent = "beta"
		respID = resp.ID
		return resp
	})
	// committed receives what the runner told the live flow, which starts the
	// transfer target only on true.
	committed := make(chan bool, 1)
	r, err := New(Config{
		AppName: appName,
		Agent: &mockLiveAgent{
			Agent: must(agent.New(agent.Config{Name: "test_agent"})),
			runLiveFn: func(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				return &dummyLiveSession{}, func(yield func(*session.Event, error) bool) {
					for ev, err := range script(ctx) {
						if !yield(ev, err) {
							return
						}
					}
					waitCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
					defer cancel()
					committed <- runconfig.FromContext(ctx).WaitLiveTransferPersist(waitCtx, respID)
				}, nil
			},
		},
		SessionService: svc,
	})
	if err != nil {
		t.Fatal(err)
	}

	_, stream, err := r.RunLive(t.Context(), userID, sessionID, agent.LiveRunConfig{})
	if err != nil {
		t.Fatalf("RunLive() error = %v", err)
	}
	var streamErrs []error
	for _, err := range stream {
		if err != nil {
			streamErrs = append(streamErrs, err)
		}
	}

	if got := <-committed; got {
		t.Errorf("WaitLiveTransferPersist() = true after the held function call failed to persist, want false")
	}
	if len(streamErrs) != 1 || !errors.Is(streamErrs[0], errCallAppend) {
		t.Errorf("stream errors = %v, want exactly one wrapping %v", streamErrs, errCallAppend)
	}
}
