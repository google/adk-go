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
	"fmt"
	"iter"
	"sync"
	"sync/atomic"
	"testing"

	legacyA2A "github.com/a2aproject/a2a-go/a2a"
	legacyAClient "github.com/a2aproject/a2a-go/a2aclient"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
)

// trackingLegacyTransport is a test legacy a2aclient.Transport that returns a
// constant reply, counts Destroy calls, and detects any send after Destroy.
type trackingLegacyTransport struct {
	reply              string
	closed             atomic.Bool
	destroyed          *atomic.Int32
	reusedAfterDestroy *atomic.Int32
}

func (tr *trackingLegacyTransport) GetTask(context.Context, *legacyA2A.TaskQueryParams) (*legacyA2A.Task, error) {
	return nil, errors.New("unexpected GetTask")
}

func (tr *trackingLegacyTransport) ListTasks(context.Context, *legacyA2A.ListTasksRequest) (*legacyA2A.ListTasksResponse, error) {
	return nil, errors.New("unexpected ListTasks")
}

func (tr *trackingLegacyTransport) CancelTask(context.Context, *legacyA2A.TaskIDParams) (*legacyA2A.Task, error) {
	return nil, errors.New("unexpected CancelTask")
}

func (tr *trackingLegacyTransport) SendMessage(context.Context, *legacyA2A.MessageSendParams) (legacyA2A.SendMessageResult, error) {
	if tr.closed.Load() {
		tr.reusedAfterDestroy.Add(1)
	}
	return legacyA2A.NewMessage(legacyA2A.MessageRoleAgent, legacyA2A.TextPart{Text: tr.reply}), nil
}

func (tr *trackingLegacyTransport) ResubscribeToTask(context.Context, *legacyA2A.TaskIDParams) iter.Seq2[legacyA2A.Event, error] {
	return func(yield func(legacyA2A.Event, error) bool) {
		yield(nil, errors.New("unexpected ResubscribeToTask"))
	}
}

func (tr *trackingLegacyTransport) SendStreamingMessage(context.Context, *legacyA2A.MessageSendParams) iter.Seq2[legacyA2A.Event, error] {
	return func(yield func(legacyA2A.Event, error) bool) {
		if tr.closed.Load() {
			tr.reusedAfterDestroy.Add(1)
		}
		yield(legacyA2A.NewMessage(legacyA2A.MessageRoleAgent, legacyA2A.TextPart{Text: tr.reply}), nil)
	}
}

func (tr *trackingLegacyTransport) GetTaskPushConfig(context.Context, *legacyA2A.GetTaskPushConfigParams) (*legacyA2A.TaskPushConfig, error) {
	return nil, errors.New("unexpected GetTaskPushConfig")
}

func (tr *trackingLegacyTransport) ListTaskPushConfig(context.Context, *legacyA2A.ListTaskPushConfigParams) ([]*legacyA2A.TaskPushConfig, error) {
	return nil, errors.New("unexpected ListTaskPushConfig")
}

func (tr *trackingLegacyTransport) SetTaskPushConfig(context.Context, *legacyA2A.TaskPushConfig) (*legacyA2A.TaskPushConfig, error) {
	return nil, errors.New("unexpected SetTaskPushConfig")
}

func (tr *trackingLegacyTransport) DeleteTaskPushConfig(context.Context, *legacyA2A.DeleteTaskPushConfigParams) error {
	return errors.New("unexpected DeleteTaskPushConfig")
}

func (tr *trackingLegacyTransport) GetAgentCard(context.Context) (*legacyA2A.AgentCard, error) {
	return nil, errors.New("unexpected GetAgentCard")
}

func (tr *trackingLegacyTransport) Destroy() error {
	if tr.closed.CompareAndSwap(false, true) {
		tr.destroyed.Add(1)
	}
	return nil
}

// TestNewA2A_SharedClientFactoryIsolation verifies that multiple legacy
// remoteagent.NewA2A agents sharing one A2AConfig.ClientFactory remain
// isolated across sequential destroy-then-rerun cycles and concurrent runs.
func TestNewA2A_SharedClientFactoryIsolation(t *testing.T) {
	const (
		url1 = "https://legacy1.example.com/rpc"
		url2 = "https://legacy2.example.com/rpc"
	)

	var (
		created            atomic.Int32
		destroyed          atomic.Int32
		reusedAfterDestroy atomic.Int32
	)

	sharedFactory := legacyAClient.NewFactory(
		legacyAClient.WithTransport(legacyA2A.TransportProtocolJSONRPC, legacyAClient.TransportFactoryFn(
			func(_ context.Context, endpoint string, _ *legacyA2A.AgentCard) (legacyAClient.Transport, error) {
				created.Add(1)
				switch endpoint {
				case url1:
					return &trackingLegacyTransport{
						reply:              "legacy-reply-1",
						destroyed:          &destroyed,
						reusedAfterDestroy: &reusedAfterDestroy,
					}, nil
				case url2:
					return &trackingLegacyTransport{
						reply:              "legacy-reply-2",
						destroyed:          &destroyed,
						reusedAfterDestroy: &reusedAfterDestroy,
					}, nil
				default:
					return nil, fmt.Errorf("unexpected endpoint %q", endpoint)
				}
			},
		)),
	)

	newLegacyAgent := func(name, endpoint string) agent.Agent {
		t.Helper()
		a, err := NewA2A(A2AConfig{
			Name: name,
			AgentCard: &legacyA2A.AgentCard{
				Name:               name,
				URL:                endpoint,
				PreferredTransport: legacyA2A.TransportProtocolJSONRPC,
				Capabilities:       legacyA2A.AgentCapabilities{Streaming: true},
			},
			ClientFactory: sharedFactory,
		})
		if err != nil {
			t.Fatalf("NewA2A(%s) error = %v", name, err)
		}
		return a
	}

	legacy1 := newLegacyAgent("legacy_1", url1)
	legacy2 := newLegacyAgent("legacy_2", url2)

	assertSingleReply := func(t *testing.T, events []*session.Event, err error, wantAuthor, wantText string) {
		t.Helper()
		if err != nil {
			t.Fatalf("Run() error = %v, want nil", err)
		}
		if len(events) != 1 {
			t.Fatalf("len(events) = %d, want 1", len(events))
		}
		if events[0].Author != wantAuthor {
			t.Errorf("events[0].Author = %q, want %q", events[0].Author, wantAuthor)
		}
		if events[0].Content == nil || len(events[0].Content.Parts) != 1 || events[0].Content.Parts[0].Text != wantText {
			t.Errorf("events[0].Content = %#v, want single text part %q", events[0].Content, wantText)
		}
	}

	// Sequential: legacy_1 -> legacy_2 -> rerun legacy_1.
	evs, err := runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), legacy1)
	assertSingleReply(t, evs, err, "legacy_1", "legacy-reply-1")
	if gotC, gotD := created.Load(), destroyed.Load(); gotC != 1 || gotD != 1 {
		t.Fatalf("after legacy_1: created=%d destroyed=%d, want 1, 1", gotC, gotD)
	}

	evs, err = runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), legacy2)
	assertSingleReply(t, evs, err, "legacy_2", "legacy-reply-2")
	if gotC, gotD := created.Load(), destroyed.Load(); gotC != 2 || gotD != 2 {
		t.Fatalf("after legacy_2: created=%d destroyed=%d, want 2, 2", gotC, gotD)
	}

	evs, err = runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), legacy1)
	assertSingleReply(t, evs, err, "legacy_1", "legacy-reply-1")
	if gotC, gotD := created.Load(), destroyed.Load(); gotC != 3 || gotD != 3 {
		t.Fatalf("after legacy_1 rerun: created=%d destroyed=%d, want 3, 3", gotC, gotD)
	}

	// Concurrent: 16 goroutines (8 per agent) racing over the shared factory.
	const workers = 16
	type runResult struct {
		wantAuthor string
		wantText   string
		events     []*session.Event
		err        error
	}
	ics := make([]agent.InvocationContext, workers)
	for i := range workers {
		ics[i] = newInvocationContext(t, []*session.Event{newUserHello()})
	}
	results := make([]runResult, workers)
	start := make(chan struct{})
	var wg sync.WaitGroup
	for i := range workers {
		wg.Add(1)
		target := legacy1
		wantAuthor := "legacy_1"
		wantText := "legacy-reply-1"
		if i%2 == 1 {
			target = legacy2
			wantAuthor = "legacy_2"
			wantText = "legacy-reply-2"
		}
		go func(idx int, a agent.Agent, author, text string) {
			defer wg.Done()
			<-start
			evs, err := runAndCollect(ics[idx], a)
			results[idx] = runResult{
				wantAuthor: author,
				wantText:   text,
				events:     evs,
				err:        err,
			}
		}(i, target, wantAuthor, wantText)
	}
	close(start)
	wg.Wait()

	for i, res := range results {
		if res.err != nil {
			t.Errorf("worker %d (%s) error = %v", i, res.wantAuthor, res.err)
			continue
		}
		if len(res.events) != 1 || res.events[0].Author != res.wantAuthor ||
			res.events[0].Content == nil || len(res.events[0].Content.Parts) != 1 ||
			res.events[0].Content.Parts[0].Text != res.wantText {
			t.Errorf("worker %d (%s) got events %#v, want author %q text %q", i, res.wantAuthor, res.events, res.wantAuthor, res.wantText)
		}
	}

	if got := created.Load(); got != 19 {
		t.Errorf("final created = %d, want 19", got)
	}
	if got := destroyed.Load(); got != 19 {
		t.Errorf("final destroyed = %d, want 19", got)
	}
	if got := reusedAfterDestroy.Load(); got != 0 {
		t.Errorf("final reusedAfterDestroy = %d, want 0", got)
	}
}
