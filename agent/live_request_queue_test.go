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

package agent_test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"iter"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/session"
)

func TestLiveRequestQueue_ZeroValueStartsOpenAndQueuesFIFO(t *testing.T) {
	var q agent.LiveRequestQueue
	if q.Closed() {
		t.Fatalf("zero-value Closed() = true, want false")
	}

	first := agent.LiveRequest{Content: genai.NewContentFromText("first", genai.RoleUser)}
	second := agent.LiveRequest{Content: genai.NewContentFromText("second", genai.RoleUser)}
	q.Send(first)
	q.Send(second)

	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()

	gotFirst, err := q.Get(ctx)
	if err != nil {
		t.Fatalf("Get(0) error = %v, want nil", err)
	}
	if diff := cmp.Diff(first, gotFirst); diff != "" {
		t.Errorf("Get(0) mismatch (-want +got):\n%s", diff)
	}

	gotSecond, err := q.Get(ctx)
	if err != nil {
		t.Fatalf("Get(1) error = %v, want nil", err)
	}
	if diff := cmp.Diff(second, gotSecond); diff != "" {
		t.Errorf("Get(1) mismatch (-want +got):\n%s", diff)
	}

	if q.Closed() {
		t.Errorf("Closed() after non-close sends = true, want false")
	}
}

func TestLiveRequestQueue_ConvenienceSendsAndCloseFIFO(t *testing.T) {
	q := agent.NewLiveRequestQueue()
	q.SendContent(genai.NewContentFromText("hi", genai.RoleUser))
	q.SendRealtime(&genai.Blob{MIMEType: "audio/pcm", Data: []byte{1, 2}})
	q.SendActivityStart()
	q.SendActivityEnd()
	q.SendAudioStreamEnd()
	q.SendContent(nil)
	q.SendRealtime(nil)

	if q.Closed() {
		t.Fatalf("Closed() before Close() = true, want false")
	}

	q.Close()
	if !q.Closed() {
		t.Errorf("Closed() immediately after Close() = false, want true")
	}

	q.SendContent(genai.NewContentFromText("after-close", genai.RoleUser))
	if !q.Closed() {
		t.Errorf("Closed() after post-close SendContent() = false, want true")
	}

	want := []agent.LiveRequest{
		{Content: genai.NewContentFromText("hi", genai.RoleUser)},
		{RealtimeInput: &genai.Blob{MIMEType: "audio/pcm", Data: []byte{1, 2}}},
		{RealtimeInput: &genai.ActivityStart{}},
		{RealtimeInput: &genai.ActivityEnd{}},
		{AudioStreamEnd: true},
		{Content: nil},
		{RealtimeInput: (*genai.Blob)(nil)},
		{Close: true},
		{Content: genai.NewContentFromText("after-close", genai.RoleUser)},
	}

	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()

	var got []agent.LiveRequest
	for i := range want {
		req, err := q.Get(ctx)
		if err != nil {
			t.Fatalf("Get(%d) error = %v, want nil", i, err)
		}
		got = append(got, req)
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Get() FIFO sequence mismatch (-want +got):\n%s", diff)
	}
	if !q.Closed() {
		t.Errorf("Closed() after dequeuing close sentinel = false, want true")
	}

	q2 := agent.NewLiveRequestQueue()
	before := agent.LiveRequest{Content: genai.NewContentFromText("before", genai.RoleUser)}
	closing := agent.LiveRequest{Close: true, Content: genai.NewContentFromText("closing", genai.RoleUser)}
	q2.Send(before)
	if q2.Closed() {
		t.Fatalf("q2.Closed() before Send(Close: true) = true, want false")
	}
	q2.Send(closing)
	if !q2.Closed() {
		t.Errorf("q2.Closed() after Send(Close: true) = false, want true")
	}
	gotBefore, err := q2.Get(ctx)
	if err != nil {
		t.Fatalf("q2.Get(0) error = %v, want nil", err)
	}
	gotClosing, err := q2.Get(ctx)
	if err != nil {
		t.Fatalf("q2.Get(1) error = %v, want nil", err)
	}
	if diff := cmp.Diff([]agent.LiveRequest{before, closing}, []agent.LiveRequest{gotBefore, gotClosing}); diff != "" {
		t.Errorf("q2.Get() FIFO sequence mismatch (-want +got):\n%s", diff)
	}
	if !q2.Closed() {
		t.Errorf("q2.Closed() after dequeuing Close: true request = false, want true")
	}
}

func TestLiveRequestQueue_GetBlocksUntilSendAndRespectsContext(t *testing.T) {
	var q agent.LiveRequestQueue

	type getResult struct {
		req agent.LiveRequest
		err error
	}
	gotCh := make(chan getResult, 1)
	go func() {
		req, err := q.Get(t.Context())
		gotCh <- getResult{req: req, err: err}
	}()

	select {
	case res := <-gotCh:
		t.Fatalf("Get() returned (%+v, %v) before Send(), want blocked", res.req, res.err)
	case <-time.After(10 * time.Millisecond):
	}

	want := agent.LiveRequest{AudioStreamEnd: true}
	q.Send(want)

	select {
	case res := <-gotCh:
		if res.err != nil {
			t.Fatalf("Get() after Send() error = %v, want nil", res.err)
		}
		if diff := cmp.Diff(want, res.req); diff != "" {
			t.Errorf("Get() after Send() mismatch (-want +got):\n%s", diff)
		}
	case <-time.After(5 * time.Second):
		t.Fatalf("Get() did not unblock after Send()")
	}

	canceledCtx, cancel := context.WithCancel(t.Context())
	cancel()
	gotEmpty, err := q.Get(canceledCtx)
	if !errors.Is(err, context.Canceled) {
		t.Errorf("Get(canceledCtx) on empty queue error = %v, want context.Canceled", err)
	}
	if diff := cmp.Diff(agent.LiveRequest{}, gotEmpty); diff != "" {
		t.Errorf("Get(canceledCtx) on empty queue req mismatch (-want +got):\n%s", diff)
	}

	waitCtx, cancelWait := context.WithCancel(t.Context())
	waitCh := make(chan getResult, 1)
	go func() {
		req, err := q.Get(waitCtx)
		waitCh <- getResult{req: req, err: err}
	}()
	cancelWait()
	select {
	case res := <-waitCh:
		if !errors.Is(res.err, context.Canceled) {
			t.Errorf("blocked Get() after cancel error = %v, want context.Canceled", res.err)
		}
		if diff := cmp.Diff(agent.LiveRequest{}, res.req); diff != "" {
			t.Errorf("blocked Get() after cancel req mismatch (-want +got):\n%s", diff)
		}
	case <-time.After(5 * time.Second):
		t.Fatalf("blocked Get() did not return after context cancel")
	}

	wantClose := agent.LiveRequest{Close: true}
	q.Send(wantClose)
	gotQueued, err := q.Get(canceledCtx)
	if err != nil {
		t.Fatalf("Get(canceledCtx) with queued item error = %v, want nil", err)
	}
	if diff := cmp.Diff(wantClose, gotQueued); diff != "" {
		t.Errorf("Get(canceledCtx) with queued item mismatch (-want +got):\n%s", diff)
	}
}

func TestLiveRequestQueue_ConcurrentProducersAndCompetingConsumers(t *testing.T) {
	const (
		numProducers = 4
		perProducer  = 50
		numConsumers = 4
		total        = numProducers * perProducer
	)

	q := agent.NewLiveRequestQueue()
	consumerCtx, cancelConsumers := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancelConsumers()

	var (
		mu          sync.Mutex
		got         []string
		consumersWG sync.WaitGroup
		producersWG sync.WaitGroup
		pollerWG    sync.WaitGroup
		started     sync.WaitGroup
	)

	started.Add(numConsumers)
	for range numConsumers {
		consumersWG.Go(func() {
			started.Done()
			for {
				req, err := q.Get(consumerCtx)
				if err != nil {
					return
				}
				var text string
				if req.Content != nil && len(req.Content.Parts) > 0 {
					text = req.Content.Parts[0].Text
				}
				mu.Lock()
				got = append(got, text)
				reached := len(got) >= total
				mu.Unlock()
				if reached {
					cancelConsumers()
					return
				}
			}
		})
	}

	pollerWG.Go(func() {
		for {
			_ = q.Closed()
			select {
			case <-consumerCtx.Done():
				return
			default:
			}
		}
	})

	started.Wait()
	time.Sleep(5 * time.Millisecond)

	var want []string
	for p := range numProducers {
		for i := range perProducer {
			want = append(want, fmt.Sprintf("p%d-%02d", p, i))
		}
	}

	for p := range numProducers {
		producersWG.Go(func() {
			for i := range perProducer {
				msg := fmt.Sprintf("p%d-%02d", p, i)
				q.SendContent(genai.NewContentFromText(msg, genai.RoleUser))
			}
		})
	}

	producersWG.Wait()
	consumersWG.Wait()
	cancelConsumers()
	pollerWG.Wait()

	q.Close()
	if !q.Closed() {
		t.Errorf("Closed() after Close() = false, want true")
	}

	slices.Sort(got)
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("competing consumers received mismatch (-want +got):\n%s", diff)
	}
}

func TestWithLiveRequestQueue_ContextPropagationAndConcurrentReads(t *testing.T) {
	var nilCtx context.Context
	if got := agent.LiveRequestQueueFromContext(nilCtx); got != nil {
		t.Errorf("LiveRequestQueueFromContext(nil) = %p, want nil", got)
	}
	if got := agent.LiveRequestQueueFromContext(t.Context()); got != nil {
		t.Errorf("LiveRequestQueueFromContext(t.Context()) = %p, want nil", got)
	}

	q1 := agent.NewLiveRequestQueue()
	q2 := agent.NewLiveRequestQueue()

	c1 := agent.WithLiveRequestQueue(t.Context(), q1)
	if got := agent.LiveRequestQueueFromContext(c1); got != q1 {
		t.Fatalf("LiveRequestQueueFromContext(c1) = %p, want %p (q1)", got, q1)
	}

	c2 := agent.WithLiveRequestQueue(c1, q2)
	if got := agent.LiveRequestQueueFromContext(c2); got != q2 {
		t.Errorf("LiveRequestQueueFromContext(c2) = %p, want %p (q2)", got, q2)
	}
	if got := agent.LiveRequestQueueFromContext(c1); got != q1 {
		t.Errorf("LiveRequestQueueFromContext(c1) after child override = %p, want %p (q1)", got, q1)
	}

	cleared := agent.WithLiveRequestQueue(c1, nil)
	if got := agent.LiveRequestQueueFromContext(cleared); got != nil {
		t.Errorf("LiveRequestQueueFromContext(WithLiveRequestQueue(c1, nil)) = %p, want nil", got)
	}
	if got := agent.LiveRequestQueueFromContext(c1); got != q1 {
		t.Errorf("LiveRequestQueueFromContext(c1) after child clear = %p, want %p (q1)", got, q1)
	}

	ic := icontext.NewInvocationContext(c1, icontext.InvocationContextParams{
		Branch: "a",
		RunConfig: &agent.RunConfig{
			Live: &agent.LiveRunConfig{
				DisableInputAudioTranscription:  true,
				DisableOutputAudioTranscription: true,
				ExplicitVADSignal:               new(true),
				EnableAffectiveDialogSet:        true,
				HistoryConfig:                   &genai.HistoryConfig{},
				ContextWindowCompression:        &genai.ContextWindowCompressionConfig{TriggerTokens: new(int64(1024))},
				AvatarConfig:                    &genai.AvatarConfig{AvatarName: "Kai"},
				TranslationConfig:               &genai.TranslationConfig{TargetLanguageCode: "es"},
			},
		},
	})
	icDerived := ic.WithICDelta(&agent.InvocationContextDelta{Branch: new("b")})
	if got := agent.LiveRequestQueueFromContext(icDerived); got != q1 {
		t.Errorf("LiveRequestQueueFromContext(ic.WithICDelta(...)) = %p, want %p (q1)", got, q1)
	}
	if got := icDerived.Branch(); got != "b" {
		t.Errorf("icDerived.Branch() = %q, want %q", got, "b")
	}

	var zeroCfg agent.LiveRunConfig
	if zeroCfg.InputAudioTranscription != nil || zeroCfg.OutputAudioTranscription != nil ||
		zeroCfg.DisableInputAudioTranscription || zeroCfg.DisableOutputAudioTranscription ||
		zeroCfg.ExplicitVADSignal != nil || zeroCfg.EnableAffectiveDialog || zeroCfg.EnableAffectiveDialogSet ||
		zeroCfg.HistoryConfig != nil || zeroCfg.ContextWindowCompression != nil ||
		zeroCfg.AvatarConfig != nil || zeroCfg.TranslationConfig != nil {
		t.Errorf("zero-value LiveRunConfig has non-zero optional fields: %+v", zeroCfg)
	}

	const numGoroutines = 16
	queues := make([]*agent.LiveRequestQueue, numGoroutines)
	got := make([]*agent.LiveRequestQueue, numGoroutines)
	for i := range numGoroutines {
		queues[i] = agent.NewLiveRequestQueue()
	}

	var wg sync.WaitGroup
	for i := range numGoroutines {
		wg.Go(func() {
			child := agent.WithLiveRequestQueue(c1, queues[i])
			got[i] = agent.LiveRequestQueueFromContext(child)
		})
	}
	wg.Wait()

	for i := range numGoroutines {
		if got[i] != queues[i] {
			t.Errorf("concurrent goroutine %d: got queue %p, want %p", i, got[i], queues[i])
		}
	}
	if gotParent := agent.LiveRequestQueueFromContext(c1); gotParent != q1 {
		t.Errorf("LiveRequestQueueFromContext(c1) after concurrent derives = %p, want %p (q1)", gotParent, q1)
	}
}

func TestLiveRequestQueue_ClonesStateDeltaAndPreservesPartial(t *testing.T) {
	q := agent.NewLiveRequestQueue()

	delta := map[string]any{"k": "v1"}
	q.Send(agent.LiveRequest{
		Content:    genai.NewContentFromText("progress", genai.RoleUser),
		Partial:    true,
		StateDelta: delta,
	})
	delta["k"] = "mutated"
	delta["extra"] = 2

	q.SendContent(genai.NewContentFromText("full", genai.RoleUser))

	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()

	gotFirst, err := q.Get(ctx)
	if err != nil {
		t.Fatalf("Get(0) error = %v, want nil", err)
	}
	wantFirst := agent.LiveRequest{
		Content:    genai.NewContentFromText("progress", genai.RoleUser),
		Partial:    true,
		StateDelta: map[string]any{"k": "v1"},
	}
	if diff := cmp.Diff(wantFirst, gotFirst); diff != "" {
		t.Errorf("Get(0) mismatch (-want +got):\n%s", diff)
	}

	gotSecond, err := q.Get(ctx)
	if err != nil {
		t.Fatalf("Get(1) error = %v, want nil", err)
	}
	wantSecond := agent.LiveRequest{
		Content:    genai.NewContentFromText("full", genai.RoleUser),
		Partial:    false,
		StateDelta: nil,
	}
	if diff := cmp.Diff(wantSecond, gotSecond); diff != "" {
		t.Errorf("Get(1) mismatch (-want +got):\n%s", diff)
	}
}

type sendAndRecordStubSession struct {
	onSend        func(agent.LiveRequest) error
	consumedClose bool
	done          chan struct{}
	once          sync.Once
}

func (s *sendAndRecordStubSession) Send(req agent.LiveRequest) error {
	_, err := s.SendAndRecord(req)
	return err
}

func (s *sendAndRecordStubSession) SendAndRecord(req agent.LiveRequest) (bool, error) {
	if s.onSend != nil {
		if err := s.onSend(req); err != nil {
			return false, err
		}
		return true, nil
	}
	return false, nil
}

func (s *sendAndRecordStubSession) ConsumedQueueClose() bool {
	return s.consumedClose
}

func (s *sendAndRecordStubSession) Close() error {
	s.once.Do(func() { close(s.done) })
	return nil
}

type plainLiveStubSession struct {
	mu        sync.Mutex
	received  []agent.LiveRequest
	errRefuse error
	done      chan struct{}
	once      sync.Once
}

func (s *plainLiveStubSession) Send(req agent.LiveRequest) error {
	if req.StateDelta["refuse"] == true {
		return s.errRefuse
	}
	s.mu.Lock()
	s.received = append(s.received, req)
	s.mu.Unlock()
	return nil
}

func (s *plainLiveStubSession) Close() error {
	s.once.Do(func() { close(s.done) })
	return nil
}

func TestSequentialLiveSession_SendAndRecordConsumedCloseAndLockedQueue(t *testing.T) {
	t.Run("send_and_record_delegation_refused_send_and_io_eof_after_end", func(t *testing.T) {
		var recorded []agent.LiveRequest
		sub1Ready := make(chan struct{})
		sub1Stub := &sendAndRecordStubSession{
			done: make(chan struct{}),
			onSend: func(req agent.LiveRequest) error {
				recorded = append(recorded, req)
				return nil
			},
		}
		sub2Ready := make(chan struct{})
		errRefused := errors.New("custom refusal")
		sub2Stub := &plainLiveStubSession{errRefuse: errRefused, done: make(chan struct{})}

		sub1, err := agent.New(agent.Config{
			Name: "sub1",
			RunLive: func(agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				return sub1Stub, func(func(*session.Event, error) bool) {
					close(sub1Ready)
					<-sub1Stub.done
				}, nil
			},
		})
		if err != nil {
			t.Fatalf("agent.New(sub1): %v", err)
		}

		sub2, err := agent.New(agent.Config{
			Name: "sub2",
			RunLive: func(agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				return sub2Stub, func(func(*session.Event, error) bool) {
					close(sub2Ready)
					<-sub2Stub.done
				}, nil
			},
		})
		if err != nil {
			t.Fatalf("agent.New(sub2): %v", err)
		}

		seqRoot, err := sequentialagent.New(sequentialagent.Config{
			AgentConfig: agent.Config{Name: "seq_root", SubAgents: []agent.Agent{sub1, sub2}},
		})
		if err != nil {
			t.Fatalf("sequentialagent.New: %v", err)
		}

		svc := session.InMemoryService()
		created, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u1", SessionID: "s1"})
		if err != nil {
			t.Fatalf("svc.Create: %v", err)
		}
		ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Session: created.Session,
		})

		sess, events, err := agent.RunLive(ic, seqRoot)
		if err != nil {
			t.Fatalf("agent.RunLive: %v", err)
		}
		sr, ok := sess.(interface {
			SendAndRecord(agent.LiveRequest) (bool, error)
		})
		if !ok {
			t.Fatalf("sess %T does not implement SendAndRecord", sess)
		}

		// Before iteration starts, SequentialAgent has no active sub-agent and must refuse.
		if gotRec, sendErr := sr.SendAndRecord(agent.LiveRequest{StateDelta: map[string]any{"pre_start": "bad"}}); sendErr == nil || gotRec {
			t.Fatalf("SendAndRecord before iteration started = (%v, %v), want (false, non-nil)", gotRec, sendErr)
		}

		iterDone := make(chan error, 1)
		go func() {
			for _, evErr := range events {
				if evErr != nil {
					iterDone <- evErr
					return
				}
			}
			iterDone <- nil
		}()

		<-sub1Ready
		callerDelta := map[string]any{"s1_partial": "v1"}
		gotRec, err := sr.SendAndRecord(agent.LiveRequest{
			Content:    &genai.Content{Parts: []*genai.Part{genai.NewPartFromText("partial-1")}},
			Partial:    true,
			StateDelta: callerDelta,
		})
		if err != nil || !gotRec {
			t.Fatalf("SendAndRecord(s1_partial) = (%v, %v), want (true, nil)", gotRec, err)
		}
		callerDelta["s1_partial"] = "mutated"
		_ = sub1Stub.Close()

		<-sub2Ready
		if gotRec, sendErr := sr.SendAndRecord(agent.LiveRequest{StateDelta: map[string]any{"refuse": true}}); !errors.Is(sendErr, errRefused) || gotRec {
			t.Fatalf("refused SendAndRecord = (%v, %v), want (false, %v)", gotRec, sendErr, errRefused)
		}
		if gotRec, err := sr.SendAndRecord(agent.LiveRequest{
			Close:      true,
			StateDelta: map[string]any{"closed": "ok"},
		}); err != nil || gotRec {
			t.Fatalf("plain sub2 SendAndRecord(Close+StateDelta) = (%v, %v), want (false, nil)", gotRec, err)
		}
		_ = sub2Stub.Close()

		if err := <-iterDone; err != nil {
			t.Fatalf("events stream error: %v", err)
		}

		// After the sequence ends naturally, Send returns io.EOF.
		if afterErr := sess.Send(agent.LiveRequest{AudioStreamEnd: true}); !errors.Is(afterErr, io.EOF) {
			t.Errorf("Send after sequence completion error = %v, want io.EOF", afterErr)
		}

		if len(recorded) != 1 || recorded[0].Content == nil || recorded[0].Content.Role != genai.RoleUser ||
			!recorded[0].Partial || recorded[0].StateDelta["s1_partial"] != "v1" {
			t.Errorf("sub1 recorded = %+v, want prepared user partial request with cloned StateDelta", recorded)
		}
		if len(sub2Stub.received) != 1 || !sub2Stub.received[0].Close || sub2Stub.received[0].StateDelta["closed"] != "ok" {
			t.Errorf("sub2 received = %+v, want Close+StateDelta request", sub2Stub.received)
		}
	})

	t.Run("consumed_queue_close_stops_sequence_and_locked_runner_queue_wins", func(t *testing.T) {
		var sub2Started bool
		sub1, _ := agent.New(agent.Config{
			Name: "sub1_close_consumer",
			RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				rc := runconfig.FromContext(ic)
				stub := &sendAndRecordStubSession{done: make(chan struct{})}
				return stub, func(yield func(*session.Event, error) bool) {
					req, err := rc.LiveRequestQueue.Get(ic)
					if err != nil {
						yield(nil, err)
						return
					}
					if req.Close {
						stub.consumedClose = true
					}
				}, nil
			},
		})
		sub2, _ := agent.New(agent.Config{
			Name: "sub2_never_runs",
			RunLive: func(agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				sub2Started = true
				return &plainLiveStubSession{done: make(chan struct{})}, func(func(*session.Event, error) bool) {}, nil
			},
		})
		seqClose, err := sequentialagent.New(sequentialagent.Config{
			AgentConfig: agent.Config{Name: "seq_close", SubAgents: []agent.Agent{sub1, sub2}},
		})
		if err != nil {
			t.Fatalf("sequentialagent.New(seq_close): %v", err)
		}

		svc := session.InMemoryService()
		created, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u1", SessionID: "s2"})
		if err != nil {
			t.Fatalf("svc.Create: %v", err)
		}

		qCtx := agent.NewLiveRequestQueue()
		qCtx.Close()
		icClose := icontext.NewInvocationContext(
			agent.WithLiveRequestQueue(t.Context(), qCtx),
			icontext.InvocationContextParams{Session: created.Session},
		)
		sessClose, eventsClose, err := agent.RunLive(icClose, seqClose)
		if err != nil {
			t.Fatalf("agent.RunLive(seqClose): %v", err)
		}
		for _, evErr := range eventsClose {
			if evErr != nil {
				t.Fatalf("eventsClose error: %v", evErr)
			}
		}
		if sub2Started {
			t.Errorf("sub2 started after sub1 reported ConsumedQueueClose() == true")
		}
		if c, ok := sessClose.(interface{ ConsumedQueueClose() bool }); !ok || !c.ConsumedQueueClose() {
			t.Errorf("sessClose.ConsumedQueueClose() = false (ok=%v), want true", ok)
		}

		// RunnerManagedLive stays set when a sub-agent clears the context queue,
		// and RunnerQueueLocked takes precedence over context-attached queues.
		var clearedRC, lockedLeafRC *runconfig.RunConfig
		clearedLeaf, _ := agent.New(agent.Config{
			Name: "cleared_leaf",
			RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				clearedRC = runconfig.FromContext(ic)
				return &plainLiveStubSession{done: make(chan struct{})}, func(func(*session.Event, error) bool) {}, nil
			},
		})
		clearedSeq, _ := sequentialagent.New(sequentialagent.Config{
			AgentConfig: agent.Config{Name: "cleared_seq", SubAgents: []agent.Agent{clearedLeaf}},
		})
		managedBase := runconfig.ToContext(
			agent.WithLiveRequestQueue(t.Context(), nil),
			&runconfig.RunConfig{
				StreamingMode:     runconfig.StreamingModeBidi,
				LiveRequestQueue:  qCtx,
				RunnerManagedLive: true,
			},
		)
		icManaged := icontext.NewInvocationContext(managedBase, icontext.InvocationContextParams{Session: created.Session})
		sessManaged, eventsManaged, err := agent.RunLive(icManaged, clearedSeq)
		if err != nil {
			t.Fatalf("agent.RunLive(clearedSeq): %v", err)
		}
		for _, evErr := range eventsManaged {
			if evErr != nil {
				t.Fatalf("eventsManaged error: %v", evErr)
			}
		}
		_ = sessManaged.Close()
		if clearedRC == nil || !clearedRC.RunnerManagedLive || clearedRC.LiveRequestQueue != nil {
			t.Errorf("clearedRC = %+v, want non-nil with RunnerManagedLive=true and LiveRequestQueue=nil", clearedRC)
		}

		qLocked := agent.NewLiveRequestQueue()
		lockedLeaf, _ := agent.New(agent.Config{
			Name: "locked_leaf",
			RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
				lockedLeafRC = runconfig.FromContext(ic)
				return &plainLiveStubSession{done: make(chan struct{})}, func(func(*session.Event, error) bool) {}, nil
			},
		})
		lockedSeq, _ := sequentialagent.New(sequentialagent.Config{
			AgentConfig: agent.Config{Name: "locked_seq", SubAgents: []agent.Agent{lockedLeaf}},
		})
		lockedBase := runconfig.ToContext(
			agent.WithLiveRequestQueue(t.Context(), qCtx),
			&runconfig.RunConfig{
				StreamingMode:     runconfig.StreamingModeBidi,
				LiveRequestQueue:  qLocked,
				RunnerQueueLocked: true,
				RunnerManagedLive: true,
			},
		)
		icLocked := icontext.NewInvocationContext(lockedBase, icontext.InvocationContextParams{Session: created.Session})
		sessLocked, eventsLocked, err := agent.RunLive(icLocked, lockedSeq)
		if err != nil {
			t.Fatalf("agent.RunLive(lockedSeq): %v", err)
		}
		if err := sessLocked.Send(agent.LiveRequest{StateDelta: map[string]any{"locked": "yes"}}); err != nil {
			t.Fatalf("sessLocked.Send: %v", err)
		}
		for _, evErr := range eventsLocked {
			if evErr != nil {
				t.Fatalf("eventsLocked error: %v", evErr)
			}
		}
		_ = sessLocked.Close()
		if lockedLeafRC == nil || lockedLeafRC.LiveRequestQueue != qLocked {
			t.Errorf("lockedLeafRC = %+v, want LiveRequestQueue == qLocked", lockedLeafRC)
		}
		gotLockedReq, err := qLocked.Get(t.Context())
		if err != nil || gotLockedReq.StateDelta["locked"] != "yes" {
			t.Errorf("qLocked.Get = (%+v, %v), want {StateDelta[locked]=yes}", gotLockedReq, err)
		}
	})
}
