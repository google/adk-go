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
	"iter"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/agent/workflowagents/loopagent"
	"google.golang.org/adk/v2/agent/workflowagents/parallelagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

type noopLiveSession struct{}

func (noopLiveSession) Send(agent.LiveRequest) error { return nil }
func (noopLiveSession) Close() error                 { return nil }

type recordingLiveSession struct {
	sent []agent.LiveRequest
}

func (s *recordingLiveSession) Send(req agent.LiveRequest) error {
	s.sent = append(s.sent, req)
	return nil
}

func (s *recordingLiveSession) Close() error { return nil }

type externalLiveWrapper struct {
	agent.Agent
	onRunLive func(agent.InvocationContext)
}

func (w *externalLiveWrapper) FindAgent(name string) agent.Agent {
	if w.Name() == name {
		return w
	}
	return w.FindSubAgent(name)
}

func (w *externalLiveWrapper) RunLive(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
	if w.onRunLive != nil {
		w.onRunLive(ic)
	}
	return noopLiveSession{}, func(func(*session.Event, error) bool) {}, nil
}

func noopRunLive(agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
	return noopLiveSession{}, func(func(*session.Event, error) bool) {}, nil
}

func TestRunLive_PreconditionAndUnsupportedAgentErrors(t *testing.T) {
	validLive, err := agent.New(agent.Config{
		Name:    "valid_live",
		RunLive: noopRunLive,
	})
	if err != nil {
		t.Fatalf("agent.New(valid_live) error = %v", err)
	}
	ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})

	t.Run("nil invocation context", func(t *testing.T) {
		sess, seq, err := agent.RunLive(nil, validLive)
		if sess != nil || seq != nil {
			t.Errorf("RunLive(nil, validLive) returned (%v, %v), want (nil, nil)", sess, seq)
		}
		if err == nil || err.Error() != "invocation context must not be nil" {
			t.Errorf("RunLive(nil, validLive) error = %v, want %q", err, "invocation context must not be nil")
		}
	})

	t.Run("nil agent", func(t *testing.T) {
		sess, seq, err := agent.RunLive(ic, nil)
		if sess != nil || seq != nil {
			t.Errorf("RunLive(ic, nil) returned (%v, %v), want (nil, nil)", sess, seq)
		}
		if err == nil || err.Error() != "agent must not be nil" {
			t.Errorf("RunLive(ic, nil) error = %v, want %q", err, "agent must not be nil")
		}
	})

	plain, err := agent.New(agent.Config{Name: "plain"})
	if err != nil {
		t.Fatalf("agent.New(plain) error = %v", err)
	}
	loop, err := loopagent.New(loopagent.Config{AgentConfig: agent.Config{Name: "loop"}})
	if err != nil {
		t.Fatalf("loopagent.New error = %v", err)
	}
	par, err := parallelagent.New(parallelagent.Config{AgentConfig: agent.Config{Name: "par"}})
	if err != nil {
		t.Fatalf("parallelagent.New error = %v", err)
	}
	noopNode := workflow.NewFunctionNode("noop", func(agent.Context, any) (string, error) {
		return "ok", nil
	}, workflow.NodeConfig{})
	wf, err := workflowagent.New(workflowagent.Config{
		Name:  "wf",
		Edges: workflow.Chain(workflow.Start, noopNode),
	})
	if err != nil {
		t.Fatalf("workflowagent.New error = %v", err)
	}

	nonLiveAgents := []struct {
		name  string
		agent agent.Agent
	}{
		{name: "plain", agent: plain},
		{name: "loop", agent: loop},
		{name: "par", agent: par},
		{name: "wf", agent: wf},
	}
	for _, tc := range nonLiveAgents {
		t.Run("unsupported_"+tc.name, func(t *testing.T) {
			if _, ok := tc.agent.(agent.LiveAgent); ok {
				t.Errorf("%s unexpectedly implements agent.LiveAgent", tc.name)
			}
			sess, seq, err := agent.RunLive(ic, tc.agent)
			if sess != nil || seq != nil {
				t.Errorf("RunLive(ic, %s) returned (%v, %v), want (nil, nil)", tc.name, sess, seq)
			}
			wantErr := fmt.Sprintf("agent %s does not support Live Run", tc.name)
			if err == nil || err.Error() != wantErr {
				t.Errorf("RunLive(ic, %s) error = %v, want %q", tc.name, err, wantErr)
			}
		})
	}

	t.Run("workflow agent constructors reject custom RunLive", func(t *testing.T) {
		gotLoop, err := loopagent.New(loopagent.Config{
			AgentConfig: agent.Config{Name: "loop_live", RunLive: noopRunLive},
		})
		if gotLoop != nil {
			t.Errorf("loopagent.New with RunLive = %v, want nil", gotLoop)
		}
		if err == nil || err.Error() != "LoopAgent doesn't allow custom RunLive implementations" {
			t.Errorf("loopagent.New with RunLive error = %v, want %q", err, "LoopAgent doesn't allow custom RunLive implementations")
		}

		gotPar, err := parallelagent.New(parallelagent.Config{
			AgentConfig: agent.Config{Name: "par_live", RunLive: noopRunLive},
		})
		if gotPar != nil {
			t.Errorf("parallelagent.New with RunLive = %v, want nil", gotPar)
		}
		if err == nil || err.Error() != "ParallelAgent doesn't allow custom RunLive implementations" {
			t.Errorf("parallelagent.New with RunLive error = %v, want %q", err, "ParallelAgent doesn't allow custom RunLive implementations")
		}

		gotSeq, err := sequentialagent.New(sequentialagent.Config{
			AgentConfig: agent.Config{Name: "seq_live", RunLive: noopRunLive},
		})
		if gotSeq != nil {
			t.Errorf("sequentialagent.New with RunLive = %v, want nil", gotSeq)
		}
		if err == nil || err.Error() != "SequentialAgent doesn't allow custom RunLive implementations" {
			t.Errorf("sequentialagent.New with RunLive error = %v, want %q", err, "SequentialAgent doesn't allow custom RunLive implementations")
		}
	})
}

func TestNew_RunLiveCustomAgentPreservesIdentityAndContext(t *testing.T) {
	child, err := agent.New(agent.Config{Name: "child"})
	if err != nil {
		t.Fatalf("agent.New(child) error = %v", err)
	}

	var (
		seenLiveAgent agent.Agent
		seenBranch    string
		seenInvID     string
		seenSess      session.Session
		seenRC        *agent.RunConfig
		seenQueue     *agent.LiveRequestQueue
		beforeSawName string
		unarySawAgent agent.Agent
		afterSawName  string
	)

	custom, err := agent.New(agent.Config{
		Name:        "custom_live",
		Description: "custom live agent",
		SubAgents:   []agent.Agent{child},
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(cctx agent.Context) (*genai.Content, error) {
				beforeSawName = cctx.AgentName()
				return nil, nil
			},
		},
		Run: func(ic agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				unarySawAgent = ic.Agent()
				ev := session.NewEvent(ic, ic.InvocationID())
				ev.Content = genai.NewContentFromText("unary", genai.RoleModel)
				yield(ev, nil)
			}
		},
		AfterAgentCallbacks: []agent.AfterAgentCallback{
			func(cctx agent.Context) (*genai.Content, error) {
				afterSawName = cctx.AgentName()
				return nil, nil
			},
		},
		RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			seenLiveAgent = ic.Agent()
			seenBranch = ic.Branch()
			seenInvID = ic.InvocationID()
			seenSess = ic.Session()
			seenRC = ic.RunConfig()
			seenQueue = agent.LiveRequestQueueFromContext(ic)

			seq := func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(ic, ic.InvocationID())
				ev.Author = ic.Agent().Name()
				ev.Branch = ic.Branch()
				ev.Content = genai.NewContentFromText("live", genai.RoleModel)
				if !yield(ev, nil) {
					return
				}
				<-ic.Done()
				yield(nil, ic.Err())
			}
			return noopLiveSession{}, seq, nil
		},
	})
	if err != nil {
		t.Fatalf("agent.New(custom_live) error = %v", err)
	}

	la, ok := custom.(agent.LiveAgent)
	if !ok {
		t.Fatalf("custom.(agent.LiveAgent) = false, want true")
	}

	gotSelf := custom.FindAgent("custom_live")
	if gotSelf != custom {
		t.Errorf("custom.FindAgent(\"custom_live\") = %p, want %p (custom)", gotSelf, custom)
	}
	if _, ok := gotSelf.(agent.LiveAgent); !ok {
		t.Errorf("custom.FindAgent(\"custom_live\").(agent.LiveAgent) = false, want true")
	}
	if gotChild := custom.FindAgent("child"); gotChild != child {
		t.Errorf("custom.FindAgent(\"child\") = %v, want %v", gotChild, child)
	}
	if gotMissing := custom.FindAgent("missing"); gotMissing != nil {
		t.Errorf("custom.FindAgent(\"missing\") = %v, want nil", gotMissing)
	}

	baseCtx, cancel := context.WithCancel(t.Context())
	defer cancel()
	q := agent.NewLiveRequestQueue()
	qCtx := agent.WithLiveRequestQueue(baseCtx, q)

	other, err := agent.New(agent.Config{Name: "other"})
	if err != nil {
		t.Fatalf("agent.New(other) error = %v", err)
	}
	sessSvc := session.InMemoryService()
	created, err := sessSvc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u1"})
	if err != nil {
		t.Fatalf("sessSvc.Create error = %v", err)
	}
	rc := &agent.RunConfig{Live: &agent.LiveRunConfig{}}
	parentCtx := icontext.NewInvocationContext(qCtx, icontext.InvocationContextParams{
		Agent:        other,
		Branch:       "main.sub",
		InvocationID: "inv-42",
		Session:      created.Session,
		RunConfig:    rc,
	})

	sess, events, err := agent.RunLive(parentCtx, custom)
	if err != nil {
		t.Fatalf("agent.RunLive(parentCtx, custom) error = %v", err)
	}
	if sess == nil {
		t.Fatalf("agent.RunLive returned nil session")
	}

	if seenLiveAgent != custom {
		t.Errorf("seenLiveAgent = %v, want %v (custom)", seenLiveAgent, custom)
	}
	if seenLiveAgent == nil || seenLiveAgent.Name() != "custom_live" {
		t.Errorf("seenLiveAgent.Name() = %v, want %q", seenLiveAgent, "custom_live")
	}
	if _, ok := seenLiveAgent.(agent.LiveAgent); !ok {
		t.Errorf("seenLiveAgent.(agent.LiveAgent) = false, want true")
	}
	if parentCtx.Agent() == nil || parentCtx.Agent().Name() != "other" {
		t.Errorf("parentCtx.Agent() = %v, want %q", parentCtx.Agent(), "other")
	}
	if seenBranch != "main.sub" {
		t.Errorf("seenBranch = %q, want %q", seenBranch, "main.sub")
	}
	if seenInvID != "inv-42" {
		t.Errorf("seenInvID = %q, want %q", seenInvID, "inv-42")
	}
	if seenSess != created.Session {
		t.Errorf("seenSess = %v, want %v", seenSess, created.Session)
	}
	if seenRC != rc {
		t.Errorf("seenRC = %p, want %p", seenRC, rc)
	}
	if seenQueue != q {
		t.Errorf("seenQueue = %p, want %p", seenQueue, q)
	}

	var (
		gotEvents []*session.Event
		streamErr error
	)
	for ev, iterErr := range events {
		if iterErr != nil {
			streamErr = iterErr
			break
		}
		gotEvents = append(gotEvents, ev)
		cancel()
	}
	if len(gotEvents) != 1 {
		t.Fatalf("got %d events, want 1", len(gotEvents))
	}
	if gotEvents[0].Author != "custom_live" || gotEvents[0].Branch != "main.sub" {
		t.Errorf("event = {Author: %q, Branch: %q}, want {Author: %q, Branch: %q}",
			gotEvents[0].Author, gotEvents[0].Branch, "custom_live", "main.sub")
	}
	if !errors.Is(streamErr, context.Canceled) {
		t.Errorf("streamErr = %v, want context.Canceled", streamErr)
	}

	// External LiveAgent implementation receives childCtx with Agent() == extLive from agent.RunLive.
	extBase, err := agent.New(agent.Config{Name: "ext_live"})
	if err != nil {
		t.Fatalf("agent.New(ext_live) error = %v", err)
	}
	var extSawAgent agent.Agent
	extLive := &externalLiveWrapper{
		Agent: extBase,
		onRunLive: func(ic agent.InvocationContext) {
			extSawAgent = ic.Agent()
		},
	}
	if _, _, err := agent.RunLive(parentCtx, extLive); err != nil {
		t.Fatalf("agent.RunLive(parentCtx, extLive) error = %v", err)
	}
	if extSawAgent != extLive {
		t.Errorf("external LiveAgent saw ctx.Agent() = %v, want %v (extLive)", extSawAgent, extLive)
	}

	// Direct LiveAgent.RunLive checks nil ctx and derives self Agent when ctx.Agent() is nil.
	if sNil, itNil, errNil := la.RunLive(nil); sNil != nil || itNil != nil || errNil == nil || errNil.Error() != "invocation context must not be nil" {
		t.Errorf("la.RunLive(nil) = (%v, %v, %v), want (nil, nil, \"invocation context must not be nil\")", sNil, itNil, errNil)
	}

	seenLiveAgent = nil
	nilAgentIC := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Session: created.Session,
	})
	if _, _, err := la.RunLive(nilAgentIC); err != nil {
		t.Fatalf("la.RunLive(nilAgentIC) error = %v", err)
	}
	if seenLiveAgent != custom {
		t.Errorf("direct la.RunLive(nilAgentIC) seenLiveAgent = %v, want %v (custom)", seenLiveAgent, custom)
	}
	if _, ok := seenLiveAgent.(agent.LiveAgent); !ok {
		t.Errorf("direct la.RunLive(nilAgentIC) seenLiveAgent.(agent.LiveAgent) = false, want true")
	}

	// Unary custom.Run preserves LiveAgent identity in callbacks and Run.
	for _, runErr := range custom.Run(nilAgentIC) {
		if runErr != nil {
			t.Fatalf("custom.Run(nilAgentIC) error = %v", runErr)
		}
	}
	if unarySawAgent != custom {
		t.Errorf("Run ic.Agent() = %v, want %v (custom)", unarySawAgent, custom)
	}
	if _, ok := unarySawAgent.(agent.LiveAgent); !ok {
		t.Errorf("Run ic.Agent().(agent.LiveAgent) = false, want true")
	}
	if beforeSawName != "custom_live" || afterSawName != "custom_live" {
		t.Errorf("callback AgentName() = (%q, %q), want (custom_live, custom_live)", beforeSawName, afterSawName)
	}

	// Direct seqAgent.RunLive checks nil ctx and derives self Agent on ctx.
	var seqSubSaw string
	seqSub, err := agent.New(agent.Config{
		Name: "seq_sub",
		RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			seqSubSaw = ic.Agent().Name()
			return noopLiveSession{}, func(func(*session.Event, error) bool) {}, nil
		},
	})
	if err != nil {
		t.Fatalf("agent.New(seq_sub) error = %v", err)
	}
	seq, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      "seq_direct",
			SubAgents: []agent.Agent{seqSub},
		},
	})
	if err != nil {
		t.Fatalf("sequentialagent.New error = %v", err)
	}
	seqLive, ok := seq.(agent.LiveAgent)
	if !ok {
		t.Fatalf("seq.(agent.LiveAgent) = false, want true")
	}
	if sNil, itNil, errNil := seqLive.RunLive(nil); sNil != nil || itNil != nil || errNil == nil || errNil.Error() != "invocation context must not be nil" {
		t.Errorf("seqLive.RunLive(nil) = (%v, %v, %v), want (nil, nil, \"invocation context must not be nil\")", sNil, itNil, errNil)
	}
	enclosingIC := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Agent:   other, // has no SubAgents; seqLive.RunLive must derive seq rather than reading other.SubAgents()
		Session: created.Session,
	})
	seqSess, seqEvents, err := seqLive.RunLive(enclosingIC)
	if err != nil {
		t.Fatalf("seqLive.RunLive(enclosingIC) error = %v", err)
	}
	for _, seqErr := range seqEvents {
		if seqErr != nil {
			t.Fatalf("seqEvents error = %v", seqErr)
		}
	}
	_ = seqSess.Close()
	if seqSubSaw != "seq_sub" {
		t.Errorf("seqLive.RunLive(enclosingIC) ran sub-agent %q, want %q", seqSubSaw, "seq_sub")
	}

	// sequentialLiveSession.Send normalizes and validates unconditionally
	// (both when liveQueue == nil with an active custom sub-agent and when liveQueue != nil).
	recSess := &recordingLiveSession{}
	unblockSub := make(chan struct{})
	recSub, err := agent.New(agent.Config{
		Name: "rec_sub",
		RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			seq := func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(ic, ic.InvocationID())
				ev.Author = ic.Agent().Name()
				ev.Content = genai.NewContentFromText("ready", genai.RoleModel)
				if !yield(ev, nil) {
					return
				}
				<-unblockSub
			}
			return recSess, seq, nil
		},
	})
	if err != nil {
		t.Fatalf("agent.New(rec_sub) error = %v", err)
	}
	seqRec, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      "seq_rec",
			SubAgents: []agent.Agent{recSub},
		},
	})
	if err != nil {
		t.Fatalf("sequentialagent.New(seq_rec) error = %v", err)
	}

	seqSessNoQ, seqEventsNoQ, err := agent.RunLive(nilAgentIC, seqRec)
	if err != nil {
		t.Fatalf("agent.RunLive(nilAgentIC, seqRec) error = %v", err)
	}
	next, stop := iter.Pull2(seqEventsNoQ)
	defer stop()
	if _, pullErr, ok := next(); !ok || pullErr != nil {
		t.Fatalf("first pull = (%v, %v), want ready event", pullErr, ok)
	}

	badReq := agent.LiveRequest{
		Content: &genai.Content{
			Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "forged"}}},
		},
	}
	if sendErr := seqSessNoQ.Send(badReq); !errors.Is(sendErr, utils.ErrUserFunctionCall) {
		t.Errorf("seqSessNoQ.Send(FunctionCall) error = %v, want errors.Is(_, ErrUserFunctionCall)", sendErr)
	}
	if len(recSess.sent) != 0 {
		t.Errorf("recSess.sent after rejected FunctionCall = %d, want 0", len(recSess.sent))
	}

	rawContent := &genai.Content{
		Parts: []*genai.Part{nil, genai.NewPartFromText("normalized")},
	}
	if sendErr := seqSessNoQ.Send(agent.LiveRequest{Content: rawContent}); sendErr != nil {
		t.Fatalf("seqSessNoQ.Send(rawContent) error = %v", sendErr)
	}
	if len(recSess.sent) != 1 || recSess.sent[0].Content == nil ||
		recSess.sent[0].Content.Role != genai.RoleUser || len(recSess.sent[0].Content.Parts) != 1 ||
		recSess.sent[0].Content.Parts[0].Text != "normalized" {
		t.Errorf("recSess.sent[0] = %+v, want Role=%q and 1 text part", recSess.sent, genai.RoleUser)
	}
	close(unblockSub)
	stop()
	_ = seqSessNoQ.Close()

	qPre := agent.NewLiveRequestQueue()
	withQIC := icontext.NewInvocationContext(
		agent.WithLiveRequestQueue(t.Context(), qPre),
		icontext.InvocationContextParams{Session: created.Session},
	)
	seqSessQ, _, err := agent.RunLive(withQIC, seq)
	if err != nil {
		t.Fatalf("agent.RunLive(withQIC, seq) error = %v", err)
	}
	if sendErr := seqSessQ.Send(badReq); !errors.Is(sendErr, utils.ErrUserFunctionCall) {
		t.Errorf("seqSessQ.Send(FunctionCall) error = %v, want errors.Is(_, ErrUserFunctionCall)", sendErr)
	}
	if sendErr := seqSessQ.Send(agent.LiveRequest{Content: &genai.Content{Parts: []*genai.Part{genai.NewPartFromText("pre")}}}); sendErr != nil {
		t.Fatalf("seqSessQ.Send(pre) error = %v", sendErr)
	}
	gotQueued, err := qPre.Get(t.Context())
	if err != nil {
		t.Fatalf("qPre.Get error = %v", err)
	}
	if gotQueued.Content == nil || gotQueued.Content.Role != genai.RoleUser {
		t.Errorf("gotQueued.Content = %+v, want Role=%q", gotQueued.Content, genai.RoleUser)
	}
	_ = seqSessQ.Close()

	// sequentialagent installs an internal runconfig.RunConfig sharing q1 across
	// sub-agents, replaces it when a sub-agent overrides q2, and clears it when cleared to nil.
	qOuter := agent.NewLiveRequestQueue()
	qOverride := agent.NewLiveRequestQueue()
	var (
		sharedRC1, sharedRC2 *runconfig.RunConfig
		overrideRC           *runconfig.RunConfig
		clearedRC            *runconfig.RunConfig
	)
	innerShared1, _ := agent.New(agent.Config{
		Name: "inner_shared_1",
		RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			sharedRC1 = runconfig.FromContext(ic)
			return noopLiveSession{}, func(func(*session.Event, error) bool) {}, nil
		},
	})
	innerShared2, _ := agent.New(agent.Config{
		Name: "inner_shared_2",
		RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			sharedRC2 = runconfig.FromContext(ic)
			return noopLiveSession{}, func(func(*session.Event, error) bool) {}, nil
		},
	})
	innerOverrideLeaf, _ := agent.New(agent.Config{
		Name: "inner_override_leaf",
		RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			overrideRC = runconfig.FromContext(ic)
			return noopLiveSession{}, func(func(*session.Event, error) bool) {}, nil
		},
	})
	innerOverrideSeq, _ := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{Name: "inner_override_seq", SubAgents: []agent.Agent{innerOverrideLeaf}},
	})
	overrideWrapper, _ := agent.New(agent.Config{
		Name: "override_wrapper",
		RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			c2 := agent.WithLiveRequestQueue(ic, qOverride)
			return agent.RunLive(ic.WithICDelta(&agent.InvocationContextDelta{Context: &c2}), innerOverrideSeq)
		},
	})
	innerClearedLeaf, _ := agent.New(agent.Config{
		Name: "inner_cleared_leaf",
		RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			clearedRC = runconfig.FromContext(ic)
			return noopLiveSession{}, func(func(*session.Event, error) bool) {}, nil
		},
	})
	innerClearedSeq, _ := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{Name: "inner_cleared_seq", SubAgents: []agent.Agent{innerClearedLeaf}},
	})
	clearWrapper, _ := agent.New(agent.Config{
		Name: "clear_wrapper",
		RunLive: func(ic agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
			cNil := agent.WithLiveRequestQueue(ic, nil)
			return agent.RunLive(ic.WithICDelta(&agent.InvocationContextDelta{Context: &cNil}), innerClearedSeq)
		},
	})
	outerSeq, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      "outer_seq",
			SubAgents: []agent.Agent{innerShared1, innerShared2, overrideWrapper, clearWrapper},
		},
	})
	if err != nil {
		t.Fatalf("sequentialagent.New(outer_seq) error = %v", err)
	}
	outerIC := icontext.NewInvocationContext(
		agent.WithLiveRequestQueue(t.Context(), qOuter),
		icontext.InvocationContextParams{Session: created.Session},
	)
	outerSess, outerEvents, err := agent.RunLive(outerIC, outerSeq)
	if err != nil {
		t.Fatalf("agent.RunLive(outerIC, outerSeq) error = %v", err)
	}
	for _, evErr := range outerEvents {
		if evErr != nil {
			t.Fatalf("outerEvents error = %v", evErr)
		}
	}
	_ = outerSess.Close()

	if sharedRC1 == nil || sharedRC1 != sharedRC2 || sharedRC1.LiveRequestQueue != qOuter {
		t.Errorf("shared sub-agents got rc1=%p rc2=%p queue=%p, want same non-nil rc with qOuter=%p",
			sharedRC1, sharedRC2, func() *agent.LiveRequestQueue {
				if sharedRC1 == nil {
					return nil
				}
				return sharedRC1.LiveRequestQueue
			}(), qOuter)
	}
	if overrideRC == nil || overrideRC == sharedRC1 || overrideRC.LiveRequestQueue != qOverride {
		t.Errorf("override sub-agent got rc=%p, want distinct rc with qOverride=%p", overrideRC, qOverride)
	}
	if clearedRC != nil {
		t.Errorf("cleared sub-agent got rc=%+v, want nil", clearedRC)
	}
}

func TestInvocationContext_ForLiveTransfer(t *testing.T) {
	sessSvc := session.InMemoryService()
	created, err := sessSvc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u1"})
	if err != nil {
		t.Fatalf("sessSvc.Create: %v", err)
	}
	parentRC := &agent.RunConfig{
		Live: &agent.LiveRunConfig{SaveLiveBlob: true},
	}
	orig := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Branch:                      "main.a",
		InvocationID:                "inv-transfer",
		Session:                     created.Session,
		RunConfig:                   parentRC,
		LiveSessionResumptionHandle: "resume-handle-parent",
	}).(*icontext.InvocationContext)

	targetRC := &agent.RunConfig{
		Live: &agent.LiveRunConfig{},
	}
	transferred := orig.ForLiveTransfer(targetRC)
	if transferred == orig {
		t.Fatalf("ForLiveTransfer returned original pointer, want copy")
	}
	if transferred.RunConfig() != targetRC {
		t.Errorf("transferred.RunConfig() = %p, want %p", transferred.RunConfig(), targetRC)
	}
	if got := transferred.(*icontext.InvocationContext).LiveSessionResumptionHandle(); got != "" {
		t.Errorf("transferred.LiveSessionResumptionHandle() = %q, want empty", got)
	}
	if transferred.Branch() != "main.a" || transferred.InvocationID() != "inv-transfer" || transferred.Session() != created.Session {
		t.Errorf("transferred metadata = (%q, %q, %v), want (main.a, inv-transfer, %v)",
			transferred.Branch(), transferred.InvocationID(), transferred.Session(), created.Session)
	}
	if orig.RunConfig() != parentRC {
		t.Errorf("orig.RunConfig() mutated to %p, want %p", orig.RunConfig(), parentRC)
	}
	if got := orig.LiveSessionResumptionHandle(); got != "resume-handle-parent" {
		t.Errorf("orig.LiveSessionResumptionHandle() mutated to %q, want %q", got, "resume-handle-parent")
	}

	nilRCTransferred := orig.ForLiveTransfer(nil)
	if nilRCTransferred.RunConfig() != nil {
		t.Errorf("ForLiveTransfer(nil).RunConfig() = %+v, want nil", nilRCTransferred.RunConfig())
	}
}
