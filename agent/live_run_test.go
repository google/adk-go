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
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

type noopLiveSession struct{}

func (noopLiveSession) Send(agent.LiveRequest) error { return nil }
func (noopLiveSession) Close() error                 { return nil }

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

	// AM1.2 & AM1.4: direct LiveAgent.RunLive with nil ctx and with ctx.Agent() == nil.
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

	// AM1.3 & AM1.4: unary custom.Run preserves LiveAgent identity in callbacks and Run.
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

	// AM1.1: direct seqAgent.RunLive checks nil ctx and derives self Agent on ctx.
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
		Agent:   other, // has no SubAgents; without AM1.1, seqLive.RunLive reads other.SubAgents()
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
}
