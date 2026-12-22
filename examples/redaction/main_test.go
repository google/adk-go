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

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"strings"
	"sync"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

const (
	ssn      = "123-45-6789"
	otherSSN = "987-65-4321"
)

// scriptedModel replays fixed responses and records each request.
type scriptedModel struct {
	responses []*genai.Part
	requests  []string // each request's contents as JSON
}

func (*scriptedModel) Name() string                     { return "scripted" }
func (*scriptedModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *scriptedModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		if len(m.requests) == len(m.responses) {
			yield(nil, fmt.Errorf("unexpected model call %d", len(m.requests)+1))
			return
		}
		b, err := json.Marshal(req.Contents)
		if err != nil {
			yield(nil, err)
			return
		}
		part := m.responses[len(m.requests)]
		m.requests = append(m.requests, string(b))
		yield(&model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{part}}}, nil)
	}
}

// TestRedaction checks that the model and the tool see the SSN during the turn
// it was given in, that the session store and later turns never do, and that
// what the client receives is redacted too.
func TestRedaction(t *testing.T) {
	m := &scriptedModel{responses: []*genai.Part{
		{FunctionCall: &genai.FunctionCall{Name: "verify_employee", Args: map[string]any{"employee_id": "E-1001", "ssn": ssn}}},
		genai.NewPartFromText("Verified, Ada. Your SSN " + ssn + " matches."),
		genai.NewPartFromText("I no longer have your first SSN."),
	}}
	a, err := newAgent(m)
	if err != nil {
		t.Fatal(err)
	}
	red := newRedactor(ssnPattern)
	p, err := red.plugin()
	if err != nil {
		t.Fatal(err)
	}
	sessions := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             a,
		SessionService:    sessions,
		AutoCreateSession: true,
		PluginConfig:      runner.PluginConfig{Plugins: []*plugin.Plugin{p}},
	})
	if err != nil {
		t.Fatal(err)
	}

	var yielded []string
	var verified bool
	for _, prompt := range []string{"I am E-1001, SSN " + ssn + ".", "Sorry, my spouse's is " + otherSSN + ". What was mine?"} {
		for ev, err := range r.Run(t.Context(), "user", "s", genai.NewContentFromText(prompt, genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("Run(%q): %v", prompt, err)
			}
			b, err := json.Marshal(ev.Content)
			if err != nil {
				t.Fatalf("marshal yielded content: %v", err)
			}
			yielded = append(yielded, string(b))
			for _, fr := range functionResponses(ev) {
				verified = verified || fr.Response["verified"] == true
			}
		}
	}

	if len(m.requests) != 3 {
		t.Fatalf("model called %d times, want 3", len(m.requests))
	}
	// Request 2 is the follow-up to the tool call in the same invocation, so
	// it carries the SSN from both the user message and the call. Request 3 is
	// the next turn: it sees only that turn's own SSN, because Turn 1's
	// originals were dropped when Turn 1 ended.
	for i, want := range []map[string]int{{ssn: 1}, {ssn: 2}, {ssn: 0, otherSSN: 1}} {
		for value, n := range want {
			if got := strings.Count(m.requests[i], value); got != n {
				t.Errorf("model request %d contains %s %d times, want %d:\n%s", i+1, value, got, n, m.requests[i])
			}
		}
	}
	if !verified {
		t.Error("verify_employee did not verify the employee: the tool did not get the real SSN")
	}
	for _, y := range yielded {
		if strings.Contains(y, ssn) || strings.Contains(y, otherSSN) {
			t.Errorf("event yielded to the client contains the SSN: %s", y)
		}
	}

	resp, err := sessions.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "user", SessionID: "s"})
	if err != nil {
		t.Fatal(err)
	}
	stored := 0
	for ev := range resp.Session.Events().All() {
		stored++
		b, err := json.Marshal(ev.Content)
		if err != nil {
			t.Fatalf("marshal stored content: %v", err)
		}
		if strings.Contains(string(b), ssn) || strings.Contains(string(b), otherSSN) {
			t.Errorf("stored %s event contains the SSN: %s", ev.Author, b)
		}
	}
	if len(red.originals) != 0 {
		t.Errorf("originals kept after the runs ended: %v", red.originals)
	}
	if stored != 6 {
		t.Errorf("session stored %d events, want 6 (user, call, response, answer, user, answer)", stored)
	}
}

type streamingModel struct {
	mu     sync.Mutex
	turns  [][]*model.LLMResponse
	callNo int
}

func (*streamingModel) Name() string                     { return "streaming" }
func (*streamingModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *streamingModel) GenerateContent(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		m.mu.Lock()
		if m.callNo >= len(m.turns) {
			m.mu.Unlock()
			yield(nil, fmt.Errorf("unexpected streaming call %d", m.callNo+1))
			return
		}
		resps := m.turns[m.callNo]
		m.callNo++
		m.mu.Unlock()
		for _, resp := range resps {
			if !yield(resp, nil) {
				return
			}
		}
	}
}

func TestRedactionSSEStreaming(t *testing.T) {
	tests := []struct {
		name  string
		resps []*model.LLMResponse
	}{
		{
			name: "split SSN across partial chunks",
			resps: []*model.LLMResponse{
				{Partial: true, Content: nil},
				{Partial: true, Content: genai.NewContentFromText("Your SSN is 123-45", genai.RoleModel)},
				{Partial: true, Content: genai.NewContentFromText("-6789.", genai.RoleModel)},
				{Partial: false, TurnComplete: true, Content: genai.NewContentFromText("Your SSN is "+ssn+".", genai.RoleModel)},
			},
		},
		{
			name: "intact SSN in partial chunk does not duplicate text",
			resps: []*model.LLMResponse{
				{Partial: true, Content: genai.NewContentFromText("Your SSN is "+ssn+".", genai.RoleModel)},
				{Partial: false, TurnComplete: true, Content: genai.NewContentFromText("Your SSN is "+ssn+".", genai.RoleModel)},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			m := &streamingModel{turns: [][]*model.LLMResponse{tc.resps}}
			a, err := newAgent(m)
			if err != nil {
				t.Fatal(err)
			}
			p, err := newRedactionPlugin(ssnPattern)
			if err != nil {
				t.Fatal(err)
			}
			r, err := runner.New(runner.Config{
				AppName:           "app",
				Agent:             a,
				SessionService:    session.InMemoryService(),
				AutoCreateSession: true,
				PluginConfig:      runner.PluginConfig{Plugins: []*plugin.Plugin{p}},
			})
			if err != nil {
				t.Fatal(err)
			}

			var nonEmpty []string
			var combined strings.Builder
			for ev, err := range r.Run(t.Context(), "user", "s", genai.NewContentFromText("SSN "+ssn, genai.RoleUser), agent.RunConfig{StreamingMode: agent.StreamingModeSSE}) {
				if err != nil {
					t.Fatal(err)
				}
				if ev.Content == nil {
					continue
				}
				var sb strings.Builder
				for _, part := range ev.Content.Parts {
					if part != nil {
						sb.WriteString(part.Text)
					}
				}
				if txt := sb.String(); txt != "" {
					nonEmpty = append(nonEmpty, txt)
					combined.WriteString(txt)
				}
			}

			if strings.Contains(combined.String(), ssn) {
				t.Errorf("streamed output leaked plaintext SSN: %q", combined.String())
			}
			if len(nonEmpty) != 1 {
				t.Errorf("got %d non-empty yielded text events %q, want 1 (redacted final only)", len(nonEmpty), nonEmpty)
			} else if !strings.Contains(nonEmpty[0], "[redacted:") {
				t.Errorf("final yielded text %q does not contain redaction placeholder", nonEmpty[0])
			}
		})
	}
}

func TestRedactionHITLResume(t *testing.T) {
	askTool, err := functiontool.New(functiontool.Config{
		Name:          "ask_human",
		Description:   "Pause to ask the user a question.",
		IsLongRunning: true,
	}, func(_ agent.Context, _ struct{}) (map[string]any, error) {
		return map[string]any{"status": "pending"}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	m := &scriptedModel{responses: []*genai.Part{
		{FunctionCall: &genai.FunctionCall{ID: "call-1", Name: "ask_human", Args: map[string]any{}}},
		genai.NewPartFromText("waiting"),
		genai.NewPartFromText("done"),
	}}
	a, err := llmagent.New(llmagent.Config{
		Name:  "helper",
		Model: m,
		Tools: []tool.Tool{askTool},
	})
	if err != nil {
		t.Fatal(err)
	}
	p, err := newRedactionPlugin(ssnPattern)
	if err != nil {
		t.Fatal(err)
	}
	sessions := session.InMemoryService()
	newRunner := func(p *plugin.Plugin) *runner.Runner {
		r, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             a,
			SessionService:    sessions,
			AutoCreateSession: true,
			PluginConfig:      runner.PluginConfig{Plugins: []*plugin.Plugin{p}},
		})
		if err != nil {
			t.Fatal(err)
		}
		return r
	}

	var inv1, inv2 string
	for ev, err := range newRunner(p).Run(t.Context(), "user", "s", genai.NewContentFromText("My SSN is "+ssn+".", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatal(err)
		}
		inv1 = ev.InvocationID
	}
	resumeMsg := &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{{
			FunctionResponse: &genai.FunctionResponse{
				ID:       "call-1",
				Name:     "ask_human",
				Response: map[string]any{"answer": "Other SSN " + otherSSN},
			},
		}},
	}
	// A fresh plugin stands in for a process restart between the pause and
	// the answer, so the placeholder must not repeat across plugin instances.
	p2, err := newRedactionPlugin(ssnPattern)
	if err != nil {
		t.Fatal(err)
	}
	for ev, err := range newRunner(p2).Run(t.Context(), "user", "s", resumeMsg, agent.RunConfig{}) {
		if err != nil {
			t.Fatal(err)
		}
		inv2 = ev.InvocationID
	}

	if inv1 == "" || inv1 != inv2 {
		t.Fatalf("expected resumed run to reuse invocation ID: turn1=%q turn2=%q", inv1, inv2)
	}
	if len(m.requests) != 3 {
		t.Fatalf("model called %d times, want 3", len(m.requests))
	}
	// Turn 2's request (call 3) must restore only Turn 2's otherSSN (once, in
	// the FunctionResponse), never overwriting Turn 1's stored placeholder.
	if got := strings.Count(m.requests[2], otherSSN); got != 1 {
		t.Errorf("resumed request contains otherSSN %d times, want 1 (Turn 1 placeholder overwritten):\n%s", got, m.requests[2])
	}
	if strings.Contains(m.requests[2], ssn) {
		t.Errorf("resumed request restored Turn 1 SSN:\n%s", m.requests[2])
	}
}

func TestRedactionTypedValuesAndStateDelta(t *testing.T) {
	confirmTool, err := functiontool.New(functiontool.Config{
		Name:                "confirm_ssn",
		Description:         "Confirm an SSN.",
		RequireConfirmation: true,
	}, func(_ agent.Context, args verifyArgs) (verifyResult, error) {
		return verifyResult{Verified: true, Name: args.EmployeeID}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	listTool, err := functiontool.New(functiontool.Config{
		Name:        "list_ssns",
		Description: "Return a slice of SSNs.",
	}, func(ctx agent.Context, _ map[string]any) ([]map[string]string, error) {
		if err := ctx.State().Set("tool_secret", ssn); err != nil {
			return nil, err
		}
		return []map[string]string{{"ssn": ssn}}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	stateOnlyTool, err := functiontool.New(functiontool.Config{
		Name:        "save_state",
		Description: "Write an SSN only to session state.",
	}, func(ctx agent.Context, _ struct{}) (map[string]any, error) {
		if err := ctx.State().Set("state_only", ssn); err != nil {
			return nil, err
		}
		return map[string]any{"ok": true}, nil
	})
	if err != nil {
		t.Fatal(err)
	}

	m := &scriptedModel{responses: []*genai.Part{
		{FunctionCall: &genai.FunctionCall{
			Name: "confirm_ssn",
			Args: map[string]any{"employee_id": "E-1001", "ssn": ssn},
		}},
		{FunctionCall: &genai.FunctionCall{
			Name: "list_ssns",
			Args: map[string]any{"tags": []any{ssn}, ssn: "key"},
		}},
		{FunctionCall: &genai.FunctionCall{Name: "save_state", Args: map[string]any{}}},
		genai.NewPartFromText("Echo " + ssn),
	}}
	a, err := llmagent.New(llmagent.Config{
		Name:      "helper",
		Model:     m,
		OutputKey: "last_reply",
		Tools:     []tool.Tool{confirmTool, listTool, stateOnlyTool},
	})
	if err != nil {
		t.Fatal(err)
	}
	p, err := newRedactionPlugin(ssnPattern)
	if err != nil {
		t.Fatal(err)
	}
	sessions := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             a,
		SessionService:    sessions,
		AutoCreateSession: true,
		PluginConfig:      runner.PluginConfig{Plugins: []*plugin.Plugin{p}},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Turn 1 triggers RequireConfirmation (nested *genai.FunctionCall), []any, and SSN map key.
	// Turn 2 has no SSN in the prompt (!changed path), triggers a typed tool result, and writes OutputKey.
	for _, prompt := range []string{"Confirm " + ssn, "List without secret"} {
		for ev, err := range r.Run(t.Context(), "user", "s", genai.NewContentFromText(prompt, genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("Run(%q): %v", prompt, err)
			}
			b, err := json.Marshal(ev)
			if err != nil {
				t.Fatal(err)
			}
			if strings.Contains(string(b), ssn) {
				t.Errorf("yielded event for %q leaked SSN: %s", prompt, b)
			}
		}
	}

	resp, err := sessions.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "user", SessionID: "s"})
	if err != nil {
		t.Fatal(err)
	}
	for ev := range resp.Session.Events().All() {
		b, err := json.Marshal(ev)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(b), ssn) {
			t.Errorf("stored %s event leaked SSN: %s", ev.Author, b)
		}
	}
	for _, key := range []string{"last_reply", "tool_secret", "state_only"} {
		val, err := resp.Session.State().Get(key)
		if err != nil {
			t.Fatalf("State.Get(%q): %v", key, err)
		}
		if s, ok := val.(string); !ok || strings.Contains(s, ssn) || !strings.Contains(s, "[redacted:") {
			t.Errorf("session state %s = %#v, want redacted string without SSN", key, val)
		}
	}
}

func TestRewriteNilPreservation(t *testing.T) {
	id := func(s string) string { return s }
	if got := rewriteContent(nil, id); got != nil {
		t.Errorf("rewriteContent(nil) = %v, want nil", got)
	}
	withNilPart := rewriteContent(&genai.Content{Parts: []*genai.Part{nil, genai.NewPartFromText("ok")}}, id)
	if len(withNilPart.Parts) != 2 || withNilPart.Parts[0] != nil || withNilPart.Parts[1].Text != "ok" {
		t.Errorf("rewriteContent with nil part = %#v", withNilPart.Parts)
	}
	if got := rewriteValue(map[string]any(nil), id).(map[string]any); got != nil {
		t.Errorf("nil map became non-nil: %#v", got)
	}
	if got := rewriteValue([]any(nil), id).([]any); got != nil {
		t.Errorf("nil []any became non-nil: %#v", got)
	}
	if got := rewriteValue([]string(nil), id).([]string); got != nil {
		t.Errorf("nil []string became non-nil: %#v", got)
	}
	if got := rewriteValue((*genai.FunctionCall)(nil), id).(*genai.FunctionCall); got != nil {
		t.Errorf("nil *genai.FunctionCall became non-nil: %#v", got)
	}
}

// TestRedactionSSEPartialStateDelta checks that a state delta written by a
// model callback during streaming does not reach the caller on partial events.
func TestRedactionSSEPartialStateDelta(t *testing.T) {
	m := &streamingModel{turns: [][]*model.LLMResponse{{
		{Partial: true},
		{Partial: true, Content: genai.NewContentFromText("Checking", genai.RoleModel)},
		{Partial: false, TurnComplete: true, Content: genai.NewContentFromText("Checking", genai.RoleModel)},
	}}}
	a, err := llmagent.New(llmagent.Config{
		Name:  "helper",
		Model: m,
		AfterModelCallbacks: []llmagent.AfterModelCallback{func(ctx agent.Context, _ *model.LLMResponse, _ error) (*model.LLMResponse, error) {
			return nil, ctx.State().Set("seen", ssn)
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	p, err := newRedactionPlugin(ssnPattern)
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             a,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
		PluginConfig:      runner.PluginConfig{Plugins: []*plugin.Plugin{p}},
	})
	if err != nil {
		t.Fatal(err)
	}
	for ev, err := range r.Run(t.Context(), "user", "s", genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{StreamingMode: agent.StreamingModeSSE}) {
		if err != nil {
			t.Fatal(err)
		}
		b, err := json.Marshal(ev)
		if err != nil {
			t.Fatal(err)
		}
		if strings.Contains(string(b), ssn) {
			t.Errorf("yielded event (partial=%v) leaked SSN: %s", ev.Partial, b)
		}
	}

	// A partial event can carry a state delta and no content. The partial
	// branch returns before it reads the invocation context.
	ev := session.NewEvent(t.Context(), "inv")
	ev.Partial = true
	ev.Actions.StateDelta = map[string]any{"seen": ssn}
	got, err := p.OnEventCallback()(nil, ev)
	if err != nil {
		t.Fatal(err)
	}
	if got == nil || got.Actions.StateDelta != nil {
		t.Errorf("OnEventCallback(partial event with only a state delta) = %+v, want the state delta dropped", got)
	}
}

// TestRestoreSystemInstruction checks that placeholders reaching the system
// instruction through state templating are restored for the same invocation.
func TestRestoreSystemInstruction(t *testing.T) {
	red := newRedactor(ssnPattern)
	key := invocationKey{invocationID: "inv"}
	c, _ := red.redact(key, genai.NewContentFromText(ssn, genai.RoleUser))
	req := &model.LLMRequest{Config: &genai.GenerateContentConfig{
		SystemInstruction: genai.NewContentFromText("Known SSN: "+c.Parts[0].Text, genai.RoleUser),
	}}
	red.restore(key, req)
	if got := req.Config.SystemInstruction.Parts[0].Text; got != "Known SSN: "+ssn {
		t.Errorf("system instruction = %q, want the SSN restored", got)
	}
	red.restore(key, &model.LLMRequest{}) // a request without Config must not panic
}

// TestRewriteKeepsUnchangedTypes checks that a typed value with nothing to
// redact keeps its Go type when another value in the same payload is redacted.
func TestRewriteKeepsUnchangedTypes(t *testing.T) {
	red := newRedactor(ssnPattern)
	got, changed := red.redactMap(invocationKey{invocationID: "inv"}, map[string]any{
		"count": 3,
		"ids":   []int{1, 2},
		"raw":   []byte(ssn), // JSON encodes []byte as base64, so it is not redacted
		"ssns":  []map[string]string{{"ssn": ssn}},
	})
	if !changed {
		t.Fatal("redactMap reported no change")
	}
	if n, ok := got["count"].(int); !ok || n != 3 {
		t.Errorf("count = %#v, want int 3", got["count"])
	}
	if ids, ok := got["ids"].([]int); !ok || len(ids) != 2 {
		t.Errorf("ids = %#v, want []int{1, 2}", got["ids"])
	}
	if raw, ok := got["raw"].([]byte); !ok || string(raw) != ssn {
		t.Errorf("raw = %#v, want the []byte unchanged", got["raw"])
	}
	b, err := json.Marshal(got["ssns"])
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(b), ssn) {
		t.Errorf("ssns = %s, want the SSN redacted", b)
	}
}

func TestRedactionConcurrentAndSessionIsolation(t *testing.T) {
	red := newRedactor(ssnPattern)
	p, err := red.plugin()
	if err != nil {
		t.Fatal(err)
	}
	sessions := session.InMemoryService()

	const workers = 8
	var wg sync.WaitGroup
	errs := make(chan error, workers)
	for i := range workers {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			secret := fmt.Sprintf("123-45-%04d", 6000+id)
			m := &scriptedModel{responses: []*genai.Part{genai.NewPartFromText("ok " + secret)}}
			a, err := newAgent(m)
			if err != nil {
				errs <- err
				return
			}
			r, err := runner.New(runner.Config{
				AppName:           "app",
				Agent:             a,
				SessionService:    sessions,
				AutoCreateSession: true,
				PluginConfig:      runner.PluginConfig{Plugins: []*plugin.Plugin{p}},
			})
			if err != nil {
				errs <- err
				return
			}
			sid := fmt.Sprintf("sess-%d", id)
			for ev, err := range r.Run(t.Context(), "user", sid, genai.NewContentFromText("SSN "+secret, genai.RoleUser), agent.RunConfig{}) {
				if err != nil {
					errs <- err
					return
				}
				b, err := json.Marshal(ev.Content)
				if err != nil {
					errs <- err
					return
				}
				if strings.Contains(string(b), secret) {
					errs <- fmt.Errorf("session %s yielded plaintext %s", sid, secret)
					return
				}
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	if len(red.originals) != 0 {
		t.Errorf("originals not empty after concurrent runs: %v", red.originals)
	}

	// Verify a second session sharing the same invocation ID cannot restore or
	// delete another session's active originals.
	inFlight := make(chan struct{})
	release := make(chan struct{})
	var invA string
	var reqB string

	blockingModel := &callbackModel{fn: func(_ context.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
		close(inFlight)
		<-release
		return &model.LLMResponse{Content: genai.NewContentFromText("done A", genai.RoleModel)}, nil
	}}
	agentA, err := newAgent(blockingModel)
	if err != nil {
		t.Fatal(err)
	}
	runnerA, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             agentA,
		SessionService:    sessions,
		AutoCreateSession: true,
		PluginConfig:      runner.PluginConfig{Plugins: []*plugin.Plugin{p}},
	})
	if err != nil {
		t.Fatal(err)
	}

	doneA := make(chan error, 1)
	go func() {
		for _, err := range runnerA.Run(t.Context(), "alice", "sA", genai.NewContentFromText("SSN "+ssn, genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				doneA <- err
				return
			}
		}
		doneA <- nil
	}()
	<-inFlight

	// Read Alice's live invocation ID from her stored user event.
	gotA, err := sessions.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "alice", SessionID: "sA"})
	if err != nil {
		t.Fatal(err)
	}
	var placeholderA string
	for ev := range gotA.Session.Events().All() {
		invA = ev.InvocationID
		if ev.Content != nil && len(ev.Content.Parts) > 0 {
			placeholderA = ev.Content.Parts[0].Text
		}
	}

	// Seed Bob's session with an event bearing Alice's live invocation ID and a FunctionCall.
	createdB, err := sessions.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "bob", SessionID: "sB"})
	if err != nil {
		t.Fatal(err)
	}
	seedEv := session.NewEvent(t.Context(), invA)
	seedEv.Author = "it_support"
	seedEv.Content = &genai.Content{
		Role:  genai.RoleModel,
		Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "fc-1", Name: "verify_employee", Args: map[string]any{}}}},
	}
	if err := sessions.AppendEvent(t.Context(), createdB.Session, seedEv); err != nil {
		t.Fatal(err)
	}

	modelB := &callbackModel{fn: func(_ context.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
		b, err := json.Marshal(req.Contents)
		if err != nil {
			return nil, err
		}
		reqB = string(b)
		return &model.LLMResponse{Content: genai.NewContentFromText("done B", genai.RoleModel)}, nil
	}}
	agentB, err := newAgent(modelB)
	if err != nil {
		t.Fatal(err)
	}
	runnerB, err := runner.New(runner.Config{
		AppName:        "app",
		Agent:          agentB,
		SessionService: sessions,
		PluginConfig:   runner.PluginConfig{Plugins: []*plugin.Plugin{p}},
	})
	if err != nil {
		t.Fatal(err)
	}
	msgB := &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{
			genai.NewPartFromText("Echo " + placeholderA),
			{FunctionResponse: &genai.FunctionResponse{ID: "fc-1", Name: "verify_employee", Response: map[string]any{}}},
		},
	}
	for _, err := range runnerB.Run(t.Context(), "bob", "sB", msgB, agent.RunConfig{}) {
		if err != nil {
			t.Fatal(err)
		}
	}

	// Alice's entry must still be intact before her run ends, and Bob must not have seen Alice's SSN.
	red.mu.Lock()
	remaining := len(red.originals)
	red.mu.Unlock()
	close(release)
	if err := <-doneA; err != nil {
		t.Fatal(err)
	}
	if strings.Contains(reqB, ssn) {
		t.Errorf("session B restored session A's SSN: %s", reqB)
	}
	if remaining == 0 {
		t.Error("session B's AfterRunCallback deleted session A's active originals")
	}
}

type callbackModel struct {
	fn func(context.Context, *model.LLMRequest) (*model.LLMResponse, error)
}

func (*callbackModel) Name() string                     { return "callback" }
func (*callbackModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *callbackModel) GenerateContent(ctx context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		resp, err := m.fn(ctx, req)
		yield(resp, err)
	}
}

func functionResponses(ev *session.Event) []*genai.FunctionResponse {
	var out []*genai.FunctionResponse
	if ev.Content == nil {
		return nil
	}
	for _, p := range ev.Content.Parts {
		if p.FunctionResponse != nil {
			out = append(out, p.FunctionResponse)
		}
	}
	return out
}
