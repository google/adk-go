// Copyright 2025 Google LLC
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

package agent

import (
	"context"
	"iter"
	"runtime"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

func TestAgentCallbacks(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name         string
		beforeAgent  []BeforeAgentCallback
		afterAgent   []AfterAgentCallback
		wantLLMCalls int
		wantEvents   []*session.Event
	}{
		{
			name: "before agent callback runs, no llm calls",
			beforeAgent: []BeforeAgentCallback{
				func(ctx Context) (*genai.Content, error) {
					return genai.NewContentFromText("hello from before_agent_callback", genai.RoleModel), nil
				},
			},
			wantEvents: []*session.Event{
				{
					Author: "test",
					LLMResponse: model.LLMResponse{
						Content: genai.NewContentFromText("hello from before_agent_callback", genai.RoleModel),
					},
					Actions: session.EventActions{
						StateDelta:    map[string]any{},
						ArtifactDelta: map[string]int64{},
					},
				},
			},
		},
		{
			name: "no callback effect if callbacks return nil",
			beforeAgent: []BeforeAgentCallback{
				func(ctx Context) (*genai.Content, error) {
					return nil, nil
				},
			},
			afterAgent: []AfterAgentCallback{
				func(Context) (*genai.Content, error) {
					return nil, nil
				},
			},
			wantLLMCalls: 1,
			wantEvents: []*session.Event{
				{
					Author: "test",
					LLMResponse: model.LLMResponse{
						Content: genai.NewContentFromText("hello", genai.RoleModel),
					},
				},
			},
		},
		{
			name: "after agent callback create a new event with new content",
			afterAgent: []AfterAgentCallback{
				func(Context) (*genai.Content, error) {
					return genai.NewContentFromText("hello from after_agent_callback", genai.RoleModel), nil
				},
			},
			wantLLMCalls: 1,
			wantEvents: []*session.Event{
				{
					Author: "test",
					LLMResponse: model.LLMResponse{
						Content: genai.NewContentFromText("hello", genai.RoleModel),
					},
				},
				{
					Author: "test",
					LLMResponse: model.LLMResponse{
						Content: genai.NewContentFromText("hello from after_agent_callback", genai.RoleModel),
					},
					Actions: session.EventActions{
						StateDelta:    map[string]any{},
						ArtifactDelta: map[string]int64{},
					},
				},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			custom := &customAgent{}

			testAgent, err := New(Config{
				Name:                 "test",
				BeforeAgentCallbacks: tt.beforeAgent,
				Run:                  custom.Run,
				AfterAgentCallbacks:  tt.afterAgent,
			})
			if err != nil {
				t.Fatalf("failed to create agent: %v", err)
			}

			ctx := &invocationContext{
				Context: t.Context(),
				agent:   testAgent,
				session: &mockSession{sessionID: "test-session"},
			}
			var gotEvents []*session.Event
			for event, err := range testAgent.Run(ctx) {
				if err != nil {
					t.Fatalf("unexpected error from the agent: %v", err)
				}

				gotEvents = append(gotEvents, event)
			}

			if tt.wantLLMCalls != custom.callCounter {
				t.Errorf("unexpected want_llm_calls, got: %v, want: %v", custom.callCounter, tt.wantLLMCalls)
			}

			if len(tt.wantEvents) != len(gotEvents) {
				t.Errorf("unexpected event lengths, got: %v, want: %v", len(gotEvents), len(tt.wantEvents))
			}

			for i, gotEvent := range gotEvents {
				if diff := cmp.Diff(tt.wantEvents[i], gotEvent, cmpopts.IgnoreFields(session.Event{}, "ID", "Timestamp", "InvocationID")); diff != "" {
					t.Errorf("diff in the events: got event[%d]: %v, want: %v, diff: %v", i, gotEvent, tt.wantEvents[i], diff)
				}
			}
		})
	}
}

func TestEndInvocation_EndsBeforeMainCall(t *testing.T) {
	custom := &customAgent{}

	testAgent, err := New(Config{
		Name: "test",
		BeforeAgentCallbacks: []BeforeAgentCallback{
			func(ctx Context) (*genai.Content, error) {
				return nil, nil
			},
		},
		Run: custom.Run,
	})
	if err != nil {
		t.Fatalf("failed to create agent: %v", err)
	}

	ctx := &invocationContext{
		Context:       t.Context(),
		agent:         testAgent,
		endInvocation: true,
		session:       &mockSession{sessionID: "test-session"},
	}
	for _, err := range testAgent.Run(ctx) {
		if err != nil {
			t.Fatalf("unexpected error from the agent: %v", err)
		}
	}

	// Even though beforeAgentCallback returns nil, it still doesn't call llm because
	// endInvocation is true.
	if custom.callCounter != 0 {
		t.Errorf("unexpected want_llm_calls, got: %v, want: %v", custom.callCounter, 0)
	}
}

func TestEndInvocation_EndsAfterMainCall(t *testing.T) {
	custom := &customAgent{endInvocation: true}

	testAgent, err := New(Config{
		Name: "test",
		AfterAgentCallbacks: []AfterAgentCallback{
			func(Context) (*genai.Content, error) {
				return genai.NewContentFromText("hello from after_agent_callback", genai.RoleModel), nil
			},
		},
		Run: custom.Run,
	})
	if err != nil {
		t.Fatalf("failed to create agent: %v", err)
	}

	ctx := &invocationContext{
		Context: t.Context(),
		agent:   testAgent,
		session: &mockSession{sessionID: "test-session"},
	}
	var gotEvents []*session.Event
	for event, err := range testAgent.Run(ctx) {
		if err != nil {
			t.Fatalf("unexpected error from the agent: %v", err)
		}
		gotEvents = append(gotEvents, event)
	}

	if custom.callCounter != 1 {
		t.Errorf("unexpected want_llm_calls, got: %v, want: %v", custom.callCounter, 0)
	}
	// Even though AfterAgentCallbacks is present, it's not returned because EndInvocation is set to true
	wantEvent := &session.Event{
		Author: "test",
		LLMResponse: model.LLMResponse{
			Content: genai.NewContentFromText("hello", genai.RoleModel),
		},
	}
	if len(gotEvents) != 1 {
		t.Errorf("unexpected number of events, got: %v, want: %v", len(gotEvents), 1)
	}
	if diff := cmp.Diff(wantEvent, gotEvents[0], cmpopts.IgnoreFields(session.Event{}, "ID", "Timestamp", "InvocationID"),
		cmpopts.IgnoreFields(session.EventActions{}, "StateDelta")); diff != "" {
		t.Errorf("unexpected event, got: %v, want: %v, diff: %v", gotEvents[0], wantEvent, diff)
	}
}

// TODO: create test util allowing to create custom agents, agent trees for test etc.
type customAgent struct {
	callCounter   int
	endInvocation bool
}

func (a *customAgent) Run(ctx InvocationContext) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		a.callCounter++

		if a.endInvocation {
			ctx.EndInvocation()
		}

		yield(&session.Event{
			LLMResponse: model.LLMResponse{
				Content: genai.NewContentFromText("hello", genai.RoleModel),
			},
		}, nil)
	}
}

type testKey struct{}

func TestWithContext(t *testing.T) {
	baseCtx := t.Context()
	inv := &invocationContext{
		Context:      baseCtx,
		invocationID: "test",
		branch:       "branch",
	}

	key := testKey{}
	val := "val"
	got := inv.WithContext(context.WithValue(baseCtx, key, val))

	if got.Value(key) != val {
		t.Errorf("WithContext() did not update context")
	}
	if diff := cmp.Diff(inv, got, cmp.AllowUnexported(invocationContext{}), cmpopts.IgnoreFields(invocationContext{}, "Context")); diff != "" {
		t.Errorf("WithContext() params mismatch (-want +got):\n%s", diff)
	}
}

type mockSession struct {
	session.Session
	sessionID string
}

func (m *mockSession) ID() string { return m.sessionID }

func TestFindAgent(t *testing.T) {
	t.Parallel()

	noOpRun := func(InvocationContext) iter.Seq2[*session.Event, error] {
		return func(func(*session.Event, error) bool) {}
	}

	createAgent := func(name string, subAgents ...Agent) Agent {
		t.Helper()
		a, err := New(Config{Name: name, Run: noOpRun, SubAgents: subAgents})
		if err != nil {
			t.Fatalf("failed to create agent %s: %v", name, err)
		}
		return a
	}

	// Setup hierarchy:
	// root -> child1
	// root -> child2 -> grandchild
	grandchild := createAgent("grandchild")
	child2 := createAgent("child2", grandchild)
	child1 := createAgent("child1")
	root := createAgent("root", child1, child2)

	tests := []struct {
		name      string
		agentName string
		want      Agent
	}{
		{
			name:      "Find self",
			agentName: "root",
			want:      root,
		},
		{
			name:      "Find direct child1",
			agentName: "child1",
			want:      child1,
		},
		{
			name:      "Find direct child2",
			agentName: "child2",
			want:      child2,
		},
		{
			name:      "Find nested grandchild",
			agentName: "grandchild",
			want:      grandchild,
		},
		{
			name:      "Find non-existent agent",
			agentName: "unknown",
			want:      nil,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := root.FindAgent(tt.agentName)
			if got != tt.want {
				t.Errorf("FindAgent(%q) = %v, want %v", tt.agentName, got, tt.want)
			}
		})
	}
}

func TestRunWithoutRunFunc(t *testing.T) {
	tests := []struct {
		name string
		// beforeContent, when set, is returned by a before-agent callback.
		beforeContent *genai.Content
		wantErr       bool
		wantEvents    int
	}{
		{name: "reports an error instead of panicking", wantErr: true},
		{name: "before-agent content still short-circuits", beforeContent: genai.NewContentFromText("cached", genai.RoleModel), wantEvents: 1},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			afterCalls := 0
			testAgent, err := New(Config{
				Name: "no_run",
				BeforeAgentCallbacks: []BeforeAgentCallback{
					func(Context) (*genai.Content, error) { return tc.beforeContent, nil },
				},
				AfterAgentCallbacks: []AfterAgentCallback{
					func(Context) (*genai.Content, error) {
						afterCalls++
						return nil, nil
					},
				},
			})
			if err != nil {
				t.Fatalf("New() error = %v", err)
			}
			ctx := &invocationContext{
				Context: t.Context(),
				agent:   testAgent,
				session: &mockSession{sessionID: "test-session"},
			}

			var errs []error
			events := 0
			for event, err := range testAgent.Run(ctx) {
				if err != nil {
					errs = append(errs, err)
				}
				if event != nil {
					events++
				}
			}

			if tc.wantErr {
				if len(errs) != 1 || !strings.Contains(errs[0].Error(), `"no_run"`) {
					t.Errorf("Run() errors = %v, want one error naming the agent", errs)
				}
			} else if len(errs) != 0 {
				t.Errorf("Run() errors = %v, want none", errs)
			}
			if events != tc.wantEvents {
				t.Errorf("Run() yielded %d events, want %d", events, tc.wantEvents)
			}
			if afterCalls != 0 {
				t.Errorf("after-agent callbacks ran %d times, want 0", afterCalls)
			}
		})
	}
}

// savingArtifacts embeds a nil Artifacts and implements only Save, which always
// succeeds with version 1.
type savingArtifacts struct{ Artifacts }

func (savingArtifacts) Save(context.Context, string, *genai.Part) (*artifact.SaveResponse, error) {
	return &artifact.SaveResponse{Version: 1}, nil
}

// TestAgentCallbacks_ArtifactOnlyDeltaEmitsEvent guards that a callback which
// saves an artifact and returns nil content still has the save recorded on a
// session event, for both the before-agent and after-agent phases.
func TestAgentCallbacks_ArtifactOnlyDeltaEmitsEvent(t *testing.T) {
	saveOnly := func(ctx Context) (*genai.Content, error) {
		_, err := ctx.Artifacts().Save(ctx, "report.txt", genai.NewPartFromText("x"))
		return nil, err
	}
	tests := []struct {
		name   string
		config Config
	}{
		{name: "before_agent", config: Config{BeforeAgentCallbacks: []BeforeAgentCallback{saveOnly}}},
		{name: "after_agent", config: Config{AfterAgentCallbacks: []AfterAgentCallback{saveOnly}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			custom := &customAgent{}
			tt.config.Name = "test"
			tt.config.Run = custom.Run
			testAgent, err := New(tt.config)
			if err != nil {
				t.Fatalf("failed to create agent: %v", err)
			}
			ctx := &invocationContext{
				Context:   t.Context(),
				agent:     testAgent,
				artifacts: savingArtifacts{},
				session:   &mockSession{sessionID: "test-session"},
			}
			var got []*session.Event
			for event, err := range testAgent.Run(ctx) {
				if err != nil {
					t.Fatalf("unexpected error from the agent: %v", err)
				}
				got = append(got, event)
			}
			var deltas []map[string]int64
			for _, ev := range got {
				if len(ev.Actions.ArtifactDelta) > 0 {
					deltas = append(deltas, ev.Actions.ArtifactDelta)
				}
			}
			want := []map[string]int64{{"report.txt": 1}}
			if diff := cmp.Diff(want, deltas); diff != "" {
				t.Errorf("artifact deltas recorded on events mismatch (-want +got):\n%s", diff)
			}
			if custom.callCounter != 1 {
				t.Errorf("agent Run called %d times, want 1", custom.callCounter)
			}
		})
	}
}

// TestAgentRun_BeforeAgentCallbackStackShape pins the stack contract relied on
// by plugin/agentanalytics's attemptSiteOfTrace: (*agent).Run appears once on
// the stack with runBeforeAgentCallbacks directly above it and at most one
// internal/telemetry wrapper frame below it.
func TestAgentRun_BeforeAgentCallbackStackShape(t *testing.T) {
	t.Parallel()
	var stackTrace string
	testAgent, err := New(Config{
		Name: "stack_check",
		BeforeAgentCallbacks: []BeforeAgentCallback{
			func(Context) (*genai.Content, error) {
				buf := make([]byte, 8<<10)
				n := runtime.Stack(buf, false)
				stackTrace = string(buf[:n])
				return nil, nil
			},
		},
		Run: func(InvocationContext) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) {}
		},
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	ctx := &invocationContext{
		Context: t.Context(),
		agent:   testAgent,
		session: &mockSession{sessionID: "test-session"},
	}
	for _, err := range testAgent.Run(ctx) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
	}

	var frames []string
	_, body, _ := strings.Cut(stackTrace, "\n")
	for line := range strings.SplitSeq(body, "\n") {
		if line == "" || line[0] == '\t' || strings.HasPrefix(line, "created by ") {
			continue
		}
		if paren := strings.LastIndexByte(line, '('); paren > 0 {
			frames = append(frames, line[:paren])
		}
	}

	const (
		agentRunPrefix  = "google.golang.org/adk/v2/agent.(*agent).Run"
		beforeCallbacks = "google.golang.org/adk/v2/agent.runBeforeAgentCallbacks"
		telemetryPrefix = "google.golang.org/adk/v2/internal/telemetry."
	)
	var runIndices []int
	telemetryFrames := 0
	for i, name := range frames {
		if rest, ok := strings.CutPrefix(name, agentRunPrefix); ok && (rest == "" || rest[0] == '.' || rest[0] == '-') {
			runIndices = append(runIndices, i)
		}
		if strings.HasPrefix(name, telemetryPrefix) {
			telemetryFrames++
		}
	}
	if len(runIndices) != 1 {
		t.Fatalf("(*agent).Run frames = %d (indices %v), want 1\nstack:\n%s", len(runIndices), runIndices, stackTrace)
	}
	runIdx := runIndices[0]
	if runIdx == 0 || frames[runIdx-1] != beforeCallbacks {
		t.Fatalf("frame above (*agent).Run = %q, want %q\nstack:\n%s", frames[max(0, runIdx-1)], beforeCallbacks, stackTrace)
	}
	if telemetryFrames > 1 {
		t.Fatalf("internal/telemetry frames = %d, want <= 1\nstack:\n%s", telemetryFrames, stackTrace)
	}
}
