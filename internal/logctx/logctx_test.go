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

package logctx

import (
	"context"
	"log/slog"
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/internal/testutil/logtest"
)

// keys returns the attribute keys of the one record rec holds, in order.
func keys(t *testing.T, rec *logtest.Recorder) []string {
	t.Helper()
	records := rec.Records()
	if len(records) != 1 {
		t.Fatalf("got %d records, want 1", len(records))
	}
	var keys []string
	for _, a := range records[0].Attrs {
		keys = append(keys, a.Key+"="+a.Value.String())
	}
	return keys
}

func write(ctx context.Context) {
	Logger(ctx).WarnContext(ctx, "probe")
}

func TestStartInvocationAndWithAgent(t *testing.T) {
	inv := Invocation{AppName: "app", InvocationID: "e-1", SessionID: "s-1", AgentName: "root"}
	invKeys := []string{"adk_app_name=app", "adk_invocation_id=e-1", "gen_ai.conversation.id=s-1"}

	for _, tc := range []struct {
		name  string
		build func(ctx context.Context) context.Context
		want  []string
	}{
		{
			name:  "invocation attributes and the root agent",
			build: func(ctx context.Context) context.Context { return StartInvocation(ctx, inv) },
			want:  append(invKeys, "gen_ai.agent.name=root"),
		},
		{
			name: "a branch is recorded when there is one",
			build: func(ctx context.Context) context.Context {
				inv := inv
				inv.Branch = "root.child"
				return StartInvocation(ctx, inv)
			},
			want: append(invKeys, "gen_ai.agent.name=root", "adk_branch=root.child"),
		},
		{
			name: "attributes added before the invocation carry into it",
			build: func(ctx context.Context) context.Context {
				return StartInvocation(With(ctx, "request_id", "r-1"), inv)
			},
			want: append([]string{"request_id=r-1"}, append(invKeys, "gen_ai.agent.name=root")...),
		},
		{
			name: "each agent change replaces the previous agent",
			build: func(ctx context.Context) context.Context {
				ctx = StartInvocation(ctx, inv)
				ctx = WithAgent(ctx, "child", "root.child")
				return WithAgent(ctx, "grandchild", "root.child.grandchild")
			},
			want: append(invKeys, "gen_ai.agent.name=grandchild", "adk_branch=root.child.grandchild"),
		},
		{
			name: "attributes added inside an invocation last until the agent changes",
			build: func(ctx context.Context) context.Context {
				ctx = With(StartInvocation(ctx, inv), "step", 1)
				return WithAgent(ctx, "child", "")
			},
			want: append(invKeys, "gen_ai.agent.name=child"),
		},
		{
			name: "a nested invocation derives from the application logger",
			build: func(ctx context.Context) context.Context {
				outer := WithAgent(StartInvocation(With(ctx, "request_id", "r-1"), inv), "child", "")
				return StartInvocation(outer, Invocation{AppName: "inner", InvocationID: "e-2", SessionID: "s-2", AgentName: "tool_agent"})
			},
			want: []string{"request_id=r-1", "adk_app_name=inner", "adk_invocation_id=e-2", "gen_ai.conversation.id=s-2", "gen_ai.agent.name=tool_agent"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logger, rec := logtest.New(nil)
			write(tc.build(NewContext(t.Context(), logger)))
			if diff := cmp.Diff(tc.want, keys(t, rec)); diff != "" {
				t.Errorf("attributes mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestWithAgentOutsideAnInvocation pins that an invocation context built
// without Run, as in many tests, still gets the agent attributes rather than
// panicking.
func TestWithAgentOutsideAnInvocation(t *testing.T) {
	logger, rec := logtest.New(nil)
	setDefault(t, logger)

	write(WithAgent(t.Context(), "solo", ""))

	if diff := cmp.Diff([]string{"gen_ai.agent.name=solo"}, keys(t, rec)); diff != "" {
		t.Errorf("attributes mismatch (-want +got):\n%s", diff)
	}
}

func TestLoggerFallbackChain(t *testing.T) {
	adkLogger, adkRec := logtest.New(nil)
	globalLogger, globalRec := logtest.New(nil)
	ctxLogger, ctxRec := logtest.New(nil)
	prev := slog.Default() //nolint:forbidigo // the test restores the process default it replaces
	t.Cleanup(func() { slog.SetDefault(prev) })
	slog.SetDefault(globalLogger)

	counts := func() [3]int {
		return [3]int{len(ctxRec.Records()), len(adkRec.Records()), len(globalRec.Records())}
	}
	for _, step := range []struct {
		name string
		do   func()
		// want counts the records of the ctx logger, the ADK default and
		// slog.Default, in that order, after the step.
		want [3]int
	}{
		{"no logger set goes to slog.Default", func() { write(t.Context()) }, [3]int{0, 0, 1}},
		{"the ADK default wins over slog.Default", func() { setDefault(t, adkLogger); write(t.Context()) }, [3]int{0, 1, 1}},
		{"the ctx logger wins over the ADK default", func() { write(NewContext(t.Context(), ctxLogger)) }, [3]int{1, 1, 1}},
		{"SetDefault(nil) restores slog.Default", func() { SetDefault(nil); write(t.Context()) }, [3]int{1, 1, 2}},
	} {
		step.do()
		if got := counts(); got != step.want {
			t.Fatalf("%s: record counts (ctx, ADK default, slog.Default) = %v, want %v", step.name, got, step.want)
		}
	}
}

func TestNewContextNilKeepsContext(t *testing.T) {
	ctx := t.Context()
	if got := NewContext(ctx, nil); got != ctx {
		t.Error("NewContext(ctx, nil) returned a new context, want ctx unchanged")
	}
}

func setDefault(t *testing.T, l *slog.Logger) {
	t.Helper()
	SetDefault(l)
	t.Cleanup(func() { SetDefault(nil) })
}
