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

package toolinternal_test

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/internal/workflowinternal"
	"google.golang.org/adk/v2/tool"
)

// TestResponseDeferrer_Contract verifies that TaskAgentTool
// implements ResponseDeferrer
func TestResponseDeferrer_Contract(t *testing.T) {
	t.Parallel()

	t.Run("TaskAgentTool implements ResponseDeferrer and returns true", func(t *testing.T) {
		t.Parallel()
		a, err := llmagent.New(llmagent.Config{
			Name: "doer",
			Mode: llmagent.ModeTask,
		})
		if err != nil {
			t.Fatal(err)
		}
		tool, err := workflowinternal.NewTaskAgentTool(a)
		if err != nil {
			t.Fatal(err)
		}
		d, ok := tool.(toolinternal.ResponseDeferrer)
		if !ok {
			t.Fatalf("TaskAgentTool does not implement toolinternal.ResponseDeferrer")
		}
		if !d.DefersResponse() {
			t.Errorf("TaskAgentTool.DefersResponse() = false, want true")
		}
	})

	t.Run("plain non-deferring tool does NOT implement ResponseDeferrer", func(t *testing.T) {
		t.Parallel()
		var tool toolinternal.FunctionTool = &nonDeferringTool{}
		if _, ok := tool.(toolinternal.ResponseDeferrer); ok {
			t.Errorf("nonDeferringTool unexpectedly implements ResponseDeferrer")
		}
	})
}

// nonDeferringTool is a minimal toolinternal.FunctionTool stub used
// only to assert that tools without an explicit DefersResponse method
// are NOT assignable to toolinternal.ResponseDeferrer.
type nonDeferringTool struct{}

func (*nonDeferringTool) Name() string        { return "non_deferring" }
func (*nonDeferringTool) Description() string { return "" }
func (*nonDeferringTool) IsLongRunning() bool { return false }
func (*nonDeferringTool) Declaration() *genai.FunctionDeclaration {
	return &genai.FunctionDeclaration{Name: "non_deferring"}
}

func (*nonDeferringTool) Run(_ agent.Context, _ any) (map[string]any, error) {
	return nil, nil
}

// ModelErrorText promises that a recovered panic becomes the generic message
// however deeply it is wrapped, because an error on its way out of a tool is
// wrapped once per agent and node it passes through.
func TestModelErrorText(t *testing.T) {
	t.Parallel()

	panicErr := toolinternal.NewPanicError("testTool", "secret-user-data-123", []byte("goroutine 28 [running]:\n"))
	wrap := func(err error, depth int) error {
		for range depth {
			err = fmt.Errorf("calling the tool failed: %w", err)
		}
		return err
	}

	for _, tc := range []struct {
		name         string
		err          error
		wantText     string
		wantPanicked bool
	}{
		{name: "unwrapped panic", err: panicErr, wantText: "Invoking `testTool()` failed with an internal error.", wantPanicked: true},
		{name: "panic wrapped once", err: wrap(panicErr, 1), wantText: "Invoking `testTool()` failed with an internal error.", wantPanicked: true},
		{name: "panic wrapped twice", err: wrap(panicErr, 2), wantText: "Invoking `testTool()` failed with an internal error.", wantPanicked: true},
		{name: "panic wrapped five deep", err: wrap(panicErr, 5), wantText: "Invoking `testTool()` failed with an internal error.", wantPanicked: true},
		{
			// The check walks a join tree as well as a wrap chain, which is
			// what distinguishes errors.AsType from unwrapping a fixed number
			// of times. No path into ModelErrorText joins errors today.
			name:         "panic joined with another error",
			err:          errors.Join(errors.New("cleanup failed"), panicErr),
			wantText:     "Invoking `testTool()` failed with an internal error.",
			wantPanicked: true,
		},
		{
			// Returning an error is how a Go tool tells the model what went
			// wrong, so an ordinary error keeps its text at any depth.
			name:     "ordinary error",
			err:      wrap(errors.New("order not found"), 2),
			wantText: "calling the tool failed: calling the tool failed: order not found",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			text, panicked := toolinternal.ModelErrorText("testTool", tc.err)
			if text != tc.wantText {
				t.Errorf("ModelErrorText() text = %q, want %q", text, tc.wantText)
			}
			if panicked != tc.wantPanicked {
				t.Errorf("ModelErrorText() panicked = %t, want %t", panicked, tc.wantPanicked)
			}
		})
	}
}

// Redacted keeps what identifies the panic and drops the panic value and the
// stack, so a redacted panic can travel in an error chain that leaves the
// process and still be recognized as a panic.
func TestPanicErrorRedacted(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name string
		err  *toolinternal.PanicError
		want string
	}{
		{
			name: "tool panic",
			err:  toolinternal.NewPanicError("testTool", "secret-user-data-123", []byte("goroutine 28 [running]:\n")),
			want: `panic in tool "testTool"`,
		},
		{
			name: "callback panic",
			err:  toolinternal.NewCallbackPanicError("BeforeTool", "testTool", "secret-user-data-123", []byte("goroutine 28 [running]:\n")),
			want: `panic in BeforeTool callback of tool "testTool"`,
		},
		{
			// A plugin callback panic is redacted on the way out of the plugin
			// manager, so an empty redacted message here would blank the error
			// Runner.Run yields rather than leak anything.
			name: "plugin panic",
			err:  toolinternal.NewPluginPanicError("panicker", "BeforeRunCallback", "secret-user-data-123", []byte("goroutine 28 [running]:\n")),
			want: `plugin "panicker" panicked in BeforeRunCallback`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			redacted := tc.err.Redacted()
			if got := redacted.Error(); got != tc.want {
				t.Errorf("Redacted().Error() = %q, want %q", got, tc.want)
			}
			if got := redacted.Redacted().Error(); got != tc.want {
				t.Errorf("Redacted().Redacted().Error() = %q, want %q", got, tc.want)
			}
			if !strings.Contains(tc.err.Error(), "secret-user-data-123") {
				t.Errorf("Redacted() changed the original error: %q", tc.err.Error())
			}
			if _, panicked := toolinternal.ModelErrorText("testTool", fmt.Errorf("wrapped: %w", redacted)); !panicked {
				t.Error("ModelErrorText() does not recognize a redacted panic")
			}
		})
	}
}

func TestPanicErrorIsOtherTarget(t *testing.T) {
	t.Parallel()

	err := toolinternal.NewPanicError("testTool", "v", []byte("stack"))
	if errors.Is(err, errors.New("other")) {
		t.Errorf("errors.Is(%q, other error) = true, want false", err)
	}
	var nilErr *toolinternal.PanicError
	if errors.Is(nilErr, tool.ErrPanicked) {
		t.Error("errors.Is(nil *PanicError, tool.ErrPanicked) = true, want false")
	}
}

func TestPanicErrorIsErrPanicked(t *testing.T) {
	t.Parallel()

	stack := []byte("goroutine 28 [running]:\n")
	toolPanic := toolinternal.NewPanicError("testTool", "secret-user-data-123", stack)
	callbackPanic := toolinternal.NewCallbackPanicError("BeforeTool", "testTool", "secret-user-data-123", stack)
	for _, tc := range []struct {
		name string
		err  error
		want bool
	}{
		{name: "tool panic", err: toolPanic, want: true},
		{name: "tool callback panic", err: callbackPanic, want: true},
		{name: "redacted tool panic", err: toolPanic.Redacted(), want: true},
		{name: "redacted tool callback panic", err: callbackPanic.Redacted(), want: true},
		{name: "wrapped tool panic", err: fmt.Errorf("outer: %w", fmt.Errorf("inner: %w", toolPanic)), want: true},
		{name: "joined with another error", err: errors.Join(errors.New("other"), callbackPanic), want: true},
		// A PanicError not made by NewPanicError or NewCallbackPanicError, such
		// as one for a run or model plugin callback, is not a tool panic.
		{name: "panic outside a tool call", err: &toolinternal.PanicError{}, want: false},
		{name: "redacted panic outside a tool call", err: (&toolinternal.PanicError{}).Redacted(), want: false},
		{name: "ordinary tool error", err: errors.New("lookup failed"), want: false},
		{name: "wrapped ordinary tool error", err: fmt.Errorf("tool %q: %w", "testTool", errors.New("lookup failed")), want: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if got := errors.Is(tc.err, tool.ErrPanicked); got != tc.want {
				t.Errorf("errors.Is(%q, tool.ErrPanicked) = %v, want %v", tc.err, got, tc.want)
			}
		})
	}
}
