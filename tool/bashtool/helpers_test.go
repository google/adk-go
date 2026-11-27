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

package bashtool_test

import (
	"context"
	"testing"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/bashtool"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

// ctxFunctionCallID is the function call id of every context newCtx builds.
const ctxFunctionCallID = "call-1"

// runnable is the method set of the tool New returns that the tests call.
type runnable interface {
	tool.Tool
	Run(ctx agent.Context, args any) (map[string]any, error)
}

// newCtx returns an agent.Context for one Run call. confirmation is the
// state the context reports: nil (not asked yet), or a pointer to a
// ToolConfirmation with Confirmed false (rejected) or true (approved).
// The context has a non-empty function call id, so RequestConfirmation works.
func newCtx(t *testing.T, confirmation *toolconfirmation.ToolConfirmation) agent.Context {
	t.Helper()
	return newCtxWithContext(t, t.Context(), confirmation)
}

// newCtxWithContext is newCtx on a caller-supplied context.Context (cancellation tests).
func newCtxWithContext(t *testing.T, base context.Context, confirmation *toolconfirmation.ToolConfirmation) agent.Context {
	t.Helper()
	invCtx := icontext.NewInvocationContext(base, icontext.InvocationContextParams{})
	return agent.NewToolContext(invCtx, ctxFunctionCallID, &session.EventActions{}, confirmation)
}

// approved is newCtx(t, &toolconfirmation.ToolConfirmation{Confirmed: true}).
func approved(t *testing.T) agent.Context {
	t.Helper()
	return newCtx(t, &toolconfirmation.ToolConfirmation{Confirmed: true})
}

// mustNew calls bashtool.New and fails the test on error. The returned
// value implements Run(agent.Context, any) (map[string]any, error).
func mustNew(t *testing.T, cfg bashtool.Config) runnable {
	t.Helper()
	tl, err := bashtool.New(cfg)
	if err != nil {
		t.Fatalf("bashtool.New() error = %v", err)
	}
	r, ok := tl.(runnable)
	if !ok {
		t.Fatalf("bashtool.New() returned %T, which has no Run method", tl)
	}
	return r
}

// runCmd is tl.Run(ctx, map[string]any{"command": command}) with the error checked to be nil.
func runCmd(t *testing.T, tl runnable, ctx agent.Context, command string) map[string]any {
	t.Helper()
	got, err := tl.Run(ctx, map[string]any{"command": command})
	if err != nil {
		t.Fatalf("Run(%q) error = %v", command, err)
	}
	return got
}
