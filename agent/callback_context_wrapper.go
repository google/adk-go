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

package agent

import (
	"context"
	"fmt"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/adkcontext"
	"google.golang.org/adk/v2/internal/adklog"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

// callbackContextWrapper is used to emit log entries for unexpected calls - those
// related to tool-context methods when an agent.Context is used as a callback context.
type callbackContextWrapper struct {
	adkcontext.Marker
	context Context
}

// WithDelta implements [Context].
func (c *callbackContextWrapper) WithDelta(d *CommonContextDelta) Context {
	return c.context.WithDelta(d)
}

// WithICDelta implements [Context].
func (c *callbackContextWrapper) WithICDelta(d *InvocationContextDelta) InvocationContext {
	return c.context.WithICDelta(d)
}

// WithAgentCancel implements [Context].
func (c *callbackContextWrapper) WithAgentCancel() (Context, context.CancelFunc) {
	return c.context.WithAgentCancel()
}

// WithAgentTimeout implements [Context].
func (c *callbackContextWrapper) WithAgentTimeout(timeout time.Duration) (Context, context.CancelFunc) {
	// Honor the Context contract: shallow-copy with timeout on the underlying context.
	return c.context.WithAgentTimeout(timeout)
}

// InvocationContext implements [Context].
func (c *callbackContextWrapper) InvocationContext() InvocationContext {
	c.unsupported("InvocationContext")
	return nil
}

// SubScheduler implements [Context].
func (c *callbackContextWrapper) SubScheduler() DynamicSubScheduler {
	c.unsupported("SubScheduler")
	return nil
}

// Agent implements [Context].
func (c *callbackContextWrapper) Agent() Agent {
	c.unsupported("Agent")
	return nil
}

// EndInvocation implements [Context].
func (c *callbackContextWrapper) EndInvocation() {
	c.unsupported("EndInvocation")
}

// Ended implements [Context].
func (c *callbackContextWrapper) Ended() bool {
	c.unsupported("Ended")
	return false
}

// IsolationScope implements [Context].
func (c *callbackContextWrapper) IsolationScope() string {
	c.unsupported("IsolationScope")
	return ""
}

// Memory implements [Context].
func (c *callbackContextWrapper) Memory() Memory {
	c.unsupported("Memory")
	return nil
}

// Path implements [Context].
func (c *callbackContextWrapper) Path() string {
	c.unsupported("Path")
	return ""
}

// ResumedInput implements [Context].
func (c *callbackContextWrapper) ResumedInput(interruptID string) (any, bool) {
	c.unsupported("ResumedInput")
	return nil, false
}

// RunConfig implements [Context].
func (c *callbackContextWrapper) RunConfig() *RunConfig {
	c.unsupported("RunConfig")
	return nil
}

// RunID implements [Context].
func (c *callbackContextWrapper) RunID() string {
	c.unsupported("RunID")
	return ""
}

// Session implements [Context].
func (c *callbackContextWrapper) Session() session.Session {
	c.unsupported("Session")
	return nil
}

// WithBranch implements [Context].
func (c *callbackContextWrapper) WithBranch(branch string) Context {
	c.unsupported("WithBranch")
	return nil
}

// WithContext implements [Context].
func (c *callbackContextWrapper) WithContext(ctx context.Context) InvocationContext {
	c.unsupported("WithContext")
	return nil
}

// WithAgentContext implements [Context].
func (c *callbackContextWrapper) WithAgentContext(ctx context.Context) Context {
	c.unsupported("WithAgentContext")
	return nil
}

// Tool-context methods: emit logs and return empty data

// Actions implements [Context].
func (c *callbackContextWrapper) Actions() *session.EventActions {
	// return nil, Actions() do not make any sense for a callback context
	c.unsupported("Actions")
	return nil
}

// FunctionCallID implements [Context].
func (c *callbackContextWrapper) FunctionCallID() string {
	// return "", FunctionCallID() do not make any sense for a callback context
	c.unsupported("FunctionCallID")
	return ""
}

// RequestConfirmation implements [Context].
func (c *callbackContextWrapper) RequestConfirmation(hint string, payload any) error {
	//  RequestConfirmation() does not make any sense for a callback context
	c.unsupported("RequestConfirmation")
	return fmt.Errorf("RequestConfirmation() is not supported for callback context")
}

// SearchMemory implements [Context].
func (c *callbackContextWrapper) SearchMemory(ctx context.Context, query string) (*memory.SearchResponse, error) {
	//  SearchMemory() does not make any sense for a callback context
	c.unsupported("SearchMemory")
	return nil, fmt.Errorf("SearchMemory() is not supported for callback context")
}

// ToolConfirmation implements [Context].
func (c *callbackContextWrapper) ToolConfirmation() *toolconfirmation.ToolConfirmation {
	// ToolConfirmation() does not make any sense for a callback context
	c.unsupported("ToolConfirmation")
	return nil
}

func (c *callbackContextWrapper) OutputForAncestors() []string {
	c.unsupported("OutputForAncestors")
	return nil
}

// Non-tool-context methods - call embedded context.

// AgentName implements [Context].
func (c *callbackContextWrapper) AgentName() string {
	return c.context.AgentName()
}

// AppName implements [Context].
func (c *callbackContextWrapper) AppName() string {
	return c.context.AppName()
}

// Artifacts implements [Context].
func (c *callbackContextWrapper) Artifacts() Artifacts {
	return c.context.Artifacts()
}

// Branch implements [Context].
func (c *callbackContextWrapper) Branch() string {
	return c.context.Branch()
}

// Deadline implements [Context].
func (c *callbackContextWrapper) Deadline() (deadline time.Time, ok bool) {
	return c.context.Deadline()
}

// Done implements [Context].
func (c *callbackContextWrapper) Done() <-chan struct{} {
	return c.context.Done()
}

// Err implements [Context].
func (c *callbackContextWrapper) Err() error {
	return c.context.Err()
}

// InvocationID implements [Context].
func (c *callbackContextWrapper) InvocationID() string {
	return c.context.InvocationID()
}

// ReadonlyState implements [Context].
func (c *callbackContextWrapper) ReadonlyState() session.ReadonlyState {
	return c.context.ReadonlyState()
}

// SessionID implements [Context].
func (c *callbackContextWrapper) SessionID() string {
	return c.context.SessionID()
}

// State implements [Context].
func (c *callbackContextWrapper) State() session.State {
	return c.context.State()
}

// UserContent implements [Context].
func (c *callbackContextWrapper) UserContent() *genai.Content {
	return c.context.UserContent()
}

// UserID implements [Context].
func (c *callbackContextWrapper) UserID() string {
	return c.context.UserID()
}

// Value implements [Context].
func (c *callbackContextWrapper) Value(key any) any {
	// Fails closed rather than dereferencing: this is reached from
	// http.RoundTripper on the caller's goroutine, where net/http does not
	// recover, and a hand-built wrapper can hold neither.
	if c == nil || c.context == nil {
		return nil
	}
	return c.context.Value(key)
}

var _ Context = (*callbackContextWrapper)(nil)

// unsupported records a call to a method that a callback context does not
// support. The method returns a zero value, so the call carries on. The
// logger is read through c rather than c.context, because c's Value fails
// closed when there is no inner context.
func (c *callbackContextWrapper) unsupported(method string) {
	adklog.FromContext(c).WarnContext(c, "method is not supported on a callback context", "method", method)
}
