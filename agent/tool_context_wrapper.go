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
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/adkcontext"
	"google.golang.org/adk/v2/internal/adklog"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

// toolContextWrapper is used to emit log entries for unexpected calls - those
// related to node-context methods when an agent.Context is used as a tool context.
type toolContextWrapper struct {
	adkcontext.Marker
	context Context
}

// WithDelta implements [Context].
func (c *toolContextWrapper) WithDelta(d *CommonContextDelta) Context {
	return c.context.WithDelta(d)
}

// WithICDelta implements [Context].
func (c *toolContextWrapper) WithICDelta(d *InvocationContextDelta) InvocationContext {
	return c.context.WithICDelta(d)
}

// WithAgentCancel implements [Context].
func (c *toolContextWrapper) WithAgentCancel() (Context, context.CancelFunc) {
	// this one is needed for tool context.
	return c.context.WithAgentCancel()
}

// WithAgentTimeout implements [Context].
func (c *toolContextWrapper) WithAgentTimeout(timeout time.Duration) (Context, context.CancelFunc) {
	// this one is needed for tool context, same as WithAgentCancel.
	return c.context.WithAgentTimeout(timeout)
}

// InvocationContext implements [Context].
func (c *toolContextWrapper) InvocationContext() InvocationContext {
	c.unsupported("InvocationContext")
	return nil
}

// SubScheduler implements [Context].
func (c *toolContextWrapper) SubScheduler() DynamicSubScheduler {
	return c.context.SubScheduler()
}

// Agent implements [Context].
func (c *toolContextWrapper) Agent() Agent {
	c.unsupported("Agent")
	return nil
}

// EndInvocation implements [Context].
func (c *toolContextWrapper) EndInvocation() {
	c.unsupported("EndInvocation")
}

// Ended implements [Context].
func (c *toolContextWrapper) Ended() bool {
	c.unsupported("Ended")
	return false
}

// IsolationScope implements [Context].
func (c *toolContextWrapper) IsolationScope() string {
	c.unsupported("IsolationScope")
	return ""
}

// Memory implements [Context].
func (c *toolContextWrapper) Memory() Memory {
	return c.context.Memory()
}

// Path implements [Context].
func (c *toolContextWrapper) Path() string {
	return c.context.Path()
}

// ResumedInput implements [Context].
func (c *toolContextWrapper) ResumedInput(interruptID string) (any, bool) {
	c.unsupported("ResumedInput")
	return nil, false
}

// RunConfig implements [Context].
func (c *toolContextWrapper) RunConfig() *RunConfig {
	c.unsupported("RunConfig")
	return nil
}

// RunID implements [Context].
func (c *toolContextWrapper) RunID() string {
	c.unsupported("RunID")
	return ""
}

// Session implements [Context].
func (c *toolContextWrapper) Session() session.Session {
	c.unsupported("Session")
	return nil
}

// WithBranch implements [Context].
func (c *toolContextWrapper) WithBranch(branch string) Context {
	c.unsupported("WithBranch")
	return nil
}

// WithContext implements [Context].
func (c *toolContextWrapper) WithContext(ctx context.Context) InvocationContext {
	c.unsupported("WithContext")
	return nil
}

// WithAgentContext implements [Context].
func (c *toolContextWrapper) WithAgentContext(ctx context.Context) Context {
	c.unsupported("WithAgentContext")
	return nil
}

// Tool-context methods: call embedded context.

// Actions implements [Context].
func (c *toolContextWrapper) Actions() *session.EventActions {
	return c.context.Actions()
}

// FunctionCallID implements [Context].
func (c *toolContextWrapper) FunctionCallID() string {
	return c.context.FunctionCallID()
}

// RequestConfirmation implements [Context].
func (c *toolContextWrapper) RequestConfirmation(hint string, payload any) error {
	return c.context.RequestConfirmation(hint, payload)
}

// SearchMemory implements [Context].
func (c *toolContextWrapper) SearchMemory(ctx context.Context, query string) (*memory.SearchResponse, error) {
	return c.context.SearchMemory(ctx, query)
}

// ToolConfirmation implements [Context].
func (c *toolContextWrapper) ToolConfirmation() *toolconfirmation.ToolConfirmation {
	return c.context.ToolConfirmation()
}

// Node-context methods: call embedded context.

func (c *toolContextWrapper) OutputForAncestors() []string {
	return c.context.OutputForAncestors()
}

// AgentName implements [Context].
func (c *toolContextWrapper) AgentName() string {
	return c.context.AgentName()
}

// AppName implements [Context].
func (c *toolContextWrapper) AppName() string {
	return c.context.AppName()
}

// Artifacts implements [Context].
func (c *toolContextWrapper) Artifacts() Artifacts {
	return c.context.Artifacts()
}

// Branch implements [Context].
func (c *toolContextWrapper) Branch() string {
	return c.context.Branch()
}

// Deadline implements [Context].
func (c *toolContextWrapper) Deadline() (deadline time.Time, ok bool) {
	return c.context.Deadline()
}

// Done implements [Context].
func (c *toolContextWrapper) Done() <-chan struct{} {
	return c.context.Done()
}

// Err implements [Context].
func (c *toolContextWrapper) Err() error {
	return c.context.Err()
}

// InvocationID implements [Context].
func (c *toolContextWrapper) InvocationID() string {
	return c.context.InvocationID()
}

// ReadonlyState implements [Context].
func (c *toolContextWrapper) ReadonlyState() session.ReadonlyState {
	return c.context.ReadonlyState()
}

// SessionID implements [Context].
func (c *toolContextWrapper) SessionID() string {
	return c.context.SessionID()
}

// State implements [Context].
func (c *toolContextWrapper) State() session.State {
	return c.context.State()
}

// UserContent implements [Context].
func (c *toolContextWrapper) UserContent() *genai.Content {
	return c.context.UserContent()
}

// UserID implements [Context].
func (c *toolContextWrapper) UserID() string {
	return c.context.UserID()
}

// Value implements [Context].
func (c *toolContextWrapper) Value(key any) any {
	// Fails closed rather than dereferencing: this is reached from
	// http.RoundTripper on the caller's goroutine, where net/http does not
	// recover, and a hand-built wrapper can hold neither.
	if c == nil || c.context == nil {
		return nil
	}
	return c.context.Value(key)
}

var _ Context = (*toolContextWrapper)(nil)

// unsupported records a call to a method that a tool context does not
// support. The method returns a zero value, so the call carries on. The
// logger is read through c rather than c.context, because c's Value fails
// closed when there is no inner context.
func (c *toolContextWrapper) unsupported(method string) {
	adklog.FromContext(c).WarnContext(c, "method is not supported on a tool context", "method", method)
}
