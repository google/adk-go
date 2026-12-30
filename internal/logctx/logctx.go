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

// Package logctx carries the logger that ADK's diagnostics go to on a
// [context.Context], and resolves it when the context carries none.
//
// The public google.golang.org/adk/v2/adklog package writes through it. Only
// ADK itself puts a logger into a context: the invocation context when an
// invocation starts and when the agent changes, and the servers per request.
// Nothing public replaces the logger in a context; adklog.With only appends
// attributes to it.
//
// ADK's invocation contexts hold the logger state in a field and answer
// [IsKey] from it in their Value method, rather than wrapping their embedded
// context: code such as the agentanalytics plugin identifies an agent run by
// that embedded context, and a wrapper would hide it.
package logctx

import (
	"context"
	"log/slog"
	"sync/atomic"

	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
)

// Keys of the attributes ADK attaches to every record written inside an
// invocation. The agent and session keys are the ones ADK's spans use, so logs
// and spans join on them; the others carry an adk_ prefix so they cannot
// collide with the application's own attributes.
const (
	AppNameKey        = "adk_app_name"
	InvocationIDKey   = "adk_invocation_id"
	ConversationIDKey = string(semconv.GenAIConversationIDKey)
	AgentNameKey      = string(semconv.GenAIAgentNameKey)
	BranchKey         = "adk_branch"
)

// adkDefault is the logger adklog.SetDefault installed, or nil.
var adkDefault atomic.Pointer[slog.Logger]

// SetDefault installs l as the ADK-wide default. A nil l restores the
// [slog.Default] fallback.
func SetDefault(l *slog.Logger) {
	adkDefault.Store(l)
}

// Fallback returns the ADK-wide default, or [slog.Default] when none is set.
// Both are read on every call, so a later SetDefault or [slog.SetDefault]
// reaches code that resolves through it.
func Fallback() *slog.Logger {
	if l := adkDefault.Load(); l != nil {
		return l
	}
	return slog.Default() //nolint:forbidigo // the documented fallback when the application configures no ADK logger
}

type ctxKey struct{}

// IsKey reports whether key is the context key the logger state is stored
// under. A context type that holds the state itself answers this key with it.
func IsKey(key any) bool {
	_, ok := key.(ctxKey)
	return ok
}

// state is what a context carries. Each logger derives from the one before it,
// and each is kept so a derivation starts from the right one: a nested
// invocation from app, so the inner invocation's attributes appear once, and
// an agent change from inv, so the agent attributes do not pile up one level
// per agent.
type state struct {
	// app is the application's logger, without invocation attributes.
	app *slog.Logger
	// inv is app with the invocation's attributes, or nil outside an
	// invocation.
	inv *slog.Logger
	// cur is the logger records go to.
	cur *slog.Logger
}

func from(ctx context.Context) (state, bool) {
	if ctx == nil {
		return state{}, false
	}
	s, ok := ctx.Value(ctxKey{}).(state)
	return s, ok
}

// Logger returns the logger records written with ctx go to: the one ctx
// carries, else the ADK-wide default, else [slog.Default].
func Logger(ctx context.Context) *slog.Logger {
	if s, ok := from(ctx); ok {
		return s.cur
	}
	return Fallback()
}

// NewContext returns a copy of ctx whose records go to l, as the
// application's logger. A nil l returns ctx unchanged. The servers use it to
// inject the logger they resolve per request.
func NewContext(ctx context.Context, l *slog.Logger) context.Context {
	if l == nil {
		return ctx
	}
	return context.WithValue(ctx, ctxKey{}, state{app: l, cur: l})
}

// With returns a copy of ctx whose records also carry args. Outside an
// invocation, the attributes become part of the application's logger, so the
// invocations started with the returned context, and any nested inside them,
// keep them. Inside an invocation they last until the agent changes, which
// re-derives the logger from the invocation-level one.
func With(ctx context.Context, args ...any) context.Context {
	if len(args) == 0 {
		return ctx
	}
	s, ok := from(ctx)
	if !ok {
		app := Fallback().With(args...)
		return context.WithValue(ctx, ctxKey{}, state{app: app, cur: app})
	}
	if s.inv == nil {
		s.app = s.app.With(args...)
		s.cur = s.app
	} else {
		s.cur = s.cur.With(args...)
	}
	return context.WithValue(ctx, ctxKey{}, s)
}

// Invocation describes the invocation StartInvocation attaches to the logger.
type Invocation struct {
	AppName      string
	InvocationID string
	SessionID    string
	AgentName    string
	Branch       string
}

// InvocationState returns the state for an invocation started with ctx, whose
// records carry inv's attributes. A context type stores it and answers [IsKey]
// with it. It derives from the application's logger in ctx, never from one
// that already carries invocation attributes, so an invocation nested in
// another, such as an agent tool's, records its own once. With no logger in
// ctx it resolves the fallback now, so the whole invocation writes to one
// logger.
func InvocationState(ctx context.Context, inv Invocation) any {
	app := Fallback()
	if s, ok := from(ctx); ok {
		app = s.app
	}
	invLogger := app.With(
		AppNameKey, inv.AppName,
		InvocationIDKey, inv.InvocationID,
		ConversationIDKey, inv.SessionID,
	)
	return state{
		app: app,
		inv: invLogger,
		cur: withAgent(invLogger, inv.AgentName, inv.Branch),
	}
}

// AgentState returns the state for ctx's invocation once agentName on branch
// takes over, whose records carry them in place of the previous agent's. It
// derives from the invocation-level logger, because slog's With appends:
// deriving from the previous agent's logger would repeat the agent key once
// per nesting level. A ctx built outside an invocation, as in many tests,
// derives from the fallback.
func AgentState(ctx context.Context, agentName, branch string) any {
	s, ok := from(ctx)
	if !ok {
		s = state{app: Fallback()}
	}
	base := s.inv
	if base == nil {
		base = s.app
	}
	s.cur = withAgent(base, agentName, branch)
	return s
}

// Rebase returns the state a context type that stored prev should store once
// its embedded context becomes ctx. A ctx from inside an invocation, such as
// one adklog.With returned, carries the logger records should go to, so the
// type stores nothing and lets lookups reach it. Any other ctx keeps prev, so
// the invocation does not lose its attributes to a context built outside it.
func Rebase(prev any, ctx context.Context) any {
	if s, ok := from(ctx); ok && s.inv != nil {
		return nil
	}
	return prev
}

// StartInvocation returns a copy of ctx that carries [InvocationState].
func StartInvocation(ctx context.Context, inv Invocation) context.Context {
	return context.WithValue(ctx, ctxKey{}, InvocationState(ctx, inv))
}

// WithAgent returns a copy of ctx that carries [AgentState].
func WithAgent(ctx context.Context, agentName, branch string) context.Context {
	return context.WithValue(ctx, ctxKey{}, AgentState(ctx, agentName, branch))
}

func withAgent(l *slog.Logger, agentName, branch string) *slog.Logger {
	var args []any
	if agentName != "" {
		args = append(args, AgentNameKey, agentName)
	}
	if branch != "" {
		args = append(args, BranchKey, branch)
	}
	if len(args) == 0 {
		return l
	}
	return l.With(args...)
}
