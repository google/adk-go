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

// Package adklog carries the application's [slog.Logger] from the runner down
// to the library code that writes ADK's diagnostics.
//
// The logger is configured on runner.Config and rides on the context.Context,
// the same way compactionctx and runconfig do, because
// [agent.InvocationContext] has no accessor for it and adding one would break
// every external implementation of that interface. Code running inside an
// invocation logs through [FromContext]:
//
//	adklog.FromContext(ctx).WarnContext(ctx, "function call from an unknown agent", "author", ev.Author)
//
// See "Logging and error messages" in AGENTS.md for the level policy.
package adklog

import (
	"context"
	"log/slog"
)

// LevelTrace is the level for traffic that repeats within one invocation, such
// as live frames, streaming chunks and transport retries, which would drown out
// [slog.LevelDebug].
const LevelTrace = slog.LevelDebug - 4

type ctxKey struct{}

// NewContext returns a copy of ctx that carries l. A nil l returns ctx
// unchanged, so a runner configured without a logger keeps the one of the
// invocation it runs inside, such as the outer runner of an agent tool.
func NewContext(ctx context.Context, l *slog.Logger) context.Context {
	if l == nil {
		return ctx
	}
	return context.WithValue(ctx, ctxKey{}, l)
}

// FromContext returns the logger ctx carries, or [slog.Default] when it carries
// none. The default is looked up on every call, so an application that calls
// [slog.SetDefault] after constructing its runner still reaches the new logger.
func FromContext(ctx context.Context) *slog.Logger {
	if l, ok := ctx.Value(ctxKey{}).(*slog.Logger); ok {
		return l
	}
	return slog.Default() //nolint:forbidigo // the documented fallback when the application configures no logger
}
