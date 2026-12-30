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

// Package adklog writes ADK's diagnostics through [log/slog].
//
// ADK packages and third-party extensions, such as tools, models and plugins,
// log through the same functions:
//
//	adklog.Warn(ctx, "function call from an unknown agent", "author", ev.Author, "event_id", ev.ID)
//
// # Where records go
//
// A record goes to the logger ctx carries, else to the ADK-wide default set
// with [SetDefault], else to [slog.Default]. An application configures ADK's
// diagnostics in one of two places:
//
//   - Process-wide, with [slog.SetDefault]. ADK follows it.
//   - ADK-wide, with [SetDefault], called once at startup. Use it when the
//     application shares its process and cannot set the global default, or to
//     run ADK at a different level than the rest of the process. To silence
//     ADK, pass slog.New(slog.DiscardHandler).
//
// Library code never calls either.
//
// # Context
//
// Every function takes the caller's context and hands it to the handler, so a
// handler such as the OpenTelemetry bridge can correlate the record with the
// active span. ADK records no trace IDs as attributes; a handler that wants
// them reads the span from the context.
//
// Inside an invocation the logger carries the invocation's attributes: the app
// name (adk_app_name), the invocation ID (adk_invocation_id), the session ID
// (gen_ai.conversation.id), the running agent's name (gen_ai.agent.name) and
// its branch (adk_branch, when there is one). The agent and session keys are
// the ones ADK's spans use. Call sites do not add these again. [With] adds
// attributes of the caller's own.
//
// Every record also carries adk_logger, the dotted import path of the package
// that wrote it, such as adk.runner for ADK's runner package.
//
// Work that outlives an invocation should use [context.WithoutCancel], which
// keeps the logger and drops the cancellation.
//
// # Levels
//
// ADK uses [LevelTrace] below DEBUG for traffic that repeats within one
// invocation. Records never carry prompts, model output, tool arguments or
// results, or session contents, at any level. See "Logging and error
// messages" in AGENTS.md for the full policy.
package adklog

import (
	"context"
	"log/slog"
	"runtime"
	"strings"
	"sync"
	"time"

	"google.golang.org/adk/v2/internal/logctx"
)

// LevelTrace is the level below [slog.LevelDebug] for traffic that repeats
// within one invocation, such as live frames, streaming chunks and transport
// retries, which would drown out DEBUG.
const LevelTrace = slog.LevelDebug - 4

// loggerKey is the attribute that names the package a record came from.
const loggerKey = "adk_logger"

// SetDefault makes l the logger ADK writes to when the context carries none,
// in place of [slog.Default]. Call it once, at startup. A nil l restores the
// [slog.Default] fallback.
func SetDefault(l *slog.Logger) {
	logctx.SetDefault(l)
}

// Debug writes a record at [slog.LevelDebug].
func Debug(ctx context.Context, msg string, args ...any) {
	write(ctx, slog.LevelDebug, msg, args, nil)
}

// Info writes a record at [slog.LevelInfo]. ADK keeps INFO for the lifecycle
// of a process it owns, never for something per invocation.
func Info(ctx context.Context, msg string, args ...any) {
	write(ctx, slog.LevelInfo, msg, args, nil)
}

// Warn writes a record at [slog.LevelWarn].
func Warn(ctx context.Context, msg string, args ...any) {
	write(ctx, slog.LevelWarn, msg, args, nil)
}

// Error writes a record at [slog.LevelError]. Do not use it for an error that
// is also returned or yielded.
func Error(ctx context.Context, msg string, args ...any) {
	write(ctx, slog.LevelError, msg, args, nil)
}

// Log writes a record at level.
func Log(ctx context.Context, level slog.Level, msg string, args ...any) {
	write(ctx, level, msg, args, nil)
}

// LogAttrs writes a record at level with attrs, which skips the conversion of
// alternating keys and values.
func LogAttrs(ctx context.Context, level slog.Level, msg string, attrs ...slog.Attr) {
	write(ctx, level, msg, nil, attrs)
}

// Enabled reports whether a record at level written with ctx would be
// handled. Use it to skip assembling expensive arguments.
func Enabled(ctx context.Context, level slog.Level) bool {
	if ctx == nil {
		ctx = context.Background()
	}
	return logctx.Logger(ctx).Enabled(ctx, level)
}

// With returns a copy of ctx whose records also carry args. Before an
// invocation starts, the attributes carry into it and into any invocation
// nested inside it. Inside an invocation they last until the next agent
// takes over.
func With(ctx context.Context, args ...any) context.Context {
	return logctx.With(ctx, args...)
}

// write checks the level before it builds the record, and records the PC of
// its caller's caller, so a handler with AddSource reports the call site
// rather than this package.
func write(ctx context.Context, level slog.Level, msg string, args []any, attrs []slog.Attr) {
	if ctx == nil {
		ctx = context.Background()
	}
	l := logctx.Logger(ctx)
	if !l.Enabled(ctx, level) {
		return
	}
	var pcs [1]uintptr
	// Skip runtime.Callers, write and the exported function.
	runtime.Callers(3, pcs[:])
	r := slog.NewRecord(time.Now(), level, msg, pcs[0])
	if name := loggerName(pcs[0]); name != "" {
		r.AddAttrs(slog.String(loggerKey, name))
	}
	r.Add(args...)
	r.AddAttrs(attrs...)
	_ = l.Handler().Handle(ctx, r)
}

const modulePath = "google.golang.org/adk/v2"

// loggerNames caches the adk_logger value of each call site's PC.
var loggerNames sync.Map

// loggerName returns the dotted import path of the package the function at
// pc belongs to, with ADK's module path shortened to adk: adk.runner for
// google.golang.org/adk/v2/runner. It returns "" when pc is unknown.
func loggerName(pc uintptr) string {
	if pc == 0 {
		return ""
	}
	if name, ok := loggerNames.Load(pc); ok {
		return name.(string)
	}
	frame, _ := runtime.CallersFrames([]uintptr{pc}).Next()
	name := packagePath(frame.Function)
	switch {
	case name == modulePath:
		name = "adk"
	case strings.HasPrefix(name, modulePath+"/"):
		name = "adk." + strings.TrimPrefix(name, modulePath+"/")
	}
	name = strings.ReplaceAll(name, "/", ".")
	loggerNames.Store(pc, name)
	return name
}

// packagePath returns the import path in a fully qualified function name such
// as google.golang.org/adk/v2/runner.(*Runner).Run.func1.
func packagePath(function string) string {
	lastSlash := strings.LastIndexByte(function, '/')
	if dot := strings.IndexByte(function[lastSlash+1:], '.'); dot >= 0 {
		return function[:lastSlash+1+dot]
	}
	return function
}
