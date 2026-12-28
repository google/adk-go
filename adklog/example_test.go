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

package adklog_test

import (
	"context"
	"log/slog"
	"os"

	"go.opentelemetry.io/otel/trace"

	"google.golang.org/adk/v2/adklog"
)

// traceHandler adds the active span's IDs to each record. ADK records no
// trace IDs itself: the OpenTelemetry bridge reads the span from the context,
// and a text or JSON handler can do the same, as this one does.
type traceHandler struct{ slog.Handler }

func (h traceHandler) Handle(ctx context.Context, r slog.Record) error {
	if sc := trace.SpanContextFromContext(ctx); sc.IsValid() {
		r.AddAttrs(
			slog.String("trace_id", sc.TraceID().String()),
			slog.String("span_id", sc.SpanID().String()),
		)
	}
	return h.Handler.Handle(ctx, r)
}

func (h traceHandler) WithAttrs(attrs []slog.Attr) slog.Handler {
	return traceHandler{h.Handler.WithAttrs(attrs)}
}

func (h traceHandler) WithGroup(name string) slog.Handler {
	return traceHandler{h.Handler.WithGroup(name)}
}

// An application that wants ADK's diagnostics at DEBUG, without its own DEBUG
// output or that of its other dependencies, sets an ADK-wide default once at
// startup.
func ExampleSetDefault() {
	handler := slog.NewJSONHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelDebug})
	adklog.SetDefault(slog.New(traceHandler{handler}))
}

// To silence ADK, discard its records.
func ExampleSetDefault_discard() {
	adklog.SetDefault(slog.New(slog.DiscardHandler))
}

// With adds attributes to every record written with the returned context,
// including those of the invocations it starts.
func ExampleWith() {
	ctx := adklog.With(context.Background(), "request_id", "r-1")
	adklog.Debug(ctx, "request accepted")
}
