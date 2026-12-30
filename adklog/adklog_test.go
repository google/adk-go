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
	"runtime"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/adklog"
	"google.golang.org/adk/v2/internal/logctx"
	"google.golang.org/adk/v2/internal/testutil/logtest"
)

func TestFunctions(t *testing.T) {
	for _, tc := range []struct {
		name      string
		write     func(ctx context.Context)
		wantLevel slog.Level
	}{
		{"Debug", func(ctx context.Context) { adklog.Debug(ctx, "msg", "k", "v") }, slog.LevelDebug},
		{"Info", func(ctx context.Context) { adklog.Info(ctx, "msg", "k", "v") }, slog.LevelInfo},
		{"Warn", func(ctx context.Context) { adklog.Warn(ctx, "msg", "k", "v") }, slog.LevelWarn},
		{"Error", func(ctx context.Context) { adklog.Error(ctx, "msg", "k", "v") }, slog.LevelError},
		{"Log at LevelTrace", func(ctx context.Context) { adklog.Log(ctx, adklog.LevelTrace, "msg", "k", "v") }, adklog.LevelTrace},
		{"LogAttrs", func(ctx context.Context) { adklog.LogAttrs(ctx, slog.LevelWarn, "msg", slog.String("k", "v")) }, slog.LevelWarn},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logger, rec := logtest.New(nil)
			tc.write(logctx.NewContext(t.Context(), logger))

			records := rec.Records()
			if len(records) != 1 {
				t.Fatalf("got %d records, want 1", len(records))
			}
			got := records[0]
			want := map[string]any{"adk_logger": "adk.adklog_test", "k": "v"}
			if got.Level != tc.wantLevel || got.Message != "msg" {
				t.Errorf("record = %v %q, want %v %q", got.Level, got.Message, tc.wantLevel, "msg")
			}
			if diff := cmp.Diff(want, got.Values()); diff != "" {
				t.Errorf("attributes mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestRecordsTheCallSite pins that a handler with AddSource reports the line
// that called adklog, not a line inside this package.
func TestRecordsTheCallSite(t *testing.T) {
	logger, rec := logtest.New(nil)
	ctx := logctx.NewContext(t.Context(), logger)

	_, _, wantLine, _ := runtime.Caller(0)
	adklog.Warn(ctx, "msg") // must stay on the line after runtime.Caller
	wantLine++

	records := rec.Records()
	if len(records) != 1 {
		t.Fatalf("got %d records, want 1", len(records))
	}
	frame, _ := runtime.CallersFrames([]uintptr{records[0].PC}).Next()
	if !strings.HasSuffix(frame.File, "adklog_test.go") || frame.Line != wantLine {
		t.Errorf("record source = %s:%d, want adklog_test.go:%d", frame.File, frame.Line, wantLine)
	}
}

type countingValuer struct{ calls *int }

func (v countingValuer) LogValue() slog.Value {
	*v.calls++
	return slog.StringValue("expensive")
}

// TestDisabledLevelBuildsNothing pins that a record below the handler's level
// is dropped before its arguments are resolved.
func TestDisabledLevelBuildsNothing(t *testing.T) {
	logger, rec := logtest.New(slog.LevelInfo)
	ctx := logctx.NewContext(t.Context(), logger)
	calls := 0

	adklog.Debug(ctx, "msg", "v", countingValuer{&calls})
	adklog.Log(ctx, adklog.LevelTrace, "msg", "v", countingValuer{&calls})

	if n := len(rec.Records()); n != 0 || calls != 0 {
		t.Errorf("got %d records and %d LogValue calls, want none", n, calls)
	}
	if adklog.Enabled(ctx, slog.LevelDebug) || !adklog.Enabled(ctx, slog.LevelInfo) {
		t.Error("Enabled does not follow the handler's level")
	}
}

func TestSetDefault(t *testing.T) {
	logger, rec := logtest.New(nil)
	adklog.SetDefault(logger)
	t.Cleanup(func() { adklog.SetDefault(nil) })

	adklog.Warn(t.Context(), "msg")

	if got := rec.Messages(); len(got) != 1 {
		t.Errorf("ADK default got %q, want one record", got)
	}
}

func TestWith(t *testing.T) {
	logger, rec := logtest.New(nil)
	ctx := logctx.NewContext(t.Context(), logger)

	adklog.Warn(adklog.With(ctx, "request_id", "r-1"), "msg")
	adklog.Warn(ctx, "msg")

	records := rec.Records()
	if len(records) != 2 {
		t.Fatalf("got %d records, want 2", len(records))
	}
	if got := records[0].Values()["request_id"]; got != "r-1" {
		t.Errorf("record written with With's ctx: request_id = %v, want r-1", got)
	}
	if records[1].Count("request_id") != 0 {
		t.Error("With changed the context it was given")
	}
}
