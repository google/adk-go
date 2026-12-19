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

package adklog

import (
	"log/slog"
	"testing"
)

func TestFromContext(t *testing.T) {
	outer := slog.New(slog.DiscardHandler)
	inner := slog.New(slog.DiscardHandler)

	tests := []struct {
		name string
		set  []*slog.Logger
		want *slog.Logger
	}{
		{name: "none carried falls back to the default", want: slog.Default()},
		{name: "nil carries nothing", set: []*slog.Logger{nil}, want: slog.Default()},
		{name: "carried", set: []*slog.Logger{outer}, want: outer},
		{name: "innermost wins", set: []*slog.Logger{outer, inner}, want: inner},
		{name: "nil keeps the enclosing logger", set: []*slog.Logger{outer, nil}, want: outer},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			for _, l := range tt.set {
				ctx = NewContext(ctx, l)
			}
			if got := FromContext(ctx); got != tt.want {
				t.Errorf("FromContext() = %p, want %p", got, tt.want)
			}
		})
	}
}

// TestFromContextReadsDefaultPerCall pins that the fallback follows a later
// slog.SetDefault rather than one captured earlier.
func TestFromContextReadsDefaultPerCall(t *testing.T) {
	prev := slog.Default()
	t.Cleanup(func() { slog.SetDefault(prev) })

	ctx := t.Context()
	l := slog.New(slog.DiscardHandler)
	slog.SetDefault(l)
	if got := FromContext(ctx); got != l {
		t.Errorf("FromContext() = %p, want the logger set by slog.SetDefault %p", got, l)
	}
}

// TestKeys pins the attribute keys on the wire: a semconv bump that renamed one
// would break users' queries and alerts, so it has to fail here first.
func TestKeys(t *testing.T) {
	for got, want := range map[string]string{
		AgentNameKey:    "gen_ai.agent.name",
		RequestModelKey: "gen_ai.request.model",
		ToolNameKey:     "gen_ai.tool.name",
		ToolCallIDKey:   "gen_ai.tool.call.id",
	} {
		if got != want {
			t.Errorf("key = %q, want %q", got, want)
		}
	}
}
