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

package runner

import (
	"log/slog"
	"slices"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/adklog"
	"google.golang.org/adk/v2/internal/adklog/adklogtest"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

const (
	unknownAgentMsg = "event from an unknown agent"
	orphanedCallMsg = "dropping function calls with no matching function response"
)

// seedLoggerSession creates a session holding a function call from the root
// agent that was never answered, which the contents processor in llminternal
// reports while building the prompt, and then an event from an agent outside
// the tree, which the runner reports while picking the agent to run. The
// unknown event comes last because that search walks back from the newest
// event and stops at the first agent it finds. One
// record from each proves the logger reaches the runner and the flow.
func seedLoggerSession(t *testing.T) session.Service {
	t.Helper()
	ctx := t.Context()
	svc := session.InMemoryService()
	resp, err := svc.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	for _, ev := range []*session.Event{
		{
			ID:     "orphan-event",
			Author: "a",
			LLMResponse: model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
				{FunctionCall: &genai.FunctionCall{ID: "orphan-call", Name: "tool"}},
			}}},
		},
		{
			ID:          "ghost-event",
			Author:      "ghost",
			LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("hi", genai.RoleModel)},
		},
	} {
		if err := svc.AppendEvent(ctx, resp.Session, ev); err != nil {
			t.Fatalf("AppendEvent() error = %v", err)
		}
	}
	return svc
}

func TestRunner_Logger(t *testing.T) {
	for _, tc := range []struct {
		name string
		// configured is passed as Config.Logger, outer on the context given to
		// Run. Each is nil when the case leaves it unset.
		configured, outer bool
		// wantConfigured reports which of the two receives the records.
		wantConfigured bool
	}{
		{name: "configured logger", configured: true, wantConfigured: true},
		{name: "nil inherits the enclosing invocation's logger", outer: true, wantConfigured: false},
		{name: "configured logger wins over the enclosing one", configured: true, outer: true, wantConfigured: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			var configuredLogger, outerLogger *slog.Logger
			var configuredRec, outerRec *adklogtest.Recorder
			if tc.configured {
				configuredLogger, configuredRec = adklogtest.New()
			}
			if tc.outer {
				outerLogger, outerRec = adklogtest.New()
				ctx = adklog.NewContext(ctx, outerLogger)
			}

			a := must(llmagent.New(llmagent.Config{Name: "a", Model: &recordingModel{}}))
			r, err := New(Config{AppName: "app", Agent: a, SessionService: seedLoggerSession(t), Logger: configuredLogger})
			if err != nil {
				t.Fatalf("New() error = %v", err)
			}
			for _, err := range r.Run(ctx, "u", "s", genai.NewContentFromText("hello", genai.RoleUser), agent.RunConfig{}) {
				if err != nil {
					t.Fatalf("Run() error = %v", err)
				}
			}

			want, other := outerRec, configuredRec
			if tc.wantConfigured {
				want, other = configuredRec, outerRec
			}
			assertRecord(t, want, slog.LevelWarn, unknownAgentMsg, map[string]any{"author": "ghost", "event_id": "ghost-event"})
			assertRecord(t, want, slog.LevelWarn, orphanedCallMsg, map[string]any{"function_call_ids": []string{"orphan-call"}})
			if other != nil {
				if got := other.Records(); len(got) != 0 {
					t.Errorf("the logger that should be shadowed received %d records: %v", len(got), other.Messages())
				}
			}
		})
	}
}

// TestRunner_RunLiveLogger pins that RunLive attaches Config.Logger too. The
// root cannot run live, so RunLive fails, but only after it has looked
// through the session for the agent to run and reported the unknown one.
func TestRunner_RunLiveLogger(t *testing.T) {
	logger, rec := adklogtest.New()
	r, err := New(Config{
		AppName:        "app",
		Agent:          must(agent.New(agent.Config{Name: "a"})),
		SessionService: seedLoggerSession(t),
		Logger:         logger,
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	if _, _, err := r.RunLive(t.Context(), "u", "s", agent.LiveRunConfig{}); err == nil {
		t.Fatal("RunLive() error = nil, want the root's lack of live support reported")
	}
	assertRecord(t, rec, slog.LevelWarn, unknownAgentMsg, map[string]any{"author": "ghost", "event_id": "ghost-event"})
}

// assertRecord fails t unless rec holds a record with msg at level whose
// attributes include wantAttrs.
func assertRecord(t *testing.T, rec *adklogtest.Recorder, level slog.Level, msg string, wantAttrs map[string]any) {
	t.Helper()
	if rec == nil {
		t.Fatalf("no logger to hold %q", msg)
	}
	records := rec.Records()
	i := slices.IndexFunc(records, func(r adklogtest.Record) bool { return r.Message == msg })
	if i < 0 {
		t.Fatalf("no %q record; got %q", msg, rec.Messages())
	}
	got := records[i]
	if got.Level != level {
		t.Errorf("%q level = %v, want %v", msg, got.Level, level)
	}
	for k, want := range wantAttrs {
		if !cmp.Equal(got.Attrs[k], want) {
			t.Errorf("%q attr %s = %#v, want %#v", msg, k, got.Attrs[k], want)
		}
	}
}

// TestRunner_PostInvocationCompactionFailureLoggedOnEarlyExit pins that a
// post-invocation compaction failure is logged at ERROR when the caller stops
// iterating early, which leaves the runner no way to yield it.
func TestRunner_PostInvocationCompactionFailureLoggedOnEarlyExit(t *testing.T) {
	logger, rec := adklogtest.New()
	ctx := adklog.NewContext(t.Context(), logger)
	r, _ := newCompactionRunner(t, &scriptedModel{replyFmt: "answer %d"}, &compaction.Config{
		CompactionInterval: 1,
		Summarizer:         failingSummarizer{},
	})

	for _, err := range r.Run(ctx, "u", "s", genai.NewContentFromText("q1", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() error = %v before the first event", err)
		}
		break
	}

	assertRecord(t, rec, slog.LevelError, "post-invocation compaction failed", nil)
}

// TestRunner_MidTurnCompactionFailureLoggedAsWarning pins that a failed
// tail-retention compaction, which lets the turn carry on with an uncompacted
// prompt, is logged at WARN with the stage that failed.
func TestRunner_MidTurnCompactionFailureLoggedAsWarning(t *testing.T) {
	logger, rec := adklogtest.New()
	ctx := adklog.NewContext(t.Context(), logger)
	r, _ := newCompactionRunner(t, &usageModel{promptTokens: 5000}, &compaction.Config{
		TokenThreshold:     1000,
		EventRetentionSize: 1,
		Summarizer:         failingSummarizer{},
	})

	drain(t, r.Run(ctx, "u", "s", genai.NewContentFromText("q1", genai.RoleUser), agent.RunConfig{}))
	drain(t, r.Run(ctx, "u", "s", genai.NewContentFromText("q2", genai.RoleUser), agent.RunConfig{}))

	records := rec.Records()
	i := slices.IndexFunc(records, func(r adklogtest.Record) bool {
		return r.Message == "compaction failed; continuing with an uncompacted prompt"
	})
	if i < 0 {
		t.Fatalf("no mid-turn compaction failure record; got %q", rec.Messages())
	}
	if got := records[i]; got.Level != slog.LevelWarn || got.Attrs["stage"] == nil || got.Attrs["error"] == nil {
		t.Errorf("record = %+v, want WARN with stage and error attributes", got)
	}
}
