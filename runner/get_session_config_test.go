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

package runner_test

import (
	"context"
	"fmt"
	"iter"
	"strings"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// requestRecordingModel replies with a fixed text and records the texts of
// every user content of each request it receives.
type requestRecordingModel struct {
	reply     string
	userTexts [][]string
}

func (*requestRecordingModel) Name() string { return "request_recording" }

func (*requestRecordingModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *requestRecordingModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	var texts []string
	for _, c := range req.Contents {
		if c == nil || c.Role != genai.RoleUser {
			continue
		}
		for _, p := range c.Parts {
			if p != nil && p.Text != "" {
				texts = append(texts, p.Text)
			}
		}
	}
	m.userTexts = append(m.userTexts, texts)
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(&model.LLMResponse{Content: genai.NewContentFromText(m.reply, genai.RoleModel)}, nil)
	}
}

// collectRun ranges seq and returns its non-nil events and its errors.
func collectRun(seq iter.Seq2[*session.Event, error]) ([]*session.Event, []error) {
	var events []*session.Event
	var errs []error
	for ev, err := range seq {
		if err != nil {
			errs = append(errs, err)
			continue
		}
		if ev != nil {
			events = append(events, ev)
		}
	}
	return events, errs
}

// storedNodeTestSession reads the node test session back from svc.
func storedNodeTestSession(t *testing.T, ctx context.Context, svc session.Service) session.Session {
	t.Helper()
	got, err := svc.Get(ctx, &session.GetRequest{AppName: nodeTestApp, UserID: nodeTestUser, SessionID: nodeTestSession})
	if err != nil {
		t.Fatalf("Get() error = %v", err)
	}
	return got.Session
}

// appendSeedEvent appends ev to the stored node test session.
func appendSeedEvent(t *testing.T, ctx context.Context, svc session.Service, ev *session.Event) {
	t.Helper()
	if err := svc.AppendEvent(ctx, storedNodeTestSession(t, ctx, svc), ev); err != nil {
		t.Fatalf("AppendEvent() error = %v", err)
	}
}

// eventText concatenates the text parts of ev's content.
func eventText(ev *session.Event) string {
	if ev == nil || ev.Content == nil {
		return ""
	}
	var b strings.Builder
	for _, p := range ev.Content.Parts {
		if p != nil {
			b.WriteString(p.Text)
		}
	}
	return b.String()
}

func TestRunner_GetSessionConfig_ForwardsLimits(t *testing.T) {
	// seed stores five user events "m0" to "m4", one second apart.
	seed := func(t *testing.T, ctx context.Context, svc session.Service) {
		t.Helper()
		newNodeTestSession(t, ctx, svc)
		for i := range 5 {
			ev := session.NewEvent(ctx, "inv_seed")
			ev.Author = "user"
			ev.Timestamp = time.Date(2026, 1, 1, 0, 0, 1+i, 0, time.UTC)
			ev.Content = genai.NewContentFromText(fmt.Sprintf("m%d", i), genai.RoleUser)
			appendSeedEvent(t, ctx, svc, ev)
		}
	}
	// newReader returns a custom agent that records the texts of the session
	// events it sees.
	newReader := func(t *testing.T, got *[]string) agent.Agent {
		t.Helper()
		a, err := agent.New(agent.Config{
			Name: "reader",
			Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
				return func(func(*session.Event, error) bool) {
					events := ctx.Session().Events()
					for i := range events.Len() {
						*got = append(*got, eventText(events.At(i)))
					}
				}
			},
		})
		if err != nil {
			t.Fatalf("agent.New() error = %v", err)
		}
		return a
	}

	t.Run("node_path_num_recent_events", func(t *testing.T) {
		ctx := t.Context()
		svc := session.InMemoryService()
		seed(t, ctx, svc)
		m := &requestRecordingModel{reply: "ok"}
		a, err := llmagent.New(llmagent.Config{Name: "greeter", Model: m})
		if err != nil {
			t.Fatalf("llmagent.New() error = %v", err)
		}
		r := newNodeTestRunner(t, a, svc)

		cfg := agent.RunConfig{GetSessionConfig: &agent.GetSessionConfig{NumRecentEvents: 2}}
		if _, errs := collectRun(r.Run(ctx, nodeTestUser, nodeTestSession, userText("hi"), cfg)); len(errs) > 0 {
			t.Fatalf("Run() errors = %v", errs)
		}

		want := [][]string{{"m3", "m4", "hi"}}
		if diff := cmp.Diff(want, m.userTexts); diff != "" {
			t.Errorf("user texts of the model requests mismatch (-want +got):\n%s", diff)
		}
	})

	for _, tc := range []struct {
		name string
		cfg  *agent.GetSessionConfig
		want []string
	}{
		{
			name: "classic_path_after",
			cfg:  &agent.GetSessionConfig{After: time.Date(2026, 1, 1, 0, 0, 4, 0, time.UTC)},
			want: []string{"m3", "m4", "hi"},
		},
		{
			name: "nil_config",
			cfg:  nil,
			want: []string{"m0", "m1", "m2", "m3", "m4", "hi"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			svc := session.InMemoryService()
			seed(t, ctx, svc)
			var got []string
			r := newNodeTestRunner(t, newReader(t, &got), svc)

			if _, errs := collectRun(r.Run(ctx, nodeTestUser, nodeTestSession, userText("hi"), agent.RunConfig{GetSessionConfig: tc.cfg})); len(errs) > 0 {
				t.Fatalf("Run() errors = %v", errs)
			}

			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("session event texts the agent saw mismatch (-want +got):\n%s", diff)
			}
		})
	}

	t.Run("snapshot_on_run_call", func(t *testing.T) {
		ctx := t.Context()
		svc := session.InMemoryService()
		seed(t, ctx, svc)
		var got []string
		r := newNodeTestRunner(t, newReader(t, &got), svc)

		cfg := agent.RunConfig{GetSessionConfig: &agent.GetSessionConfig{NumRecentEvents: 2}}
		seq := r.Run(ctx, nodeTestUser, nodeTestSession, userText("hi"), cfg)
		cfg.GetSessionConfig.NumRecentEvents = 1
		if _, errs := collectRun(seq); len(errs) > 0 {
			t.Fatalf("Run() errors = %v", errs)
		}

		want := []string{"m3", "m4", "hi"}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("session event texts the agent saw mismatch (-want +got):\n%s", diff)
		}
	})
}
