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
	"errors"
	"iter"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
)

func TestRunner_AfterRunCallbackError(t *testing.T) {
	afterRunErr := errors.New("after_run failed")
	for _, kind := range []string{"custom", "llm"} {
		t.Run(kind, func(t *testing.T) {
			var a agent.Agent
			if kind == "llm" {
				a = must(llmagent.New(llmagent.Config{Name: "assistant", Model: &scriptedModel{replyFmt: "reply %d"}}))
			} else {
				a = must(agent.New(agent.Config{
					Name: "assistant",
					Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
						return func(yield func(*session.Event, error) bool) {
							ev := session.NewEvent(ctx, ctx.InvocationID())
							ev.Author = "assistant"
							ev.Content = genai.NewContentFromText("ok", genai.RoleModel)
							yield(ev, nil)
						}
					},
				}))
			}
			failing, err := plugin.New(plugin.Config{
				Name:             "failing",
				AfterRunCallback: func(agent.InvocationContext) error { return afterRunErr },
			})
			if err != nil {
				t.Fatal(err)
			}
			laterAfterRun := 0
			later, err := plugin.New(plugin.Config{
				Name:             "later",
				AfterRunCallback: func(agent.InvocationContext) error { laterAfterRun++; return nil },
			})
			if err != nil {
				t.Fatal(err)
			}
			r, err := New(Config{
				AppName: "test", Agent: a, SessionService: session.InMemoryService(), AutoCreateSession: true,
				PluginConfig: PluginConfig{Plugins: []*plugin.Plugin{failing, later}},
			})
			if err != nil {
				t.Fatal(err)
			}
			var gotErrs []error
			for _, err := range r.Run(t.Context(), "user", "session", genai.NewContentFromText("hello", genai.RoleUser), agent.RunConfig{}) {
				if err != nil {
					gotErrs = append(gotErrs, err)
				}
			}
			if len(gotErrs) != 1 || !errors.Is(gotErrs[0], afterRunErr) {
				t.Fatalf("Run errors = %v, want one wrapping %v", gotErrs, afterRunErr)
			}
			// One plugin's failure does not skip another's cleanup.
			if laterAfterRun != 1 {
				t.Errorf("later plugin AfterRunCallback calls = %d, want 1", laterAfterRun)
			}
		})
	}
}
