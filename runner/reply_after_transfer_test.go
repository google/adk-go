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
	"fmt"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// After a transfer the user talks to the agent that asked something, also when
// the root agent has a task sub-agent.
func TestRunner_ReplyAfterTransfer(t *testing.T) {
	t.Parallel()
	text := func(s string) *genai.Content { return genai.NewContentFromText(s, genai.RoleModel) }
	call := func(name string, args map[string]any) *genai.Content {
		return genai.NewContentFromFunctionCall(name, args, genai.RoleModel)
	}
	transfer := func(to string) *genai.Content {
		return call("transfer_to_agent", map[string]any{"agent_name": to})
	}
	delegate := map[string]any{"request": "x"}
	finish := call("finish_task", map[string]any{"result": "done"})
	const finished = "finish_task returns map[result:Task completed.]"

	for _, tc := range []struct {
		name string
		// The models' turns. front_desk is the root. orders and the task agent
		// booker are its sub-agents, and orders has the task agent lookup.
		frontDesk, orders, booker, lookup []*genai.Content
		// replies are the user's messages after the first. An empty one
		// confirms the tool call that an agent asked about.
		replies []string
		want    [][]string
	}{
		{
			name:      "confirmation",
			frontDesk: []*genai.Content{transfer("orders")},
			orders:    []*genai.Content{call("cancel_order", nil), text("cancelled")},
			replies:   []string{""},
			want: [][]string{
				{
					"front_desk calls transfer_to_agent", "transfer_to_agent returns map[result:<nil>]",
					"orders calls cancel_order",
					`cancel_order returns map[error:error tool "cancel_order" requires confirmation, please approve or reject]`,
					"orders calls adk_request_confirmation",
				},
				{"cancel_order returns map[ok:true]", "orders says cancelled"},
			},
		},
		{
			name:      "text",
			frontDesk: []*genai.Content{transfer("orders")},
			orders:    []*genai.Content{text("which order?"), text("noted")},
			replies:   []string{"A-1"},
			want: [][]string{
				{"front_desk calls transfer_to_agent", "transfer_to_agent returns map[result:<nil>]", "orders says which order?"},
				{"orders says noted"},
			},
		},
		{
			name:      "text for a task of the other agent",
			frontDesk: []*genai.Content{transfer("orders")},
			orders:    []*genai.Content{text("how can I help?"), call("lookup", delegate), text("found it")},
			lookup:    []*genai.Content{text("which order?"), finish},
			replies:   []string{"where is my order?", "A-1"},
			want: [][]string{
				{"front_desk calls transfer_to_agent", "transfer_to_agent returns map[result:<nil>]", "orders says how can I help?"},
				{"orders calls lookup", "lookup says which order?"},
				{"lookup calls finish_task", finished, "lookup returns map[result:done]", "orders says found it"},
			},
		},
		{
			name:      "text for a task of the root after a transfer back",
			frontDesk: []*genai.Content{transfer("orders"), call("booker", delegate), text("booked")},
			orders:    []*genai.Content{transfer("front_desk")},
			booker:    []*genai.Content{text("which day?"), finish},
			replies:   []string{"today"},
			want: [][]string{
				{
					"front_desk calls transfer_to_agent", "transfer_to_agent returns map[result:<nil>]",
					"orders calls transfer_to_agent", "transfer_to_agent returns map[result:<nil>]",
					"front_desk calls booker", "booker says which day?",
				},
				{"booker calls finish_task", finished, "booker returns map[result:done]", "front_desk says booked"},
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			cancelOrder, err := functiontool.New(functiontool.Config{Name: "cancel_order", RequireConfirmation: true},
				func(agent.Context, struct{}) (map[string]any, error) { return map[string]any{"ok": true}, nil })
			if err != nil {
				t.Fatal(err)
			}
			newAgent := func(name string, mode llmagent.Mode, turns []*genai.Content, subAgents ...agent.Agent) agent.Agent {
				a, err := llmagent.New(llmagent.Config{
					Name: name, Mode: mode, SubAgents: subAgents, Tools: []tool.Tool{cancelOrder},
					// MockModel fails when it is called more often than it has responses.
					Model: &testutil.MockModel{Responses: turns},
				})
				if err != nil {
					t.Fatal(err)
				}
				return a
			}
			orders := newAgent("orders", llmagent.ModeChat, tc.orders, newAgent("lookup", llmagent.ModeTask, tc.lookup))
			booker := newAgent("booker", llmagent.ModeTask, tc.booker)
			frontDesk := newAgent("front_desk", llmagent.ModeChat, tc.frontDesk, orders, booker)
			r, err := runner.New(runner.Config{AppName: "app", Agent: frontDesk, SessionService: session.InMemoryService(), AutoCreateSession: true})
			if err != nil {
				t.Fatal(err)
			}
			var asked *genai.FunctionCall
			turn := func(msg *genai.Content) (lines []string) {
				for ev, err := range r.Run(t.Context(), "u", "s", msg, agent.RunConfig{}) {
					if err != nil {
						t.Fatalf("Run() error = %v", err)
					}
					if ev.Content == nil {
						continue
					}
					for _, p := range ev.Content.Parts {
						switch {
						case p.FunctionCall != nil:
							lines = append(lines, ev.Author+" calls "+p.FunctionCall.Name)
							if p.FunctionCall.Name == "adk_request_confirmation" {
								asked = p.FunctionCall
							}
						case p.FunctionResponse != nil:
							lines = append(lines, fmt.Sprintf("%s returns %v", p.FunctionResponse.Name, p.FunctionResponse.Response))
						default:
							lines = append(lines, ev.Author+" says "+p.Text)
						}
					}
				}
				return lines
			}

			got := [][]string{turn(genai.NewContentFromText("hi", genai.RoleUser))}
			for _, reply := range tc.replies {
				msg := genai.NewContentFromText(reply, genai.RoleUser)
				if reply == "" {
					if asked == nil {
						t.Fatalf("no confirmation was asked for in %q", got)
					}
					msg = genai.NewContentFromFunctionResponse(asked.Name, map[string]any{"confirmed": true}, genai.RoleUser)
					msg.Parts[0].FunctionResponse.ID = asked.ID
				}
				got = append(got, turn(msg))
			}

			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("transcript mismatch, by user turn (-want +got):\n%s", diff)
			}
		})
	}
}
