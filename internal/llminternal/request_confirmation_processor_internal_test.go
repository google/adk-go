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

package llminternal

import (
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

type panicOnNameTool struct{}

func (panicOnNameTool) Name() string        { panic("unexpected Tool.Name call before confirmation match") }
func (panicOnNameTool) Description() string { return "" }
func (panicOnNameTool) IsLongRunning() bool { return false }

func TestRequestConfirmationRequestProcessorProbe(t *testing.T) {
	const (
		toolName = "mock_tool"
		callID   = "call-1"
		confID   = "conf-1"
	)
	confirmationRequest := func() *session.Event {
		return &session.Event{
			Author: "agent",
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Role: genai.RoleModel,
					Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{
							ID:   confID,
							Name: toolconfirmation.FunctionCallName,
							Args: map[string]any{
								"originalFunctionCall": map[string]any{
									"id":   callID,
									"name": toolName,
									"args": map[string]any{},
								},
								"toolConfirmation": toolconfirmation.ToolConfirmation{
									Confirmed: false,
									Hint:      "confirm",
								},
							},
						},
					}},
				},
			},
		}
	}
	approval := func() *session.Event {
		return userFunctionResponseEvent("", confID, toolconfirmation.FunctionCallName, map[string]any{"confirmed": true})
	}

	tests := []struct {
		name       string
		events     []*session.Event
		wantEvents int
		wantErr    bool
		wantAt     []int
	}{
		{
			name: "FastPathStopsAtLatestUser/NilContent",
			events: append(
				benchEvents(97, "agent"),
				confirmationRequest(),
				approval(),
				&session.Event{Author: "user"},
			),
			wantAt: []int{99},
		},
		{
			name: "FastPathStopsAtLatestUser/NonConfirmationFunctionResponse",
			events: append(
				benchEvents(97, "agent"),
				confirmationRequest(),
				approval(),
				userFunctionResponseEvent("", confID, "other_tool", map[string]any{"confirmed": true}),
			),
			wantAt: []int{99},
		},
		{
			name: "IndexZeroUserEvent",
			events: []*session.Event{
				userFunctionResponseEvent("", confID, toolconfirmation.FunctionCallName, map[string]any{"response": nil}),
			},
			wantErr: true,
			wantAt:  []int{0},
		},
		{
			name:       "SingleSnapshotOnSlowPath",
			events:     []*session.Event{confirmationRequest(), approval()},
			wantEvents: 1,
			wantAt:     []int{1, 0, 1},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			sess := &countingSession{events: tc.events}
			ctx := newProbeContext(t, sess, "")

			var (
				tools         []tool.Tool
				toolConfirmed bool
			)
			if tc.wantEvents > 0 {
				tools = []tool.Tool{&mockFunctionTool{
					name: toolName,
					runFunc: func(ctx agent.Context, _ map[string]any) (map[string]any, error) {
						toolConfirmed = ctx.ToolConfirmation() != nil && ctx.ToolConfirmation().Confirmed
						return map[string]any{"ok": true}, nil
					},
				}}
			} else {
				tools = []tool.Tool{panicOnNameTool{}}
			}

			var (
				gotEvents int
				gotErr    error
			)
			for ev, err := range RequestConfirmationRequestProcessor(ctx, &model.LLMRequest{}, &Flow{Tools: tools}) {
				if err != nil {
					gotErr = err
					break
				}
				if ev == nil {
					t.Error("RequestConfirmationRequestProcessor() yielded nil event")
					continue
				}
				gotEvents++
			}
			if tc.wantErr {
				if gotErr == nil {
					t.Error("RequestConfirmationRequestProcessor() error = nil, want error")
				}
			} else if gotErr != nil {
				t.Errorf("RequestConfirmationRequestProcessor() unexpected error: %v", gotErr)
			}
			if gotEvents != tc.wantEvents {
				t.Errorf("RequestConfirmationRequestProcessor() got %d events, want %d", gotEvents, tc.wantEvents)
			}
			if tc.wantEvents > 0 && !toolConfirmed {
				t.Errorf("resumed tool %q did not run with confirmed=true", toolName)
			}
			sess.assertAccess(t, tc.wantAt)
		})
	}
}
