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

package adka2a_test

import (
	"context"
	"errors"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	adka2a "google.golang.org/adk/v2/server/adka2a/v2"
)

// Fails if: the author is taken from ctx's agent ("remote") instead of author,
// an empty author is kept empty instead of becoming "a2a agent", "user" is
// refused, ctx is not used for the invocation id and branch, or the content
// role follows the author instead of the message role.
func TestToSessionEventAuthoredBy_AuthorAndContext(t *testing.T) {
	ctx := peerTestContext(t)
	testCases := []struct {
		name       string
		ctx        agent.InvocationContext
		role       a2a.MessageRole
		author     string
		wantAuthor string
		wantRole   string
		wantBranch string
	}{
		{name: "user author, user message", ctx: ctx, role: a2a.MessageRoleUser, author: "user", wantAuthor: "user", wantRole: "user", wantBranch: "main"},
		{name: "user author, agent message", ctx: ctx, role: a2a.MessageRoleAgent, author: "user", wantAuthor: "user", wantRole: "model", wantBranch: "main"},
		{name: "custom author", ctx: ctx, role: a2a.MessageRoleAgent, author: "custom-peer", wantAuthor: "custom-peer", wantRole: "model", wantBranch: "main"},
		{name: "empty author", ctx: ctx, role: a2a.MessageRoleAgent, author: "", wantAuthor: "a2a agent", wantRole: "model", wantBranch: "main"},
		{name: "user author, nil context", ctx: nil, role: a2a.MessageRoleUser, author: "user", wantAuthor: "user", wantRole: "user", wantBranch: ""},
		{name: "empty author, nil context", ctx: nil, role: a2a.MessageRoleAgent, author: "", wantAuthor: "a2a agent", wantRole: "model", wantBranch: ""},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			input := &a2a.Message{ID: "m", Role: tc.role, Parts: a2a.ContentParts{a2a.NewTextPart("hello")}}

			got, err := adka2a.ToSessionEventAuthoredBy(tc.ctx, input, tc.author, nil)
			if err != nil {
				t.Fatalf("ToSessionEventAuthoredBy() error = %v, want nil", err)
			}

			if got.Author != tc.wantAuthor {
				t.Errorf("Author = %q, want %q", got.Author, tc.wantAuthor)
			}
			wantContent := &genai.Content{Role: tc.wantRole, Parts: []*genai.Part{{Text: "hello"}}}
			if diff := cmp.Diff(wantContent, got.Content); diff != "" {
				t.Errorf("Content mismatch (-want +got):\n%s", diff)
			}
			if got.Branch != tc.wantBranch {
				t.Errorf("Branch = %q, want %q", got.Branch, tc.wantBranch)
			}
			if got.InvocationID == "" || (tc.ctx != nil && got.InvocationID != tc.ctx.InvocationID()) {
				t.Errorf("InvocationID = %q, want the context's invocation id, or a fresh one for a nil context", got.InvocationID)
			}
		})
	}
}

// Fails if: the author is not set on one of the four A2A event types, ctx or
// partConverter is not passed on, the input event is modified, or the
// long-running ids, actions or custom metadata of the conversion are lost.
func TestToSessionEventAuthoredBy_AllEventTypesMatchWithParts(t *testing.T) {
	prefixText := func(_ context.Context, _ a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
		if text, ok := part.Content.(a2a.Text); ok {
			return []*genai.Part{genai.NewPartFromText("conv:" + string(text))}, nil
		}
		return adka2a.ToGenAIParts([]*a2a.Part{part})
	}
	longRunningCall := func() *a2a.Part {
		p := a2a.NewDataPart(map[string]any{"id": "lr-1", "name": "wait"})
		p.Metadata = map[string]any{"adk_type": "function_call", "adk_is_long_running": true}
		return p
	}
	idsMetadata := map[string]any{"a2a:task_id": "t1", "a2a:context_id": "c1"}
	testCases := []struct {
		name               string
		input              func() a2a.Event
		wantText           string
		wantLongRunning    []string
		wantEscalate       bool
		wantCustomMetadata map[string]any
	}{
		{
			name: "message",
			input: func() a2a.Event {
				return &a2a.Message{
					ID: "m1", TaskID: "t1", ContextID: "c1", Role: a2a.MessageRoleAgent,
					Parts:    a2a.ContentParts{a2a.NewTextPart("hi"), longRunningCall()},
					Metadata: map[string]any{"adk_escalate": true},
				}
			},
			wantText:           "conv:hi",
			wantLongRunning:    []string{"lr-1"},
			wantEscalate:       true,
			wantCustomMetadata: idsMetadata,
		},
		{
			name: "task",
			input: func() a2a.Event {
				return &a2a.Task{
					ID: "t1", ContextID: "c1",
					Artifacts: []*a2a.Artifact{{ID: "a1", Parts: a2a.ContentParts{a2a.NewTextPart("art")}}},
					Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
				}
			},
			wantText:           "conv:art",
			wantCustomMetadata: idsMetadata,
		},
		{
			name: "status update",
			input: func() a2a.Event {
				return &a2a.TaskStatusUpdateEvent{
					TaskID: "t1", ContextID: "c1",
					Status: a2a.TaskStatus{State: a2a.TaskStateWorking, Message: &a2a.Message{ID: "m2", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{a2a.NewTextPart("prog")}}},
				}
			},
			wantText:           "conv:prog",
			wantCustomMetadata: idsMetadata,
		},
		{
			name: "artifact update",
			input: func() a2a.Event {
				return &a2a.TaskArtifactUpdateEvent{
					TaskID: "t1", ContextID: "c1",
					Artifact:  &a2a.Artifact{ID: "a1", Parts: a2a.ContentParts{a2a.NewTextPart("chunk")}},
					LastChunk: true,
				}
			},
			wantText:           "conv:chunk",
			wantCustomMetadata: idsMetadata,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			input := tc.input()

			got, err := adka2a.ToSessionEventAuthoredBy(peerTestContext(t), input, "explicit-peer", prefixText)
			if err != nil {
				t.Fatalf("ToSessionEventAuthoredBy() error = %v, want nil", err)
			}

			if got.Author != "explicit-peer" {
				t.Errorf("Author = %q, want %q", got.Author, "explicit-peer")
			}
			if got.Content.Parts[0].Text != tc.wantText {
				t.Errorf("first part text = %q, want %q", got.Content.Parts[0].Text, tc.wantText)
			}
			if got.Branch != "main" {
				t.Errorf("Branch = %q, want %q", got.Branch, "main")
			}
			if diff := cmp.Diff(tc.wantLongRunning, got.LongRunningToolIDs); diff != "" {
				t.Errorf("LongRunningToolIDs mismatch (-want +got):\n%s", diff)
			}
			if got.Actions.Escalate != tc.wantEscalate {
				t.Errorf("Actions.Escalate = %v, want %v", got.Actions.Escalate, tc.wantEscalate)
			}
			if diff := cmp.Diff(tc.wantCustomMetadata, got.CustomMetadata); diff != "" {
				t.Errorf("CustomMetadata mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.input(), input); diff != "" {
				t.Errorf("input event changed (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: an event is built or authored when the conversion yields nothing
// to record, or a conversion error is dropped or not wrapped.
func TestToSessionEventAuthoredBy_NilEventAndErrors(t *testing.T) {
	t.Run("nothing to record", func(t *testing.T) {
		input := &a2a.Task{ID: "t", ContextID: "c", Status: a2a.TaskStatus{State: a2a.TaskStateWorking}}

		got, err := adka2a.ToSessionEventAuthoredBy(peerTestContext(t), input, "user", nil)

		if got != nil || err != nil {
			t.Errorf("ToSessionEventAuthoredBy() = (%+v, %v), want (nil, nil)", got, err)
		}
	})
	t.Run("part converter error", func(t *testing.T) {
		canceled := func(context.Context, a2a.Event, *a2a.Part) ([]*genai.Part, error) { return nil, context.Canceled }
		input := &a2a.Message{ID: "m", Role: a2a.MessageRoleUser, Parts: a2a.ContentParts{a2a.NewTextPart("x")}}

		got, err := adka2a.ToSessionEventAuthoredBy(peerTestContext(t), input, "user", canceled)

		if !errors.Is(err, context.Canceled) {
			t.Errorf("ToSessionEventAuthoredBy() error = %v, want it to wrap %v", err, context.Canceled)
		}
		if got != nil {
			t.Errorf("ToSessionEventAuthoredBy() = %+v, want nil", got)
		}
	})
}
