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
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

func TestBuildResumeResponses_OpenLongRunningCallsCapturedBeforeAppend(t *testing.T) {
	ctx := t.Context()
	svc := session.InMemoryService()
	created, err := svc.Create(ctx, &session.CreateRequest{
		AppName:   "app",
		UserID:    "u",
		SessionID: "s",
	})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	sess := created.Session

	callEv := session.NewEvent(ctx, "inv-1")
	callEv.Author = "worker"
	callEv.LongRunningToolIDs = []string{"lr-1", "lr-2"}
	callEv.LLMResponse.Content = &genai.Content{
		Role: genai.RoleModel,
		Parts: []*genai.Part{
			{FunctionCall: &genai.FunctionCall{ID: "lr-1", Name: "ask_human"}},
			{FunctionCall: &genai.FunctionCall{ID: "lr-2", Name: "ask_human"}},
		},
	}
	if err := svc.AppendEvent(ctx, sess, callEv); err != nil {
		t.Fatalf("AppendEvent(callEv) error = %v", err)
	}

	// Snapshot open calls before appending the user's FunctionResponse,
	// matching Runner.runNode.
	openBeforeAppend := openLongRunningCallIDs(sess)

	reply := &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{{
			FunctionResponse: &genai.FunctionResponse{
				ID:       "lr-2",
				Name:     "ask_human",
				Response: map[string]any{"output": "approved"},
			},
		}},
	}
	replyEv := session.NewEvent(ctx, "inv-1")
	replyEv.Author = "user"
	replyEv.LLMResponse.Content = reply
	if err := svc.AppendEvent(ctx, sess, replyEv); err != nil {
		t.Fatalf("AppendEvent(replyEv) error = %v", err)
	}

	// Simulate RunState recording only lr-1 as waiting while lr-2 is open in history.
	state := &workflow.RunState{
		Nodes: map[string]*workflow.NodeState{
			"worker": {
				Status:     workflow.NodeWaiting,
				Interrupts: []string{"lr-1"},
			},
		},
	}

	got := buildResumeResponses(reply, state, openBeforeAppend)
	want := map[string]any{
		"lr-2": map[string]any{"output": "approved"},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("buildResumeResponses() with pre-append snapshot mismatch (-want +got):\n%s", diff)
	}

	// Confirm the post-append session no longer considers lr-2 open, which
	// is why snapshotting after appendMessageToSession missed the resume.
	openAfterAppend := openLongRunningCallIDs(sess)
	if _, ok := openAfterAppend["lr-2"]; ok {
		t.Errorf("expected lr-2 to be marked answered in openAfterAppend, got %v", openAfterAppend)
	}
}
