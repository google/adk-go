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
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/platform"
	adka2a "google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

// peerTestContext returns an invocation context for agent "remote" on branch "main".
func peerTestContext(t *testing.T) agent.InvocationContext {
	t.Helper()
	return peerTestContextOn(t, t.Context())
}

// peerTestContextOn returns the invocation context of peerTestContext built on ctx.
func peerTestContextOn(t *testing.T, ctx context.Context) agent.InvocationContext {
	t.Helper()
	agnt, err := agent.New(agent.Config{Name: "remote"})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}
	return icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{Branch: "main", Agent: agnt})
}

// convertPeer converts input with a test invocation context and fails the test on an error.
func convertPeer(t *testing.T, input a2a.Event, conv adka2a.A2APartConverter) *session.Event {
	t.Helper()
	got, err := adka2a.ToSessionEventWithParts(peerTestContext(t), input, conv)
	if err != nil {
		t.Fatalf("ToSessionEventWithParts() error = %v, want nil", err)
	}
	return got
}

func textMessage(text string) *a2a.Message {
	return a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart(text))
}

// rawTextPlainPart returns a raw A2A part with media type text/plain holding s.
func rawTextPlainPart(s string) *a2a.Part {
	p := a2a.NewRawPart([]byte(s))
	p.MediaType = "text/plain"
	return p
}

// longRunningCallPart returns a function call data part with the given id and
// name, marked long-running.
func longRunningCallPart(id, name string) *a2a.Part {
	p := a2a.NewDataPart(map[string]any{"id": id, "name": name, "args": map[string]any{}})
	p.Metadata = map[string]any{"adk_type": "function_call", "adk_is_long_running": true}
	return p
}

// Fails if: the conversion fails or panics when ctx is nil, or the event's
// author is not "a2a agent", its branch is set, or its invocation id is empty.
func TestToSessionEventWithParts_NilContext(t *testing.T) {
	testCases := []struct {
		name      string
		input     a2a.Event
		wantParts []*genai.Part
	}{
		{
			name:      "message",
			input:     &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{a2a.NewTextPart("hello")}},
			wantParts: []*genai.Part{{Text: "hello"}},
		},
		{
			name: "completed task",
			input: &a2a.Task{
				ID: "t", ContextID: "c",
				Artifacts: []*a2a.Artifact{{ID: "a1", Parts: a2a.ContentParts{a2a.NewTextPart("hello")}}},
				Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
			},
			wantParts: []*genai.Part{{Text: "hello"}},
		},
		{
			name: "artifact update",
			input: &a2a.TaskArtifactUpdateEvent{
				TaskID: "t", ContextID: "c",
				Artifact:  &a2a.Artifact{ID: "a1", Parts: a2a.ContentParts{a2a.NewTextPart("hello")}},
				LastChunk: true,
			},
			wantParts: []*genai.Part{{Text: "hello"}},
		},
		{
			name: "working status update",
			input: &a2a.TaskStatusUpdateEvent{
				TaskID: "t", ContextID: "c",
				Status: a2a.TaskStatus{State: a2a.TaskStateWorking, Message: textMessage("hello")},
			},
			wantParts: []*genai.Part{{Text: "hello", Thought: true}},
		},
		{
			name: "completed status update",
			input: &a2a.TaskStatusUpdateEvent{
				TaskID: "t", ContextID: "c",
				Status: a2a.TaskStatus{State: a2a.TaskStateCompleted, Message: textMessage("hello")},
			},
			wantParts: []*genai.Part{{Text: "hello"}},
		},
		{
			name: "auth-required status update without message",
			input: &a2a.TaskStatusUpdateEvent{
				TaskID: "t", ContextID: "c",
				Status: a2a.TaskStatus{State: a2a.TaskStateAuthRequired},
			},
			wantParts: nil,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := adka2a.ToSessionEventWithParts(nil, tc.input, nil)
			if err != nil {
				t.Fatalf("ToSessionEventWithParts(nil, ...) error = %v, want nil", err)
			}
			if got == nil {
				t.Fatal("ToSessionEventWithParts(nil, ...) = nil, want an event")
			}
			if got.Author != "a2a agent" {
				t.Errorf("Author = %q, want %q", got.Author, "a2a agent")
			}
			if got.Branch != "" {
				t.Errorf("Branch = %q, want empty", got.Branch)
			}
			if got.InvocationID == "" {
				t.Error("InvocationID is empty, want a fresh id")
			}
			var gotParts []*genai.Part
			if got.Content != nil {
				gotParts = got.Content.Parts
			}
			if diff := cmp.Diff(tc.wantParts, gotParts); diff != "" {
				t.Errorf("parts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: a task's status message is used in every state, so a submitted task
// gives an event, or a failed task whose artifacts have parts also gets the
// status text as content.
func TestToSessionEventWithParts_TaskStatusMessageUnused(t *testing.T) {
	t.Run("submitted task", func(t *testing.T) {
		got := convertPeer(t, &a2a.Task{
			ID: "t", ContextID: "c",
			Status: a2a.TaskStatus{State: a2a.TaskStateSubmitted, Message: textMessage("status")},
		}, nil)
		if got != nil {
			t.Errorf("ToSessionEventWithParts() = %+v, want nil", got)
		}
	})
	t.Run("failed task with artifact parts", func(t *testing.T) {
		got := convertPeer(t, &a2a.Task{
			ID: "t", ContextID: "c",
			Artifacts: []*a2a.Artifact{{ID: "a1", Parts: a2a.ContentParts{a2a.NewTextPart("art")}}},
			Status:    a2a.TaskStatus{State: a2a.TaskStateFailed, Message: textMessage("status")},
		}, nil)
		if diff := cmp.Diff([]*genai.Part{{Text: "art"}}, got.Content.Parts); diff != "" {
			t.Errorf("parts mismatch (-want +got):\n%s", diff)
		}
		if got.ErrorMessage != "status" {
			t.Errorf("ErrorMessage = %q, want %q", got.ErrorMessage, "status")
		}
		if !got.Actions.SkipSummarization {
			t.Error("SkipSummarization = false, want true")
		}
	})
}

// Fails if: an artifact update's Partial is !LastChunk instead of
// Append || !LastChunk, so append plus last chunk is not partial.
func TestToSessionEventWithParts_ArtifactUpdatePartial(t *testing.T) {
	got := convertPeer(t, &a2a.TaskArtifactUpdateEvent{
		TaskID: "t", ContextID: "c",
		Artifact: &a2a.Artifact{ID: "a1", Parts: a2a.ContentParts{a2a.NewTextPart("x")}},
		Append:   true, LastChunk: true,
	}, nil)
	if !got.Partial {
		t.Error("Partial = false, want true for append plus last chunk")
	}
	if diff := cmp.Diff([]*genai.Part{{Text: "x"}}, got.Content.Parts); diff != "" {
		t.Errorf("parts mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: the valid-looking fields of an invalid adk_actions value are
// applied (a value that is not a boolean, a number other than 0 or 1, both
// skip-summarization spellings), or an invalid value fails the conversion.
func TestToSessionEventWithParts_PeerActionsInvalid(t *testing.T) {
	testCases := []struct {
		name string
		meta map[string]any
	}{
		{name: "not JSON", meta: map[string]any{"adk_actions": "not-json"}},
		{name: "not a map", meta: map[string]any{"adk_actions": []any{true}}},
		{name: "value not a bool", meta: map[string]any{"adk_actions": map[string]any{"escalate": "maybe", "skipSummarization": true}}},
		{name: "number other than 0 or 1", meta: map[string]any{"adk_actions": map[string]any{"escalate": float64(2), "skipSummarization": true}}},
		{name: "both skip spellings", meta: map[string]any{"adk_actions": map[string]any{"escalate": true, "skip_summarization": true, "skipSummarization": true}}},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := convertPeer(t, &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{a2a.NewTextPart("hi")}, Metadata: tc.meta}, nil)
			if diff := cmp.Diff([]*genai.Part{{Text: "hi"}}, got.Content.Parts); diff != "" {
				t.Errorf("parts mismatch (-want +got):\n%s", diff)
			}
			if got.Actions.Escalate || got.Actions.SkipSummarization {
				t.Errorf("Actions = %+v, want no peer action applied", got.Actions)
			}
		})
	}
}

// Fails if: an explicit false counts as an absent action, so a part-less
// artifact update that carries it gives no event, or the action-only event is
// partial.
func TestToSessionEventWithParts_PeerActionsExplicitFalse(t *testing.T) {
	got := convertPeer(t, &a2a.TaskArtifactUpdateEvent{
		TaskID: "t", ContextID: "c",
		Artifact:  &a2a.Artifact{ID: "a1", Metadata: map[string]any{"adk_actions": map[string]any{"escalate": false}}},
		LastChunk: true,
	}, nil)
	if got == nil {
		t.Fatal("ToSessionEventWithParts() = nil, want an action-only event")
	}
	if got.Content != nil {
		t.Errorf("Content = %+v, want nil", got.Content)
	}
	if got.Actions.Escalate || got.Actions.SkipSummarization {
		t.Errorf("Actions = %+v, want Escalate and SkipSummarization false", got.Actions)
	}
	if got.Partial {
		t.Error("Partial = true, want false")
	}
}

// Fails if: the boolean parsing of adk_actions stops accepting a lax boolean
// form ("yes", "TRUE", 1, "off", "t", a Go int), or the string "off" counts as
// absent.
func TestToSessionEventWithParts_PeerActionsLaxBool(t *testing.T) {
	testCases := []struct {
		name         string
		actions      map[string]any
		wantEscalate bool
		wantSkip     bool
	}{
		{name: "string yes", actions: map[string]any{"escalate": "yes"}, wantEscalate: true},
		{name: "string TRUE", actions: map[string]any{"escalate": "TRUE"}, wantEscalate: true},
		{name: "number one", actions: map[string]any{"skipSummarization": float64(1)}, wantSkip: true},
		{name: "string off", actions: map[string]any{"escalate": "off", "skip_summarization": "t"}, wantSkip: true},
		{name: "Go int one and zero", actions: map[string]any{"escalate": 1, "skipSummarization": 0}, wantEscalate: true},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := convertPeer(t, &a2a.Message{
				ID: "m", Role: a2a.MessageRoleAgent,
				Parts:    a2a.ContentParts{a2a.NewTextPart("hi")},
				Metadata: map[string]any{"adk_actions": tc.actions},
			}, nil)
			if got.Actions.Escalate != tc.wantEscalate || got.Actions.SkipSummarization != tc.wantSkip {
				t.Errorf("Actions = {Escalate: %v, SkipSummarization: %v}, want {%v, %v}",
					got.Actions.Escalate, got.Actions.SkipSummarization, tc.wantEscalate, tc.wantSkip)
			}
		})
	}
	t.Run("string false is an explicit action", func(t *testing.T) {
		got := convertPeer(t, &a2a.TaskArtifactUpdateEvent{
			TaskID: "t", ContextID: "c",
			Artifact:  &a2a.Artifact{ID: "a1", Metadata: map[string]any{"adk_actions": `{"escalate": "off"}`}},
			LastChunk: true,
		}, nil)
		if got == nil {
			t.Fatal("ToSessionEventWithParts() = nil, want an action-only event")
		}
	})
}

// Fails if: the flat adk_escalate key overrides a valid adk_actions or fills a
// field it leaves out (cases 1 and 2), or an invalid adk_actions hides the flat
// key (case 3).
func TestToSessionEventWithParts_PeerActionsWinOverFlatKey(t *testing.T) {
	testCases := []struct {
		name         string
		meta         map[string]any
		wantEscalate bool
		wantSkip     bool
	}{
		{
			name:         "explicit false wins over the flat key",
			meta:         map[string]any{"adk_actions": map[string]any{"escalate": false}, "adk_escalate": true},
			wantEscalate: false,
		},
		{
			name:         "flat key does not fill a field adk_actions leaves out",
			meta:         map[string]any{"adk_actions": map[string]any{"skipSummarization": true}, "adk_escalate": true},
			wantEscalate: false,
			wantSkip:     true,
		},
		{
			name:         "invalid adk_actions counts as absent",
			meta:         map[string]any{"adk_actions": "not-json", "adk_escalate": true},
			wantEscalate: true,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := convertPeer(t, &a2a.Message{
				ID: "m", Role: a2a.MessageRoleAgent,
				Parts:    a2a.ContentParts{a2a.NewTextPart("hi")},
				Metadata: tc.meta,
			}, nil)
			if got.Actions.Escalate != tc.wantEscalate || got.Actions.SkipSummarization != tc.wantSkip {
				t.Errorf("Actions = {Escalate: %v, SkipSummarization: %v}, want {%v, %v}",
					got.Actions.Escalate, got.Actions.SkipSummarization, tc.wantEscalate, tc.wantSkip)
			}
		})
	}
}

// Fails if: a later source's actions do not overwrite an earlier source's field
// by field (for example escalate merged with ||), or an unused status message
// contributes its actions.
func TestToSessionEventWithParts_TaskActionsMergeOrder(t *testing.T) {
	t.Run("later sources overwrite field by field", func(t *testing.T) {
		got := convertPeer(t, &a2a.Task{
			ID: "t", ContextID: "c",
			Artifacts: []*a2a.Artifact{
				{ID: "a1", Metadata: map[string]any{"adk_actions": map[string]any{"escalate": true, "skipSummarization": true}}},
				{ID: "a2", Metadata: map[string]any{"adk_actions": map[string]any{"escalate": false}}},
			},
			Status: a2a.TaskStatus{
				State:   a2a.TaskStateInputRequired,
				Message: &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Metadata: map[string]any{"adk_actions": map[string]any{"skipSummarization": false}}},
			},
		}, nil)
		if got.Actions.Escalate || got.Actions.SkipSummarization {
			t.Errorf("Actions = %+v, want Escalate and SkipSummarization false", got.Actions)
		}
		if got.Content != nil {
			t.Errorf("Content = %+v, want nil", got.Content)
		}
	})
	t.Run("unused status message adds no actions", func(t *testing.T) {
		got := convertPeer(t, &a2a.Task{
			ID: "t", ContextID: "c",
			Artifacts: []*a2a.Artifact{{
				ID:       "a1",
				Parts:    a2a.ContentParts{a2a.NewTextPart("art")},
				Metadata: map[string]any{"adk_actions": map[string]any{"escalate": false}},
			}},
			Status: a2a.TaskStatus{
				State: a2a.TaskStateFailed,
				Message: &a2a.Message{
					ID: "m", Role: a2a.MessageRoleAgent,
					Parts:    a2a.ContentParts{a2a.NewTextPart("status")},
					Metadata: map[string]any{"adk_actions": map[string]any{"escalate": true}},
				},
			},
		}, nil)
		if got.Actions.Escalate || !got.Actions.SkipSummarization {
			t.Errorf("Actions = %+v, want Escalate false and SkipSummarization true", got.Actions)
		}
		if diff := cmp.Diff([]*genai.Part{{Text: "art"}}, got.Content.Parts); diff != "" {
			t.Errorf("parts mismatch (-want +got):\n%s", diff)
		}
	})
}

// Fails if: one of the five GenAI fields is not restored from a JSON string
// value.
func TestToSessionEventWithParts_GenAIMetadataAllFields(t *testing.T) {
	got := convertPeer(t, &a2a.Message{
		ID: "m", Role: a2a.MessageRoleAgent,
		Parts: a2a.ContentParts{a2a.NewTextPart("hi")},
		Metadata: map[string]any{
			"adk_grounding_metadata": `{"webSearchQueries":["q"]}`,
			"adk_usage_metadata":     `{"promptTokenCount":3}`,
			"adk_citation_metadata":  `{"citations":[{"title":"T"}]}`,
			"adk_custom_metadata":    `{"k":"v"}`,
			"adk_error_code":         "E1",
		},
	}, nil)
	want := model.LLMResponse{
		Content:           genai.NewContentFromParts([]*genai.Part{{Text: "hi"}}, genai.RoleModel),
		GroundingMetadata: &genai.GroundingMetadata{WebSearchQueries: []string{"q"}},
		UsageMetadata:     &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 3},
		CitationMetadata:  &genai.CitationMetadata{Citations: []*genai.Citation{{Title: "T"}}},
		CustomMetadata:    map[string]any{"k": "v"},
		ErrorCode:         "E1",
		TurnComplete:      true,
	}
	if diff := cmp.Diff(want, got.LLMResponse); diff != "" {
		t.Errorf("LLMResponse mismatch (-want +got):\n%s", diff)
	}
}

// An adk_error_code value is a plain code or a JSON string literal that
// encodes one; every other string is the code as written.
// Fails if: the code is read without decoding a JSON string literal, decoded
// by stripping quotes, decoded into any JSON value, or taken from a value that
// is not a string.
func TestToSessionEventWithParts_ErrorCodeForms(t *testing.T) {
	testCases := []struct {
		name  string
		value any
		want  string
	}{
		{name: "a JSON string literal with an escape is decoded", value: `"E\u0031"`, want: "E1"},
		{name: "a numeric code stays as written", value: `500`, want: "500"},
		{name: "an object string stays as written", value: `{"reason":"x"}`, want: `{"reason":"x"}`},
		{name: "JSON null gives no code", value: `null`, want: ""},
		{name: "a non-string value gives no code", value: float64(500), want: ""},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := convertPeer(t, &a2a.TaskArtifactUpdateEvent{
				TaskID: "t", ContextID: "c",
				Artifact: &a2a.Artifact{
					ID:       "a1",
					Parts:    a2a.ContentParts{a2a.NewTextPart("x")},
					Metadata: map[string]any{"adk_error_code": tc.value},
				},
				LastChunk: true,
			}, nil)
			if got.ErrorCode != tc.want {
				t.Errorf("ErrorCode = %q, want %q", got.ErrorCode, tc.want)
			}
		})
	}
}

// Fails if: a task's GenAI fields are merged across sources or taken from a
// later source, instead of from the first source that yields any.
func TestToSessionEventWithParts_GenAIMetadataFirstSource(t *testing.T) {
	got := convertPeer(t, &a2a.Task{
		ID: "t", ContextID: "c",
		Artifacts: []*a2a.Artifact{{
			ID:       "a1",
			Parts:    a2a.ContentParts{a2a.NewTextPart("a")},
			Metadata: map[string]any{"adk_grounding_metadata": map[string]any{"webSearchQueries": []any{"q"}}},
		}, {
			ID:       "a2",
			Parts:    a2a.ContentParts{a2a.NewTextPart("b")},
			Metadata: map[string]any{"adk_grounding_metadata": map[string]any{"webSearchQueries": []any{"later"}}},
		}},
		Status: a2a.TaskStatus{
			State: a2a.TaskStateCompleted,
			Message: &a2a.Message{
				ID: "m", Role: a2a.MessageRoleAgent,
				Parts:    a2a.ContentParts{a2a.NewTextPart("s")},
				Metadata: map[string]any{"adk_custom_metadata": map[string]any{"k": "v"}},
			},
		},
	}, nil)
	if diff := cmp.Diff(&genai.GroundingMetadata{WebSearchQueries: []string{"q"}}, got.GroundingMetadata); diff != "" {
		t.Errorf("GroundingMetadata mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string]any{"a2a:task_id": "t", "a2a:context_id": "c"}, got.CustomMetadata); diff != "" {
		t.Errorf("CustomMetadata mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: the first-source check of a task's GenAI fields looks at some of
// the five fields only, so an artifact that yields only the citation, the
// error code, the custom or the usage metadata does not stop the status
// message's grounding from replacing it.
func TestToSessionEventWithParts_GenAIMetadataFirstSourceAnyField(t *testing.T) {
	artifact := func(id string, meta map[string]any) *a2a.Artifact {
		return &a2a.Artifact{ID: a2a.ArtifactID(id), Parts: a2a.ContentParts{a2a.NewTextPart(id)}, Metadata: meta}
	}
	testCases := []struct {
		name      string
		artifacts []*a2a.Artifact
		want      model.LLMResponse
	}{
		{
			name: "first of two artifacts",
			artifacts: []*a2a.Artifact{
				artifact("a1", map[string]any{"adk_grounding_metadata": `{"webSearchQueries":["first"]}`}),
				artifact("a2", map[string]any{"adk_grounding_metadata": `{"webSearchQueries":["second"]}`}),
			},
			want: model.LLMResponse{
				GroundingMetadata: &genai.GroundingMetadata{WebSearchQueries: []string{"first"}},
				CustomMetadata:    map[string]any{"a2a:task_id": "t", "a2a:context_id": "c"},
			},
		},
		{
			name:      "citation only",
			artifacts: []*a2a.Artifact{artifact("a1", map[string]any{"adk_citation_metadata": `{"citations":[{"title":"T"}]}`})},
			want: model.LLMResponse{
				CitationMetadata: &genai.CitationMetadata{Citations: []*genai.Citation{{Title: "T"}}},
				CustomMetadata:   map[string]any{"a2a:task_id": "t", "a2a:context_id": "c"},
			},
		},
		{
			name:      "error code only",
			artifacts: []*a2a.Artifact{artifact("a1", map[string]any{"adk_error_code": "E1"})},
			want: model.LLMResponse{
				ErrorCode:      "E1",
				CustomMetadata: map[string]any{"a2a:task_id": "t", "a2a:context_id": "c"},
			},
		},
		{
			name:      "custom only",
			artifacts: []*a2a.Artifact{artifact("a1", map[string]any{"adk_custom_metadata": `{"k":"v"}`})},
			want: model.LLMResponse{
				CustomMetadata: map[string]any{"k": "v", "a2a:task_id": "t", "a2a:context_id": "c"},
			},
		},
		{
			name:      "usage only",
			artifacts: []*a2a.Artifact{artifact("a1", map[string]any{"adk_usage_metadata": `{"promptTokenCount":3}`})},
			want: model.LLMResponse{
				UsageMetadata:  &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 3},
				CustomMetadata: map[string]any{"a2a:task_id": "t", "a2a:context_id": "c"},
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := convertPeer(t, &a2a.Task{
				ID: "t", ContextID: "c",
				Artifacts: tc.artifacts,
				Status: a2a.TaskStatus{
					State: a2a.TaskStateCompleted,
					Message: &a2a.Message{
						ID: "m", Role: a2a.MessageRoleAgent,
						Parts:    a2a.ContentParts{a2a.NewTextPart("s")},
						Metadata: map[string]any{"adk_grounding_metadata": `{"webSearchQueries":["status"]}`},
					},
				},
			}, nil)
			gotFields := model.LLMResponse{
				GroundingMetadata: got.GroundingMetadata,
				UsageMetadata:     got.UsageMetadata,
				CitationMetadata:  got.CitationMetadata,
				CustomMetadata:    got.CustomMetadata,
				ErrorCode:         got.ErrorCode,
			}
			if diff := cmp.Diff(tc.want, gotFields); diff != "" {
				t.Errorf("GenAI fields mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: a message, or a task or status update in a state that ends the
// interaction, gives an event when the part converter drops every part it
// had, instead of only when it had no part to convert.
func TestToSessionEventWithParts_PartConverterDropsAll(t *testing.T) {
	dropAll := func(context.Context, a2a.Event, *a2a.Part) ([]*genai.Part, error) { return nil, nil }
	testCases := []struct {
		name  string
		input a2a.Event
	}{
		{
			name:  "message parts",
			input: &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{a2a.NewTextPart("x")}},
		},
		{
			name: "task artifact parts",
			input: &a2a.Task{
				ID: "t", ContextID: "c",
				Artifacts: []*a2a.Artifact{{ID: "a1", Parts: a2a.ContentParts{a2a.NewTextPart("x")}}},
				Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
			},
		},
		{
			name: "task status message parts",
			input: &a2a.Task{
				ID: "t", ContextID: "c",
				Status: a2a.TaskStatus{State: a2a.TaskStateCompleted, Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("x"))},
			},
		},
		{
			name: "status update message parts",
			input: &a2a.TaskStatusUpdateEvent{
				TaskID: "t", ContextID: "c",
				Status: a2a.TaskStatus{State: a2a.TaskStateCompleted, Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("x"))},
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := convertPeer(t, tc.input, dropAll)
			if got != nil {
				t.Errorf("ToSessionEventWithParts() = %+v, want nil", got)
			}
		})
	}
}

// Fails if: a part-less status update in a state that ends or pauses the
// interaction gives no event, gives a partial one or one without TurnComplete,
// or a failed one lacks the error message "a2a task failed".
func TestToSessionEventWithParts_BoundaryStatesEmpty(t *testing.T) {
	testCases := []struct {
		state            a2a.TaskState
		wantErrorMessage string
	}{
		{state: a2a.TaskStateCompleted},
		{state: a2a.TaskStateFailed, wantErrorMessage: "a2a task failed"},
		{state: a2a.TaskStateCanceled},
		{state: a2a.TaskStateRejected},
		{state: a2a.TaskStateAuthRequired},
	}
	for _, tc := range testCases {
		t.Run(string(tc.state), func(t *testing.T) {
			got := convertPeer(t, &a2a.TaskStatusUpdateEvent{TaskID: "t", ContextID: "c", Status: a2a.TaskStatus{State: tc.state}}, nil)
			if got == nil {
				t.Fatal("ToSessionEventWithParts() = nil, want an event without content")
			}
			if got.Content != nil {
				t.Errorf("Content = %+v, want nil", got.Content)
			}
			if !got.TurnComplete {
				t.Error("TurnComplete = false, want true")
			}
			if got.Partial {
				t.Error("Partial = true, want false")
			}
			if got.ErrorMessage != tc.wantErrorMessage {
				t.Errorf("ErrorMessage = %q, want %q", got.ErrorMessage, tc.wantErrorMessage)
			}
		})
	}
}

// Fails if: a part converter error is skipped, or is not wrapped with %w, or an
// event is returned with the error.
func TestToSessionEventWithParts_PartConverterError(t *testing.T) {
	errBoom := errors.New("boom")
	failing := func(context.Context, a2a.Event, *a2a.Part) ([]*genai.Part, error) { return nil, errBoom }
	input := &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{a2a.NewTextPart("x")}}

	got, err := adka2a.ToSessionEventWithParts(peerTestContext(t), input, failing)

	if !errors.Is(err, errBoom) {
		t.Errorf("ToSessionEventWithParts() error = %v, want it to wrap %v", err, errBoom)
	}
	if got != nil {
		t.Errorf("ToSessionEventWithParts() = %+v, want nil", got)
	}
}

// Fails if: the peer's custom metadata is restored without dropping internal
// keys (__adk_internal_ and adk.workflow. prefixes).
func TestToSessionEventWithParts_InternalMetadataDropped(t *testing.T) {
	got := convertPeer(t, &a2a.Message{
		ID: "m", Role: a2a.MessageRoleAgent, TaskID: "t", ContextID: "c",
		Parts: a2a.ContentParts{a2a.NewTextPart("hi")},
		Metadata: map[string]any{"adk_custom_metadata": map[string]any{
			"__adk_internal_foo": 1,
			"adk.workflow.node":  "n1",
			"public":             "ok",
		}},
	}, nil)
	want := map[string]any{"public": "ok", "a2a:task_id": "t", "a2a:context_id": "c"}
	if diff := cmp.Diff(want, got.CustomMetadata); diff != "" {
		t.Errorf("CustomMetadata mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: a nil event, a typed nil of one of the four types, or an artifact
// update without an artifact gives no error.
func TestToSessionEventWithParts_NilInputs(t *testing.T) {
	testCases := []struct {
		name  string
		input a2a.Event
	}{
		{name: "untyped nil", input: nil},
		{name: "nil message", input: (*a2a.Message)(nil)},
		{name: "nil task", input: (*a2a.Task)(nil)},
		{name: "nil status update", input: (*a2a.TaskStatusUpdateEvent)(nil)},
		{name: "nil artifact update", input: (*a2a.TaskArtifactUpdateEvent)(nil)},
		{name: "artifact update without artifact", input: &a2a.TaskArtifactUpdateEvent{TaskID: "t", ContextID: "c"}},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := adka2a.ToSessionEventWithParts(peerTestContext(t), tc.input, nil)
			if err == nil {
				t.Error("ToSessionEventWithParts() error = nil, want an error")
			}
			if got != nil {
				t.Errorf("ToSessionEventWithParts() = %+v, want nil", got)
			}
		})
	}
}

// Fails if: the synthetic required-input call is not made, replaces a part
// other than the last one with a usable prompt, takes a non-object or empty
// data blob as a prompt, reads only one of the two blob forms, or is made when
// the event already has a long-running id.
func TestToSessionEventWithParts_RequiredInputCall(t *testing.T) {
	blob := func(s string) *a2a.Part {
		p := a2a.NewRawPart([]byte(s))
		p.MediaType = "text/plain"
		return p
	}
	inputRequiredTask := func(p *a2a.Part) *a2a.Task {
		return &a2a.Task{
			ID: "t", ContextID: "c",
			Status: a2a.TaskStatus{State: a2a.TaskStateInputRequired, Message: a2a.NewMessage(a2a.MessageRoleAgent, p)},
		}
	}

	t.Run("auth-required update with a trailing image", func(t *testing.T) {
		img := a2a.NewRawPart([]byte("img"))
		img.MediaType = "image/png"
		got := convertPeer(t, &a2a.TaskStatusUpdateEvent{
			TaskID: "t", ContextID: "c",
			Status: a2a.TaskStatus{State: a2a.TaskStateAuthRequired, Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("please login"), img)},
		}, nil)
		if len(got.Content.Parts) != 2 {
			t.Fatalf("len(parts) = %d, want 2", len(got.Content.Parts))
		}
		call := got.Content.Parts[0].FunctionCall
		if call == nil || call.ID == "" {
			t.Fatalf("part 0 = %+v, want a function call with an id", got.Content.Parts[0])
		}
		if call.Name != "mock_function_call_for_required_user_auth" {
			t.Errorf("call name = %q, want %q", call.Name, "mock_function_call_for_required_user_auth")
		}
		if diff := cmp.Diff(map[string]any{"auth_required": "please login"}, call.Args); diff != "" {
			t.Errorf("call args mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(&genai.Blob{MIMEType: "image/png", Data: []byte("img")}, got.Content.Parts[1].InlineData); diff != "" {
			t.Errorf("part 1 mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{call.ID}, got.LongRunningToolIDs); diff != "" {
			t.Errorf("LongRunningToolIDs mismatch (-want +got):\n%s", diff)
		}
	})

	for _, tc := range []struct{ name, blob string }{
		{name: "bare data blob", blob: `<a2a_datapart_json>{"prompt":"enter pin"}</a2a_datapart_json>`},
		{name: "wrapper data blob", blob: `<a2a_datapart_json>{"data":{"prompt":"enter pin"},"kind":"data"}</a2a_datapart_json>`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := convertPeer(t, inputRequiredTask(blob(tc.blob)), nil)
			if len(got.Content.Parts) != 1 || got.Content.Parts[0].FunctionCall == nil {
				t.Fatalf("parts = %+v, want one function call", got.Content.Parts)
			}
			call := got.Content.Parts[0].FunctionCall
			if call.Name != "mock_function_call_for_required_user_input" {
				t.Errorf("call name = %q, want %q", call.Name, "mock_function_call_for_required_user_input")
			}
			if diff := cmp.Diff(map[string]any{"input_required": map[string]any{"prompt": "enter pin"}}, call.Args); diff != "" {
				t.Errorf("call args mismatch (-want +got):\n%s", diff)
			}
		})
	}

	t.Run("non-object data blob is not a prompt", func(t *testing.T) {
		const x = `<a2a_datapart_json>[1, 2, 3]</a2a_datapart_json>`
		got := convertPeer(t, inputRequiredTask(blob(x)), nil)
		want := []*genai.Part{{InlineData: &genai.Blob{MIMEType: "text/plain", Data: []byte(x)}}}
		if diff := cmp.Diff(want, got.Content.Parts); diff != "" {
			t.Errorf("parts mismatch (-want +got):\n%s", diff)
		}
		if got.LongRunningToolIDs != nil {
			t.Errorf("LongRunningToolIDs = %v, want nil", got.LongRunningToolIDs)
		}
	})

	t.Run("empty data object is not a prompt", func(t *testing.T) {
		const x = `<a2a_datapart_json>{}</a2a_datapart_json>`
		got := convertPeer(t, inputRequiredTask(blob(x)), nil)
		want := []*genai.Part{{InlineData: &genai.Blob{MIMEType: "text/plain", Data: []byte(x)}}}
		if diff := cmp.Diff(want, got.Content.Parts); diff != "" {
			t.Errorf("parts mismatch (-want +got):\n%s", diff)
		}
		if got.LongRunningToolIDs != nil {
			t.Errorf("LongRunningToolIDs = %v, want nil", got.LongRunningToolIDs)
		}
	})

	t.Run("last of two text prompts becomes the call", func(t *testing.T) {
		ctx := peerTestContextOn(t, platform.WithUUIDProvider(t.Context(), func() string { return "uuid-1" }))
		input := &a2a.Task{
			ID: "t", ContextID: "c",
			Status: a2a.TaskStatus{
				State:   a2a.TaskStateInputRequired,
				Message: a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("Part 1"), a2a.NewTextPart("Part 2")),
			},
		}
		got, err := adka2a.ToSessionEventWithParts(ctx, input, nil)
		if err != nil {
			t.Fatalf("ToSessionEventWithParts() error = %v, want nil", err)
		}
		want := []*genai.Part{
			{Text: "Part 1"},
			{FunctionCall: &genai.FunctionCall{
				ID:   "uuid-1",
				Name: "mock_function_call_for_required_user_input",
				Args: map[string]any{"input_required": "Part 2"},
			}},
		}
		if diff := cmp.Diff(want, got.Content.Parts); diff != "" {
			t.Errorf("parts mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"uuid-1"}, got.LongRunningToolIDs); diff != "" {
			t.Errorf("LongRunningToolIDs mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("existing long-running id stops the call", func(t *testing.T) {
		lr := a2a.NewDataPart(map[string]any{"id": "lr-1", "name": "approve", "args": map[string]any{}})
		lr.Metadata = map[string]any{"adk_type": "function_call", "adk_is_long_running": true}
		got := convertPeer(t, &a2a.TaskStatusUpdateEvent{
			TaskID: "t", ContextID: "c",
			Status: a2a.TaskStatus{State: a2a.TaskStateInputRequired, Message: a2a.NewMessage(a2a.MessageRoleAgent, lr, a2a.NewTextPart("please approve"))},
		}, nil)
		if len(got.Content.Parts) != 2 {
			t.Fatalf("len(parts) = %d, want 2", len(got.Content.Parts))
		}
		if call := got.Content.Parts[0].FunctionCall; call == nil || call.ID != "lr-1" {
			t.Errorf("part 0 = %+v, want function call lr-1", got.Content.Parts[0])
		}
		if got.Content.Parts[1].Text != "please approve" {
			t.Errorf("part 1 text = %q, want %q", got.Content.Parts[1].Text, "please approve")
		}
		if diff := cmp.Diff([]string{"lr-1"}, got.LongRunningToolIDs); diff != "" {
			t.Errorf("LongRunningToolIDs mismatch (-want +got):\n%s", diff)
		}
	})
}

// Fails if: long-running ids are collected for only some of the four inputs, or
// a flag other than the boolean true (the string "true", false) marks a part
// long-running.
func TestToSessionEventWithParts_LongRunningIDsAllInputs(t *testing.T) {
	toCall := func(context.Context, a2a.Event, *a2a.Part) ([]*genai.Part, error) {
		return []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "call-1", Name: "wait"}}}, nil
	}
	part := func(flag any) *a2a.Part {
		p := a2a.NewTextPart("x")
		p.Metadata = map[string]any{"adk_is_long_running": flag}
		return p
	}
	message := func(flag any) *a2a.Message {
		return &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{part(flag)}}
	}
	statusUpdate := func(state a2a.TaskState) *a2a.TaskStatusUpdateEvent {
		return &a2a.TaskStatusUpdateEvent{TaskID: "t", ContextID: "c", Status: a2a.TaskStatus{State: state, Message: a2a.NewMessage(a2a.MessageRoleAgent, part(true))}}
	}
	task := func(state a2a.TaskState) *a2a.Task {
		return &a2a.Task{ID: "t", ContextID: "c", Artifacts: []*a2a.Artifact{{ID: "a1", Parts: a2a.ContentParts{part(true)}}}, Status: a2a.TaskStatus{State: state}}
	}

	testCases := []struct {
		name      string
		input     a2a.Event
		wantIDs   []string
		wantParts int
	}{
		{name: "message", input: message(true), wantIDs: []string{"call-1"}, wantParts: 1},
		{
			name: "artifact update",
			input: &a2a.TaskArtifactUpdateEvent{
				TaskID: "t", ContextID: "c",
				Artifact:  &a2a.Artifact{ID: "a1", Parts: a2a.ContentParts{part(true)}},
				LastChunk: true,
			},
			wantIDs:   []string{"call-1"},
			wantParts: 1,
		},
		{name: "working status update", input: statusUpdate(a2a.TaskStateWorking), wantIDs: []string{"call-1"}, wantParts: 1},
		{name: "input-required status update", input: statusUpdate(a2a.TaskStateInputRequired), wantIDs: []string{"call-1"}, wantParts: 1},
		{name: "working task", input: task(a2a.TaskStateWorking), wantIDs: []string{"call-1"}, wantParts: 1},
		{name: "auth-required task", input: task(a2a.TaskStateAuthRequired), wantIDs: []string{"call-1"}, wantParts: 1},
		{name: "string flag", input: message("true"), wantIDs: nil, wantParts: 1},
		{name: "false flag", input: message(false), wantIDs: nil, wantParts: 1},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := convertPeer(t, tc.input, toCall)
			if diff := cmp.Diff(tc.wantIDs, got.LongRunningToolIDs); diff != "" {
				t.Errorf("LongRunningToolIDs mismatch (-want +got):\n%s", diff)
			}
			if len(got.Content.Parts) != tc.wantParts {
				t.Errorf("len(parts) = %d, want %d", len(got.Content.Parts), tc.wantParts)
			}
		})
	}
}

// Fails if: EventToMessage writes internal custom metadata keys to the message
// metadata, or writes adk_custom_metadata when only internal keys were present.
func TestEventToMessage_InternalMetadataDropped(t *testing.T) {
	t.Run("only internal keys", func(t *testing.T) {
		msg, err := adka2a.EventToMessage(&session.Event{LLMResponse: model.LLMResponse{
			CustomMetadata: map[string]any{"__adk_internal_restored": true, "adk.workflow.node": "n1"},
		}})
		if err != nil {
			t.Fatalf("EventToMessage() error = %v", err)
		}
		if v, ok := msg.Metadata["adk_custom_metadata"]; ok {
			t.Errorf("Metadata[adk_custom_metadata] = %v, want the key absent", v)
		}
	})
	t.Run("internal and public keys", func(t *testing.T) {
		msg, err := adka2a.EventToMessage(&session.Event{LLMResponse: model.LLMResponse{
			CustomMetadata: map[string]any{"__adk_internal_restored": true, "public": "ok"},
		}})
		if err != nil {
			t.Fatalf("EventToMessage() error = %v", err)
		}
		if diff := cmp.Diff(map[string]any{"public": "ok"}, msg.Metadata["adk_custom_metadata"]); diff != "" {
			t.Errorf("Metadata[adk_custom_metadata] mismatch (-want +got):\n%s", diff)
		}
	})
}

// Fails if: GenAI metadata alone makes an event, so a part-less working status
// update whose message carries only custom metadata gives one.
func TestToSessionEventWithParts_FB1_WorkingStatusNoParts(t *testing.T) {
	got := convertPeer(t, &a2a.TaskStatusUpdateEvent{
		TaskID: "t", ContextID: "c",
		Status: a2a.TaskStatus{
			State:   a2a.TaskStateWorking,
			Message: &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Metadata: map[string]any{"adk_custom_metadata": `{"step":1}`}},
		},
	}, nil)
	if got != nil {
		t.Errorf("ToSessionEventWithParts() = %+v, want nil", got)
	}
}

// Fails if: converting an artifact update writes the artifact's metadata keys
// into the update's metadata map or changes the artifact's map.
func TestToSessionEventWithParts_FB2_ArtifactUpdateMutatesArtifactMetadata(t *testing.T) {
	u := &a2a.TaskArtifactUpdateEvent{
		TaskID: "t", ContextID: "c",
		Artifact: &a2a.Artifact{
			ID:       "a1",
			Parts:    a2a.ContentParts{a2a.NewTextPart("hi")},
			Metadata: map[string]any{"adk_custom_metadata": map[string]any{"k": "v"}},
		},
		Metadata:  map[string]any{"x": "1"},
		LastChunk: true,
	}

	got := convertPeer(t, u, nil)

	if diff := cmp.Diff(map[string]any{"x": "1"}, u.Metadata); diff != "" {
		t.Errorf("update Metadata changed (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string]any{"adk_custom_metadata": map[string]any{"k": "v"}}, u.Artifact.Metadata); diff != "" {
		t.Errorf("artifact Metadata changed (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string]any{"k": "v", "a2a:task_id": "t", "a2a:context_id": "c"}, got.CustomMetadata); diff != "" {
		t.Errorf("CustomMetadata mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: the peer's custom metadata is copied after the A2A task and context
// ids, so a peer can replace a2a:task_id or a2a:context_id.
func TestToSessionEventWithParts_FB3_TaskIDContextIDNotOverwritten(t *testing.T) {
	got := convertPeer(t, &a2a.Message{
		ID: "m", Role: a2a.MessageRoleAgent, TaskID: "t", ContextID: "c",
		Parts:    a2a.ContentParts{a2a.NewTextPart("hi")},
		Metadata: map[string]any{"adk_custom_metadata": map[string]any{"a2a:task_id": "other", "a2a:context_id": "other"}},
	}, nil)
	if diff := cmp.Diff(map[string]any{"a2a:task_id": "t", "a2a:context_id": "c"}, got.CustomMetadata); diff != "" {
		t.Errorf("CustomMetadata mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: the task's own metadata counts as a peer action when deciding
// whether there is an event, so a submitted part-less task whose metadata holds
// adk_escalate gives one.
func TestToSessionEventWithParts_LegacyMetadataMakesNoEvent(t *testing.T) {
	got := convertPeer(t, &a2a.Task{
		ID: "t", ContextID: "c",
		Status:   a2a.TaskStatus{State: a2a.TaskStateSubmitted},
		Metadata: map[string]any{"adk_escalate": true},
	}, nil)
	if got != nil {
		t.Errorf("ToSessionEventWithParts() = %+v, want nil", got)
	}
}

// Fails if: a user message's content gets role model, or an agent message's
// content gets role user.
func TestToSessionEventWithParts_MessageRole(t *testing.T) {
	testCases := []struct {
		role a2a.MessageRole
		want string
	}{
		{role: a2a.MessageRoleUser, want: "user"},
		{role: a2a.MessageRoleAgent, want: "model"},
	}
	for _, tc := range testCases {
		t.Run(string(tc.role), func(t *testing.T) {
			got := convertPeer(t, &a2a.Message{ID: "m", Role: tc.role, Parts: a2a.ContentParts{a2a.NewTextPart("hi")}}, nil)
			if got.Content.Role != tc.want {
				t.Errorf("Content.Role = %q, want %q", got.Content.Role, tc.want)
			}
		})
	}
}

// Fails if: the peer actions of a part-less working status update's message do
// not make an event, or the action-only event is partial.
func TestToSessionEventWithParts_WorkingStatusUpdateActionOnly(t *testing.T) {
	got := convertPeer(t, &a2a.TaskStatusUpdateEvent{
		TaskID: "t", ContextID: "c",
		Status: a2a.TaskStatus{
			State:   a2a.TaskStateWorking,
			Message: &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Metadata: map[string]any{"adk_actions": map[string]any{"escalate": true}}},
		},
	}, nil)
	if got == nil {
		t.Fatal("ToSessionEventWithParts() = nil, want an action-only event")
	}
	if !got.Actions.Escalate {
		t.Error("Escalate = false, want true")
	}
	if got.Content != nil {
		t.Errorf("Content = %+v, want nil", got.Content)
	}
	if got.Partial {
		t.Error("Partial = true, want false")
	}
}

// Fails if: a status update does not restore the custom metadata, error code or
// usage metadata of its status message.
func TestToSessionEventWithParts_StatusUpdateGenAIMetadata(t *testing.T) {
	got := convertPeer(t, &a2a.TaskStatusUpdateEvent{
		TaskID: "t", ContextID: "c",
		Status: a2a.TaskStatus{
			State: a2a.TaskStateWorking,
			Message: &a2a.Message{
				ID: "m", Role: a2a.MessageRoleAgent,
				Parts: a2a.ContentParts{a2a.NewTextPart("step")},
				Metadata: map[string]any{
					"adk_custom_metadata": map[string]any{"k": "v"},
					"adk_error_code":      "E1",
					"adk_usage_metadata":  map[string]any{"promptTokenCount": 3},
				},
			},
		},
	}, nil)
	if diff := cmp.Diff(map[string]any{"k": "v", "a2a:task_id": "t", "a2a:context_id": "c"}, got.CustomMetadata); diff != "" {
		t.Errorf("CustomMetadata mismatch (-want +got):\n%s", diff)
	}
	if got.ErrorCode != "E1" {
		t.Errorf("ErrorCode = %q, want %q", got.ErrorCode, "E1")
	}
	if diff := cmp.Diff(&genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 3}, got.UsageMetadata); diff != "" {
		t.Errorf("UsageMetadata mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: a long-running flag on a part that does not convert to a function
// call adds a long-running id, or the part's metadata is dropped.
func TestToSessionEventWithParts_LongRunningFlagOnNonCallPart(t *testing.T) {
	p := a2a.NewTextPart("x")
	p.Metadata = map[string]any{"adk_is_long_running": true}
	got := convertPeer(t, &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{p}}, nil)
	want := []*genai.Part{{Text: "x"}}
	if diff := cmp.Diff(want, got.Content.Parts); diff != "" {
		t.Errorf("parts mismatch (-want +got):\n%s", diff)
	}
	if got.LongRunningToolIDs != nil {
		t.Errorf("LongRunningToolIDs = %v, want nil", got.LongRunningToolIDs)
	}
}

// Fails if: a function call id is recorded twice when two long-running parts
// convert to calls with the same id.
func TestToSessionEventWithParts_LongRunningIDsDeduplicated(t *testing.T) {
	toCall := func(context.Context, a2a.Event, *a2a.Part) ([]*genai.Part, error) {
		return []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "call-1", Name: "wait"}}}, nil
	}
	flagged := func() *a2a.Part {
		p := a2a.NewTextPart("x")
		p.Metadata = map[string]any{"adk_is_long_running": true}
		return p
	}
	got := convertPeer(t, &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{flagged(), flagged()}}, toCall)
	if diff := cmp.Diff([]string{"call-1"}, got.LongRunningToolIDs); diff != "" {
		t.Errorf("LongRunningToolIDs mismatch (-want +got):\n%s", diff)
	}
	if len(got.Content.Parts) != 2 {
		t.Errorf("len(parts) = %d, want 2", len(got.Content.Parts))
	}
}

// Fails if: the part converter receives a nil context when the invocation
// context is nil.
func TestToSessionEventWithParts_NilContextConverterContext(t *testing.T) {
	var gotCtx context.Context
	record := func(ctx context.Context, _ a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
		gotCtx = ctx
		return adka2a.ToGenAIParts([]*a2a.Part{part})
	}
	_, err := adka2a.ToSessionEventWithParts(nil, textMessage("hi"), record)
	if err != nil {
		t.Fatalf("ToSessionEventWithParts(nil, ...) error = %v, want nil", err)
	}
	if gotCtx == nil {
		t.Error("converter context = nil, want a non-nil context")
	}
}

// Fails if: an artifact update reads its peer actions from one map in which
// the artifact's adk_actions replaces the update's, so the update cannot fill
// a field the artifact leaves unset (cases 1 and 2), or the update's
// adk_actions wins over the artifact's flat adk_escalate (case 3).
func TestToSessionEventWithParts_ArtifactUpdateActionSources(t *testing.T) {
	testCases := []struct {
		name         string
		updateMeta   map[string]any
		artifactMeta map[string]any
		want         session.EventActions
	}{
		{
			name:         "update escalates, artifact skips summarization",
			updateMeta:   map[string]any{"adk_actions": map[string]any{"escalate": true}},
			artifactMeta: map[string]any{"adk_actions": map[string]any{"skipSummarization": true}},
			want:         session.EventActions{Escalate: true, SkipSummarization: true},
		},
		{
			name:         "artifact escalates, update skips summarization",
			updateMeta:   map[string]any{"adk_actions": map[string]any{"skipSummarization": true}},
			artifactMeta: map[string]any{"adk_actions": map[string]any{"escalate": true}},
			want:         session.EventActions{Escalate: true, SkipSummarization: true},
		},
		{
			name:         "artifact flat key over update adk_actions",
			updateMeta:   map[string]any{"adk_actions": map[string]any{"escalate": false}},
			artifactMeta: map[string]any{"adk_escalate": true},
			want:         session.EventActions{Escalate: true},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := convertPeer(t, &a2a.TaskArtifactUpdateEvent{
				TaskID: "t", ContextID: "c",
				Artifact:  &a2a.Artifact{ID: "a1", Parts: a2a.ContentParts{a2a.NewTextPart("hi")}, Metadata: tc.artifactMeta},
				Metadata:  tc.updateMeta,
				LastChunk: true,
			}, nil)
			if diff := cmp.Diff(tc.want, got.Actions); diff != "" {
				t.Errorf("Actions mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: an artifact update reads its custom metadata with the update's
// keys over the artifact's.
func TestToSessionEventWithParts_ArtifactUpdateCustomMetadataPrecedence(t *testing.T) {
	got := convertPeer(t, &a2a.TaskArtifactUpdateEvent{
		TaskID: "t", ContextID: "c",
		Artifact: &a2a.Artifact{
			ID:       "a1",
			Parts:    a2a.ContentParts{a2a.NewTextPart("hi")},
			Metadata: map[string]any{"adk_custom_metadata": map[string]any{"source": "artifact"}},
		},
		Metadata:  map[string]any{"adk_custom_metadata": map[string]any{"source": "update"}},
		LastChunk: true,
	}, nil)
	want := map[string]any{"source": "artifact", "a2a:task_id": "t", "a2a:context_id": "c"}
	if diff := cmp.Diff(want, got.CustomMetadata); diff != "" {
		t.Errorf("CustomMetadata mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: a nil artifact in a task panics or fails the conversion, or a nil
// part reaches the part converter instead of failing the conversion with an
// error naming its index.
func TestToSessionEventWithParts_NilEntries(t *testing.T) {
	t.Run("nil artifact in a task is skipped", func(t *testing.T) {
		got := convertPeer(t, &a2a.Task{
			ID: "t", ContextID: "c",
			Artifacts: []*a2a.Artifact{nil, {ID: "a1", Parts: a2a.ContentParts{a2a.NewTextPart("x")}}},
			Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
		}, nil)
		if diff := cmp.Diff([]*genai.Part{{Text: "x"}}, got.Content.Parts); diff != "" {
			t.Errorf("parts mismatch (-want +got):\n%s", diff)
		}
	})
	t.Run("nil part in an artifact fails the conversion", func(t *testing.T) {
		conv := func(_ context.Context, _ a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
			if part == nil {
				t.Error("converter called with a nil part")
			}
			return adka2a.ToGenAIParts([]*a2a.Part{part})
		}
		got, err := adka2a.ToSessionEventWithParts(peerTestContext(t), &a2a.Task{
			ID: "t", ContextID: "c",
			Artifacts: []*a2a.Artifact{{ID: "a1", Parts: a2a.ContentParts{nil}}},
			Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
		}, conv)
		if err == nil || !strings.Contains(err.Error(), "part 0") {
			t.Errorf("ToSessionEventWithParts() error = %v, want an error naming part 0", err)
		}
		if got != nil {
			t.Errorf("ToSessionEventWithParts() = %+v, want nil", got)
		}
	})
}

// Fails if: the first part of a status message marked adk_is_error_message is
// left out in a state other than failed.
func TestToSessionEventWithParts_ErrorMarkedPartKeptOutsideFailed(t *testing.T) {
	errorMarkedText := func() *a2a.Message {
		p := a2a.NewTextPart("oops")
		p.Metadata = map[string]any{"adk_is_error_message": true}
		return a2a.NewMessage(a2a.MessageRoleAgent, p)
	}
	testCases := []struct {
		name  string
		input a2a.Event
		want  []*genai.Part
	}{
		{
			name: "completed task",
			input: &a2a.Task{
				ID: "t", ContextID: "c",
				Status: a2a.TaskStatus{State: a2a.TaskStateCompleted, Message: errorMarkedText()},
			},
			want: []*genai.Part{{Text: "oops"}},
		},
		{
			name: "working status update",
			input: &a2a.TaskStatusUpdateEvent{
				TaskID: "t", ContextID: "c",
				Status: a2a.TaskStatus{State: a2a.TaskStateWorking, Message: errorMarkedText()},
			},
			want: []*genai.Part{{Text: "oops", Thought: true}},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := convertPeer(t, tc.input, nil)
			if got == nil || got.Content == nil {
				t.Fatalf("ToSessionEventWithParts() = %+v, want an event with content", got)
			}
			if diff := cmp.Diff(tc.want, got.Content.Parts); diff != "" {
				t.Errorf("parts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: a message gives an event although no part survives conversion and
// its metadata yields no peer action (no parts at all, or parts the converter
// dropped, with only GenAI metadata), or a message whose parts the converter
// dropped gives no event although its metadata carries a peer action.
func TestToSessionEventWithParts_EmptyMessageMetadataAndActions(t *testing.T) {
	dropAll := func(context.Context, a2a.Event, *a2a.Part) ([]*genai.Part, error) { return nil, nil }
	genAIMetadataOnly := func() map[string]any {
		return map[string]any{
			"adk_grounding_metadata": map[string]any{"webSearchQueries": []any{"q"}},
			"adk_usage_metadata":     map[string]any{"promptTokenCount": float64(3)},
			"adk_citation_metadata":  map[string]any{"citations": []any{map[string]any{"title": "T"}}},
			"adk_custom_metadata":    map[string]any{"k": "v"},
			"adk_error_code":         "E1",
		}
	}

	t.Run("part-less message with GenAI metadata only gives nil", func(t *testing.T) {
		got := convertPeer(t, &a2a.Message{
			ID: "m", TaskID: "t", ContextID: "c", Role: a2a.MessageRoleAgent,
			Metadata: genAIMetadataOnly(),
		}, nil)
		if got != nil {
			t.Errorf("ToSessionEventWithParts() = %+v, want nil", got)
		}
	})
	t.Run("dropped message parts with GenAI metadata only gives nil", func(t *testing.T) {
		got := convertPeer(t, &a2a.Message{
			ID: "m", TaskID: "t", ContextID: "c", Role: a2a.MessageRoleAgent,
			Parts:    a2a.ContentParts{a2a.NewTextPart("drop")},
			Metadata: genAIMetadataOnly(),
		}, dropAll)
		if got != nil {
			t.Errorf("ToSessionEventWithParts() = %+v, want nil", got)
		}
	})
	t.Run("dropped message parts with peer action gives action-only event", func(t *testing.T) {
		got := convertPeer(t, &a2a.Message{
			ID: "m", TaskID: "t", ContextID: "c", Role: a2a.MessageRoleAgent,
			Parts: a2a.ContentParts{a2a.NewTextPart("drop")},
			Metadata: map[string]any{
				"adk_actions":         map[string]any{"skipSummarization": true},
				"adk_custom_metadata": map[string]any{"k": "v"},
			},
		}, dropAll)
		if got == nil {
			t.Fatal("ToSessionEventWithParts() = nil, want an action-only event")
		}
		if got.Content != nil {
			t.Errorf("Content = %+v, want nil", got.Content)
		}
		if diff := cmp.Diff(session.EventActions{SkipSummarization: true}, got.Actions); diff != "" {
			t.Errorf("Actions mismatch (-want +got):\n%s", diff)
		}
		if !got.TurnComplete {
			t.Error("TurnComplete = false, want true")
		}
		if diff := cmp.Diff(map[string]any{"k": "v", "a2a:task_id": "t", "a2a:context_id": "c"}, got.CustomMetadata); diff != "" {
			t.Errorf("CustomMetadata mismatch (-want +got):\n%s", diff)
		}
	})
}

// Fails if: a working task uses the parts or actions of its status message, a
// completed task whose artifacts have parts uses them too, the GenAI metadata
// of an unused status message is not read when no artifact supplies any, or a
// completed task whose artifact parts the converter dropped falls back to its
// status message.
func TestToSessionEventWithParts_TaskStatusMessageCompletedAndWorking(t *testing.T) {
	progress := func() *a2a.Message {
		return &a2a.Message{
			ID: "m", Role: a2a.MessageRoleAgent,
			Parts:    a2a.ContentParts{a2a.NewTextPart("progress")},
			Metadata: map[string]any{"adk_actions": map[string]any{"escalate": true}},
		}
	}

	t.Run("working task without artifacts ignores status parts and actions", func(t *testing.T) {
		got := convertPeer(t, &a2a.Task{
			ID: "t", ContextID: "c",
			Status: a2a.TaskStatus{State: a2a.TaskStateWorking, Message: progress()},
		}, nil)
		if got != nil {
			t.Errorf("ToSessionEventWithParts() = %+v, want nil", got)
		}
	})
	t.Run("working task with artifact parts ignores status parts and actions", func(t *testing.T) {
		got := convertPeer(t, &a2a.Task{
			ID: "t", ContextID: "c",
			Artifacts: []*a2a.Artifact{{ID: "a1", Parts: a2a.ContentParts{a2a.NewTextPart("art")}}},
			Status:    a2a.TaskStatus{State: a2a.TaskStateWorking, Message: progress()},
		}, nil)
		if got == nil || got.Content == nil {
			t.Fatalf("ToSessionEventWithParts() = %+v, want an event with content", got)
		}
		if diff := cmp.Diff([]*genai.Part{{Text: "art"}}, got.Content.Parts); diff != "" {
			t.Errorf("parts mismatch (-want +got):\n%s", diff)
		}
		if got.Actions.Escalate || got.Actions.SkipSummarization {
			t.Errorf("Actions = %+v, want Escalate and SkipSummarization false", got.Actions)
		}
		if got.TurnComplete {
			t.Error("TurnComplete = true, want false")
		}
	})
	t.Run("completed task with artifact parts ignores status parts and actions but reads status GenAI metadata fallback", func(t *testing.T) {
		got := convertPeer(t, &a2a.Task{
			ID: "t", ContextID: "c",
			Artifacts: []*a2a.Artifact{{ID: "a1", Parts: a2a.ContentParts{a2a.NewTextPart("art")}}},
			Status: a2a.TaskStatus{
				State: a2a.TaskStateCompleted,
				Message: &a2a.Message{
					ID: "m", Role: a2a.MessageRoleAgent,
					Parts: a2a.ContentParts{a2a.NewTextPart("done")},
					Metadata: map[string]any{
						"adk_actions":         map[string]any{"escalate": true},
						"adk_custom_metadata": map[string]any{"source": "status"},
					},
				},
			},
		}, nil)
		if got == nil || got.Content == nil {
			t.Fatalf("ToSessionEventWithParts() = %+v, want an event with content", got)
		}
		if diff := cmp.Diff([]*genai.Part{{Text: "art"}}, got.Content.Parts); diff != "" {
			t.Errorf("parts mismatch (-want +got):\n%s", diff)
		}
		if got.Actions.Escalate || !got.Actions.SkipSummarization {
			t.Errorf("Actions = %+v, want Escalate false and SkipSummarization true", got.Actions)
		}
		if diff := cmp.Diff(map[string]any{"source": "status", "a2a:task_id": "t", "a2a:context_id": "c"}, got.CustomMetadata); diff != "" {
			t.Errorf("CustomMetadata mismatch (-want +got):\n%s", diff)
		}
	})
	t.Run("completed task whose artifact parts are all dropped does not fall back to status message", func(t *testing.T) {
		dropArtifactText := func(_ context.Context, _ a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
			if part.Text() == "drop" {
				return nil, nil
			}
			return adka2a.ToGenAIParts([]*a2a.Part{part})
		}
		got := convertPeer(t, &a2a.Task{
			ID: "t", ContextID: "c",
			Artifacts: []*a2a.Artifact{{ID: "a1", Parts: a2a.ContentParts{a2a.NewTextPart("drop")}}},
			Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted, Message: textMessage("status")},
		}, dropArtifactText)
		if got != nil {
			t.Errorf("ToSessionEventWithParts() = %+v, want nil", got)
		}
	})
}

// Fails if: a task in a state that ends the interaction loses the long-running
// ids of its artifact parts, or of its status message when the artifacts have
// no parts.
func TestToSessionEventWithParts_TerminalTaskLongRunningIDs(t *testing.T) {
	toCall := func(context.Context, a2a.Event, *a2a.Part) ([]*genai.Part, error) {
		return []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "call-1", Name: "wait"}}}, nil
	}
	flagged := func() *a2a.Part {
		p := a2a.NewTextPart("x")
		p.Metadata = map[string]any{"adk_is_long_running": true}
		return p
	}

	testCases := []struct {
		state            a2a.TaskState
		wantSkip         bool
		wantErrorMessage string
	}{
		{state: a2a.TaskStateFailed, wantSkip: true, wantErrorMessage: "a2a task failed"},
		{state: a2a.TaskStateCanceled, wantSkip: true},
		{state: a2a.TaskStateRejected, wantSkip: false},
	}
	for _, tc := range testCases {
		t.Run(string(tc.state), func(t *testing.T) {
			got := convertPeer(t, &a2a.Task{
				ID: "t", ContextID: "c",
				Artifacts: []*a2a.Artifact{{ID: "a1", Parts: a2a.ContentParts{flagged()}}},
				Status:    a2a.TaskStatus{State: tc.state},
			}, toCall)
			if got == nil {
				t.Fatal("ToSessionEventWithParts() = nil, want an event")
			}
			if diff := cmp.Diff([]string{"call-1"}, got.LongRunningToolIDs); diff != "" {
				t.Errorf("LongRunningToolIDs mismatch (-want +got):\n%s", diff)
			}
			if got.Actions.SkipSummarization != tc.wantSkip {
				t.Errorf("SkipSummarization = %v, want %v", got.Actions.SkipSummarization, tc.wantSkip)
			}
			if !got.TurnComplete {
				t.Error("TurnComplete = false, want true")
			}
			if got.ErrorMessage != tc.wantErrorMessage {
				t.Errorf("ErrorMessage = %q, want %q", got.ErrorMessage, tc.wantErrorMessage)
			}
			if !got.IsFinalResponse() {
				t.Error("IsFinalResponse() = false, want true")
			}
		})
	}
	t.Run("completed task without artifacts preserves long-running id from status message", func(t *testing.T) {
		got := convertPeer(t, &a2a.Task{
			ID: "t", ContextID: "c",
			Status: a2a.TaskStatus{State: a2a.TaskStateCompleted, Message: a2a.NewMessage(a2a.MessageRoleAgent, flagged())},
		}, toCall)
		if got == nil || got.Content == nil {
			t.Fatalf("ToSessionEventWithParts() = %+v, want an event with content", got)
		}
		if diff := cmp.Diff([]string{"call-1"}, got.LongRunningToolIDs); diff != "" {
			t.Errorf("LongRunningToolIDs mismatch (-want +got):\n%s", diff)
		}
		want := []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "call-1", Name: "wait"}}}
		if diff := cmp.Diff(want, got.Content.Parts); diff != "" {
			t.Errorf("parts mismatch (-want +got):\n%s", diff)
		}
		if !got.Actions.SkipSummarization {
			t.Error("SkipSummarization = false, want true")
		}
	})
}

// Fails if: the synthetic required-input call cannot replace a task's artifact
// part, replaces a prompt other than the last one among the artifact parts
// followed by the status message parts, takes an empty text as a prompt, sets
// SkipSummarization on an input-required or auth-required task, or is made when
// an artifact part already gave a long-running id.
func TestToSessionEventWithParts_RequiredInputCallFromArtifacts(t *testing.T) {
	convert := func(t *testing.T, task *a2a.Task) *session.Event {
		t.Helper()
		ctx := peerTestContextOn(t, platform.WithUUIDProvider(t.Context(), func() string { return "uuid-1" }))
		got, err := adka2a.ToSessionEventWithParts(ctx, task, nil)
		if err != nil {
			t.Fatalf("ToSessionEventWithParts() error = %v, want nil", err)
		}
		if got == nil || got.Content == nil {
			t.Fatalf("ToSessionEventWithParts() = %+v, want an event with content", got)
		}
		return got
	}
	png := func() *a2a.Part {
		p := a2a.NewRawPart([]byte("img"))
		p.MediaType = "image/png"
		return p
	}

	t.Run("input-required task replaces last artifact text part when status message is nil", func(t *testing.T) {
		got := convert(t, &a2a.Task{
			ID: "t", ContextID: "c",
			Artifacts: []*a2a.Artifact{{ID: "a1", Parts: a2a.ContentParts{a2a.NewTextPart("step 1"), a2a.NewTextPart("what city?")}}},
			Status:    a2a.TaskStatus{State: a2a.TaskStateInputRequired},
		})
		want := []*genai.Part{
			{Text: "step 1"},
			{FunctionCall: &genai.FunctionCall{
				ID:   "uuid-1",
				Name: "mock_function_call_for_required_user_input",
				Args: map[string]any{"input_required": "what city?"},
			}},
		}
		if diff := cmp.Diff(want, got.Content.Parts); diff != "" {
			t.Errorf("parts mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"uuid-1"}, got.LongRunningToolIDs); diff != "" {
			t.Errorf("LongRunningToolIDs mismatch (-want +got):\n%s", diff)
		}
		if !got.TurnComplete {
			t.Error("TurnComplete = false, want true")
		}
		if got.Actions.SkipSummarization {
			t.Error("Actions.SkipSummarization = true, want false")
		}
	})
	t.Run("auth-required task replaces artifact data blob when status message has only image part", func(t *testing.T) {
		got := convert(t, &a2a.Task{
			ID: "t", ContextID: "c",
			Artifacts: []*a2a.Artifact{{ID: "a1", Parts: a2a.ContentParts{
				rawTextPlainPart(`<a2a_datapart_json>{"authUrl":"https://example.com"}</a2a_datapart_json>`),
			}}},
			Status: a2a.TaskStatus{State: a2a.TaskStateAuthRequired, Message: a2a.NewMessage(a2a.MessageRoleAgent, png())},
		})
		want := []*genai.Part{
			{FunctionCall: &genai.FunctionCall{
				ID:   "uuid-1",
				Name: "mock_function_call_for_required_user_auth",
				Args: map[string]any{"auth_required": map[string]any{"authUrl": "https://example.com"}},
			}},
			{InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte("img")}},
		}
		if diff := cmp.Diff(want, got.Content.Parts); diff != "" {
			t.Errorf("parts mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"uuid-1"}, got.LongRunningToolIDs); diff != "" {
			t.Errorf("LongRunningToolIDs mismatch (-want +got):\n%s", diff)
		}
		if got.Actions.SkipSummarization {
			t.Error("Actions.SkipSummarization = true, want false")
		}
	})
	t.Run("status message prompt wins over earlier artifact prompt", func(t *testing.T) {
		got := convert(t, &a2a.Task{
			ID: "t", ContextID: "c",
			Artifacts: []*a2a.Artifact{{ID: "a1", Parts: a2a.ContentParts{a2a.NewTextPart("artifact text")}}},
			Status:    a2a.TaskStatus{State: a2a.TaskStateInputRequired, Message: textMessage("status prompt")},
		})
		want := []*genai.Part{
			{Text: "artifact text"},
			{FunctionCall: &genai.FunctionCall{
				ID:   "uuid-1",
				Name: "mock_function_call_for_required_user_input",
				Args: map[string]any{"input_required": "status prompt"},
			}},
		}
		if diff := cmp.Diff(want, got.Content.Parts); diff != "" {
			t.Errorf("parts mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"uuid-1"}, got.LongRunningToolIDs); diff != "" {
			t.Errorf("LongRunningToolIDs mismatch (-want +got):\n%s", diff)
		}
	})
	t.Run("long-running call in artifact prevents synthetic call from artifact or status prompt", func(t *testing.T) {
		got := convert(t, &a2a.Task{
			ID: "t", ContextID: "c",
			Artifacts: []*a2a.Artifact{{ID: "a1", Parts: a2a.ContentParts{longRunningCallPart("lr-art", "approve"), a2a.NewTextPart("artifact text")}}},
			Status:    a2a.TaskStatus{State: a2a.TaskStateInputRequired, Message: textMessage("status prompt")},
		})
		if len(got.Content.Parts) != 3 {
			t.Fatalf("len(parts) = %d, want 3", len(got.Content.Parts))
		}
		if call := got.Content.Parts[0].FunctionCall; call == nil || call.ID != "lr-art" || call.Name != "approve" {
			t.Errorf("part 0 = %+v, want function call lr-art named approve", got.Content.Parts[0])
		}
		if got.Content.Parts[1].Text != "artifact text" {
			t.Errorf("part 1 text = %q, want %q", got.Content.Parts[1].Text, "artifact text")
		}
		if got.Content.Parts[2].Text != "status prompt" {
			t.Errorf("part 2 text = %q, want %q", got.Content.Parts[2].Text, "status prompt")
		}
		if diff := cmp.Diff([]string{"lr-art"}, got.LongRunningToolIDs); diff != "" {
			t.Errorf("LongRunningToolIDs mismatch (-want +got):\n%s", diff)
		}
	})
	t.Run("no usable prompt in artifact or status message leaves parts unchanged", func(t *testing.T) {
		got := convert(t, &a2a.Task{
			ID: "t", ContextID: "c",
			Artifacts: []*a2a.Artifact{{ID: "a1", Parts: a2a.ContentParts{png(), a2a.NewTextPart("")}}},
			Status:    a2a.TaskStatus{State: a2a.TaskStateAuthRequired},
		})
		want := []*genai.Part{
			{InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte("img")}},
			{Text: ""},
		}
		if diff := cmp.Diff(want, got.Content.Parts); diff != "" {
			t.Errorf("parts mismatch (-want +got):\n%s", diff)
		}
		if got.LongRunningToolIDs != nil {
			t.Errorf("LongRunningToolIDs = %v, want nil", got.LongRunningToolIDs)
		}
	})
}
