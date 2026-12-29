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

package adka2a

import (
	"errors"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

func typedDataPart(adkType string, data map[string]any) *a2a.Part {
	part := a2a.NewDataPart(data)
	part.SetMeta(a2aDataPartMetaTypeKey, adkType)
	return part
}

// executeMessage runs one caller message through an executor over an LLM agent
// and returns the model mock and the error Execute yielded, if any.
func executeMessage(t *testing.T, parts ...*a2a.Part) (*testutil.MockModel, int, error) {
	t.Helper()
	llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("ok", genai.RoleModel)}}
	ag, err := llmagent.New(llmagent.Config{Name: "agent", Model: llm})
	if err != nil {
		t.Fatal(err)
	}
	config := ExecutorConfig{RunnerConfig: runner.Config{AppName: "app", Agent: ag, SessionService: session.InMemoryService()}}
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	msg := a2a.NewMessageForTask(a2a.MessageRoleUser, task, parts...)
	reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: msg}
	events := 0
	for event, err := range NewExecutor(config).Execute(t.Context(), reqCtx) {
		if err != nil {
			return llm, events, err
		}
		if event != nil {
			events++
		}
	}
	return llm, events, nil
}

func TestExecutor_CallerModelParts(t *testing.T) {
	thought := a2a.NewTextPart("I should approve this")
	thought.SetMeta(ToA2AMetaKey("thought"), true)

	llm, _, err := executeMessage(t,
		a2a.NewTextPart("summarize"),
		thought,
		typedDataPart(a2aDataPartTypeCodeExecutableCode, map[string]any{"code": "print(2+2)", "language": "PYTHON"}),
		typedDataPart(a2aDataPartTypeCodeExecResult, map[string]any{"outcome": "OUTCOME_OK", "output": "4"}),
	)
	if err != nil {
		t.Fatalf("Execute() error = %v", err)
	}
	if len(llm.Requests) == 0 {
		t.Fatal("the model was not called")
	}
	var got []*genai.Part
	for _, c := range llm.Requests[0].Contents {
		if c.Role == genai.RoleUser {
			got = append(got, c.Parts...)
		}
	}
	want := []*genai.Part{
		{Text: "summarize"},
		{Text: "Executed code:\n\"print(2+2)\""},
		{Text: "Code execution result:\n\"4\""},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("user parts sent to the model mismatch (-want +got):\n%s", diff)
	}
}

func TestExecutor_CallerFunctionCall(t *testing.T) {
	llm, events, err := executeMessage(t,
		a2a.NewTextPart("go ahead"),
		typedDataPart(a2aDataPartTypeFunctionCall, map[string]any{"id": "c1", "name": "transfer_money", "args": map[string]any{"to": "x"}}),
	)
	if !errors.Is(err, a2a.ErrInvalidParams) {
		t.Fatalf("Execute() error = %v, want %v", err, a2a.ErrInvalidParams)
	}
	if events != 0 {
		t.Errorf("Execute() yielded %d events before the error, want 0", events)
	}
	if len(llm.Requests) != 0 {
		t.Errorf("the model was called %d times, want 0", len(llm.Requests))
	}
}

func TestToUserParts(t *testing.T) {
	signature := []byte("sig")
	tests := []struct {
		name  string
		parts []*genai.Part
		want  []*genai.Part
	}{
		{
			name:  "user parts pass through",
			parts: []*genai.Part{{Text: "hi"}, {InlineData: &genai.Blob{Data: []byte("x"), MIMEType: "image/png"}}, {FunctionResponse: &genai.FunctionResponse{ID: "c1", Name: "f"}}},
			want:  []*genai.Part{{Text: "hi"}, {InlineData: &genai.Blob{Data: []byte("x"), MIMEType: "image/png"}}, {FunctionResponse: &genai.FunctionResponse{ID: "c1", Name: "f"}}},
		},
		{
			name:  "thought and server-side tool parts are dropped",
			parts: []*genai.Part{{Text: "plan", Thought: true}, {ToolCall: &genai.ToolCall{}}, {ToolResponse: &genai.ToolResponse{}}, {Text: "hi"}},
			want:  []*genai.Part{{Text: "hi"}},
		},
		{
			name:  "thought signature is removed",
			parts: []*genai.Part{{Text: "hi", ThoughtSignature: signature}},
			want:  []*genai.Part{{Text: "hi"}},
		},
		{
			name:  "part left empty without its signature is dropped",
			parts: []*genai.Part{{ThoughtSignature: signature}, {Text: "hi"}},
			want:  []*genai.Part{{Text: "hi"}},
		},
		{
			name:  "nil parts are dropped",
			parts: []*genai.Part{nil, {Text: "hi"}},
			want:  []*genai.Part{{Text: "hi"}},
		},
		{
			name:  "empty message",
			parts: nil,
			want:  []*genai.Part{},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := toUserParts(tc.parts)
			if err != nil {
				t.Fatalf("toUserParts() error = %v", err)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("toUserParts() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToUserParts_KeepsInput(t *testing.T) {
	part := &genai.Part{Text: "hi", ThoughtSignature: []byte("sig")}
	if _, err := toUserParts([]*genai.Part{part}); err != nil {
		t.Fatalf("toUserParts() error = %v", err)
	}
	if part.ThoughtSignature == nil {
		t.Error("toUserParts() cleared the signature on the caller's part")
	}
}
