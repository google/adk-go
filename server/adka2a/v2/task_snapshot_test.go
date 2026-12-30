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
	"encoding/json"
	"errors"
	"iter"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2acompat/a2av0"
	"github.com/a2aproject/a2a-go/v2/a2aevent"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

// snapshotOp is one event an agent publishes.
type snapshotOp struct {
	Partial bool
	Text    string
	Data    string // JSON of an A2A data part, used when Text is empty
}

func (o snapshotOp) part() *genai.Part {
	if o.Text != "" {
		return genai.NewPartFromText(o.Text)
	}
	return genai.NewPartFromBytes([]byte("<a2a_datapart_json>"+o.Data+"</a2a_datapart_json>"), "text/plain")
}

// snapshotModel tracks what a task has to hold after each published event. It
// knows what the agent published and never looks at an A2A artifact.
type snapshotModel struct {
	mode      OutputMode
	artifacts [][]*genai.Part
	draft     int // index of the artifact with the current draft, -1 if none
	answer    int // index of the artifact with the answers of a run, -1 if none
}

func (m *snapshotModel) publish(op snapshotOp) {
	slot := &m.answer
	if op.Partial || m.mode == OutputArtifactPerEvent {
		slot = &m.draft
	}
	if *slot < 0 {
		*slot = len(m.artifacts)
		m.artifacts = append(m.artifacts, nil)
	}
	// A run keeps only its latest draft and all of its answers. In the
	// per-event mode an answer replaces the drafts it was streamed as.
	if op.Partial == (m.mode == OutputArtifactPerRun) {
		m.artifacts[*slot] = nil
	}
	m.artifacts[*slot] = append(m.artifacts[*slot], op.part())
	if m.mode == OutputArtifactPerEvent && !op.Partial {
		m.draft = -1
	}
}

func (m *snapshotModel) resetDraft() {
	if m.draft >= 0 {
		m.artifacts[m.draft] = nil
	}
}

// TestExecutor_taskSnapshotsKeepPublishedContent reads the task back after every
// event of random runs. A caller may cancel or read the task at any of these
// points, and must get what the agent published and nothing else.
func TestExecutor_taskSnapshotsKeepPublishedContent(t *testing.T) {
	t.Parallel()
	rng := rand.New(rand.NewPCG(1, 2))
	choices := []snapshotOp{
		{Partial: true, Text: "dra"},
		{Partial: true, Text: "draft"},
		{Partial: true, Data: `{}`},
		{Partial: true, Data: `{"a":"b"}`},
		{Text: "answer"},
		{Data: `{}`},
		{Data: `{"c":"d"}`},
	}
	for range 500 {
		ops := make([]snapshotOp, rng.IntN(6))
		for i := range ops {
			ops[i] = choices[rng.IntN(len(choices))]
		}
		mode := []OutputMode{OutputArtifactPerRun, OutputArtifactPerEvent}[rng.IntN(2)]
		agentFails, callbackFails := rng.IntN(4) == 0, rng.IntN(4) == 0
		if !checkTaskSnapshots(t, ops, mode, agentFails, callbackFails) {
			t.Fatalf("failed for ops = %+v, mode = %q, agentFails = %t, callbackFails = %t", ops, mode, agentFails, callbackFails)
		}
	}
}

func checkTaskSnapshots(t *testing.T, ops []snapshotOp, mode OutputMode, agentFails, callbackFails bool) bool {
	t.Helper()
	want := &snapshotModel{mode: mode, draft: -1, answer: -1}
	runEnded := false
	testAgent, err := agent.New(agent.Config{
		Name: "test",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				for _, op := range ops {
					want.publish(op)
					response := model.LLMResponse{Content: genai.NewContentFromParts([]*genai.Part{op.part()}, genai.RoleModel), Partial: op.Partial}
					if !yield(&session.Event{LLMResponse: response}, nil) {
						return
					}
				}
				runEnded = true
				if agentFails {
					yield(nil, errors.New("agent failed"))
				}
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}
	config := ExecutorConfig{
		RunnerConfig:       runner.Config{AppName: "test", Agent: testAgent, SessionService: session.InMemoryService()},
		OutputMode:         mode,
		ExposeErrorDetails: true,
	}
	if callbackFails {
		config.AfterExecuteCallback = func(ExecutorContext, *a2a.TaskStatusUpdateEvent, error) error {
			return errors.New("callback failed")
		}
	}
	readCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Agent: testAgent})

	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	execCtx := &a2asrv.ExecutorContext{
		TaskID:    task.ID,
		ContextID: task.ContextID,
		Message:   a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("hi")),
	}
	for event, err := range NewExecutor(config).Execute(t.Context(), execCtx) {
		if err != nil {
			if !callbackFails {
				t.Fatalf("executor.Execute() error = %v", err)
			}
			// The A2A server fails the task when an executor returns an error.
			event = a2a.NewStatusUpdateEvent(execCtx, a2a.TaskStateFailed, nil)
		}
		if _, ok := event.(*a2a.TaskArtifactUpdateEvent); ok && runEnded {
			want.resetDraft()
		}
		if task, err = a2aevent.ApplyUpdate(task, event); err != nil {
			t.Fatalf("a2aevent.ApplyUpdate() error = %v", err)
		}
		if !checkTaskContent(t, readCtx, task, slices.Concat(want.artifacts...)) {
			return false
		}
	}
	if !task.Status.State.Terminal() {
		t.Errorf("task state = %q, want a terminal state", task.Status.State)
		return false
	}
	return true
}

func checkTaskContent(t *testing.T, ctx agent.InvocationContext, task *a2a.Task, want []*genai.Part) bool {
	t.Helper()
	canceled := *task
	canceled.Status = a2a.TaskStatus{State: a2a.TaskStateCanceled}
	v0, err := a2av0.ToV1Task(a2av0.FromV1Task(task))
	if err != nil {
		t.Fatalf("a2av0.ToV1Task() error = %v", err)
	}
	data, err := json.Marshal(task)
	if err != nil {
		t.Fatalf("json.Marshal() error = %v", err)
	}
	var decoded a2a.Task
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatalf("json.Unmarshal() error = %v", err)
	}

	ok := true
	for _, snapshot := range []struct {
		name string
		task *a2a.Task
	}{{"stored", task}, {"canceled", &canceled}, {"v0", v0}, {"JSON", &decoded}} {
		event, err := ToSessionEvent(ctx, snapshot.task)
		if err != nil {
			t.Fatalf("ToSessionEvent(%s task) error = %v", snapshot.name, err)
		}
		var got []*genai.Part
		if event != nil && event.Content != nil {
			got = event.Content.Parts
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("ToSessionEvent(%s task in state %q) wrong parts (-want +got):\n%s", snapshot.name, task.Status.State, diff)
			ok = false
		}
	}
	return ok
}
