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
	"context"
	"iter"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// versionOneArtifacts is an agent.Artifacts whose Save stores nothing and
// reports version 1.
type versionOneArtifacts struct{ agent.Artifacts }

func (versionOneArtifacts) Save(context.Context, string, *genai.Part) (*artifact.SaveResponse, error) {
	return &artifact.SaveResponse{Version: 1}, nil
}

// The events of one streamed model call each carry their own StateDelta and
// ArtifactDelta: every event holds what the model callbacks recorded, and a
// write into one event's maps, as an agent's OutputKey makes into the closing
// event, does not show in the events the caller already holds.
//
// Fails when finalizeModelResponseEvent hands every event of the call the
// call's own maps: the writes into the closing event appear in both partial
// events.
func TestFlowRun_StreamedEventsOwnTheirDeltas(t *testing.T) {
	sessionService := session.InMemoryService()
	created, err := sessionService.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "user", SessionID: "sess"})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	f := &Flow{
		Model: &mockModelForTest{
			name: "streamed",
			generateContent: func(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
				return func(yield func(*model.LLMResponse, error) bool) {
					for _, r := range []*model.LLMResponse{
						{Content: genai.NewContentFromText("Hel", genai.RoleModel), Partial: true},
						{Content: genai.NewContentFromText("lo", genai.RoleModel), Partial: true},
						{Content: genai.NewContentFromText("Hello", genai.RoleModel), FinishReason: genai.FinishReasonStop},
					} {
						if !yield(r, nil) {
							return
						}
					}
				}
			},
		},
		BeforeModelCallbacks: []BeforeModelCallback{
			func(ctx agent.Context, _ *model.LLMRequest) (*model.LLMResponse, error) {
				if err := ctx.State().Set("cb_key", "cb_value"); err != nil {
					return nil, err
				}
				_, err := ctx.Artifacts().Save(ctx, "report.txt", genai.NewPartFromText("report"))
				return nil, err
			},
		},
	}
	ctx := icontext.NewInvocationContext(
		runconfig.ToContext(t.Context(), &runconfig.RunConfig{}),
		icontext.InvocationContextParams{
			InvocationID: "inv_1",
			Agent:        &mockAgent{name: "agent_1"},
			Artifacts:    versionOneArtifacts{},
			Session:      created.Session,
			RunConfig:    &agent.RunConfig{StreamingMode: agent.StreamingModeSSE},
		},
	)

	var events []*session.Event
	for ev, err := range f.Run(ctx) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		events = append(events, ev)
	}
	if len(events) != 3 {
		t.Fatalf("Run() yielded %d events, want 3 (two partial, one closing)", len(events))
	}
	closing := events[2]
	closing.Actions.StateDelta["output"] = "Hello"
	closing.Actions.ArtifactDelta["closing.txt"] = 2

	type deltas struct {
		Partial       bool
		StateDelta    map[string]any
		ArtifactDelta map[string]int64
	}
	want := []deltas{
		{Partial: true, StateDelta: map[string]any{"cb_key": "cb_value"}, ArtifactDelta: map[string]int64{"report.txt": 1}},
		{Partial: true, StateDelta: map[string]any{"cb_key": "cb_value"}, ArtifactDelta: map[string]int64{"report.txt": 1}},
		{
			StateDelta:    map[string]any{"cb_key": "cb_value", "output": "Hello"},
			ArtifactDelta: map[string]int64{"report.txt": 1, "closing.txt": 2},
		},
	}
	var got []deltas
	for _, ev := range events {
		got = append(got, deltas{Partial: ev.Partial, StateDelta: ev.Actions.StateDelta, ArtifactDelta: ev.Actions.ArtifactDelta})
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("deltas of the yielded events after writing into the closing event mismatch (-want +got):\n%s", diff)
	}
}
