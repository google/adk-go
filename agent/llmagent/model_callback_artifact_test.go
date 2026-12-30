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

package llmagent_test

import (
	"fmt"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

// TestModelCallbackArtifactSaveRecordedOnEvent checks that artifacts saved from
// before and after model callbacks show up in the model response event's
// ArtifactDelta, the same way state set in those callbacks shows up in
// StateDelta.
func TestModelCallbackArtifactSaveRecordedOnEvent(t *testing.T) {
	ctx := t.Context()
	sessionService := session.InMemoryService()

	saveArtifact := func(cctx agent.Context, name string) error {
		_, err := cctx.Artifacts().Save(cctx, name, genai.NewPartFromText(name))
		return err
	}
	a, err := llmagent.New(llmagent.Config{
		Name:  "root_agent",
		Model: &FakeLLM{},
		BeforeModelCallbacks: []llmagent.BeforeModelCallback{
			func(cctx agent.Context, _ *model.LLMRequest) (*model.LLMResponse, error) {
				return nil, saveArtifact(cctx, "before.txt")
			},
		},
		AfterModelCallbacks: []llmagent.AfterModelCallback{
			func(cctx agent.Context, _ *model.LLMResponse, _ error) (*model.LLMResponse, error) {
				return nil, saveArtifact(cctx, "after.txt")
			},
		},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	r, err := runner.New(runner.Config{
		AppName:         "test_app",
		Agent:           a,
		SessionService:  sessionService,
		ArtifactService: artifact.InMemoryService(),
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}
	createResp, err := sessionService.Create(ctx, &session.CreateRequest{AppName: "test_app", UserID: "u"})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}

	var modelEvent *session.Event
	for ev, err := range r.Run(ctx, "u", createResp.Session.ID(), genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if ev.Author == "root_agent" && ev.Content != nil {
			modelEvent = ev
		}
	}
	if modelEvent == nil {
		t.Fatal("no model response event")
	}
	for _, name := range []string{"before.txt", "after.txt"} {
		if _, ok := modelEvent.Actions.ArtifactDelta[name]; !ok {
			t.Errorf("model response event ArtifactDelta = %v, missing %q", modelEvent.Actions.ArtifactDelta, name)
		}
	}
}

// TestStreamedEventsKeepTheirDeltas checks that each event of a streamed model
// call lists the state and artifacts recorded up to that event. A caller may
// still be reading an event when the next chunk arrives, so later writes must
// not reach it.
func TestStreamedEventsKeepTheirDeltas(t *testing.T) {
	ctx := t.Context()
	sessionService := session.InMemoryService()

	responses := 0
	a, err := llmagent.New(llmagent.Config{
		Name: "root_agent",
		Model: &testutil.MockModel{
			Responses: []*genai.Content{
				genai.NewContentFromText("Hello", genai.RoleModel),
				genai.NewContentFromText(" world", genai.RoleModel),
			},
			StreamResponsesCount: 2,
		},
		OutputKey: "answer",
		AfterModelCallbacks: []llmagent.AfterModelCallback{
			func(cctx agent.Context, resp *model.LLMResponse, _ error) (*model.LLMResponse, error) {
				responses++
				if err := cctx.State().Set(fmt.Sprintf("response_%d", responses), true); err != nil {
					return nil, err
				}
				if _, err := cctx.Artifacts().Save(cctx, fmt.Sprintf("draft_%d.txt", responses), genai.NewPartFromText("draft")); err != nil {
					return nil, err
				}
				if responses == 1 {
					// A complete event in the middle of the call.
					return &model.LLMResponse{Content: resp.Content}, nil
				}
				return nil, nil
			},
		},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	r, err := runner.New(runner.Config{
		AppName:         "test_app",
		Agent:           a,
		SessionService:  sessionService,
		ArtifactService: artifact.InMemoryService(),
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}
	createResp, err := sessionService.Create(ctx, &session.CreateRequest{AppName: "test_app", UserID: "u"})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}

	events, err := testutil.CollectEvents(r.Run(ctx, "u", createResp.Session.ID(), genai.NewContentFromText("hi", genai.RoleUser),
		agent.RunConfig{StreamingMode: agent.StreamingModeSSE}))
	if err != nil {
		t.Fatalf("Run() error = %v", err)
	}

	type deltas struct {
		Partial   bool
		State     map[string]any
		Artifacts map[string]int64
	}
	var got []deltas
	for _, ev := range events {
		got = append(got, deltas{ev.Partial, ev.Actions.StateDelta, ev.Actions.ArtifactDelta})
	}
	want := []deltas{
		{false, map[string]any{"response_1": true, "answer": "Hello"}, map[string]int64{"draft_1.txt": 0}},
		{true, map[string]any{"response_1": true, "response_2": true}, map[string]int64{"draft_1.txt": 0, "draft_2.txt": 0}},
		{false, map[string]any{"response_1": true, "response_2": true, "response_3": true, "answer": "Hello world"}, map[string]int64{"draft_1.txt": 0, "draft_2.txt": 0, "draft_3.txt": 0}},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("event deltas mismatch (-want +got):\n%s", diff)
	}
}
