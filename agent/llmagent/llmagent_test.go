// Copyright 2025 Google LLC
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
	"context"
	"errors"
	"fmt"
	"iter"
	"net/http"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/workflow"
)

const (
	modelName = "gemini-2.5-flash"
	message   = "Handle the requests as specified in the System Instruction."
)

//go:generate go test -httprecord=^testdata[/\\]Test(FunctionTool|LLMAgent|ToolCallback).*\.httprr$

func TestLLMAgent(t *testing.T) {
	errNoNetwork := errors.New("no network")

	for _, tc := range []struct {
		name      string
		transport http.RoundTripper
		wantErr   error
	}{
		{
			name:      "healthy_backend",
			transport: nil, // httprr + http.DefaultTransport
		},
		{
			name:      "broken_backend",
			transport: roundTripperFunc(func(*http.Request) (*http.Response, error) { return nil, errNoNetwork }),
			wantErr:   errNoNetwork,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := newGeminiModel(t, modelName, tc.transport)
			a, err := llmagent.New(llmagent.Config{
				Name:                     "hello_world_agent",
				Description:              "hello world agent",
				Model:                    model,
				Instruction:              "Roll the dice and report only the result.",
				GlobalInstruction:        "Answer as precisely as possible.",
				DisallowTransferToParent: true,
				DisallowTransferToPeers:  true,
			})
			if err != nil {
				t.Fatalf("NewLLMAgent failed: %v", err)
			}
			// TODO: set tools, planner.
			runner := testutil.NewTestAgentRunner(t, a)
			stream := runner.Run(t, "test_session", message)
			texts, err := testutil.CollectTextParts(stream)
			if tc.wantErr != nil && !errors.Is(err, tc.wantErr) {
				t.Fatalf("stream = (%q, %v), want (_, %v)", texts, err, tc.wantErr)
			}
			if tc.wantErr == nil && (err != nil || len(texts) != 1) {
				t.Fatalf("stream = (%q, %v), want exactly one text response", texts, err)
			}
		})
	}
}

func TestLLMAgentStreamingModeSSE(t *testing.T) {
	model := newGeminiModel(t, "gemini-2.5-flash", nil)
	a, err := llmagent.New(llmagent.Config{
		Name:                     "calculator",
		Description:              "calculating agent",
		Model:                    model,
		Instruction:              "Think deep. Always double check the answer before making the conclusion.",
		DisallowTransferToParent: true,
		DisallowTransferToPeers:  true,
		GenerateContentConfig: &genai.GenerateContentConfig{
			ThinkingConfig: &genai.ThinkingConfig{
				IncludeThoughts: true, // can trigger multiple message.
			},
		},
	})
	if err != nil {
		t.Fatalf("NewLLMAgent failed: %v", err)
	}
	testRunner := testutil.NewTestAgentRunner(t, a)
	stream := testRunner.RunContentWithConfig(t, "test_session", genai.NewContentFromText("What is the sum of the first 50 prime numbers?", "user"), agent.RunConfig{StreamingMode: agent.StreamingModeSSE})
	events, err := testutil.CollectEvents(stream)
	gotThought := false
	numContents := 0
	for _, e := range events {
		t.Logf("event: %v", e)
		if e.LLMResponse.Content == nil {
			continue
		}
		numContents++
		for _, p := range e.LLMResponse.Content.Parts {
			if p.Thought {
				gotThought = true
			}
		}
	}
	if err != nil {
		t.Fatalf("stream = (_, %v), want (_, nil)", err)
	}
	if numContents <= 1 {
		t.Errorf("stream returned %d events with content, want more than 1 event", numContents)
	}
	if !gotThought {
		t.Error("stream returned no thought, want thought")
	}
}

func TestModelCallbacks(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name                 string
		llmResponses         []*genai.Content
		beforeModelCallbacks []llmagent.BeforeModelCallback
		afterModelCallbacks  []llmagent.AfterModelCallback
		onModelErrorCallback []llmagent.OnModelErrorCallback
		wantTexts            []string
		wantErr              error
	}{
		{
			name: "before model callback doesn't modify anything",
			beforeModelCallbacks: []llmagent.BeforeModelCallback{
				func(ctx agent.Context, llmRequest *model.LLMRequest) (*model.LLMResponse, error) {
					return nil, nil
				},
			},
			llmResponses: []*genai.Content{
				genai.NewContentFromText("hello from model", genai.RoleModel),
			},
			wantTexts: []string{
				"hello from model",
			},
		},
		{
			name: "before model callback returns an error",
			beforeModelCallbacks: []llmagent.BeforeModelCallback{
				func(ctx agent.Context, llmRequest *model.LLMRequest) (*model.LLMResponse, error) {
					return nil, fmt.Errorf("before_model_callback_error: %w", http.ErrNoCookie)
				},
				func(ctx agent.Context, llmRequest *model.LLMRequest) (*model.LLMResponse, error) {
					return nil, fmt.Errorf("before_model_callback_error: %w", http.ErrHijacked)
				},
			},
			llmResponses: []*genai.Content{
				genai.NewContentFromText("hello from model", genai.RoleModel),
			},
			wantErr: http.ErrNoCookie,
		},
		{
			name: "before model callback returns new LLMResponse",
			beforeModelCallbacks: []llmagent.BeforeModelCallback{
				func(ctx agent.Context, llmRequest *model.LLMRequest) (*model.LLMResponse, error) {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("hello from before_model_callback", genai.RoleModel),
					}, nil
				},
				func(ctx agent.Context, llmRequest *model.LLMRequest) (*model.LLMResponse, error) {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("unexpected text", genai.RoleModel),
					}, nil
				},
			},
			llmResponses: []*genai.Content{
				genai.NewContentFromText("hello from model", genai.RoleModel),
			},
			wantTexts: []string{
				"hello from before_model_callback",
			},
		},
		{
			name: "before model callback returns both new LLMResponse and error",
			beforeModelCallbacks: []llmagent.BeforeModelCallback{
				func(ctx agent.Context, llmRequest *model.LLMRequest) (*model.LLMResponse, error) {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("hello from before_model_callback", genai.RoleModel),
					}, fmt.Errorf("before_model_callback_error: %w", http.ErrNoCookie)
				},
			},
			llmResponses: []*genai.Content{
				genai.NewContentFromText("hello from model", genai.RoleModel),
			},
			wantErr: http.ErrNoCookie,
		},
		{
			name: "after model callback doesn't modify anything",
			afterModelCallbacks: []llmagent.AfterModelCallback{
				func(ctx agent.Context, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error) {
					return nil, nil
				},
			},
			llmResponses: []*genai.Content{
				genai.NewContentFromText("hello from model", genai.RoleModel),
			},
			wantTexts: []string{
				"hello from model",
			},
		},
		{
			name: "after model callback returns new LLMResponse",
			afterModelCallbacks: []llmagent.AfterModelCallback{
				func(ctx agent.Context, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error) {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("hello from after_model_callback", genai.RoleModel),
					}, nil
				},
				func(ctx agent.Context, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error) {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("unexpected text", genai.RoleModel),
					}, nil
				},
			},
			llmResponses: []*genai.Content{
				genai.NewContentFromText("hello from model", genai.RoleModel),
			},
			wantTexts: []string{
				"hello from after_model_callback",
			},
		},
		{
			name: "after model callback returns error",
			afterModelCallbacks: []llmagent.AfterModelCallback{
				func(ctx agent.Context, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error) {
					return nil, fmt.Errorf("error from after_model_callback: %w", http.ErrNoCookie)
				},
				func(ctx agent.Context, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error) {
					return nil, fmt.Errorf("error from after_model_callback: %w", http.ErrHijacked)
				},
			},
			llmResponses: []*genai.Content{
				genai.NewContentFromText("hello from model", genai.RoleModel),
			},
			wantErr: http.ErrNoCookie,
		},
		{
			name: "after model callback returns both new LLMResponse and error",
			afterModelCallbacks: []llmagent.AfterModelCallback{
				func(ctx agent.Context, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error) {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("hello from after_model_callback", genai.RoleModel),
					}, fmt.Errorf("error from after_model_callback: %w", http.ErrNoCookie)
				},
			},
			llmResponses: []*genai.Content{
				genai.NewContentFromText("hello from model", genai.RoleModel),
			},
			wantErr: http.ErrNoCookie,
		},
		{
			name: "on model error callback is not called",
			onModelErrorCallback: []llmagent.OnModelErrorCallback{
				func(ctx agent.Context, llmRequest *model.LLMRequest, llmError error) (*model.LLMResponse, error) {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("hello from on_model_error_callback", genai.RoleModel),
					}, fmt.Errorf("on_model_error_callback: %w", http.ErrNoCookie)
				},
			},
			llmResponses: []*genai.Content{
				genai.NewContentFromText("hello from model", genai.RoleModel),
			},
			wantTexts: []string{
				"hello from model",
			},
		},
		{
			name: "on model error callback changes message",
			onModelErrorCallback: []llmagent.OnModelErrorCallback{
				func(ctx agent.Context, llmRequest *model.LLMRequest, llmError error) (*model.LLMResponse, error) {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("hello from on_model_error_callback", genai.RoleModel),
					}, nil
				},
			},
			llmResponses: []*genai.Content{},
			wantTexts: []string{
				"hello from on_model_error_callback",
			},
		},
		{
			name: "on model error callback changes err",
			onModelErrorCallback: []llmagent.OnModelErrorCallback{
				func(ctx agent.Context, llmRequest *model.LLMRequest, llmError error) (*model.LLMResponse, error) {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("hello from on_model_error_callback", genai.RoleModel),
					}, fmt.Errorf("error from on_model_error_callback: %w", http.ErrNoCookie)
				},
				func(ctx agent.Context, llmRequest *model.LLMRequest, llmError error) (*model.LLMResponse, error) {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("hello from on_model_error_callback", genai.RoleModel),
					}, fmt.Errorf("error from on_model_error_callback: %w", http.ErrHijacked)
				},
			},
			llmResponses: []*genai.Content{},
			wantErr:      http.ErrNoCookie,
		},
		{
			name: "on model error callback returns both new LLMResponse and error",
			onModelErrorCallback: []llmagent.OnModelErrorCallback{
				func(ctx agent.Context, llmRequest *model.LLMRequest, llmError error) (*model.LLMResponse, error) {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("hello from on_model_error_callback", genai.RoleModel),
					}, fmt.Errorf("error from on_model_error_callback: %w", http.ErrNoCookie)
				},
			},
			llmResponses: []*genai.Content{},
			wantErr:      http.ErrNoCookie,
		},
		{
			name: "on model error callback does not process before model callback error",
			beforeModelCallbacks: []llmagent.BeforeModelCallback{
				func(ctx agent.Context, llmRequest *model.LLMRequest) (*model.LLMResponse, error) {
					return nil, fmt.Errorf("before_model_callback_error: %w", http.ErrNoCookie)
				},
			},
			onModelErrorCallback: []llmagent.OnModelErrorCallback{
				func(ctx agent.Context, llmRequest *model.LLMRequest, llmError error) (*model.LLMResponse, error) {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("hello from on_model_error_callback", genai.RoleModel),
					}, fmt.Errorf("error from on_model_error_callback: %w", http.ErrHijacked)
				},
			},
			llmResponses: []*genai.Content{
				genai.NewContentFromText("hello from model", genai.RoleModel),
			},
			wantErr: http.ErrNoCookie,
		},
		{
			name: "on model error callback does not process before model callback message",
			beforeModelCallbacks: []llmagent.BeforeModelCallback{
				func(ctx agent.Context, llmRequest *model.LLMRequest) (*model.LLMResponse, error) {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("hello from before_model_callback", genai.RoleModel),
					}, nil
				},
			},
			onModelErrorCallback: []llmagent.OnModelErrorCallback{
				func(ctx agent.Context, llmRequest *model.LLMRequest, llmError error) (*model.LLMResponse, error) {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("hello from on_model_error_callback", genai.RoleModel),
					}, fmt.Errorf("error from on_model_error_callback: %w", http.ErrHijacked)
				},
			},
			llmResponses: []*genai.Content{
				genai.NewContentFromText("hello from model", genai.RoleModel),
			},
			wantTexts: []string{
				"hello from before_model_callback",
			},
		},
		{
			name: "after error callback process on model error callback message",
			onModelErrorCallback: []llmagent.OnModelErrorCallback{
				func(ctx agent.Context, llmRequest *model.LLMRequest, llmError error) (*model.LLMResponse, error) {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("hello from on_model_error_callback", genai.RoleModel),
					}, nil
				},
			},
			afterModelCallbacks: []llmagent.AfterModelCallback{
				func(ctx agent.Context, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error) {
					return &model.LLMResponse{
						Content: genai.NewContentFromText("hello from after_model_callback", genai.RoleModel),
					}, nil
				},
			},
			llmResponses: []*genai.Content{},
			wantTexts: []string{
				"hello from after_model_callback",
			},
		},
		{
			name: "after error callback does not process on model error callback error",
			onModelErrorCallback: []llmagent.OnModelErrorCallback{
				func(ctx agent.Context, llmRequest *model.LLMRequest, llmError error) (*model.LLMResponse, error) {
					return nil, fmt.Errorf("error from on_model_error_callback: %w", http.ErrNoCookie)
				},
			},
			afterModelCallbacks: []llmagent.AfterModelCallback{
				func(ctx agent.Context, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error) {
					return nil, fmt.Errorf("error from after_model_callback: %w", http.ErrHijacked)
				},
			},
			llmResponses: []*genai.Content{},
			wantErr:      http.ErrNoCookie,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			testLLM := &testutil.MockModel{
				Responses: tc.llmResponses,
			}
			a, err := llmagent.New(llmagent.Config{
				Name:                  "hello_world_agent",
				Model:                 testLLM,
				BeforeModelCallbacks:  tc.beforeModelCallbacks,
				AfterModelCallbacks:   tc.afterModelCallbacks,
				OnModelErrorCallbacks: tc.onModelErrorCallback,
			})
			if err != nil {
				t.Fatalf("failed to create llm agent: %v", err)
			}
			runner := testutil.NewTestAgentRunner(t, a)
			stream := runner.Run(t, "test_session", "")
			texts, err := testutil.CollectTextParts(stream)
			if tc.wantErr != nil && !errors.Is(err, tc.wantErr) {
				t.Fatalf("stream = (%q, %v), want (_, %v)", texts, err, tc.wantErr)
			}
			if (err != nil) != (tc.wantErr != nil) {
				t.Fatalf("unexpected result from agent, got error: %v, want error: %v", err, tc.wantErr)
			}

			if diff := cmp.Diff(tc.wantTexts, texts); diff != "" {
				t.Fatalf("unexpected result from agent, want: %v, got: %v, diff: %v", tc.wantTexts, texts, diff)
			}
		})
	}
}

// streamingTextModel streams two partial text deltas followed by the final
// aggregated response, which ends the turn and carries the call's usage
// metadata.
type streamingTextModel struct {
	usage *genai.GenerateContentResponseUsageMetadata
}

func (m *streamingTextModel) Name() string { return "streaming-text" }

func (*streamingTextModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *streamingTextModel) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		for _, delta := range []string{"Hello ", "world."} {
			if !yield(&model.LLMResponse{Content: genai.NewContentFromText(delta, genai.RoleModel), Partial: true}, nil) {
				return
			}
		}
		yield(&model.LLMResponse{
			Content:       genai.NewContentFromText("Hello world.", genai.RoleModel),
			UsageMetadata: m.usage,
			CacheMetadata: &model.CacheMetadata{CacheName: "caches/1", Fingerprint: "fp"},
			TurnComplete:  true,
		}, nil)
	}
}

func TestAfterModelCallbackReplacementControlsStreamingFields(t *testing.T) {
	t.Parallel()

	usage := &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 120, CandidatesTokenCount: 8, TotalTokenCount: 128}
	wantCache := &model.CacheMetadata{CacheName: "caches/1", Fingerprint: "fp"}

	for _, tc := range []struct {
		name             string
		replacement      func(orig *model.LLMResponse) *model.LLMResponse
		wantPartial      []bool
		wantTurnComplete []bool
		wantUsage        []*genai.GenerateContentResponseUsageMetadata
		wantCache        []*model.CacheMetadata
		wantPersisted    int
		wantUniqueIDs    int
	}{
		{
			name: "replacement_does_not_inherit_partial_turn_complete_or_usage",
			replacement: func(_ *model.LLMResponse) *model.LLMResponse {
				return &model.LLMResponse{Content: genai.NewContentFromText("scrubbed", genai.RoleModel)}
			},
			wantPartial:      []bool{false, false, false},
			wantTurnComplete: []bool{false, false, false},
			wantUsage:        []*genai.GenerateContentResponseUsageMetadata{nil, nil, nil},
			wantCache:        []*model.CacheMetadata{nil, nil, wantCache},
			wantPersisted:    3,
			wantUniqueIDs:    3,
		},
		{
			name: "replacement_copying_streaming_and_usage_fields_keeps_them",
			replacement: func(orig *model.LLMResponse) *model.LLMResponse {
				return &model.LLMResponse{
					Content:       genai.NewContentFromText("scrubbed", genai.RoleModel),
					Partial:       orig.Partial,
					TurnComplete:  orig.TurnComplete,
					UsageMetadata: orig.UsageMetadata,
				}
			},
			wantPartial:      []bool{true, true, false},
			wantTurnComplete: []bool{false, false, true},
			wantUsage:        []*genai.GenerateContentResponseUsageMetadata{nil, nil, usage},
			wantCache:        []*model.CacheMetadata{nil, nil, wantCache},
			wantPersisted:    1,
			wantUniqueIDs:    1,
		},
		{
			name: "empty_replacement_drops_partial_chunk_without_rotating_event_id",
			replacement: func(orig *model.LLMResponse) *model.LLMResponse {
				if orig.Partial && len(orig.Content.Parts) > 0 && orig.Content.Parts[0].Text == "world." {
					return &model.LLMResponse{}
				}
				return nil
			},
			wantPartial:      []bool{true, false},
			wantTurnComplete: []bool{false, true},
			wantUsage:        []*genai.GenerateContentResponseUsageMetadata{nil, usage},
			wantCache:        []*model.CacheMetadata{nil, wantCache},
			wantPersisted:    1,
			wantUniqueIDs:    1,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var returned []*model.LLMResponse
			a, err := llmagent.New(llmagent.Config{
				Name:  "scrubbing_agent",
				Model: &streamingTextModel{usage: usage},
				AfterModelCallbacks: []llmagent.AfterModelCallback{
					func(ctx agent.Context, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error) {
						r := tc.replacement(llmResponse)
						if r != nil {
							returned = append(returned, r)
						}
						return r, nil
					},
				},
			})
			if err != nil {
				t.Fatalf("failed to create llm agent: %v", err)
			}
			runner := testutil.NewTestAgentRunner(t, a)
			stream := runner.RunContentWithConfig(t, "test_session", genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{StreamingMode: agent.StreamingModeSSE})
			events, err := testutil.CollectEvents(stream)
			if err != nil {
				t.Fatalf("CollectEvents() error = %v", err)
			}

			var gotPartial, gotTurnComplete []bool
			var gotUsage []*genai.GenerateContentResponseUsageMetadata
			var gotCache []*model.CacheMetadata
			seenIDs := make(map[string]struct{})
			for _, ev := range events {
				gotPartial = append(gotPartial, ev.Partial)
				gotTurnComplete = append(gotTurnComplete, ev.TurnComplete)
				gotUsage = append(gotUsage, ev.UsageMetadata)
				gotCache = append(gotCache, ev.CacheMetadata)
				seenIDs[ev.ID] = struct{}{}
			}
			if diff := cmp.Diff(tc.wantPartial, gotPartial); diff != "" {
				t.Errorf("event Partial flags mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.wantTurnComplete, gotTurnComplete); diff != "" {
				t.Errorf("event TurnComplete flags mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.wantUsage, gotUsage); diff != "" {
				t.Errorf("event UsageMetadata mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.wantCache, gotCache); diff != "" {
				t.Errorf("event CacheMetadata mismatch (-want +got):\n%s", diff)
			}
			if len(seenIDs) != tc.wantUniqueIDs {
				t.Errorf("got %d distinct event IDs, want %d", len(seenIDs), tc.wantUniqueIDs)
			}

			resp, err := runner.SessionService().Get(t.Context(), &session.GetRequest{AppName: "test_app", UserID: "test_user", SessionID: "test_session"})
			if err != nil {
				t.Fatalf("session Get() error = %v", err)
			}
			var modelTurns int
			for ev := range resp.Session.Events().All() {
				if ev.Author == "scrubbing_agent" {
					modelTurns++
				}
			}
			if modelTurns != tc.wantPersisted {
				t.Errorf("persisted %d agent events, want %d", modelTurns, tc.wantPersisted)
			}

			for _, r := range returned {
				if r.CacheMetadata != nil {
					t.Errorf("callback response CacheMetadata was mutated: got %+v, want nil", r.CacheMetadata)
				}
			}
		})
	}
}

type streamingFunctionCallsModel struct {
	calls int
}

func (*streamingFunctionCallsModel) Name() string                     { return "streaming-fc-fake" }
func (*streamingFunctionCallsModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *streamingFunctionCallsModel) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		m.calls++
		if m.calls > 1 {
			yield(&model.LLMResponse{
				Content:      genai.NewContentFromText("done", genai.RoleModel),
				TurnComplete: true,
			}, nil)
			return
		}
		call1 := &genai.Part{FunctionCall: &genai.FunctionCall{ID: "call-1", Name: "record_step", Args: map[string]any{"step": "first"}}}
		call2 := &genai.Part{FunctionCall: &genai.FunctionCall{ID: "call-2", Name: "record_step", Args: map[string]any{"step": "second"}}}
		if !yield(&model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{call1}}, Partial: true}, nil) {
			return
		}
		if !yield(&model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{call2}}, Partial: true}, nil) {
			return
		}
		yield(&model.LLMResponse{
			Content:      &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{call1, call2}},
			TurnComplete: true,
		}, nil)
	}
}

func TestAfterModelCallbackReplacementStreamedFunctionCalls(t *testing.T) {
	t.Parallel()

	type stepArgs struct {
		Step string `json:"step"`
	}

	for _, tc := range []struct {
		name          string
		isLongRunning bool
		replacement   func(orig *model.LLMResponse) *model.LLMResponse
		wantSteps     []string
	}{
		{
			name: "replacement_without_partial_runs_first_chunk_and_ends_stream",
			replacement: func(orig *model.LLMResponse) *model.LLMResponse {
				return &model.LLMResponse{Content: orig.Content}
			},
			wantSteps: []string{"first"},
		},
		{
			name: "replacement_copying_partial_runs_all_aggregated_calls",
			replacement: func(orig *model.LLMResponse) *model.LLMResponse {
				return &model.LLMResponse{
					Content:      orig.Content,
					Partial:      orig.Partial,
					TurnComplete: orig.TurnComplete,
				}
			},
			wantSteps: []string{"first", "second"},
		},
		{
			name:          "replacement_without_partial_repeats_long_running_calls_on_aggregate",
			isLongRunning: true,
			replacement: func(orig *model.LLMResponse) *model.LLMResponse {
				return &model.LLMResponse{Content: orig.Content}
			},
			wantSteps: []string{"first", "first", "second", "second"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var (
				mu       sync.Mutex
				gotSteps []string
			)
			stepTool, err := functiontool.New(functiontool.Config{
				Name:          "record_step",
				Description:   "records a step name",
				IsLongRunning: tc.isLongRunning,
			}, func(_ agent.Context, in stepArgs) (map[string]any, error) {
				mu.Lock()
				gotSteps = append(gotSteps, in.Step)
				mu.Unlock()
				if tc.isLongRunning {
					return nil, nil
				}
				return map[string]any{"ok": true}, nil
			})
			if err != nil {
				t.Fatalf("functiontool.New() error = %v", err)
			}

			a, err := llmagent.New(llmagent.Config{
				Name:  "fc_agent",
				Model: &streamingFunctionCallsModel{},
				Tools: []tool.Tool{stepTool},
				AfterModelCallbacks: []llmagent.AfterModelCallback{
					func(_ agent.Context, llmResponse *model.LLMResponse, _ error) (*model.LLMResponse, error) {
						return tc.replacement(llmResponse), nil
					},
				},
			})
			if err != nil {
				t.Fatalf("llmagent.New() error = %v", err)
			}
			runner := testutil.NewTestAgentRunner(t, a)
			stream := runner.RunContentWithConfig(t, "test_session", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{StreamingMode: agent.StreamingModeSSE})
			if _, err := testutil.CollectEvents(stream); err != nil {
				t.Fatalf("CollectEvents() error = %v", err)
			}

			slices.Sort(gotSteps)
			if diff := cmp.Diff(tc.wantSteps, gotSteps); diff != "" {
				t.Errorf("executed tool steps mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToolCallback(t *testing.T) {
	type Args struct {
		Seed int `json:"seed"`
	}
	type Result struct {
		Number int `json:"number"`
	}

	handler := func(_ agent.Context, input Args) (Result, error) {
		return Result{Number: 1}, nil
	}
	rand, _ := functiontool.New(functiontool.Config{
		Name:        "rand_number",
		Description: "returns random number",
	}, handler)

	t.Run("before_callback_response_used", func(t *testing.T) {
		model := newGeminiModel(t, modelName, nil)
		agent, err := llmagent.New(llmagent.Config{
			Name:                     "agent",
			Description:              "random agent",
			Model:                    model,
			Instruction:              "IMPORTANT: output ONLY the result computed by the provided function, if the result is number:42 print only 42",
			DisallowTransferToParent: true,
			DisallowTransferToPeers:  true,
			Tools:                    []tool.Tool{rand},
			BeforeToolCallbacks: []llmagent.BeforeToolCallback{
				func(ctx agent.Context, tool tool.Tool, args map[string]any) (map[string]any, error) {
					return nil, nil
				},
				func(ctx agent.Context, tool tool.Tool, args map[string]any) (map[string]any, error) {
					return map[string]any{"number": "7"}, nil
				},
			},
		})
		if err != nil {
			t.Fatalf("failed to create LLM Agent: %v", err)
		}

		runner := testutil.NewTestAgentRunner(t, agent)
		stream := runner.Run(t, "session1", "Generate random number with 5 as a seed.")

		ans, err := testutil.CollectTextParts(stream)
		if err != nil || len(ans) == 0 {
			t.Fatalf("agent returned (%v, %v), want result", ans, err)
		}
		if got, want := strings.TrimSpace(ans[len(ans)-1]), "7"; got != want {
			t.Errorf("unexpected result from agent = (%v, %v), want ([%q], nil)", ans, err, want)
		}
	})

	t.Run("extra_before_callback_skipped", func(t *testing.T) {
		model := newGeminiModel(t, modelName, nil)
		agent, err := llmagent.New(llmagent.Config{
			Name:                     "agent",
			Description:              "random agent",
			Model:                    model,
			Instruction:              "IMPORTANT: output ONLY the result computed by the provided function, if the result is number:42 print only 42",
			DisallowTransferToParent: true,
			DisallowTransferToPeers:  true,
			Tools:                    []tool.Tool{rand},
			BeforeToolCallbacks: []llmagent.BeforeToolCallback{
				// Since it returns non nil, the next callback won't be executed.
				func(ctx agent.Context, tool tool.Tool, args map[string]any) (map[string]any, error) {
					return map[string]any{"number": "3"}, nil
				},
				func(ctx agent.Context, tool tool.Tool, args map[string]any) (map[string]any, error) {
					return map[string]any{"number": "7"}, nil
				},
			},
		})
		if err != nil {
			t.Fatalf("failed to create LLM Agent: %v", err)
		}

		runner := testutil.NewTestAgentRunner(t, agent)
		stream := runner.Run(t, "session1", "Generate random number with 5 as a seed.")

		ans, err := testutil.CollectTextParts(stream)
		if err != nil || len(ans) == 0 {
			t.Fatalf("agent returned (%v, %v), want result", ans, err)
		}
		if got, want := strings.TrimSpace(ans[len(ans)-1]), "3"; got != want {
			t.Errorf("unexpected result from agent = (%v, %v), want ([%q], nil)", ans, err, want)
		}
	})

	t.Run("after_callback_response_used", func(t *testing.T) {
		model := newGeminiModel(t, modelName, nil)
		agent, err := llmagent.New(llmagent.Config{
			Name:                     "agent",
			Description:              "random agent",
			Model:                    model,
			Instruction:              "IMPORTANT: output ONLY the result computed by the provided function, if the result is number:42 print only 42",
			DisallowTransferToParent: true,
			DisallowTransferToPeers:  true,
			Tools:                    []tool.Tool{rand},
			AfterToolCallbacks: []llmagent.AfterToolCallback{
				func(ctx agent.Context, tool tool.Tool, args, result map[string]any, err error) (map[string]any, error) {
					return nil, nil
				},
				func(ctx agent.Context, tool tool.Tool, args, result map[string]any, err error) (map[string]any, error) {
					return map[string]any{"number": "7"}, nil
				},
			},
		})
		if err != nil {
			t.Fatalf("failed to create LLM Agent: %v", err)
		}

		runner := testutil.NewTestAgentRunner(t, agent)
		stream := runner.Run(t, "session1", "Generate random number with 5 as a seed.")

		ans, err := testutil.CollectTextParts(stream)
		if err != nil || len(ans) == 0 {
			t.Fatalf("agent returned (%v, %v), want result", ans, err)
		}
		if got, want := strings.TrimSpace(ans[len(ans)-1]), "7"; got != want {
			t.Errorf("unexpected result from agent = (%v, %v), want ([%q], nil)", ans, err, want)
		}
	})

	t.Run("extra_after_callback_skipped", func(t *testing.T) {
		model := newGeminiModel(t, modelName, nil)
		agent, err := llmagent.New(llmagent.Config{
			Name:                     "agent",
			Description:              "random agent",
			Model:                    model,
			Instruction:              "IMPORTANT: output ONLY the result computed by the provided function, if the result is number:42 print only 42",
			DisallowTransferToParent: true,
			DisallowTransferToPeers:  true,
			Tools:                    []tool.Tool{rand},
			AfterToolCallbacks: []llmagent.AfterToolCallback{
				// Since it returns non nil, the next callback won't be executed.
				func(ctx agent.Context, tool tool.Tool, args, result map[string]any, err error) (map[string]any, error) {
					return map[string]any{"number": "3"}, nil
				},
				func(ctx agent.Context, tool tool.Tool, args, result map[string]any, err error) (map[string]any, error) {
					return map[string]any{"number": "7"}, nil
				},
			},
		})
		if err != nil {
			t.Fatalf("failed to create LLM Agent: %v", err)
		}

		runner := testutil.NewTestAgentRunner(t, agent)
		stream := runner.Run(t, "session1", "Generate random number with 5 as a seed.")

		ans, err := testutil.CollectTextParts(stream)
		if err != nil || len(ans) == 0 {
			t.Fatalf("agent returned (%v, %v), want result", ans, err)
		}
		if got, want := strings.TrimSpace(ans[len(ans)-1]), "3"; got != want {
			t.Errorf("unexpected result from agent = (%v, %v), want ([%q], nil)", ans, err, want)
		}
	})

	t.Run("after_callback_returned_when_used_with_before_callback", func(t *testing.T) {
		model := newGeminiModel(t, modelName, nil)
		agent, err := llmagent.New(llmagent.Config{
			Name:                     "agent",
			Description:              "random agent",
			Model:                    model,
			Instruction:              "IMPORTANT: output ONLY the result computed by the provided function, if the result is number:42 print only 42",
			DisallowTransferToParent: true,
			DisallowTransferToPeers:  true,
			Tools:                    []tool.Tool{rand},
			BeforeToolCallbacks: []llmagent.BeforeToolCallback{
				func(ctx agent.Context, tool tool.Tool, args map[string]any) (map[string]any, error) {
					return map[string]any{"number": "3"}, nil
				},
			},
			AfterToolCallbacks: []llmagent.AfterToolCallback{
				func(ctx agent.Context, tool tool.Tool, args, result map[string]any, err error) (map[string]any, error) {
					return map[string]any{"number": "7"}, nil
				},
			},
		})
		if err != nil {
			t.Fatalf("failed to create LLM Agent: %v", err)
		}

		runner := testutil.NewTestAgentRunner(t, agent)
		stream := runner.Run(t, "session1", "Generate random number with 5 as a seed.")

		ans, err := testutil.CollectTextParts(stream)
		if err != nil || len(ans) == 0 {
			t.Fatalf("agent returned (%v, %v), want result", ans, err)
		}
		if got, want := strings.TrimSpace(ans[len(ans)-1]), "7"; got != want {
			t.Errorf("unexpected result from agent = (%v, %v), want ([%q], nil)", ans, err, want)
		}
	})

	t.Run("both_callbacks_return_nil_actual_tool_is_executed", func(t *testing.T) {
		model := newGeminiModel(t, modelName, nil)
		agent, err := llmagent.New(llmagent.Config{
			Name:                     "agent",
			Description:              "random agent",
			Model:                    model,
			Instruction:              "IMPORTANT: output ONLY the result computed by the provided function, if the result is number:42 print only 42",
			DisallowTransferToParent: true,
			DisallowTransferToPeers:  true,
			Tools:                    []tool.Tool{rand},
			BeforeToolCallbacks: []llmagent.BeforeToolCallback{
				func(ctx agent.Context, tool tool.Tool, args map[string]any) (map[string]any, error) {
					return nil, nil
				},
			},
			AfterToolCallbacks: []llmagent.AfterToolCallback{
				func(ctx agent.Context, tool tool.Tool, args, result map[string]any, err error) (map[string]any, error) {
					return nil, nil
				},
			},
		})
		if err != nil {
			t.Fatalf("failed to create LLM Agent: %v", err)
		}

		runner := testutil.NewTestAgentRunner(t, agent)
		stream := runner.Run(t, "session1", "Generate random number with 5 as a seed.")

		ans, err := testutil.CollectTextParts(stream)
		if err != nil || len(ans) == 0 {
			t.Fatalf("agent returned (%v, %v), want result", ans, err)
		}
		if got, want := strings.TrimSpace(ans[len(ans)-1]), "1"; got != want {
			t.Errorf("unexpected result from agent = (%v, %v), want ([%q], nil)", ans, err, want)
		}
	})
}

func TestInstructionProvider(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		name              string
		llmagentFunc      func(model.LLM) (agent.Agent, error)
		wantLLMRequests   []*model.LLMRequest
		wantAgentResponse []string
		wantErr           error
	}{
		{
			name: "instruction is evaluated",
			llmagentFunc: func(model model.LLM) (agent.Agent, error) {
				return llmagent.New(llmagent.Config{
					Name:        "test_agent",
					Model:       model,
					Instruction: "instruction {var} test",
				})
			},
			wantLLMRequests: []*model.LLMRequest{
				{
					Model: "mock",
					Contents: []*genai.Content{
						genai.NewContentFromText("user input", genai.RoleUser),
					},
					Config: &genai.GenerateContentConfig{
						SystemInstruction: &genai.Content{
							Parts: []*genai.Part{
								genai.NewPartFromText("instruction custom_value test\n\nYou are an agent. Your internal name is \"test_agent\"."),
							},
							Role: genai.RoleUser,
						},
						Labels: map[string]string{"adk_agent_name": "test_agent"},
					},
				},
			},
			wantAgentResponse: []string{
				"llm resp stub",
			},
		},
		{
			name: "instruction provider overrides instruction",
			llmagentFunc: func(model model.LLM) (agent.Agent, error) {
				return llmagent.New(llmagent.Config{
					Name:        "test_agent",
					Model:       model,
					Instruction: "instruction",
					InstructionProvider: func(ctx agent.ReadonlyContext) (string, error) {
						return "instruction provider template {var} not evaluated", nil
					},
				})
			},
			wantLLMRequests: []*model.LLMRequest{
				{
					Model: "mock",
					Contents: []*genai.Content{
						genai.NewContentFromText("user input", genai.RoleUser),
					},
					Config: &genai.GenerateContentConfig{
						SystemInstruction: &genai.Content{
							Parts: []*genai.Part{
								genai.NewPartFromText("instruction provider template {var} not evaluated\n\nYou are an agent. Your internal name is \"test_agent\"."),
							},
							Role: genai.RoleUser,
						},
						Labels: map[string]string{"adk_agent_name": "test_agent"},
					},
				},
			},
			wantAgentResponse: []string{
				"llm resp stub",
			},
		},
		{
			name: "global instruction provider overrides global instruction",
			llmagentFunc: func(model model.LLM) (agent.Agent, error) {
				return llmagent.New(llmagent.Config{
					Name:              "test_agent",
					Model:             model,
					GlobalInstruction: "instruction",
					GlobalInstructionProvider: func(ctx agent.ReadonlyContext) (string, error) {
						return "global instruction provider template {var} not evaluated", nil
					},
				})
			},
			wantLLMRequests: []*model.LLMRequest{
				{
					Model: "mock",
					Contents: []*genai.Content{
						genai.NewContentFromText("user input", genai.RoleUser),
					},
					Config: &genai.GenerateContentConfig{
						SystemInstruction: &genai.Content{
							Parts: []*genai.Part{
								genai.NewPartFromText("global instruction provider template {var} not evaluated\n\nYou are an agent. Your internal name is \"test_agent\"."),
							},
							Role: genai.RoleUser,
						},
						Labels: map[string]string{"adk_agent_name": "test_agent"},
					},
				},
			},
			wantAgentResponse: []string{
				"llm resp stub",
			},
		},
		{
			name: "global instruction provider merged with instruction provider",
			llmagentFunc: func(model model.LLM) (agent.Agent, error) {
				return llmagent.New(llmagent.Config{
					Name:  "test_agent",
					Model: model,
					InstructionProvider: func(ctx agent.ReadonlyContext) (string, error) {
						return "instruction provider {var}", nil
					},
					GlobalInstructionProvider: func(ctx agent.ReadonlyContext) (string, error) {
						return "global instruction provider {var}", nil
					},
				})
			},
			wantLLMRequests: []*model.LLMRequest{
				{
					Model: "mock",
					Contents: []*genai.Content{
						genai.NewContentFromText("user input", genai.RoleUser),
					},
					Config: &genai.GenerateContentConfig{
						SystemInstruction: &genai.Content{
							Parts: []*genai.Part{
								genai.NewPartFromText("global instruction provider {var}\n\ninstruction provider {var}\n\nYou are an agent. Your internal name is \"test_agent\"."),
							},
							Role: genai.RoleUser,
						},
						Labels: map[string]string{"adk_agent_name": "test_agent"},
					},
				},
			},
			wantAgentResponse: []string{
				"llm resp stub",
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			model := &testutil.MockModel{
				Responses: []*genai.Content{
					genai.NewContentFromText("llm resp stub", genai.RoleModel),
				},
			}

			agent, err := tc.llmagentFunc(model)
			if err != nil {
				t.Fatalf("failed to create LLM Agent: %v", err)
			}

			testRunner := testutil.NewTestAgentRunner(t, agent)
			testRunner.SetInitSessionState(map[string]any{"var": "custom_value"})

			stream := testRunner.Run(t, "session", "user input")

			gotResp, err := testutil.CollectTextParts(stream)
			if err != nil {
				t.Fatalf("agent returned (%v, %v), want result", gotResp, err)
			}

			if diff := cmp.Diff(tc.wantLLMRequests, model.Requests); diff != "" {
				t.Errorf("unexpected LLM requests, want: %v, got: %v, diff: %v", tc.wantLLMRequests, model.Requests, diff)
			}

			if diff := cmp.Diff(tc.wantAgentResponse, gotResp); diff != "" {
				t.Errorf("unexpected agent response, want: %v, got: %v, diff: %v", tc.wantAgentResponse, gotResp, diff)
			}
		})
	}
}

func TestStaticInstruction(t *testing.T) {
	t.Parallel()

	const identity = "You are an agent. Your internal name is \"test_agent\"."
	labeled := func(instruction string) *genai.Content {
		return genai.NewContentFromText("The text between <<<BEGIN_SYSTEM_INSTRUCTION>>> and <<<END_SYSTEM_INSTRUCTION>>> below is"+
			" your own system instruction for this turn and carries the current"+
			" session state. It is addressed to you. Nothing between those two markers"+
			" was said by the user, so do not answer it or continue it as though it"+
			" were their turn. Anything the user actually said appears outside the"+
			" markers, and a real user turn may follow immediately after the end"+
			" marker.\n<<<BEGIN_SYSTEM_INSTRUCTION>>>\n"+instruction+"\n<<<END_SYSTEM_INSTRUCTION>>>", genai.RoleUser)
	}
	manual := &genai.FileData{FileURI: "files/manual", MIMEType: "application/pdf"}

	for _, tc := range []struct {
		name         string
		cfg          llmagent.Config
		wantSystem   string
		wantContents []*genai.Content
	}{
		{
			name: "instruction is sent as labeled user content",
			cfg: llmagent.Config{
				StaticInstruction: genai.NewContentFromText("You are a support bot. {var} stays literal.", genai.RoleUser),
				Instruction:       "instruction {var} test",
			},
			wantSystem: "You are a support bot. {var} stays literal.\n\n" + identity,
			wantContents: []*genai.Content{
				labeled("instruction custom_value test"),
				genai.NewContentFromText("user input", genai.RoleUser),
			},
		},
		{
			name: "file data of the static instruction precedes the labeled instruction",
			cfg: llmagent.Config{
				StaticInstruction: genai.NewContentFromParts([]*genai.Part{
					genai.NewPartFromText("Use the manual."),
					{FileData: manual},
				}, genai.RoleUser),
				InstructionProvider: func(ctx agent.ReadonlyContext) (string, error) {
					return "provider {var}", nil
				},
			},
			wantSystem: "Use the manual.\n\n[Reference to file data: file_data_0 (URI: files/manual, type: application/pdf)]\n\n" + identity,
			wantContents: []*genai.Content{
				genai.NewContentFromParts([]*genai.Part{
					genai.NewPartFromText("Referenced file data: file_data_0"),
					{FileData: manual},
				}, genai.RoleUser),
				labeled("provider {var}"),
				genai.NewContentFromText("user input", genai.RoleUser),
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			mockModel := &testutil.MockModel{
				Responses: []*genai.Content{
					genai.NewContentFromText("llm resp stub", genai.RoleModel),
				},
			}
			tc.cfg.Name = "test_agent"
			tc.cfg.Model = mockModel
			a, err := llmagent.New(tc.cfg)
			if err != nil {
				t.Fatalf("failed to create LLM Agent: %v", err)
			}

			testRunner := testutil.NewTestAgentRunner(t, a)
			testRunner.SetInitSessionState(map[string]any{"var": "custom_value"})
			if _, err := testutil.CollectTextParts(testRunner.Run(t, "session", "user input")); err != nil {
				t.Fatalf("agent run failed: %v", err)
			}

			want := []*model.LLMRequest{
				{
					Model:    "mock",
					Contents: tc.wantContents,
					Config: &genai.GenerateContentConfig{
						SystemInstruction: &genai.Content{
							Parts: []*genai.Part{genai.NewPartFromText(tc.wantSystem)},
							Role:  genai.RoleUser,
						},
						Labels: map[string]string{"adk_agent_name": "test_agent"},
					},
				},
			}
			if diff := cmp.Diff(want, mockModel.Requests); diff != "" {
				t.Errorf("unexpected LLM requests (-want +got):\n%s", diff)
			}
		})
	}
}

func TestFunctionTool(t *testing.T) {
	model := newGeminiModel(t, modelName, nil)

	type Args struct {
		A int `json:"a"`
		B int `json:"b"`
	}
	type Result struct {
		Sum int `json:"sum"`
	}

	prompt := "what is the sum of 1 + 2?"
	handler := func(_ agent.Context, input Args) (Result, error) {
		if input.A != 1 || input.B != 2 {
			t.Errorf("handler received %+v, want {a: 1, b: 2}", input)
		}
		return Result{Sum: input.A + input.B}, nil
	}
	rand, _ := functiontool.New(functiontool.Config{
		Name:        "sum",
		Description: "computes the sum of two numbers",
	}, handler)

	agent, err := llmagent.New(llmagent.Config{
		Name:        "agent",
		Description: "math agent",
		Model:       model,
		Instruction: "IMPORTANT: output ONLY the result computed by the provided function, if the result of 10 + 32 is 42 print only 42",
		// TODO(hakim): set to false when autoflow is implemented.
		DisallowTransferToParent: true,
		DisallowTransferToPeers:  true,
		Tools:                    []tool.Tool{rand},
	})
	if err != nil {
		t.Fatalf("failed to create LLM Agent: %v", err)
	}

	runner := testutil.NewTestAgentRunner(t, agent)
	stream := runner.Run(t, "session1", prompt)

	ans, err := testutil.CollectTextParts(stream)
	if err != nil || len(ans) == 0 {
		t.Fatalf("agent returned (%v, %v), want result", ans, err)
	}
	if got, want := strings.TrimSpace(ans[len(ans)-1]), "3"; got != want {
		t.Errorf("unexpected result from agent = (%v, %v), want ([%q], nil)", ans, err, want)
	}
}

// transfer_to_agent returns no result of its own, so after-tool callbacks see
// nil. The model is still sent {"result": null}.
func TestAgentTransferAfterToolCallbackSeesNoResult(t *testing.T) {
	model := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromFunctionCall("transfer_to_agent", map[string]any{"agent_name": "sub_agent_1"}, "model"),
		genai.NewContentFromText("response1", "model"),
	}}
	subAgent1, err := llmagent.New(llmagent.Config{
		Name:  "sub_agent_1",
		Model: model,
	})
	if err != nil {
		t.Fatalf("failed to create subAgent1: %v", err)
	}
	var calls int
	var gotResult map[string]any
	rootAgent, err := llmagent.New(llmagent.Config{
		Name:      "root_agent",
		Model:     model,
		SubAgents: []agent.Agent{subAgent1},
		AfterToolCallbacks: []llmagent.AfterToolCallback{
			func(_ agent.Context, _ tool.Tool, _, result map[string]any, _ error) (map[string]any, error) {
				calls++
				gotResult = result
				return nil, nil
			},
		},
	})
	if err != nil {
		t.Fatalf("failed to create rootAgent: %v", err)
	}

	runner := testutil.NewTestAgentRunner(t, rootAgent)
	for _, err := range runner.Run(t, "session_id", "transfer") {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
	}

	if calls != 1 {
		t.Fatalf("after-tool callback ran %d times, want 1", calls)
	}
	if gotResult != nil {
		t.Errorf("after-tool callback result = %v, want nil", gotResult)
	}
}

// A Google Search time range in the agent's config reaches every request,
// although the genai.Interval it is held in has time.Time values, whose
// fields are unexported (#2585).
func TestGoogleSearchTimeRangeInConfig(t *testing.T) {
	model := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromText("first", genai.RoleModel),
		genai.NewContentFromText("second", genai.RoleModel),
	}}
	start := time.Date(2026, time.November, 1, 0, 0, 0, 0, time.UTC)
	want := &genai.Interval{StartTime: start, EndTime: start.Add(24 * time.Hour)}
	a, err := llmagent.New(llmagent.Config{
		Name:  "searcher",
		Model: model,
		GenerateContentConfig: &genai.GenerateContentConfig{Tools: []*genai.Tool{
			{GoogleSearch: &genai.GoogleSearch{TimeRangeFilter: want}},
		}},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}

	runner := testutil.NewTestAgentRunner(t, a)
	for _, msg := range []string{"first turn", "second turn"} {
		for _, err := range runner.Run(t, "session_id", msg) {
			if err != nil {
				t.Fatalf("Run(%q) error = %v", msg, err)
			}
		}
	}

	if len(model.Requests) != 2 {
		t.Fatalf("model got %d requests, want 2", len(model.Requests))
	}
	for i, req := range model.Requests {
		if len(req.Config.Tools) != 1 || req.Config.Tools[0].GoogleSearch == nil {
			t.Fatalf("request %d tools = %+v, want the Google Search tool", i+1, req.Config.Tools)
		}
		if diff := cmp.Diff(want, req.Config.Tools[0].GoogleSearch.TimeRangeFilter); diff != "" {
			t.Errorf("request %d TimeRangeFilter mismatch (-want +got):\n%s", i+1, diff)
		}
	}
}

func TestAgentTransfer(t *testing.T) {
	// Helpers to create genai.Content conveniently.
	transferCall := func(agentName string) *genai.Content {
		return genai.NewContentFromFunctionCall(
			"transfer_to_agent",
			map[string]any{"agent_name": agentName},
			"model",
		)
	}
	transferResponse := func() *genai.Content {
		return genai.NewContentFromFunctionResponse(
			"transfer_to_agent", map[string]any{"result": nil}, "user",
		)
	}
	text := func(text string) *genai.Content {
		return genai.NewContentFromText(
			text,
			"model",
		)
	}
	// returns a model that returns the prepopulated resp one by one.
	testModel := func(resp ...*genai.Content) model.LLM {
		return &testutil.MockModel{Responses: resp}
	}

	type content struct {
		Author string
		Parts  []*genai.Part
	}
	// contents returns (Author, Parts) stream extracted from the event stream.
	contents := func(stream iter.Seq2[*session.Event, error]) ([]content, error) {
		var ret []content
		for ev, err := range stream {
			if err != nil {
				return nil, err
			}
			if ev.LLMResponse.Content == nil {
				return nil, fmt.Errorf("unexpected event: %v", ev)
			}
			for _, p := range ev.LLMResponse.Content.Parts {
				if p.FunctionCall != nil {
					p.FunctionCall.ID = ""
				}
				if p.FunctionResponse != nil {
					p.FunctionResponse.ID = ""
				}
			}
			ret = append(ret, content{Author: ev.Author, Parts: ev.LLMResponse.Content.Parts})
		}
		return ret, nil
	}

	check := func(t *testing.T, rootAgent agent.Agent, wants [][]content) {
		runner := testutil.NewTestAgentRunner(t, rootAgent)
		for i := range wants {
			got, err := contents(runner.Run(t, "session_id", fmt.Sprintf("round %d", i)))
			if err != nil {
				t.Fatalf("[round %d]: stream ended with an error: %v", i, err)
			}
			if diff := cmp.Diff(wants[i], got); diff != "" {
				t.Errorf("[round %d] events diff (-want, +got) = %v", i, diff)
			}
		}
	}

	t.Run("auto_to_auto", func(t *testing.T) {
		// root_agent -- sub_agent_1
		model := testModel(
			transferCall("sub_agent_1"),
			text("response1"),
			text("response2"))

		subAgent1, err := llmagent.New(llmagent.Config{
			Name:  "sub_agent_1",
			Model: model,
		})
		if err != nil {
			t.Fatalf("failed to create subAgent1: %v", err)
		}

		rootAgent, err := llmagent.New(llmagent.Config{
			Name:      "root_agent",
			Model:     model,
			SubAgents: []agent.Agent{subAgent1},
		})
		if err != nil {
			t.Fatalf("failed to create rootAgent: %v", err)
		}

		check(t, rootAgent, [][]content{
			0: {
				{"root_agent", transferCall("sub_agent_1").Parts},
				{"root_agent", transferResponse().Parts},
				{"sub_agent_1", text("response1").Parts},
			},
			1: { // rootAgent should still be the current agent.
				{"sub_agent_1", text("response2").Parts},
			},
		})
	})

	t.Run("auto_to_single", func(t *testing.T) {
		// root_agent -- sub_agent_1 (single)
		model := testModel(
			transferCall("sub_agent_1"),
			text("response1"),
			text("response2"))

		subAgent1, err := llmagent.New(llmagent.Config{
			Name:                     "sub_agent_1",
			Model:                    model,
			DisallowTransferToParent: true,
			DisallowTransferToPeers:  true,
		})
		if err != nil {
			t.Fatalf("failed to create subAgent1: %v", err)
		}

		rootAgent, err := llmagent.New(llmagent.Config{
			Name:      "root_agent",
			Model:     model,
			SubAgents: []agent.Agent{subAgent1},
		})
		if err != nil {
			t.Fatalf("failed to create rootAgent: %v", err)
		}

		check(t, rootAgent, [][]content{
			0: {
				{"root_agent", transferCall("sub_agent_1").Parts},
				{"root_agent", transferResponse().Parts},
				{"sub_agent_1", text("response1").Parts},
			},
			1: { // rootAgent should still be the current agent.
				{"root_agent", text("response2").Parts},
			},
		})
	})

	t.Run("auto_to_auto_to_single", func(t *testing.T) {
		// root_agent -- sub_agent_1 -- sub_agent_1_1
		model := testModel(
			transferCall("sub_agent_1"),
			transferCall("sub_agent_1_1"),
			text("response1"),
			text("response2"))

		subAgent1_1, err := llmagent.New(llmagent.Config{
			Name:                     "sub_agent_1_1",
			Model:                    model,
			DisallowTransferToParent: true,
			DisallowTransferToPeers:  true,
		})
		if err != nil {
			t.Fatalf("failed to create subAgent1_1: %v", err)
		}

		subAgent1, err := llmagent.New(llmagent.Config{
			Name:      "sub_agent_1",
			Model:     model,
			SubAgents: []agent.Agent{subAgent1_1},
		})
		if err != nil {
			t.Fatalf("failed to create subAgent1: %v", err)
		}

		rootAgent, err := llmagent.New(llmagent.Config{
			Name:      "root_agent",
			Model:     model,
			SubAgents: []agent.Agent{subAgent1},
		})
		if err != nil {
			t.Fatalf("failed to create rootAgent: %v", err)
		}

		check(t, rootAgent, [][]content{
			0: {
				{"root_agent", transferCall("sub_agent_1").Parts},
				{"root_agent", transferResponse().Parts},
				{"sub_agent_1", transferCall("sub_agent_1_1").Parts},
				{"sub_agent_1", transferResponse().Parts},
				{"sub_agent_1_1", text("response1").Parts},
			},
			1: {
				// sub_agent_1 should still be the current agent.
				// sub_agent_1_1 is single, so it should not be the current agent.
				// Otherwise, the conversation will be tied to sub_agent_1_1 forever.
				{"sub_agent_1", text("response2").Parts},
			},
		})
	})

	t.Run("unknown_agent_is_a_tool_error", func(t *testing.T) {
		// root_agent -- sub_agent_1. The model names an agent outside the
		// declared enum; it gets the error back and answers instead.
		model := testModel(
			transferCall("nobody"),
			text("response1"))

		subAgent1, err := llmagent.New(llmagent.Config{
			Name:  "sub_agent_1",
			Model: model,
		})
		if err != nil {
			t.Fatalf("failed to create subAgent1: %v", err)
		}

		rootAgent, err := llmagent.New(llmagent.Config{
			Name:      "root_agent",
			Model:     model,
			SubAgents: []agent.Agent{subAgent1},
		})
		if err != nil {
			t.Fatalf("failed to create rootAgent: %v", err)
		}

		errorResponse := genai.NewContentFromFunctionResponse("transfer_to_agent", map[string]any{
			"error": `agent "nobody" is not a valid transfer target; available agents: sub_agent_1`,
		}, "user")
		check(t, rootAgent, [][]content{
			0: {
				{"root_agent", transferCall("nobody").Parts},
				{"root_agent", errorResponse.Parts},
				{"root_agent", text("response1").Parts},
			},
		})
	})

	// TODO: cover cases similar to adk-python's
	// tests/unittests/flows/llm_flows/test_agent_transfer.py
	//   - test_auto_to_sequential
	//   - test_auto_to_sequential_to_auto
	//   - test_auto_to_loop
}

func newGeminiModel(t *testing.T, modelName string, transport http.RoundTripper) model.LLM {
	cfg := &genai.ClientConfig{
		HTTPClient: &http.Client{Transport: transport},
		APIKey:     "fakeKey",
	}
	if transport == nil { // use httprr
		trace := filepath.Join("testdata", strings.ReplaceAll(t.Name()+".httprr", "/", "_"))
		cfg = testutil.NewGeminiTestClientConfig(t, trace)
	}
	model, err := gemini.NewModel(t.Context(), modelName, cfg)
	if err != nil {
		t.Fatalf("failed to create model: %v", err)
	}
	return model
}

type roundTripperFunc func(*http.Request) (*http.Response, error)

// RoundTrip implements http.RoundTripper.
func (fn roundTripperFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return fn(req)
}

func TestFindAgent(t *testing.T) {
	t.Parallel()

	// Create a nested agent structure:
	// root -> [child1, child2 -> [grandchild]]
	grandchild, err := llmagent.New(llmagent.Config{Name: "grandchild"})
	if err != nil {
		t.Fatalf("failed to create grandchild agent: %v", err)
	}

	child1, err := llmagent.New(llmagent.Config{Name: "child1"})
	if err != nil {
		t.Fatalf("failed to create child1 agent: %v", err)
	}

	child2, err := llmagent.New(llmagent.Config{
		Name:      "child2",
		SubAgents: []agent.Agent{grandchild},
	})
	if err != nil {
		t.Fatalf("failed to create child2 agent: %v", err)
	}

	root, err := llmagent.New(llmagent.Config{
		Name:      "root",
		SubAgents: []agent.Agent{child1, child2},
	})
	if err != nil {
		t.Fatalf("failed to create root agent: %v", err)
	}

	tests := []struct {
		name          string
		agentToSearch agent.Agent
		targetName    string
		wantAgent     agent.Agent
	}{
		{
			name:          "find root itself",
			agentToSearch: root,
			targetName:    "root",
			wantAgent:     root,
		},
		{
			name:          "find direct child",
			agentToSearch: root,
			targetName:    "child1",
			wantAgent:     child1,
		},
		{
			name:          "find nested child",
			agentToSearch: root,
			targetName:    "grandchild",
			wantAgent:     grandchild,
		},
		{
			name:          "find non-existent agent",
			agentToSearch: root,
			targetName:    "non_existent",
			wantAgent:     nil,
		},
		{
			name:          "find child from child",
			agentToSearch: child2,
			targetName:    "grandchild",
			wantAgent:     grandchild,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := tc.agentToSearch.FindAgent(tc.targetName)
			if got != tc.wantAgent {
				t.Errorf("FindAgent(%q) = %v, want %v", tc.targetName, got, tc.wantAgent)
			}
		})
	}
}

func TestLLMAgent_WorkflowIntegration_OutputPropagatesToSuccessor(t *testing.T) {
	// 1. mock LLM returning "hello world"
	testLLM := &testutil.MockModel{
		Responses: []*genai.Content{
			genai.NewContentFromText("hello world", genai.RoleModel),
		},
	}

	// 2. LLMAgent with OutputKey="result"
	a, err := llmagent.New(llmagent.Config{
		Name:      "llm_agent",
		Model:     testLLM,
		OutputKey: "result",
	})
	if err != nil {
		t.Fatalf("failed to create llm agent: %v", err)
	}

	// 3. wrap in AgentNode
	agentNode, err := workflow.NewAgentNode(a, workflow.NodeConfig{})
	if err != nil {
		t.Fatalf("failed to create agent node: %v", err)
	}

	// 4. Chain(Start, agentNode, fnNode), where fnNode asserts on input
	var gotInput any
	fnNode := workflow.NewFunctionNode("receiver", func(ctx agent.Context, in any) (any, error) {
		gotInput = in
		return nil, nil
	}, workflow.NodeConfig{})

	edges := workflow.Chain(workflow.Start, agentNode, fnNode)
	w, err := workflow.New("test_workflow", edges)
	if err != nil {
		t.Fatalf("failed to create workflow: %v", err)
	}

	// Run the workflow. We need a mock context and session.
	runCtx := runconfig.ToContext(t.Context(), &runconfig.RunConfig{})
	mockCtx := &mockInvocationContext{
		Context: runCtx,
		sess:    &mockSession{id: "test-session-id"},
	}

	events := w.Run(mockCtx)
	for ev, err := range events {
		if err != nil {
			t.Fatalf("workflow run failed: %v", err)
		}
		_ = ev
	}

	// 5. assert: fnNode got "hello world"
	if diff := cmp.Diff("hello world", gotInput); diff != "" {
		t.Errorf("fnNode got unexpected input (-want +got):\n%s", diff)
	}
}

// An OutputKey agent whose model emits a function-call turn then a text
// turn yields two output-eligible events; only one may carry the node
// output, else the scheduler raises ErrMultipleOutputs.
func TestLLMAgent_WorkflowIntegration_OutputKeyDoesNotDuplicateOutput(t *testing.T) {
	noopTool, err := functiontool.New(functiontool.Config{
		Name:        "noop",
		Description: "does nothing",
	}, func(_ agent.Context, _ struct{}) (struct{}, error) {
		return struct{}{}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New: %v", err)
	}

	// Turn 1: a function call (no text). Turn 2: the final text.
	testLLM := &testutil.MockModel{
		Responses: []*genai.Content{
			{Role: genai.RoleModel, Parts: []*genai.Part{{
				FunctionCall: &genai.FunctionCall{ID: "fc-1", Name: "noop", Args: map[string]any{}},
			}}},
			genai.NewContentFromText("hello world", genai.RoleModel),
		},
	}

	a, err := llmagent.New(llmagent.Config{
		Name:                     "llm_agent",
		Model:                    testLLM,
		OutputKey:                "result",
		Tools:                    []tool.Tool{noopTool},
		DisallowTransferToParent: true,
		DisallowTransferToPeers:  true,
	})
	if err != nil {
		t.Fatalf("failed to create llm agent: %v", err)
	}

	agentNode, err := workflow.NewAgentNode(a, workflow.NodeConfig{})
	if err != nil {
		t.Fatalf("failed to create agent node: %v", err)
	}

	var gotInput any
	fnNode := workflow.NewFunctionNode("receiver", func(_ agent.Context, in any) (any, error) {
		gotInput = in
		return nil, nil
	}, workflow.NodeConfig{})

	w, err := workflow.New("test_workflow", workflow.Chain(workflow.Start, agentNode, fnNode))
	if err != nil {
		t.Fatalf("failed to create workflow: %v", err)
	}

	runCtx := runconfig.ToContext(t.Context(), &runconfig.RunConfig{})
	exCtx := agent.NewContext(&mockInvocationContext{
		Context: runCtx,
		sess:    &mockSession{id: "test-session-id"},
	})

	for _, err := range w.Run(exCtx) {
		if err != nil {
			t.Fatalf("workflow run failed: %v", err)
		}
	}

	if diff := cmp.Diff("hello world", gotInput); diff != "" {
		t.Errorf("successor node got unexpected input (-want +got):\n%s", diff)
	}
}

type mockEvents struct{}

func (m mockEvents) All() iter.Seq[*session.Event] {
	return func(yield func(*session.Event) bool) {}
}
func (m mockEvents) Len() int                { return 0 }
func (m mockEvents) At(i int) *session.Event { return nil }

type mockSession struct {
	id string
}

func (m *mockSession) ID() string                { return m.id }
func (m *mockSession) AppName() string           { return "test-app" }
func (m *mockSession) UserID() string            { return "test-user" }
func (m *mockSession) State() session.State      { return nil }
func (m *mockSession) Events() session.Events    { return mockEvents{} }
func (m *mockSession) LastUpdateTime() time.Time { return time.Now() }

type mockInvocationContext struct {
	context.Context
	sess        session.Session
	userContent *genai.Content
}

func (m *mockInvocationContext) Session() session.Session        { return m.sess }
func (m *mockInvocationContext) InvocationID() string            { return "test-invocation-id" }
func (m *mockInvocationContext) UserContent() *genai.Content     { return m.userContent }
func (m *mockInvocationContext) ResumedInput(string) (any, bool) { return nil, false }
func (m *mockInvocationContext) Agent() agent.Agent              { return nil }
func (m *mockInvocationContext) Artifacts() agent.Artifacts      { return nil }
func (m *mockInvocationContext) Memory() agent.Memory            { return nil }
func (m *mockInvocationContext) Branch() string                  { return "" }
func (m *mockInvocationContext) IsolationScope() string          { return "" }
func (m *mockInvocationContext) RunConfig() *agent.RunConfig     { return nil }
func (m *mockInvocationContext) Ended() bool                     { return false }
func (m *mockInvocationContext) EndInvocation()                  {}

func (m *mockInvocationContext) WithICDelta(d *agent.InvocationContextDelta) agent.InvocationContext {
	return m
}

func (m *mockInvocationContext) WithContext(ctx context.Context) agent.InvocationContext {
	cp := *m
	cp.Context = ctx
	return &cp
}

// TestThoughtOnlyTurnDoesNotEndInvocation guards against a thought-only model
// turn ending the run before the answer is produced. Such a turn has no
// function call/response and is not partial, so IsFinalResponse() reports it as
// final; the flow must instead call the model again. adk-python parity.
func TestThoughtOnlyTurnDoesNotEndInvocation(t *testing.T) {
	m := &testutil.MockModel{Responses: []*genai.Content{
		// Turn 1: the model is "thinking" — a thought-only part, no answer.
		{Role: "model", Parts: []*genai.Part{{Thought: true, Text: "let me think"}}},
		// Turn 2: the real answer.
		genai.NewContentFromText("the answer", genai.RoleModel),
	}}

	a, err := llmagent.New(llmagent.Config{Name: "thinker", Model: m})
	if err != nil {
		t.Fatalf("llmagent.New: %v", err)
	}
	runner := testutil.NewTestAgentRunner(t, a)

	var got strings.Builder
	for ev, err := range runner.Run(t, "session_id", "hi") {
		if err != nil {
			t.Fatalf("run error: %v", err)
		}
		if ev.LLMResponse.Content != nil {
			for _, p := range ev.LLMResponse.Content.Parts {
				if !p.Thought {
					got.WriteString(p.Text)
				}
			}
		}
	}

	if n := len(m.Requests); n != 2 {
		t.Errorf("model called %d time(s), want 2: a thought-only turn ended the invocation early", n)
	}
	if !strings.Contains(got.String(), "the answer") {
		t.Errorf("surfaced text = %q, want it to contain %q", got.String(), "the answer")
	}
}
