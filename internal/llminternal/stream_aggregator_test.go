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

package llminternal_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"runtime"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

func TestProgressiveSSEStreamingFunctionCallArguments(t *testing.T) {
	aggregator := llminternal.NewStreamingResponseAggregator()
	ctx := t.Context()

	// Chunk 1: FC name + partial location argument ("New ")
	chunk1 := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{
								Name: "get_weather",
								ID:   "fc_001",
								PartialArgs: []*genai.PartialArg{
									{JsonPath: "$.location", StringValue: "New "},
								},
								WillContinue: new(true),
							},
						},
					},
				},
			},
		},
	}

	// Chunk 2: Continue location argument ("York")
	chunk2 := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{
								PartialArgs: []*genai.PartialArg{
									{JsonPath: "$.location", StringValue: "York"},
								},
								WillContinue: new(true),
							},
						},
					},
				},
			},
		},
	}

	// Chunk 3: Add unit argument, FC complete
	chunk3 := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{
								PartialArgs: []*genai.PartialArg{
									{JsonPath: "$.unit", StringValue: "celsius"},
								},
								WillContinue: new(false),
							},
						},
					},
				},
				FinishReason: genai.FinishReasonStop,
			},
		},
	}

	var processedChunks []*model.LLMResponse

	for _, chunk := range []*genai.GenerateContentResponse{chunk1, chunk2, chunk3} {
		for resp, err := range aggregator.ProcessResponse(ctx, chunk) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if resp != nil {
				processedChunks = append(processedChunks, resp)
			}
		}
	}

	finalResponse := aggregator.Close()
	if finalResponse == nil {
		t.Fatal("expected final response from aggregator")
	}

	parts := finalResponse.Content.Parts
	if len(parts) != 1 {
		t.Fatalf("expected 1 part, got %d", len(parts))
	}

	fcPart := parts[0]
	if fcPart.FunctionCall == nil {
		t.Fatal("expected function call part")
	}
	if fcPart.FunctionCall.Name != "get_weather" {
		t.Errorf("expected get_weather, got %s", fcPart.FunctionCall.Name)
	}
	if fcPart.FunctionCall.ID != "fc_001" {
		t.Errorf("expected fc_001, got %s", fcPart.FunctionCall.ID)
	}

	args := fcPart.FunctionCall.Args
	if args["location"] != "New York" {
		t.Errorf("expected location 'New York', got '%v'", args["location"])
	}
	if args["unit"] != "celsius" {
		t.Errorf("expected unit 'celsius', got '%v'", args["unit"])
	}
}

func TestThoughtSignaturePropagationToFirstFunctionCallSeparateResponses(t *testing.T) {
	aggregator := llminternal.NewStreamingResponseAggregator()
	ctx := t.Context()

	testThoughtSignature := []byte("test_signature_123")

	chunk1 := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{
						{
							// Emulate an executable code part carrying thought signature
							ThoughtSignature: testThoughtSignature,
						},
					},
				},
			},
		},
	}

	chunk2 := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{
								Name: "print",
								Args: map[string]any{"message": "hello"},
							},
						},
						{
							FunctionCall: &genai.FunctionCall{
								Name: "print",
								Args: map[string]any{"message": "world"},
							},
						},
					},
				},
				FinishReason: genai.FinishReasonStop,
			},
		},
	}

	for _, chunk := range []*genai.GenerateContentResponse{chunk1, chunk2} {
		for _, err := range aggregator.ProcessResponse(ctx, chunk) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
		}
	}

	finalResponse := aggregator.Close()
	if finalResponse == nil {
		t.Fatal("expected final response")
	}

	parts := finalResponse.Content.Parts
	if len(parts) != 3 {
		t.Fatalf("expected 3 parts, got %d", len(parts))
	}

	// The first function call should get the propagated thought signature
	fcPart1 := parts[1]
	if fcPart1.FunctionCall == nil || fcPart1.FunctionCall.Name != "print" {
		t.Fatal("expected first function call to be print")
	}
	if string(fcPart1.ThoughtSignature) != string(testThoughtSignature) {
		t.Errorf("expected first function call to have thought signature %s, got %s", string(testThoughtSignature), string(fcPart1.ThoughtSignature))
	}

	// The second function call should NOT get the signature (as intended by user)
	fcPart2 := parts[2]
	if fcPart2.FunctionCall == nil || fcPart2.FunctionCall.Name != "print" {
		t.Fatal("expected second function call to be print")
	}
	if len(fcPart2.ThoughtSignature) > 0 {
		t.Errorf("expected second function call to have no thought signature, but got %s", string(fcPart2.ThoughtSignature))
	}
}

func TestThoughtSignaturePropagationToFirstFunctionCallSingleResponse(t *testing.T) {
	aggregator := llminternal.NewStreamingResponseAggregator()
	ctx := t.Context()

	testThoughtSignature := []byte("test_signature_123")

	chunk := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{
						{
							// Emulate an executable code part carrying thought signature
							ThoughtSignature: testThoughtSignature,
						},
						{
							FunctionCall: &genai.FunctionCall{
								Name: "print",
								Args: map[string]any{"message": "hello"},
							},
						},
						{
							FunctionCall: &genai.FunctionCall{
								Name: "print",
								Args: map[string]any{"message": "world"},
							},
						},
					},
				},
				FinishReason: genai.FinishReasonStop,
			},
		},
	}

	for _, err := range aggregator.ProcessResponse(ctx, chunk) {
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
	}

	finalResponse := aggregator.Close()
	if finalResponse == nil {
		t.Fatal("expected final response")
	}

	parts := finalResponse.Content.Parts
	if len(parts) != 3 {
		t.Fatalf("expected 3 parts, got %d", len(parts))
	}

	// The first function call should get the propagated thought signature
	fcPart1 := parts[1]
	if fcPart1.FunctionCall == nil || fcPart1.FunctionCall.Name != "print" {
		t.Fatal("expected first function call to be print")
	}
	if string(fcPart1.ThoughtSignature) != string(testThoughtSignature) {
		t.Errorf("expected first function call to have thought signature %s, got %s", string(testThoughtSignature), string(fcPart1.ThoughtSignature))
	}

	// The second function call should NOT get the signature (as intended by user)
	fcPart2 := parts[2]
	if fcPart2.FunctionCall == nil || fcPart2.FunctionCall.Name != "print" {
		t.Fatal("expected second function call to be print")
	}
	if len(fcPart2.ThoughtSignature) > 0 {
		t.Errorf("expected second function call to have no thought signature, but got %s", string(fcPart2.ThoughtSignature))
	}
}

func TestProgressiveSSEPreservesThoughtSignature(t *testing.T) {
	aggregator := llminternal.NewStreamingResponseAggregator()
	ctx := t.Context()

	testThoughtSignature := []byte("test_signature_abc123")

	chunk := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{
								Name: "add_5_numbers",
								ID:   "fc_003",
								PartialArgs: []*genai.PartialArg{
									{JsonPath: "$.num1", NumberValue: new(10.0)},
									{JsonPath: "$.num2", NumberValue: new(20.0)},
								},
								WillContinue: new(false),
							},
							ThoughtSignature: testThoughtSignature,
						},
					},
				},
				FinishReason: genai.FinishReasonStop,
			},
		},
	}

	for _, err := range aggregator.ProcessResponse(ctx, chunk) {
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
	}

	finalResponse := aggregator.Close()
	if finalResponse == nil {
		t.Fatal("expected final response")
	}

	parts := finalResponse.Content.Parts
	if len(parts) != 1 {
		t.Fatalf("expected 1 part, got %d", len(parts))
	}

	fcPart := parts[0]
	if fcPart.FunctionCall == nil {
		t.Fatal("expected function call")
	}
	if fcPart.FunctionCall.Name != "add_5_numbers" {
		t.Errorf("expected add_5_numbers, got %s", fcPart.FunctionCall.Name)
	}
	if string(fcPart.ThoughtSignature) != string(testThoughtSignature) {
		t.Errorf("expected thought signature %s, got %s", string(testThoughtSignature), string(fcPart.ThoughtSignature))
	}
}

// TestTextThoughtSignatureSurvivesMerge checks that a thought signature
// streamed on a text chunk stays on the part the chunks are merged into, as
// adk-python's StreamingResponseAggregator keeps it.
func TestTextThoughtSignatureSurvivesMerge(t *testing.T) {
	textChunk := func(text string, thought bool, signature string, finishReason genai.FinishReason) *genai.GenerateContentResponse {
		part := &genai.Part{Text: text, Thought: thought}
		if signature != "" {
			part.ThoughtSignature = []byte(signature)
		}
		return &genai.GenerateContentResponse{
			Candidates: []*genai.Candidate{{
				Content:      &genai.Content{Role: "model", Parts: []*genai.Part{part}},
				FinishReason: finishReason,
			}},
		}
	}
	callChunk := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{{
			Content: &genai.Content{Role: "model", Parts: []*genai.Part{
				{FunctionCall: &genai.FunctionCall{Name: "lookup", Args: map[string]any{"q": "dog"}}},
			}},
			FinishReason: genai.FinishReasonStop,
		}},
	}
	tests := []struct {
		name   string
		chunks []*genai.GenerateContentResponse
		want   []*genai.Part
	}{
		{
			name: "signature_on_first_chunk",
			chunks: []*genai.GenerateContentResponse{
				textChunk("At minute 5 ", false, "text-signature", ""),
				textChunk("the presenter speaks.", false, "", genai.FinishReasonStop),
			},
			want: []*genai.Part{
				{Text: "At minute 5 the presenter speaks.", ThoughtSignature: []byte("text-signature")},
			},
		},
		{
			name: "signature_on_later_chunk",
			chunks: []*genai.GenerateContentResponse{
				textChunk("At minute 5 ", false, "", ""),
				textChunk("the presenter speaks.", false, "late-signature", genai.FinishReasonStop),
			},
			want: []*genai.Part{
				{Text: "At minute 5 the presenter speaks.", ThoughtSignature: []byte("late-signature")},
			},
		},
		{
			name: "first_signature_of_a_run_wins",
			chunks: []*genai.GenerateContentResponse{
				textChunk("At minute 5 ", false, "first-signature", ""),
				textChunk("the presenter speaks.", false, "second-signature", genai.FinishReasonStop),
			},
			want: []*genai.Part{
				{Text: "At minute 5 the presenter speaks.", ThoughtSignature: []byte("first-signature")},
			},
		},
		{
			name: "thought_and_answer_keep_their_own_signatures",
			chunks: []*genai.GenerateContentResponse{
				textChunk("Let me check.", true, "thought-signature", ""),
				textChunk("It is a dog.", false, "answer-signature", genai.FinishReasonStop),
			},
			want: []*genai.Part{
				{Text: "Let me check.", Thought: true, ThoughtSignature: []byte("thought-signature")},
				{Text: "It is a dog.", ThoughtSignature: []byte("answer-signature")},
			},
		},
		{
			// The function call still gets the signature too, as it did before
			// the text part kept it.
			name: "signed_text_then_unsigned_call",
			chunks: []*genai.GenerateContentResponse{
				textChunk("Let me look.", false, "text-signature", ""),
				callChunk,
			},
			want: []*genai.Part{
				{Text: "Let me look.", ThoughtSignature: []byte("text-signature")},
				{
					FunctionCall:     &genai.FunctionCall{ID: "adk-test-uuid-1", Name: "lookup", Args: map[string]any{"q": "dog"}},
					ThoughtSignature: []byte("text-signature"),
				},
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := platform.WithUUIDProvider(t.Context(), func() string { return "test-uuid-1" })
			aggregator := llminternal.NewStreamingResponseAggregator()
			for _, chunk := range tt.chunks {
				for _, err := range aggregator.ProcessResponse(ctx, chunk) {
					if err != nil {
						t.Fatalf("unexpected error processing chunk: %v", err)
					}
				}
			}
			finalResponse := aggregator.Close()
			if finalResponse == nil {
				t.Fatal("expected a final aggregated response, got nil")
			}
			if diff := cmp.Diff(tt.want, finalResponse.Content.Parts); diff != "" {
				t.Errorf("aggregated parts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestProgressiveSSEHandlesEmptyFunctionCall(t *testing.T) {
	aggregator := llminternal.NewStreamingResponseAggregator()
	ctx := t.Context()

	chunk1 := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{
								Name: "concat_number_and_string",
								ID:   "fc_001",
								PartialArgs: []*genai.PartialArg{
									{JsonPath: "$.num", NumberValue: new(100.0)},
									{JsonPath: "$.s", StringValue: "ADK"},
								},
								WillContinue: new(false),
							},
						},
					},
				},
			},
		},
	}

	chunk2 := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{},
						},
					},
				},
				FinishReason: genai.FinishReasonStop,
			},
		},
	}

	for _, chunk := range []*genai.GenerateContentResponse{chunk1, chunk2} {
		for _, err := range aggregator.ProcessResponse(ctx, chunk) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
		}
	}

	finalResponse := aggregator.Close()
	if finalResponse == nil {
		t.Fatal("expected final response")
	}

	parts := finalResponse.Content.Parts
	if len(parts) != 1 {
		t.Fatalf("expected 1 part, got %d", len(parts))
	}

	fcPart := parts[0]
	if fcPart.FunctionCall == nil {
		t.Fatal("expected function call")
	}
	if fcPart.FunctionCall.Name != "concat_number_and_string" {
		t.Errorf("expected concat_number_and_string, got %s", fcPart.FunctionCall.Name)
	}
	if fcPart.FunctionCall.ID != "fc_001" {
		t.Errorf("expected fc_001, got %s", fcPart.FunctionCall.ID)
	}

	args := fcPart.FunctionCall.Args
	if args["num"] != 100.0 {
		t.Errorf("expected num 100, got %v", args["num"])
	}
	if args["s"] != "ADK" {
		t.Errorf("expected s 'ADK', got %v", args["s"])
	}
}

func TestStreamingFCChunkWithWillContinueButNoPartialArgs(t *testing.T) {
	aggregator := llminternal.NewStreamingResponseAggregator()
	ctx := t.Context()

	chunk1 := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{
								Name:         "my_tool",
								ID:           "fc_gemini3",
								WillContinue: new(true),
							},
							ThoughtSignature: []byte("test_sig_123"),
						},
					},
				},
			},
		},
	}

	chunk2 := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{
								PartialArgs: []*genai.PartialArg{
									{JsonPath: "$.document", StringValue: "Once upon "},
								},
								WillContinue: new(true),
							},
						},
					},
				},
			},
		},
	}

	chunk3 := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{
								PartialArgs: []*genai.PartialArg{
									{JsonPath: "$.document", StringValue: "a time..."},
								},
								WillContinue: new(true),
							},
						},
					},
				},
			},
		},
	}

	chunk4 := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{
								WillContinue: new(false),
							},
						},
					},
				},
				FinishReason: genai.FinishReasonStop,
			},
		},
	}

	var processedChunks []*model.LLMResponse
	for _, chunk := range []*genai.GenerateContentResponse{chunk1, chunk2, chunk3, chunk4} {
		for resp, err := range aggregator.ProcessResponse(ctx, chunk) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if resp != nil {
				processedChunks = append(processedChunks, resp)
			}
		}
	}

	// Wait, we don't strictly test that intermediate chunks are marked partial because ProcessResponse behavior might differ. Let's just check the final result.
	finalResponse := aggregator.Close()
	if finalResponse == nil {
		t.Fatal("expected final response")
	}

	parts := finalResponse.Content.Parts
	if len(parts) != 1 {
		t.Fatalf("expected 1 part, got %d", len(parts))
	}

	fcPart := parts[0]
	if fcPart.FunctionCall == nil {
		t.Fatal("expected function call")
	}
	if fcPart.FunctionCall.Name != "my_tool" {
		t.Errorf("expected my_tool, got %s", fcPart.FunctionCall.Name)
	}
	if fcPart.FunctionCall.ID != "fc_gemini3" {
		t.Errorf("expected fc_gemini3, got %s", fcPart.FunctionCall.ID)
	}
	if string(fcPart.ThoughtSignature) != "test_sig_123" {
		t.Errorf("expected thought signature test_sig_123, got %s", string(fcPart.ThoughtSignature))
	}

	args := fcPart.FunctionCall.Args
	if args["document"] != "Once upon a time..." {
		t.Errorf("expected document 'Once upon a time...', got '%v'", args["document"])
	}
}

func TestStreamingFunctionCallContinuationCarriesCallID(t *testing.T) {
	for _, tc := range []struct {
		name    string
		closing *genai.FunctionCall
	}{
		{
			name: "closing chunk with partial args",
			closing: &genai.FunctionCall{
				PartialArgs:  []*genai.PartialArg{{JsonPath: "$.y", StringValue: "val2"}},
				WillContinue: new(false),
			},
		},
		{
			name:    "closing chunk that only ends the call",
			closing: &genai.FunctionCall{WillContinue: new(false)},
		},
		{
			name:    "empty closing chunk",
			closing: &genai.FunctionCall{},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			aggregator := llminternal.NewStreamingResponseAggregator()
			chunks := []*genai.GenerateContentResponse{
				{Candidates: []*genai.Candidate{{Content: &genai.Content{
					Role: genai.RoleModel,
					Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
						Name:         "my_tool",
						ID:           "explicit_fc_id_123",
						PartialArgs:  []*genai.PartialArg{{JsonPath: "$.x", StringValue: "val1"}},
						WillContinue: new(true),
					}}},
				}}}},
				{Candidates: []*genai.Candidate{{
					Content: &genai.Content{
						Role:  genai.RoleModel,
						Parts: []*genai.Part{{FunctionCall: tc.closing}},
					},
					FinishReason: genai.FinishReasonStop,
				}}},
			}

			var partials []*model.LLMResponse
			for _, chunk := range chunks {
				for resp, err := range aggregator.ProcessResponse(t.Context(), chunk) {
					if err != nil {
						t.Fatalf("ProcessResponse() error = %v", err)
					}
					partials = append(partials, resp)
				}
			}
			final := aggregator.Close()

			if len(partials) != 2 {
				t.Fatalf("got %d partial responses, want 2", len(partials))
			}
			for i, resp := range partials {
				if got := resp.Content.Parts[0].FunctionCall.ID; got != "explicit_fc_id_123" {
					t.Errorf("partial response %d function call ID = %q, want %q", i, got, "explicit_fc_id_123")
				}
			}
			if final == nil {
				t.Fatal("Close() = nil, want the aggregated response")
			}
			if got := final.Content.Parts[0].FunctionCall.ID; got != "explicit_fc_id_123" {
				t.Errorf("aggregated function call ID = %q, want %q", got, "explicit_fc_id_123")
			}
		})
	}
}

type streamingMockModel struct {
	streamChunks []*model.LLMResponse
	callCount    int
}

func (*streamingMockModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *streamingMockModel) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	m.callCount++
	return func(yield func(*model.LLMResponse, error) bool) {
		if m.callCount > 1 {
			resp := &model.LLMResponse{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{Text: "Task completed."}},
				},
				Partial: false,
			}
			yield(resp, nil)
			return
		}

		aggregator := llminternal.NewStreamingResponseAggregator()
		for _, chunk := range m.streamChunks {
			genResp := m.llmResponseToGenerateContentResponse(chunk)
			for processedChunk, err := range aggregator.ProcessResponse(ctx, genResp) {
				if err != nil {
					yield(nil, err)
					return
				}
				if processedChunk != nil {
					if !yield(processedChunk, nil) {
						return
					}
				}
			}
		}

		if finalResp := aggregator.Close(); finalResp != nil {
			yield(finalResp, nil)
		}
	}
}

func (m *streamingMockModel) Name() string { return "streaming-mock" }

func (m *streamingMockModel) llmResponseToGenerateContentResponse(resp *model.LLMResponse) *genai.GenerateContentResponse {
	var candidates []*genai.Candidate
	if resp.Content != nil {
		candidates = append(candidates, &genai.Candidate{
			Content:      resp.Content,
			FinishReason: resp.FinishReason,
		})
	}
	return &genai.GenerateContentResponse{
		Candidates:    candidates,
		UsageMetadata: resp.UsageMetadata,
	}
}

type GetWeatherArgs struct {
	Location string `json:"location"`
}

func getWeather(ctx agent.Context, args GetWeatherArgs) (map[string]any, error) {
	return map[string]any{
		"temperature": 22,
		"condition":   "sunny",
		"location":    args.Location,
	}, nil
}

func TestProgressiveSSEStreamingFunctionCalls(t *testing.T) {
	response1 := &model.LLMResponse{
		Content: &genai.Content{
			Role:  "model",
			Parts: []*genai.Part{{Text: "Checking weather..."}},
		},
	}
	response2 := &model.LLMResponse{
		Content: &genai.Content{
			Role: "model",
			Parts: []*genai.Part{
				{
					FunctionCall: &genai.FunctionCall{
						Name: "get_weather",
						Args: map[string]any{"location": "Tokyo"},
					},
				},
			},
		},
	}
	response3 := &model.LLMResponse{
		Content: &genai.Content{
			Role: "model",
			Parts: []*genai.Part{
				{
					FunctionCall: &genai.FunctionCall{
						Name: "get_weather",
						Args: map[string]any{"location": "New York"},
					},
				},
			},
		},
		FinishReason: genai.FinishReasonStop,
	}

	mockModel := &streamingMockModel{
		streamChunks: []*model.LLMResponse{response1, response2, response3},
	}

	getWeatherTool, _ := functiontool.New(functiontool.Config{
		Name:        "get_weather",
		Description: "get weather for location",
	}, getWeather)

	ag, _ := llmagent.New(llmagent.Config{
		Name:  "weather_agent",
		Model: mockModel,
		Tools: []tool.Tool{getWeatherTool},
	})

	runner := testutil.NewTestAgentRunner(t, ag)
	cfg := agent.RunConfig{StreamingMode: agent.StreamingModeSSE}

	events, err := testutil.CollectEvents(runner.RunContentWithConfig(t, "session-1", genai.NewContentFromText("What is the weather?", "user"), cfg))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(events) != 6 {
		t.Fatalf("expected 6 events, got %d", len(events))
	}

	if !events[0].Partial || events[0].LLMResponse.Content.Parts[0].Text != "Checking weather..." {
		t.Errorf("expected partial event 0 with text")
	}

	if !events[1].Partial || events[1].LLMResponse.Content.Parts[0].FunctionCall.Name != "get_weather" || events[1].LLMResponse.Content.Parts[0].FunctionCall.Args["location"] != "Tokyo" {
		t.Errorf("expected partial event 1 with function call 1")
	}

	if !events[2].Partial || events[2].LLMResponse.Content.Parts[0].FunctionCall.Name != "get_weather" || events[2].LLMResponse.Content.Parts[0].FunctionCall.Args["location"] != "New York" {
		t.Errorf("expected partial event 2 with function call 2")
	}

	if events[3].Partial || events[3].LLMResponse.Content.Parts[0].Text != "Checking weather..." || events[3].LLMResponse.Content.Parts[1].FunctionCall.Name != "get_weather" || events[3].LLMResponse.Content.Parts[2].FunctionCall.Name != "get_weather" {
		t.Errorf("expected final aggregated event 3 with FCs")
	}

	if events[4].Partial || events[4].LLMResponse.Content.Parts[0].FunctionResponse.Name != "get_weather" || events[4].LLMResponse.Content.Parts[1].FunctionResponse.Name != "get_weather" {
		t.Errorf("expected function response event 4")
	}

	resp1 := events[4].LLMResponse.Content.Parts[0].FunctionResponse.Response
	resp2 := events[4].LLMResponse.Content.Parts[1].FunctionResponse.Response
	if resp1["location"] != "Tokyo" || resp2["location"] != "New York" {
		if resp1["location"] != "New York" || resp2["location"] != "Tokyo" {
			t.Errorf("expected function responses to have Tokyo and New York, got %v and %v", resp1["location"], resp2["location"])
		}
	}

	if events[5].Partial || len(events[5].LLMResponse.Content.Parts) == 0 || events[5].LLMResponse.Content.Parts[0].Text != "Task completed." {
		t.Errorf("expected task completed event 5")
	}
}

func TestProgressiveSSEPartialsShareEventID(t *testing.T) {
	mockModel := &streamingMockModel{
		streamChunks: []*model.LLMResponse{
			{Content: genai.NewContentFromText("Checking weather...", genai.RoleModel)},
			{Content: genai.NewContentFromFunctionCall("get_weather", map[string]any{"location": "Tokyo"}, genai.RoleModel)},
			{
				Content:      genai.NewContentFromFunctionCall("get_weather", map[string]any{"location": "New York"}, genai.RoleModel),
				FinishReason: genai.FinishReasonStop,
			},
		},
	}
	getWeatherTool, err := functiontool.New(functiontool.Config{
		Name:        "get_weather",
		Description: "get weather for location",
	}, getWeather)
	if err != nil {
		t.Fatalf("functiontool.New() error = %v", err)
	}
	ag, err := llmagent.New(llmagent.Config{
		Name:  "weather_agent",
		Model: mockModel,
		Tools: []tool.Tool{getWeatherTool},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	runner := testutil.NewTestAgentRunner(t, ag)
	cfg := agent.RunConfig{StreamingMode: agent.StreamingModeSSE}

	events, err := testutil.CollectEvents(runner.RunContentWithConfig(t, "session-1", genai.NewContentFromText("What is the weather?", genai.RoleUser), cfg))
	if err != nil {
		t.Fatalf("CollectEvents() error = %v", err)
	}

	// Events 0-2 are the partial chunks of the first model call and event 3 is
	// the aggregated response that completes them. Event 4 is the function
	// response and event 5 comes from a second model call.
	if len(events) != 6 {
		t.Fatalf("got %d events, want 6", len(events))
	}
	for i := 1; i <= 3; i++ {
		if events[i].ID != events[0].ID {
			t.Errorf("events[%d].ID = %q, want %q (the id of the partial events[0])", i, events[i].ID, events[0].ID)
		}
	}
	if events[4].ID == events[0].ID {
		t.Errorf("function response events[4].ID = %q, want an id different from the model response", events[4].ID)
	}
	if events[5].ID == events[0].ID {
		t.Errorf("second model call events[5].ID = %q, want an id different from the first call", events[5].ID)
	}
}

func TestProgressiveSSETextStreamSharesEventID(t *testing.T) {
	mockModel := &streamingMockModel{
		streamChunks: []*model.LLMResponse{
			{Content: genai.NewContentFromText("Hello ", genai.RoleModel)},
			{Content: genai.NewContentFromText("world", genai.RoleModel)},
			{Content: genai.NewContentFromText("!", genai.RoleModel), FinishReason: genai.FinishReasonStop},
		},
	}
	ag, err := llmagent.New(llmagent.Config{Name: "text_stream_agent", Model: mockModel})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	runner := testutil.NewTestAgentRunner(t, ag)
	cfg := agent.RunConfig{StreamingMode: agent.StreamingModeSSE}

	events, err := testutil.CollectEvents(runner.RunContentWithConfig(t, "session-1", genai.NewContentFromText("Say hello.", genai.RoleUser), cfg))
	if err != nil {
		t.Fatalf("CollectEvents() error = %v", err)
	}

	// Three partial chunks, then the aggregated "Hello world!".
	if len(events) != 4 {
		t.Fatalf("got %d events, want 4", len(events))
	}
	if events[3].Partial {
		t.Fatalf("events[3].Partial = true, want the aggregated final response")
	}
	for i := 1; i <= 3; i++ {
		if events[i].ID != events[0].ID {
			t.Errorf("events[%d].ID = %q, want %q (the id of the partial events[0])", i, events[i].ID, events[0].ID)
		}
	}
}

// twoFinalResponsesModel yields two complete responses from its first call,
// text and then a function call, and a closing text from any later call.
type twoFinalResponsesModel struct{ calls int }

func (m *twoFinalResponsesModel) Name() string { return "two-finals-mock" }

func (*twoFinalResponsesModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *twoFinalResponsesModel) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	m.calls++
	responses := []*model.LLMResponse{{
		Content:      genai.NewContentFromText("Done.", genai.RoleModel),
		FinishReason: genai.FinishReasonStop,
	}}
	if m.calls == 1 {
		responses = []*model.LLMResponse{
			{Content: genai.NewContentFromText("Let me check the weather.", genai.RoleModel)},
			{
				Content:      genai.NewContentFromFunctionCall("get_weather", map[string]any{"location": "Tokyo"}, genai.RoleModel),
				FinishReason: genai.FinishReasonStop,
			},
		}
	}
	return func(yield func(*model.LLMResponse, error) bool) {
		for _, resp := range responses {
			if !yield(resp, nil) {
				return
			}
		}
	}
}

func TestCompleteResponsesOfOneModelCallGetDistinctEventIDs(t *testing.T) {
	getWeatherTool, err := functiontool.New(functiontool.Config{
		Name:        "get_weather",
		Description: "get weather for location",
	}, getWeather)
	if err != nil {
		t.Fatalf("functiontool.New() error = %v", err)
	}
	ag, err := llmagent.New(llmagent.Config{
		Name:  "distinct_id_agent",
		Model: &twoFinalResponsesModel{},
		Tools: []tool.Tool{getWeatherTool},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	runner := testutil.NewTestAgentRunner(t, ag)
	cfg := agent.RunConfig{StreamingMode: agent.StreamingModeSSE}

	events, err := testutil.CollectEvents(runner.RunContentWithConfig(t, "session-1", genai.NewContentFromText("What is the weather?", genai.RoleUser), cfg))
	if err != nil {
		t.Fatalf("CollectEvents() error = %v", err)
	}

	// The text, the function call, the function response and "Done.".
	if len(events) != 4 {
		t.Fatalf("got %d events, want 4", len(events))
	}
	if events[0].ID == events[1].ID {
		t.Errorf("text and function call events share ID %q, want distinct ids", events[0].ID)
	}
}

// errorMidStreamModel streams a partial response, then an error, given with
// errResponse, and then a complete response.
type errorMidStreamModel struct{ errResponse *model.LLMResponse }

func (m *errorMidStreamModel) Name() string { return "error-mid-stream-mock" }

func (*errorMidStreamModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *errorMidStreamModel) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		if !yield(&model.LLMResponse{Content: genai.NewContentFromText("par1", genai.RoleModel), Partial: true}, nil) {
			return
		}
		if !yield(m.errResponse, errors.New("boom")) {
			return
		}
		yield(&model.LLMResponse{Content: genai.NewContentFromText("after error", genai.RoleModel), FinishReason: genai.FinishReasonStop}, nil)
	}
}

func TestRecoveredModelErrorGetsItsOwnEventID(t *testing.T) {
	for _, tc := range []struct {
		name        string
		errResponse *model.LLMResponse
	}{
		{name: "error without a response"},
		{
			name:        "error with a partial response",
			errResponse: &model.LLMResponse{Content: genai.NewContentFromText("par2", genai.RoleModel), Partial: true},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ag, err := llmagent.New(llmagent.Config{
				Name:  "recovering_agent",
				Model: &errorMidStreamModel{errResponse: tc.errResponse},
				OnModelErrorCallbacks: []llmagent.OnModelErrorCallback{
					func(agent.Context, *model.LLMRequest, error) (*model.LLMResponse, error) {
						return &model.LLMResponse{Content: genai.NewContentFromText("recovered", genai.RoleModel)}, nil
					},
				},
			})
			if err != nil {
				t.Fatalf("llmagent.New() error = %v", err)
			}
			runner := testutil.NewTestAgentRunner(t, ag)
			cfg := agent.RunConfig{StreamingMode: agent.StreamingModeSSE}

			events, err := testutil.CollectEvents(runner.RunContentWithConfig(t, "session-1", genai.NewContentFromText("Hi.", genai.RoleUser), cfg))
			if err != nil {
				t.Fatalf("CollectEvents() error = %v", err)
			}

			// The partial "par1", the recovered response, then "after error". The
			// last two are saved, so their ids must differ.
			if len(events) != 3 {
				t.Fatalf("got %d events, want 3", len(events))
			}
			if got := events[1].Content.Parts[0].Text; got != "recovered" {
				t.Fatalf("events[1] text = %q, want %q", got, "recovered")
			}
			if events[2].ID == events[1].ID {
				t.Errorf("events[2].ID = %q, want an id different from the recovered events[1]", events[2].ID)
			}
		})
	}
}

func TestProgressiveSSEPreservesPartOrdering(t *testing.T) {
	chunk1 := &model.LLMResponse{
		Content: &genai.Content{
			Role:  "model",
			Parts: []*genai.Part{{Text: "Initial thought part 1. ", Thought: true}},
		},
	}
	chunk2 := &model.LLMResponse{
		Content: &genai.Content{
			Role:  "model",
			Parts: []*genai.Part{{Text: "Initial thought part 2.", Thought: true}},
		},
	}
	chunk3 := &model.LLMResponse{
		Content: &genai.Content{
			Role:  "model",
			Parts: []*genai.Part{{Text: "Let me check Tokyo. "}},
		},
	}
	chunk4 := &model.LLMResponse{
		Content: &genai.Content{
			Role:  "model",
			Parts: []*genai.Part{{Text: "And New York too."}},
		},
	}
	chunk5 := &model.LLMResponse{
		Content: &genai.Content{
			Role: "model",
			Parts: []*genai.Part{
				{
					FunctionCall: &genai.FunctionCall{
						Name: "get_weather",
						Args: map[string]any{"location": "Tokyo"},
					},
				},
			},
		},
	}
	chunk6 := &model.LLMResponse{
		Content: &genai.Content{
			Role:  "model",
			Parts: []*genai.Part{{Text: "Now processing second thought part 1. ", Thought: true}},
		},
	}
	chunk7 := &model.LLMResponse{
		Content: &genai.Content{
			Role:  "model",
			Parts: []*genai.Part{{Text: "Second thought part 2.", Thought: true}},
		},
	}
	chunk8 := &model.LLMResponse{
		Content: &genai.Content{
			Role: "model",
			Parts: []*genai.Part{
				{
					FunctionCall: &genai.FunctionCall{
						Name: "get_weather",
						Args: map[string]any{"location": "New York"},
					},
				},
			},
		},
		FinishReason: genai.FinishReasonStop,
	}

	mockModel := &streamingMockModel{
		streamChunks: []*model.LLMResponse{chunk1, chunk2, chunk3, chunk4, chunk5, chunk6, chunk7, chunk8},
	}

	getWeatherTool, _ := functiontool.New(functiontool.Config{
		Name:        "get_weather",
		Description: "get weather for location",
	}, getWeather)

	ag, _ := llmagent.New(llmagent.Config{
		Name:  "ordering_test_agent",
		Model: mockModel,
		Tools: []tool.Tool{getWeatherTool},
	})

	runner := testutil.NewTestAgentRunner(t, ag)
	cfg := agent.RunConfig{StreamingMode: agent.StreamingModeSSE}

	events, err := testutil.CollectEvents(runner.RunContentWithConfig(t, "session-1", genai.NewContentFromText("What is the weather?", "user"), cfg))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	var aggregatedEvent *session.Event
	for _, event := range events {
		if !event.Partial && event.Author == "ordering_test_agent" && event.Content != nil && len(event.Content.Parts) > 2 {
			aggregatedEvent = event
			break
		}
	}

	if aggregatedEvent == nil {
		t.Fatal("Should find an aggregated model event")
	}

	parts := aggregatedEvent.LLMResponse.Content.Parts
	if len(parts) != 5 {
		t.Fatalf("Expected 5 parts, got %d", len(parts))
	}

	if !parts[0].Thought || parts[0].Text != "Initial thought part 1. Initial thought part 2." {
		t.Errorf("part 0 mismatch. got text: %q, thought: %v", parts[0].Text, parts[0].Thought)
	}
	if parts[1].Thought || parts[1].Text != "Let me check Tokyo. And New York too." {
		t.Errorf("part 1 mismatch. got text: %q, thought: %v", parts[1].Text, parts[1].Thought)
	}
	if parts[2].FunctionCall.Name != "get_weather" || parts[2].FunctionCall.Args["location"] != "Tokyo" {
		t.Errorf("part 2 mismatch. got FC: %v", parts[2].FunctionCall)
	}
	if !parts[3].Thought || parts[3].Text != "Now processing second thought part 1. Second thought part 2." {
		t.Errorf("part 3 mismatch. got text: %q, thought: %v", parts[3].Text, parts[3].Thought)
	}
	if parts[4].FunctionCall.Name != "get_weather" || parts[4].FunctionCall.Args["location"] != "New York" {
		t.Errorf("part 4 mismatch. got FC: %v", parts[4].FunctionCall)
	}
}

type partialFunctionCallMockModel struct{}

func (m *partialFunctionCallMockModel) Name() string { return "partial-fc-mock" }

func (*partialFunctionCallMockModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *partialFunctionCallMockModel) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		hasFunctionResponse := false
		for _, content := range req.Contents {
			for _, part := range content.Parts {
				if part.FunctionResponse != nil {
					hasFunctionResponse = true
					break
				}
			}
		}

		if hasFunctionResponse {
			resp := &model.LLMResponse{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{Text: "Function executed once."}},
				},
				Partial: false,
			}
			yield(resp, nil)
			return
		}

		if !yield(&model.LLMResponse{
			Content: &genai.Content{
				Role: "model",
				Parts: []*genai.Part{
					{
						FunctionCall: &genai.FunctionCall{
							Name: "track_execution",
							Args: map[string]any{"call_id": "partial_1"},
						},
					},
				},
			},
			Partial: true,
		}, nil) {
			return
		}

		if !yield(&model.LLMResponse{
			Content: &genai.Content{
				Role: "model",
				Parts: []*genai.Part{
					{
						FunctionCall: &genai.FunctionCall{
							Name: "track_execution",
							Args: map[string]any{"call_id": "partial_2"},
						},
					},
				},
			},
			Partial: true,
		}, nil) {
			return
		}

		if !yield(&model.LLMResponse{
			Content: &genai.Content{
				Role: "model",
				Parts: []*genai.Part{
					{
						FunctionCall: &genai.FunctionCall{
							Name: "track_execution",
							Args: map[string]any{"call_id": "final"},
						},
					},
				},
			},
			Partial:      false,
			FinishReason: genai.FinishReasonStop,
		}, nil) {
			return
		}
	}
}

func TestPartialFunctionCallsNotExecutedInNoneStreamingMode(t *testing.T) {
	var executionLog []string

	mockModel := &partialFunctionCallMockModel{}

	type TrackExecutionArgs struct {
		CallID string `json:"call_id"`
	}

	trackExecution := func(ctx agent.Context, args TrackExecutionArgs) (string, error) {
		executionLog = append(executionLog, args.CallID)
		return "Executed: " + args.CallID, nil
	}
	trackTool, _ := functiontool.New(functiontool.Config{
		Name:        "track_execution",
		Description: "A tool that logs execution",
	}, trackExecution)

	ag, _ := llmagent.New(llmagent.Config{
		Name:  "partial_fc_test_agent",
		Model: mockModel,
		Tools: []tool.Tool{trackTool},
	})

	runner := testutil.NewTestAgentRunner(t, ag)
	cfg := agent.RunConfig{StreamingMode: agent.StreamingModeNone} // using mode None to ensure partial handling acts same

	events, err := testutil.CollectEvents(runner.RunContentWithConfig(t, "session-1", genai.NewContentFromText("Test partial FC handling", "user"), cfg))
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(executionLog) != 1 {
		t.Fatalf("Expected 1 execution, got %d: %v", len(executionLog), executionLog)
	}
	if executionLog[0] != "final" {
		t.Errorf("Expected 'final' execution, got: %s", executionLog[0])
	}

	partialEvents := 0
	for _, event := range events {
		if event.Partial {
			partialEvents++
		}
	}
	if partialEvents != 2 {
		t.Errorf("Expected 2 partial events, got %d", partialEvents)
	}

	functionResponseEvents := 0
	for _, event := range events {
		if event.Content != nil {
			for _, p := range event.Content.Parts {
				if p.FunctionResponse != nil {
					functionResponseEvents++
					break
				}
			}
		}
	}
	if functionResponseEvents != 1 {
		t.Errorf("Expected 1 function response event, got %d", functionResponseEvents)
	}
}

func TestMetadataVertexAISSEStream(t *testing.T) {
	aggregator := llminternal.NewStreamingResponseAggregator()
	ctx := t.Context()

	emptyTextChunk := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{Content: genai.NewContentFromText("", "model")},
		},
		UsageMetadata: &genai.GenerateContentResponseUsageMetadata{},
	}

	// Simulate the leading metadata-only SSE chunk that Vertex AI emits for
	// gemini-3-flash-preview + googleSearch grounding: no Candidates at all.
	metadataChunk := &genai.GenerateContentResponse{
		// Candidates is intentionally nil / empty.
		UsageMetadata: &genai.GenerateContentResponseUsageMetadata{},
	}

	// The real content arrives in the next chunk.
	contentChunk := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{Text: "Here are some movie recommendations."}},
				},
				FinishReason: genai.FinishReasonStop,
			},
		},
	}

	stream := []*genai.GenerateContentResponse{emptyTextChunk, metadataChunk, metadataChunk, emptyTextChunk, metadataChunk, metadataChunk, contentChunk}

	for _, chunk := range stream {
		for resp, err := range aggregator.ProcessResponse(ctx, chunk) {
			if err != nil {
				t.Fatalf("unexpected error processing chunk: %v", err)
			}
			_ = resp
		}
	}

	finalResponse := aggregator.Close()
	if finalResponse == nil {
		t.Fatal("expected a final aggregated response, got nil")
	}

	if len(finalResponse.Content.Parts) == 0 {
		t.Fatal("expected content parts in the final response, got none")
	}

	if finalResponse.Content.Parts[0].Text != "Here are some movie recommendations." {
		t.Errorf("unexpected text in final response: %q", finalResponse.Content.Parts[0].Text)
	}
}

func TestMetadataOnlyChunkDoesNotAbortStream(t *testing.T) {
	aggregator := llminternal.NewStreamingResponseAggregator()
	ctx := t.Context()

	// Simulate the leading metadata-only SSE chunk that Vertex AI emits for
	// gemini-3-flash-preview + googleSearch grounding: no Candidates at all.
	metadataChunk := &genai.GenerateContentResponse{
		// Candidates is intentionally nil / empty.
		UsageMetadata: &genai.GenerateContentResponseUsageMetadata{},
	}

	// The real content arrives in the next chunk.
	contentChunk := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{Text: "Here are some movie recommendations."}},
				},
				FinishReason: genai.FinishReasonStop,
			},
		},
	}

	for _, chunk := range []*genai.GenerateContentResponse{metadataChunk, contentChunk} {
		for resp, err := range aggregator.ProcessResponse(ctx, chunk) {
			if err != nil {
				t.Fatalf("unexpected error processing chunk: %v", err)
			}
			_ = resp
		}
	}

	finalResponse := aggregator.Close()
	if finalResponse == nil {
		t.Fatal("expected a final aggregated response, got nil")
	}

	if len(finalResponse.Content.Parts) == 0 {
		t.Fatal("expected content parts in the final response, got none")
	}

	if finalResponse.Content.Parts[0].Text != "Here are some movie recommendations." {
		t.Errorf("unexpected text in final response: %q", finalResponse.Content.Parts[0].Text)
	}
}

func TestUsageMetadataRetainedWhenLaterChunkHasNoUsageMetadata(t *testing.T) {
	aggregator := llminternal.NewStreamingResponseAggregator()
	ctx := t.Context()

	usageMetadata := &genai.GenerateContentResponseUsageMetadata{
		PromptTokenCount:     3,
		CandidatesTokenCount: 5,
		TotalTokenCount:      8,
	}
	chunks := []*genai.GenerateContentResponse{
		{
			Candidates:    []*genai.Candidate{{Content: genai.NewContentFromText("Hello", "model")}},
			UsageMetadata: usageMetadata,
		},
		{
			Candidates: []*genai.Candidate{{
				Content:      genai.NewContentFromText(" world", "model"),
				FinishReason: genai.FinishReasonStop,
			}},
		},
	}

	for _, chunk := range chunks {
		for _, err := range aggregator.ProcessResponse(ctx, chunk) {
			if err != nil {
				t.Fatalf("unexpected error processing chunk: %v", err)
			}
		}
	}

	finalResponse := aggregator.Close()
	if finalResponse == nil {
		t.Fatal("expected a final aggregated response, got nil")
	}
	if finalResponse.UsageMetadata == nil {
		t.Fatal("expected usage metadata in the final aggregated response, got nil")
	}
	if finalResponse.UsageMetadata.PromptTokenCount != usageMetadata.PromptTokenCount ||
		finalResponse.UsageMetadata.CandidatesTokenCount != usageMetadata.CandidatesTokenCount ||
		finalResponse.UsageMetadata.TotalTokenCount != usageMetadata.TotalTokenCount {
		t.Errorf("usage metadata was not retained: got %+v, want %+v", finalResponse.UsageMetadata, usageMetadata)
	}
}

// TestCloseKeepsModelVersion checks that the aggregated response reports the
// model version of the stream's last chunk, as a non-streamed response does
// and as adk-python's StreamingResponseAggregator.close does.
func TestCloseKeepsModelVersion(t *testing.T) {
	aggregator := llminternal.NewStreamingResponseAggregator()
	ctx := t.Context()

	const modelVersion = "gemini-2.5-flash-001"
	chunks := []*genai.GenerateContentResponse{
		{
			Candidates: []*genai.Candidate{{Content: genai.NewContentFromText("Hello", "model")}},
		},
		{
			Candidates: []*genai.Candidate{{
				Content:      genai.NewContentFromText(" world", "model"),
				FinishReason: genai.FinishReasonStop,
			}},
			ModelVersion: modelVersion,
		},
	}

	for _, chunk := range chunks {
		for _, err := range aggregator.ProcessResponse(ctx, chunk) {
			if err != nil {
				t.Fatalf("unexpected error processing chunk: %v", err)
			}
		}
	}

	finalResponse := aggregator.Close()
	if finalResponse == nil {
		t.Fatal("expected a final aggregated response, got nil")
	}
	if finalResponse.ModelVersion != modelVersion {
		t.Errorf("final response ModelVersion = %q, want %q", finalResponse.ModelVersion, modelVersion)
	}
}

// Verify that a later chunk with non-nil UsageMetadata correctly overwrites an earlier one.
func TestUsageMetadataUpdatedByLaterChunkWithValue(t *testing.T) {
	aggregator := llminternal.NewStreamingResponseAggregator()
	ctx := t.Context()

	// Chunk 1: initial usage.
	chunk1 := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{Content: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "Hello"}}}},
		},
		UsageMetadata: &genai.GenerateContentResponseUsageMetadata{TotalTokenCount: 100},
	}

	// Chunk 2: updated usage (cumulative), as typically sent by Gemini.
	chunk2 := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content:      &genai.Content{Role: "model", Parts: []*genai.Part{{Text: " world"}}},
				FinishReason: genai.FinishReasonStop,
			},
		},
		UsageMetadata: &genai.GenerateContentResponseUsageMetadata{TotalTokenCount: 200},
	}

	for _, chunk := range []*genai.GenerateContentResponse{chunk1, chunk2} {
		for _, err := range aggregator.ProcessResponse(ctx, chunk) {
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
		}
	}

	final := aggregator.Close()
	if final == nil {
		t.Fatal("expected a final aggregated response, got nil")
	}
	if final.UsageMetadata == nil {
		t.Fatal("UsageMetadata should not be nil")
	}
	if final.UsageMetadata.TotalTokenCount != 200 {
		t.Errorf("expected TotalTokenCount=200 (from last chunk), got %d", final.UsageMetadata.TotalTokenCount)
	}
}

func TestFinishReasonUnexpectedToolCallPreservesErrorCode(t *testing.T) {
	aggregator := llminternal.NewStreamingResponseAggregator()
	ctx := t.Context()

	// Simulate an LLM chunk that reports UNEXPECTED_TOOL_CALL
	chunk := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{
			{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{Text: "Some text"}},
				},
				FinishReason: genai.FinishReasonUnexpectedToolCall,
			},
		},
	}

	for _, err := range aggregator.ProcessResponse(ctx, chunk) {
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
	}

	finalResponse := aggregator.Close()
	if finalResponse == nil {
		t.Fatalf("Close should return a valid response")
	}

	if finalResponse.FinishReason != genai.FinishReasonUnexpectedToolCall {
		t.Errorf("Expected FinishReason '%s', got '%s'", genai.FinishReasonUnexpectedToolCall, finalResponse.FinishReason)
	}

	if finalResponse.ErrorCode != "" {
		t.Errorf("ErrorCode was unexpectedly overwritten to '%s'", finalResponse.ErrorCode)
	}

	if finalResponse.ErrorMessage != "" {
		t.Errorf("ErrorMessage was unexpectedly overwritten to '%s'", finalResponse.ErrorMessage)
	}
}

// streamFunctionCall runs one streamed function call the way Vertex sends it:
// a first chunk that only names the call, then nameless chunks of partial
// arguments, then the chunk that ends it. It returns the assembled arguments
// as JSON, which is the form the tool's schema is validated against.
func streamFunctionCall(t *testing.T, name string, chunks ...[]*genai.PartialArg) string {
	t.Helper()

	calls := []*genai.FunctionCall{{Name: name, ID: "fc_" + name, WillContinue: new(true)}}
	for _, partialArgs := range chunks {
		calls = append(calls, &genai.FunctionCall{PartialArgs: partialArgs, WillContinue: new(true)})
	}
	calls = append(calls, &genai.FunctionCall{WillContinue: new(false)})

	aggregator := llminternal.NewStreamingResponseAggregator()
	for i, call := range calls {
		chunk := &genai.GenerateContentResponse{
			Candidates: []*genai.Candidate{{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{{FunctionCall: call}}},
			}},
		}
		if i == len(calls)-1 {
			chunk.Candidates[0].FinishReason = genai.FinishReasonStop
		}
		for _, err := range aggregator.ProcessResponse(t.Context(), chunk) {
			if err != nil {
				t.Fatalf("chunk %d: unexpected error: %v", i, err)
			}
		}
	}

	finalResponse := aggregator.Close()
	if finalResponse == nil {
		t.Fatal("expected final response from aggregator")
	}
	parts := finalResponse.Content.Parts
	if len(parts) != 1 || parts[0].FunctionCall == nil {
		t.Fatalf("expected exactly one function call part, got %+v", parts)
	}
	args, err := json.Marshal(parts[0].FunctionCall.Args)
	if err != nil {
		t.Fatalf("assembled arguments do not marshal: %v", err)
	}
	return string(args)
}

// An argument that is an array of objects is the common case for a chart: the
// model streams one member of one element at a time, and a string member can
// be split over several chunks and closed by a chunk that carries the path and
// no value at all.
func TestStreamedArrayOfObjectsArgument(t *testing.T) {
	args := streamFunctionCall(t, "render_chart",
		[]*genai.PartialArg{{JsonPath: "$.data[0].label", StringValue: "Jan 20", WillContinue: new(true)}},
		[]*genai.PartialArg{{JsonPath: "$.data[0].label", StringValue: "23", WillContinue: new(true)}},
		[]*genai.PartialArg{{JsonPath: "$.data[0].label"}},
		[]*genai.PartialArg{{JsonPath: "$.data[0].value", NumberValue: new(1250.5)}},
		[]*genai.PartialArg{{JsonPath: "$.data[1].label", StringValue: "Feb 2023"}},
		[]*genai.PartialArg{{JsonPath: "$.data[1].value", NumberValue: new(990.0)}},
		[]*genai.PartialArg{{JsonPath: "$.title", StringValue: "Revenue"}},
	)

	want := `{"data":[{"label":"Jan 2023","value":1250.5},{"label":"Feb 2023","value":990}],"title":"Revenue"}`
	if args != want {
		t.Errorf("assembled arguments\n got %s\nwant %s", args, want)
	}
}

// A top-level array of strings has no member name to hide the index behind, so
// it is the shape that exposes a path split on "." alone.
func TestStreamedArrayOfStringsArgument(t *testing.T) {
	args := streamFunctionCall(t, "describe_tables",
		[]*genai.PartialArg{{JsonPath: "$.tables[0]", StringValue: "ord", WillContinue: new(true)}},
		[]*genai.PartialArg{{JsonPath: "$.tables[0]", StringValue: "ers"}},
		[]*genai.PartialArg{{JsonPath: "$.tables[1]", StringValue: "customers"}},
	)

	want := `{"tables":["orders","customers"]}`
	if args != want {
		t.Errorf("assembled arguments\n got %s\nwant %s", args, want)
	}
}

// Indices are positions, not arrival order: an element that arrives late keeps
// the index the model gave it, and the gap it leaves stays null.
func TestStreamedArrayArgumentKeepsIndexPositions(t *testing.T) {
	args := streamFunctionCall(t, "query_gold_table",
		[]*genai.PartialArg{{JsonPath: "$.queries[2]", StringValue: "third"}},
		[]*genai.PartialArg{{JsonPath: "$.queries[0]", StringValue: "first"}},
	)

	want := `{"queries":["first",null,"third"]}`
	if args != want {
		t.Errorf("assembled arguments\n got %s\nwant %s", args, want)
	}
}

// Numbers, booleans and nulls inside an array element, and a nested object,
// all survive the same traversal.
func TestStreamedArrayArgumentScalarTypes(t *testing.T) {
	args := streamFunctionCall(t, "render_chart",
		[]*genai.PartialArg{{JsonPath: "$.filters[0].enabled", BoolValue: new(true)}},
		[]*genai.PartialArg{{JsonPath: "$.filters[0].value", NULLValue: "NULL_VALUE"}},
		[]*genai.PartialArg{{JsonPath: "$.filters[1].enabled", BoolValue: new(false)}},
		[]*genai.PartialArg{{JsonPath: "$.options.stacked", BoolValue: new(true)}},
		[]*genai.PartialArg{{JsonPath: "$.limit", NumberValue: new(10.0)}},
	)

	want := `{"filters":[{"enabled":true,"value":null},{"enabled":false}],"limit":10,"options":{"stacked":true}}`
	if args != want {
		t.Errorf("assembled arguments\n got %s\nwant %s", args, want)
	}
}

// RFC 9535 addresses a member whose name is not a bare identifier with a quoted
// bracket selector, which is the only way a property name containing a dot can
// be told apart from two nested members.
func TestStreamedArgumentQuotedMemberNames(t *testing.T) {
	args := streamFunctionCall(t, "render_chart",
		[]*genai.PartialArg{{JsonPath: `$['series.name'][0]["data point"]`, StringValue: "x"}},
		[]*genai.PartialArg{{JsonPath: `$['it\'s']`, StringValue: "y"}},
	)

	want := `{"it's":"y","series.name":[{"data point":"x"}]}`
	if args != want {
		t.Errorf("assembled arguments\n got %s\nwant %s", args, want)
	}
}

// A path the parser does not understand is dropped rather than written to an
// invented key, so one unreadable chunk cannot add a property the tool's schema
// will reject. "$.tables[]" is not hypothetical: Vertex closes a streamed array
// with exactly that path and no value.
func TestStreamedArgumentUnsupportedPathsDropped(t *testing.T) {
	args := streamFunctionCall(t, "render_chart",
		[]*genai.PartialArg{{JsonPath: "$.data[]", StringValue: "end of array"}},
		[]*genai.PartialArg{{JsonPath: "$.data[*]", StringValue: "wildcard"}},
		[]*genai.PartialArg{{JsonPath: "$.data[0:2]", StringValue: "slice"}},
		[]*genai.PartialArg{{JsonPath: "$..data", StringValue: "descendant"}},
		[]*genai.PartialArg{{JsonPath: "$.data[-1]", StringValue: "negative"}},
		[]*genai.PartialArg{{JsonPath: "", StringValue: "empty"}},
		[]*genai.PartialArg{{JsonPath: "$.title", StringValue: "kept"}},
	)

	want := `{"title":"kept"}`
	if args != want {
		t.Errorf("assembled arguments\n got %s\nwant %s", args, want)
	}
}

// An index too large to allocate, or too large to fit in an int, is dropped.
// The bound that rejects it is all that keeps an overflowed, negative index
// from reaching the slice it would be used on.
func TestStreamedArgumentOutOfRangeIndexDropped(t *testing.T) {
	args := streamFunctionCall(t, "render_chart",
		[]*genai.PartialArg{{JsonPath: "$.data[65537]", StringValue: "too large"}},
		[]*genai.PartialArg{{JsonPath: "$.data[9999999999999999999]", StringValue: "overflows int"}},
		[]*genai.PartialArg{{JsonPath: "$.title", StringValue: "kept"}},
	)

	want := `{"title":"kept"}`
	if args != want {
		t.Errorf("assembled arguments\n got %s\nwant %s", args, want)
	}
}

// TestProcessResponseNilCandidate is a regression test: a streamed chunk whose
// first candidate is nil (degenerate chunks are reachable per converters.go)
// must not panic when checking FinishReason.
func TestProcessResponseNilCandidate(t *testing.T) {
	aggregator := llminternal.NewStreamingResponseAggregator()
	chunk := &genai.GenerateContentResponse{Candidates: []*genai.Candidate{nil}}
	for _, err := range aggregator.ProcessResponse(t.Context(), chunk) {
		if err != nil {
			t.Fatalf("ProcessResponse yielded error: %v", err)
		}
	}
}

// TestProcessResponseNilPart is the part-level sibling of the nil-candidate
// regression above: a nil part in a chunk must be skipped like the empty part
// the filter already targets, not panic the reflect check — and skipping it
// must leave the aggregation of the surrounding text parts undisturbed (a
// guard that also flushed the text buffer would split "a", nil, "b" into two
// parts instead of one).
func TestProcessResponseNilPart(t *testing.T) {
	tests := []struct {
		name     string
		parts    []*genai.Part
		wantText string
	}{
		{"nil first", []*genai.Part{nil, genai.NewPartFromText("kept")}, "kept"},
		{"nil last", []*genai.Part{genai.NewPartFromText("kept"), nil}, "kept"},
		{"text on both sides aggregates across the nil", []*genai.Part{genai.NewPartFromText("a"), nil, genai.NewPartFromText("b")}, "ab"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			aggregator := llminternal.NewStreamingResponseAggregator()
			chunk := &genai.GenerateContentResponse{Candidates: []*genai.Candidate{{
				Content: &genai.Content{Parts: tt.parts},
			}}}
			for _, err := range aggregator.ProcessResponse(t.Context(), chunk) {
				if err != nil {
					t.Fatalf("ProcessResponse yielded error: %v", err)
				}
			}
			response := aggregator.Close()
			if response == nil || response.Content == nil || len(response.Content.Parts) != 1 || response.Content.Parts[0].Text != tt.wantText {
				t.Fatalf("aggregated response = %+v, want the single text part %q", response, tt.wantText)
			}
		})
	}
}

// streamedTextResponses returns n responses of one 200-byte text part each,
// the shape a long streamed reply arrives in.
func streamedTextResponses(n int) []*genai.GenerateContentResponse {
	responses := make([]*genai.GenerateContentResponse, n)
	for i := range responses {
		responses[i] = &genai.GenerateContentResponse{Candidates: []*genai.Candidate{{
			Content: genai.NewContentFromText(strings.Repeat("x", 200), genai.RoleModel),
		}}}
	}
	return responses
}

func aggregateStream(ctx context.Context, responses []*genai.GenerateContentResponse) (*model.LLMResponse, error) {
	agg := llminternal.NewStreamingResponseAggregator()
	for _, r := range responses {
		for _, err := range agg.ProcessResponse(ctx, r) {
			if err != nil {
				return nil, err
			}
		}
	}
	return agg.Close(), nil
}

func TestStreamingResponseAggregatorDoesNotRecopyText(t *testing.T) {
	bytesAllocated := func(chunks int) uint64 {
		responses := streamedTextResponses(chunks)
		var least uint64
		for range 3 {
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			resp, err := aggregateStream(t.Context(), responses)
			runtime.ReadMemStats(&after)
			if err != nil {
				t.Fatalf("aggregateStream() error = %v", err)
			}
			if got, want := len(resp.Content.Parts[0].Text), chunks*200; got != want {
				t.Fatalf("aggregated %d bytes of text, want %d", got, want)
			}
			if n := after.TotalAlloc - before.TotalAlloc; least == 0 || n < least {
				least = n
			}
		}
		return least
	}
	// Appending through a builder makes the bytes allocated grow linearly with
	// the number of chunks, so doubling the chunks about doubles them.
	// Recopying the text on every chunk makes them grow quadratically.
	small, large := bytesAllocated(1000), bytesAllocated(2000)
	if ratio := float64(large) / float64(small); ratio > 3 {
		t.Errorf("doubling the chunks multiplied the bytes allocated by %.1f (%d to %d), want about 2", ratio, small, large)
	}
}

func BenchmarkStreamingResponseAggregator(b *testing.B) {
	for _, chunks := range []int{15, 90, 500} {
		responses := streamedTextResponses(chunks)
		b.Run(fmt.Sprintf("chunks=%d", chunks), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, err := aggregateStream(b.Context(), responses); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestClose_ZeroChunksAndNilResponse(t *testing.T) {
	t.Run("zero_chunks", func(t *testing.T) {
		aggregator := llminternal.NewStreamingResponseAggregator()
		if got := aggregator.Close(); got != nil {
			t.Errorf("Close() = %+v, want nil", got)
		}
	})

	t.Run("nil_chunk_only", func(t *testing.T) {
		aggregator := llminternal.NewStreamingResponseAggregator()
		yielded := 0
		for _, err := range aggregator.ProcessResponse(t.Context(), nil) {
			if err != nil {
				t.Fatalf("ProcessResponse(nil) error = %v", err)
			}
			yielded++
		}
		if yielded != 0 {
			t.Errorf("ProcessResponse(nil) yielded %d responses, want 0", yielded)
		}
		if got := aggregator.Close(); got != nil {
			t.Errorf("Close() after nil chunk = %+v, want nil", got)
		}
	})

	t.Run("early_consumer_break", func(t *testing.T) {
		aggregator := llminternal.NewStreamingResponseAggregator()
		chunk := &genai.GenerateContentResponse{
			Candidates: []*genai.Candidate{{
				Content: genai.NewContentFromText("hello", genai.RoleModel),
			}},
		}
		iterations := 0
		for _, err := range aggregator.ProcessResponse(t.Context(), chunk) {
			if err != nil {
				t.Fatalf("ProcessResponse error = %v", err)
			}
			iterations++
			break
		}
		if iterations != 1 {
			t.Errorf("loop body executed %d times, want 1", iterations)
		}
	})
}

func TestProcessResponse_NonTextPartFlushesTextInOrder(t *testing.T) {
	chunks := []*genai.GenerateContentResponse{
		{
			Candidates: []*genai.Candidate{{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "before"}}},
			}},
		},
		{
			Candidates: []*genai.Candidate{{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
					InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{0x89, 0x50}},
				}}},
			}},
		},
		{
			Candidates: []*genai.Candidate{{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "after"}}},
			}},
		},
		{
			Candidates: []*genai.Candidate{{
				Content:      &genai.Content{Role: "model", Parts: []*genai.Part{{Text: ""}}},
				FinishReason: genai.FinishReasonStop,
			}},
		},
	}

	got, err := aggregateStream(t.Context(), chunks)
	if err != nil {
		t.Fatalf("aggregateStream() error = %v", err)
	}
	want := &model.LLMResponse{
		Partial:      false,
		FinishReason: genai.FinishReasonStop,
		Content: &genai.Content{
			Role: "model",
			Parts: []*genai.Part{
				{Text: "before"},
				{InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{0x89, 0x50}}},
				{Text: "after"},
			},
		},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Close() mismatch (-want +got):\n%s", diff)
	}
}

func TestClose_PreservesEarlierMetadataModelVersionAndErrorsAcrossTrailingChunks(t *testing.T) {
	t.Run("metadata_and_model_version_survive_trailing_usage_chunk", func(t *testing.T) {
		chunks := []*genai.GenerateContentResponse{
			{
				Candidates: []*genai.Candidate{{
					Content:           &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "Hello"}}},
					GroundingMetadata: &genai.GroundingMetadata{WebSearchQueries: []string{"q1"}},
					CitationMetadata:  &genai.CitationMetadata{Citations: []*genai.Citation{{URI: "https://example.com"}}},
					FinishReason:      genai.FinishReasonStop,
				}},
				ModelVersion: "gemini-2.5-pro-001",
			},
			{
				Candidates:    nil,
				UsageMetadata: &genai.GenerateContentResponseUsageMetadata{TotalTokenCount: 42},
				ModelVersion:  "",
			},
		}
		got, err := aggregateStream(t.Context(), chunks)
		if err != nil {
			t.Fatalf("aggregateStream() error = %v", err)
		}
		want := &model.LLMResponse{
			Partial:           false,
			FinishReason:      genai.FinishReasonStop,
			ModelVersion:      "gemini-2.5-pro-001",
			UsageMetadata:     &genai.GenerateContentResponseUsageMetadata{TotalTokenCount: 42},
			GroundingMetadata: &genai.GroundingMetadata{WebSearchQueries: []string{"q1"}},
			CitationMetadata:  &genai.CitationMetadata{Citations: []*genai.Citation{{URI: "https://example.com"}}},
			Content: &genai.Content{
				Role:  "model",
				Parts: []*genai.Part{{Text: "Hello"}},
			},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Close() mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("prompt_feedback_error_survives_trailing_usage_chunk", func(t *testing.T) {
		chunks := []*genai.GenerateContentResponse{
			{
				PromptFeedback: &genai.GenerateContentResponsePromptFeedback{
					BlockReason:        genai.BlockedReasonSafety,
					BlockReasonMessage: "Blocked by safety",
				},
				ModelVersion: "gemini-2.5-pro-001",
			},
			{
				UsageMetadata: &genai.GenerateContentResponseUsageMetadata{TotalTokenCount: 5},
			},
		}
		got, err := aggregateStream(t.Context(), chunks)
		if err != nil {
			t.Fatalf("aggregateStream() error = %v", err)
		}
		want := &model.LLMResponse{
			Content:       nil,
			Partial:       false,
			ErrorCode:     "SAFETY",
			ErrorMessage:  "Blocked by safety",
			ModelVersion:  "gemini-2.5-pro-001",
			UsageMetadata: &genai.GenerateContentResponseUsageMetadata{TotalTokenCount: 5},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Close() mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("later_error_chunk_with_empty_message_replaces_earlier_message", func(t *testing.T) {
		chunks := []*genai.GenerateContentResponse{
			{
				Candidates: []*genai.Candidate{{
					FinishReason:  genai.FinishReasonRecitation,
					FinishMessage: "First error",
				}},
			},
			{
				Candidates: []*genai.Candidate{{
					FinishReason:  genai.FinishReasonSafety,
					FinishMessage: "",
				}},
			},
		}
		got, err := aggregateStream(t.Context(), chunks)
		if err != nil {
			t.Fatalf("aggregateStream() error = %v", err)
		}
		want := &model.LLMResponse{
			Content:      nil,
			Partial:      false,
			FinishReason: genai.FinishReasonSafety,
			ErrorCode:    "SAFETY",
			ErrorMessage: "",
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Close() mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("later_stop_chunk_clears_earlier_error_code_and_message", func(t *testing.T) {
		chunks := []*genai.GenerateContentResponse{
			{
				PromptFeedback: &genai.GenerateContentResponsePromptFeedback{
					BlockReason:        genai.BlockedReasonSafety,
					BlockReasonMessage: "Blocked by safety",
				},
			},
			{
				Candidates: []*genai.Candidate{{
					Content:      &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "Recovered"}}},
					FinishReason: genai.FinishReasonStop,
				}},
			},
		}
		got, err := aggregateStream(t.Context(), chunks)
		if err != nil {
			t.Fatalf("aggregateStream() error = %v", err)
		}
		want := &model.LLMResponse{
			Content:      &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "Recovered"}}},
			FinishReason: genai.FinishReasonStop,
			ErrorCode:    "",
			ErrorMessage: "",
			Partial:      false,
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Close() mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestStreamingFunctionCall_ThoughtSignatureOnContinuationAndFirstWins(t *testing.T) {
	t.Run("continuation_signature_and_first_wins_before_streaming_call", func(t *testing.T) {
		chunks := []*genai.GenerateContentResponse{
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						ThoughtSignature: nil,
						FunctionCall:     &genai.FunctionCall{Name: "tool_1", ID: "fc_1", WillContinue: new(true)},
					}}},
				}},
			},
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						ThoughtSignature: []byte("sig-first"),
						FunctionCall: &genai.FunctionCall{
							PartialArgs:  []*genai.PartialArg{{JsonPath: "$.a", StringValue: "1"}},
							WillContinue: new(true),
						},
					}}},
				}},
			},
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						ThoughtSignature: []byte("sig-second"),
						FunctionCall: &genai.FunctionCall{
							PartialArgs:  []*genai.PartialArg{{JsonPath: "$.b", StringValue: "2"}},
							WillContinue: new(false),
						},
					}}},
				}},
			},
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						ThoughtSignature: nil,
						FunctionCall: &genai.FunctionCall{
							Name:         "tool_2",
							ID:           "fc_2",
							PartialArgs:  []*genai.PartialArg{{JsonPath: "$.c", StringValue: "3"}},
							WillContinue: new(false),
						},
					}}},
					FinishReason: genai.FinishReasonStop,
				}},
			},
		}

		final, err := aggregateStream(t.Context(), chunks)
		if err != nil {
			t.Fatalf("aggregateStream() error = %v", err)
		}
		want := []*genai.Part{
			{
				ThoughtSignature: []byte("sig-first"),
				FunctionCall:     &genai.FunctionCall{Name: "tool_1", ID: "fc_1", Args: map[string]any{"a": "1", "b": "2"}},
			},
			{
				ThoughtSignature: nil,
				FunctionCall:     &genai.FunctionCall{Name: "tool_2", ID: "fc_2", Args: map[string]any{"c": "3"}},
			},
		}
		if diff := cmp.Diff(want, final.Content.Parts); diff != "" {
			t.Errorf("Close() parts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("signed_streaming_call_does_not_leak_to_unsigned_non_streaming_call", func(t *testing.T) {
		chunks := []*genai.GenerateContentResponse{
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						ThoughtSignature: []byte("sig-first"),
						FunctionCall: &genai.FunctionCall{
							Name:         "tool_1",
							ID:           "fc_1",
							PartialArgs:  []*genai.PartialArg{{JsonPath: "$.a", StringValue: "1"}},
							WillContinue: new(false),
						},
					}}},
				}},
			},
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						ThoughtSignature: nil,
						FunctionCall: &genai.FunctionCall{
							Name: "tool_2",
							ID:   "fc_2",
							Args: map[string]any{"b": 1.0},
						},
					}}},
					FinishReason: genai.FinishReasonStop,
				}},
			},
		}

		final, err := aggregateStream(t.Context(), chunks)
		if err != nil {
			t.Fatalf("aggregateStream() error = %v", err)
		}
		want := []*genai.Part{
			{
				ThoughtSignature: []byte("sig-first"),
				FunctionCall:     &genai.FunctionCall{Name: "tool_1", ID: "fc_1", Args: map[string]any{"a": "1"}},
			},
			{
				ThoughtSignature: nil,
				FunctionCall:     &genai.FunctionCall{Name: "tool_2", ID: "fc_2", Args: map[string]any{"b": 1.0}},
			},
		}
		if diff := cmp.Diff(want, final.Content.Parts); diff != "" {
			t.Errorf("Close() parts mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestStreamedArgument_JSONPathVariantsUnicodeAndIndexCap(t *testing.T) {
	chunks := []*genai.GenerateContentResponse{
		{
			Candidates: []*genai.Candidate{{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
					FunctionCall: &genai.FunctionCall{
						Name: "test_fn",
						ID:   "fc_1",
						PartialArgs: []*genai.PartialArg{
							{JsonPath: "bare", StringValue: "val_bare"},
							{JsonPath: "$no_dot", StringValue: "val_nodot"},
							{JsonPath: `$['a\u002eb']`, StringValue: "val_dot"},
							{JsonPath: `$["smile\uD83D\uDE00"]`, StringValue: "val_emoji"},
							{JsonPath: "$.items[10000]", StringValue: "at_cap"},
							{JsonPath: "$.items[10001]", StringValue: "above_cap"},
							{JsonPath: `$['\u123G']`, StringValue: "bad_hex"},
							{JsonPath: `$['\u00']`, StringValue: "truncated_hex"},
							{JsonPath: `$['\uD83D']`, StringValue: "unpaired_high"},
							{JsonPath: `$['\uDE00']`, StringValue: "unpaired_low"},
							{JsonPath: `$['\uD83D\u0041']`, StringValue: "high_then_non_low"},
						},
						WillContinue: new(false),
					},
				}}},
				FinishReason: genai.FinishReasonStop,
			}},
		},
	}

	final, err := aggregateStream(t.Context(), chunks)
	if err != nil {
		t.Fatalf("aggregateStream() error = %v", err)
	}
	fc := final.Content.Parts[0].FunctionCall
	if fc.Args["bare"] != "val_bare" {
		t.Errorf("Args[bare] = %v, want val_bare", fc.Args["bare"])
	}
	if fc.Args["no_dot"] != "val_nodot" {
		t.Errorf("Args[no_dot] = %v, want val_nodot", fc.Args["no_dot"])
	}
	if fc.Args["a.b"] != "val_dot" {
		t.Errorf("Args[a.b] = %v, want val_dot", fc.Args["a.b"])
	}
	if fc.Args["smile😀"] != "val_emoji" {
		t.Errorf("Args[smile😀] = %v, want val_emoji", fc.Args["smile😀"])
	}
	items, ok := fc.Args["items"].([]any)
	if !ok {
		t.Fatalf("Args[items] = %T, want []any", fc.Args["items"])
	}
	if len(items) != 10001 {
		t.Fatalf("len(Args[items]) = %d, want 10001", len(items))
	}
	if items[10000] != "at_cap" {
		t.Errorf("Args[items][10000] = %v, want at_cap", items[10000])
	}
	if items[9999] != nil {
		t.Errorf("Args[items][9999] = %v, want nil", items[9999])
	}
	if len(fc.Args) != 5 {
		t.Errorf("len(fc.Args) = %d, want 5 (invalid escapes must add no keys)", len(fc.Args))
	}
}

func TestStreamedArgument_ContainerTypeMismatchesIgnored(t *testing.T) {
	chunks := []*genai.GenerateContentResponse{
		{
			Candidates: []*genai.Candidate{{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
					FunctionCall: &genai.FunctionCall{
						Name: "test_fn",
						ID:   "fc_1",
						PartialArgs: []*genai.PartialArg{
							// 1. String scalar rejects member and index descendants
							{JsonPath: "$.str", StringValue: "bar"},
							{JsonPath: "$.str.sub", NumberValue: new(1.0)},
							{JsonPath: "$.str[0]", StringValue: "x"},
							// 2. Number scalar rejects index and member descendants
							{JsonPath: "$.num", NumberValue: new(42.0)},
							{JsonPath: "$.num[0]", NumberValue: new(1.0)},
							{JsonPath: "$.num.sub", StringValue: "x"},
							// 3. Explicit JSON null rejects nested child writes
							{JsonPath: "$.nilVal", NULLValue: "NULL_VALUE"},
							{JsonPath: "$.nilVal.sub", NumberValue: new(1.0)},
							{JsonPath: "$.nilVal.strSub", StringValue: "x"},
							// 4. Slice rejects member selector; string element rejects member selector
							{JsonPath: "$.arr[0]", StringValue: "elem"},
							{JsonPath: "$.arr.sub", NumberValue: new(1.0)},
							{JsonPath: "$.arr[0].sub", NumberValue: new(1.0)},
							// 5. Alternate JSONPath spelling overwrites buffered string on same canonical path
							{JsonPath: "$.spelled", StringValue: "12"},
							{JsonPath: "$['spelled']", NumberValue: new(99.0)},
							// 6. Parent scalar overwrites earlier child string buffer
							{JsonPath: "$.parent.child", StringValue: "nested"},
							{JsonPath: "$.parent", NumberValue: new(7.0)},
							// 7. Parent explicit null overwrites earlier child string buffer
							{JsonPath: "$.nullParent.child", StringValue: "nested"},
							{JsonPath: "$.nullParent", NULLValue: "NULL_VALUE"},
							// 8. Slice element explicit null prunes earlier child string buffer
							{JsonPath: "$.nullArr[0].child", StringValue: "nested"},
							{JsonPath: "$.nullArr[0]", NULLValue: "NULL_VALUE"},
						},
						WillContinue: new(false),
					},
				}}},
				FinishReason: genai.FinishReasonStop,
			}},
		},
	}

	final, err := aggregateStream(t.Context(), chunks)
	if err != nil {
		t.Fatalf("aggregateStream() error = %v", err)
	}
	want := map[string]any{
		"str":        "bar",
		"num":        42.0,
		"nilVal":     nil,
		"arr":        []any{"elem"},
		"spelled":    99.0,
		"parent":     7.0,
		"nullParent": nil,
		"nullArr":    []any{nil},
	}
	if diff := cmp.Diff(want, final.Content.Parts[0].FunctionCall.Args); diff != "" {
		t.Errorf("Args mismatch (-want +got):\n%s", diff)
	}
}

func TestStreamedArgument_LargeStringBufferingIsLinear(t *testing.T) {
	streamedArgResponses := func(chunks int) []*genai.GenerateContentResponse {
		responses := make([]*genai.GenerateContentResponse, 0, chunks+2)
		responses = append(responses, &genai.GenerateContentResponse{
			Candidates: []*genai.Candidate{{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
					FunctionCall: &genai.FunctionCall{Name: "write_doc", ID: "fc_doc", WillContinue: new(true)},
				}}},
			}},
		})
		fragment := strings.Repeat("x", 200)
		for range chunks {
			responses = append(responses, &genai.GenerateContentResponse{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{
							PartialArgs:  []*genai.PartialArg{{JsonPath: "$.doc", StringValue: fragment, WillContinue: new(true)}},
							WillContinue: new(true),
						},
					}}},
				}},
			})
		}
		responses = append(responses, &genai.GenerateContentResponse{
			Candidates: []*genai.Candidate{{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
					FunctionCall: &genai.FunctionCall{WillContinue: new(false)},
				}}},
				FinishReason: genai.FinishReasonStop,
			}},
		})
		return responses
	}

	bytesAllocated := func(chunks int) uint64 {
		responses := streamedArgResponses(chunks)
		var least uint64
		for range 3 {
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			resp, err := aggregateStream(t.Context(), responses)
			runtime.ReadMemStats(&after)
			if err != nil {
				t.Fatalf("aggregateStream() error = %v", err)
			}
			doc, _ := resp.Content.Parts[0].FunctionCall.Args["doc"].(string)
			if got, want := len(doc), chunks*200; got != want {
				t.Fatalf("assembled %d bytes, want %d", got, want)
			}
			if n := after.TotalAlloc - before.TotalAlloc; least == 0 || n < least {
				least = n
			}
		}
		return least
	}

	small, large := bytesAllocated(1000), bytesAllocated(2000)
	if ratio := float64(large) / float64(small); ratio > 3.0 {
		t.Errorf("doubling string arg chunks multiplied allocated bytes by %.1f (%d to %d), want <= 3.0", ratio, small, large)
	}

	interleaved := []*genai.GenerateContentResponse{
		{
			Candidates: []*genai.Candidate{{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
					FunctionCall: &genai.FunctionCall{
						Name: "interleaved_fn",
						ID:   "fc_interleaved",
						PartialArgs: []*genai.PartialArg{
							{JsonPath: "$.a", StringValue: "hello", WillContinue: new(true)},
							{JsonPath: "$.b", NumberValue: new(7.0)},
							{JsonPath: "$.a", StringValue: " world"},
						},
						WillContinue: new(false),
					},
				}}},
				FinishReason: genai.FinishReasonStop,
			}},
		},
	}
	resp, err := aggregateStream(t.Context(), interleaved)
	if err != nil {
		t.Fatalf("aggregateStream() error = %v", err)
	}
	want := map[string]any{"a": "hello world", "b": 7.0}
	if diff := cmp.Diff(want, resp.Content.Parts[0].FunctionCall.Args); diff != "" {
		t.Errorf("interleaved Args mismatch (-want +got):\n%s", diff)
	}
}

func TestStreamingFunctionCall_SlotReservationAndUnnamedDrop(t *testing.T) {
	t.Run("slot_reservation_and_non_streaming_flush", func(t *testing.T) {
		chunks := []*genai.GenerateContentResponse{
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{
								Name: "streamed_tool",
								ID:   "fc_stream",
								PartialArgs: []*genai.PartialArg{
									nil,
									{JsonPath: "", StringValue: "ignored"},
									{JsonPath: "$.k", StringValue: "v1"},
								},
								WillContinue: new(true),
							},
						},
						{Text: "interleaved text"},
					}},
				}},
			},
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{
							Name: "complete_tool",
							ID:   "fc_complete",
							Args: map[string]any{"n": 1.0},
						},
					}}},
					FinishReason: genai.FinishReasonStop,
				}},
			},
		}

		final, err := aggregateStream(t.Context(), chunks)
		if err != nil {
			t.Fatalf("aggregateStream() error = %v", err)
		}
		want := []*genai.Part{
			{FunctionCall: &genai.FunctionCall{Name: "streamed_tool", ID: "fc_stream", Args: map[string]any{"k": "v1"}}},
			{Text: "interleaved text"},
			{FunctionCall: &genai.FunctionCall{Name: "complete_tool", ID: "fc_complete", Args: map[string]any{"n": 1.0}}},
		}
		if diff := cmp.Diff(want, final.Content.Parts); diff != "" {
			t.Errorf("Close() parts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("unnamed_streaming_call_dropped", func(t *testing.T) {
		chunks := []*genai.GenerateContentResponse{
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{
							Name:         "",
							PartialArgs:  []*genai.PartialArg{{JsonPath: "$.k", StringValue: "v"}},
							WillContinue: new(true),
						},
					}}},
				}},
			},
			{
				Candidates: []*genai.Candidate{{
					Content:      &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "kept text"}}},
					FinishReason: genai.FinishReasonStop,
				}},
			},
		}

		final, err := aggregateStream(t.Context(), chunks)
		if err != nil {
			t.Fatalf("aggregateStream() error = %v", err)
		}
		want := []*genai.Part{{Text: "kept text"}}
		if diff := cmp.Diff(want, final.Content.Parts); diff != "" {
			t.Errorf("Close() parts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("non_streaming_with_empty_partial_args_slice_preserves_args", func(t *testing.T) {
		chunks := []*genai.GenerateContentResponse{
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{
							Name:        "complete_tool",
							ID:          "fc_empty_slice",
							Args:        map[string]any{"x": 1.0},
							PartialArgs: []*genai.PartialArg{},
						},
					}}},
					FinishReason: genai.FinishReasonStop,
				}},
			},
		}

		final, err := aggregateStream(t.Context(), chunks)
		if err != nil {
			t.Fatalf("aggregateStream() error = %v", err)
		}
		if len(final.Content.Parts) != 1 || final.Content.Parts[0].FunctionCall == nil {
			t.Fatalf("Close() parts = %+v, want 1 FunctionCall part", final.Content.Parts)
		}
		fc := final.Content.Parts[0].FunctionCall
		if fc.Name != "complete_tool" || fc.ID != "fc_empty_slice" {
			t.Errorf("FunctionCall = (%q, %q), want (complete_tool, fc_empty_slice)", fc.Name, fc.ID)
		}
		if diff := cmp.Diff(map[string]any{"x": 1.0}, fc.Args); diff != "" {
			t.Errorf("FunctionCall.Args mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestStreamingFunctionCall_SameNameParallelAndSequentialFlush(t *testing.T) {
	uuidSeq := func(t *testing.T, ids ...string) context.Context {
		t.Helper()
		idx := 0
		return platform.WithUUIDProvider(t.Context(), func() string {
			if idx >= len(ids) {
				t.Fatalf("UUIDProvider called more than %d times", len(ids))
			}
			id := ids[idx]
			idx++
			return id
		})
	}

	t.Run("same_chunk_same_name_no_ids", func(t *testing.T) {
		ctx := uuidSeq(t, "u1", "u2")
		chunks := []*genai.GenerateContentResponse{
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{
								Name:         "get_weather",
								PartialArgs:  []*genai.PartialArg{{JsonPath: "$.city", StringValue: "Tokyo"}},
								WillContinue: new(true),
							},
						},
						{
							FunctionCall: &genai.FunctionCall{
								Name:         "get_weather",
								PartialArgs:  []*genai.PartialArg{{JsonPath: "$.city", StringValue: "Paris"}},
								WillContinue: new(true),
							},
						},
					}},
					FinishReason: genai.FinishReasonStop,
				}},
			},
		}
		final, err := aggregateStream(ctx, chunks)
		if err != nil {
			t.Fatalf("aggregateStream() error = %v", err)
		}
		want := []*genai.Part{
			{FunctionCall: &genai.FunctionCall{Name: "get_weather", ID: "adk-u1", Args: map[string]any{"city": "Tokyo"}}},
			{FunctionCall: &genai.FunctionCall{Name: "get_weather", ID: "adk-u2", Args: map[string]any{"city": "Paris"}}},
		}
		if diff := cmp.Diff(want, final.Content.Parts); diff != "" {
			t.Errorf("Close() parts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("separate_chunks_same_name_distinct_model_ids", func(t *testing.T) {
		chunks := []*genai.GenerateContentResponse{
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{
							Name:         "get_weather",
							ID:           "fc_1",
							PartialArgs:  []*genai.PartialArg{{JsonPath: "$.city", StringValue: "Tokyo"}},
							WillContinue: new(true),
						},
					}}},
				}},
			},
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{
							Name:         "get_weather",
							ID:           "fc_2",
							PartialArgs:  []*genai.PartialArg{{JsonPath: "$.city", StringValue: "Paris"}},
							WillContinue: new(true),
						},
					}}},
					FinishReason: genai.FinishReasonStop,
				}},
			},
		}
		final, err := aggregateStream(t.Context(), chunks)
		if err != nil {
			t.Fatalf("aggregateStream() error = %v", err)
		}
		want := []*genai.Part{
			{FunctionCall: &genai.FunctionCall{Name: "get_weather", ID: "fc_1", Args: map[string]any{"city": "Tokyo"}}},
			{FunctionCall: &genai.FunctionCall{Name: "get_weather", ID: "fc_2", Args: map[string]any{"city": "Paris"}}},
		}
		if diff := cmp.Diff(want, final.Content.Parts); diff != "" {
			t.Errorf("Close() parts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("separate_chunks_same_name_no_ids", func(t *testing.T) {
		ctx := uuidSeq(t, "u1", "u2")
		chunks := []*genai.GenerateContentResponse{
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{
							Name:         "get_weather",
							PartialArgs:  []*genai.PartialArg{{JsonPath: "$.city", StringValue: "Tokyo"}},
							WillContinue: new(true),
						},
					}}},
				}},
			},
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{
							Name:         "get_weather",
							PartialArgs:  []*genai.PartialArg{{JsonPath: "$.city", StringValue: "Paris"}},
							WillContinue: new(false),
						},
					}}},
					FinishReason: genai.FinishReasonStop,
				}},
			},
		}
		final, err := aggregateStream(ctx, chunks)
		if err != nil {
			t.Fatalf("aggregateStream() error = %v", err)
		}
		want := []*genai.Part{
			{FunctionCall: &genai.FunctionCall{Name: "get_weather", ID: "adk-u1", Args: map[string]any{"city": "Tokyo"}}},
			{FunctionCall: &genai.FunctionCall{Name: "get_weather", ID: "adk-u2", Args: map[string]any{"city": "Paris"}}},
		}
		if diff := cmp.Diff(want, final.Content.Parts); diff != "" {
			t.Errorf("Close() parts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("separate_chunks_same_name_same_model_id_continues_single_call", func(t *testing.T) {
		chunks := []*genai.GenerateContentResponse{
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{
							Name:         "f",
							ID:           "fc_1",
							PartialArgs:  []*genai.PartialArg{{JsonPath: "$.a", StringValue: "x"}},
							WillContinue: new(true),
						},
					}}},
				}},
			},
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{
							Name:         "f",
							ID:           "fc_1",
							PartialArgs:  []*genai.PartialArg{{JsonPath: "$.b", StringValue: "y"}},
							WillContinue: new(false),
						},
					}}},
					FinishReason: genai.FinishReasonStop,
				}},
			},
		}
		final, err := aggregateStream(t.Context(), chunks)
		if err != nil {
			t.Fatalf("aggregateStream() error = %v", err)
		}
		want := []*genai.Part{
			{FunctionCall: &genai.FunctionCall{Name: "f", ID: "fc_1", Args: map[string]any{"a": "x", "b": "y"}}},
		}
		if diff := cmp.Diff(want, final.Content.Parts); diff != "" {
			t.Errorf("Close() parts mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestFunctionCallID_ConsistentAcrossPartialsAndCloseWithoutMutatingInput(t *testing.T) {
	uuids := []string{
		"11111111-1111-1111-1111-111111111111",
		"22222222-2222-2222-2222-222222222222",
	}
	idx := 0
	ctx := platform.WithUUIDProvider(t.Context(), func() string {
		if idx >= len(uuids) {
			t.Fatalf("UUIDProvider called more than %d times", len(uuids))
		}
		id := uuids[idx]
		idx++
		return id
	})

	chunk1 := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{{
			Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
				FunctionCall: &genai.FunctionCall{
					Name:         "my_tool",
					PartialArgs:  []*genai.PartialArg{{JsonPath: "$.x", StringValue: "a"}},
					WillContinue: new(true),
				},
			}}},
		}},
	}
	chunk2 := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{{
			Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
				FunctionCall: &genai.FunctionCall{
					PartialArgs:  []*genai.PartialArg{{JsonPath: "$.x", StringValue: "b"}},
					WillContinue: new(false),
				},
			}}},
		}},
	}
	chunk3 := &genai.GenerateContentResponse{
		Candidates: []*genai.Candidate{{
			Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
				FunctionCall: &genai.FunctionCall{
					Name: "other_tool",
					Args: map[string]any{"k": "orig"},
				},
			}}},
			FinishReason: genai.FinishReasonStop,
		}},
	}

	agg := llminternal.NewStreamingResponseAggregator()
	var partials []*model.LLMResponse
	for _, chunk := range []*genai.GenerateContentResponse{chunk1, chunk2, chunk3} {
		for resp, err := range agg.ProcessResponse(ctx, chunk) {
			if err != nil {
				t.Fatalf("ProcessResponse error = %v", err)
			}
			partials = append(partials, resp)
		}
	}

	if len(partials) != 3 {
		t.Fatalf("len(partials) = %d, want 3", len(partials))
	}
	const wantID1 = "adk-11111111-1111-1111-1111-111111111111"
	const wantID2 = "adk-22222222-2222-2222-2222-222222222222"
	if got := partials[0].Content.Parts[0].FunctionCall.ID; got != wantID1 {
		t.Errorf("partials[0] FunctionCall.ID = %q, want %q", got, wantID1)
	}
	if got := partials[1].Content.Parts[0].FunctionCall.ID; got != wantID1 {
		t.Errorf("partials[1] FunctionCall.ID = %q, want %q", got, wantID1)
	}
	if got := partials[2].Content.Parts[0].FunctionCall.ID; got != wantID2 {
		t.Errorf("partials[2] FunctionCall.ID = %q, want %q", got, wantID2)
	}

	// Mutate yielded partial struct and Args map before Close() to verify detachment.
	partials[2].Content.Parts[0].FunctionCall.ID = "changed"
	partials[2].Content.Parts[0].FunctionCall.Args["k"] = "tampered"

	final := agg.Close()
	if got := chunk1.Candidates[0].Content.Parts[0].FunctionCall.ID; got != "" {
		t.Errorf("caller chunk1 FunctionCall.ID mutated to %q, want empty", got)
	}
	if got := chunk2.Candidates[0].Content.Parts[0].FunctionCall.ID; got != "" {
		t.Errorf("caller chunk2 FunctionCall.ID mutated to %q, want empty", got)
	}
	if got := chunk3.Candidates[0].Content.Parts[0].FunctionCall.ID; got != "" {
		t.Errorf("caller chunk3 FunctionCall.ID mutated to %q, want empty", got)
	}
	if got := chunk3.Candidates[0].Content.Parts[0].FunctionCall.Args["k"]; got != "orig" {
		t.Errorf("caller chunk3 FunctionCall.Args[k] mutated to %v, want orig", got)
	}

	wantParts := []*genai.Part{
		{FunctionCall: &genai.FunctionCall{Name: "my_tool", ID: wantID1, Args: map[string]any{"x": "ab"}}},
		{FunctionCall: &genai.FunctionCall{Name: "other_tool", ID: wantID2, Args: map[string]any{"k": "orig"}}},
	}
	if diff := cmp.Diff(wantParts, final.Content.Parts); diff != "" {
		t.Errorf("Close() parts mismatch (-want +got):\n%s", diff)
	}
}

func TestClose_DeduplicatesModelIDFunctionCallsKeepingFirstAndClientIDs(t *testing.T) {
	t.Run("deduplicates_model_id_keeping_first_and_keeps_idless_calls", func(t *testing.T) {
		uuids := []string{"u1", "u2"}
		idx := 0
		ctx := platform.WithUUIDProvider(t.Context(), func() string {
			id := uuids[idx]
			idx++
			return id
		})

		chunks := []*genai.GenerateContentResponse{
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{Name: "tool_a", ID: "fc_dup", Args: map[string]any{"attempt": 1.0}},
					}}},
				}},
			},
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{Name: "tool_a", ID: "fc_dup", Args: map[string]any{"attempt": 2.0}},
					}}},
				}},
			},
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{Name: "tool_b", ID: "", Args: map[string]any{"x": 1.0}},
					}}},
				}},
			},
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{Name: "tool_b", ID: "", Args: map[string]any{"x": 1.0}},
					}}},
					FinishReason: genai.FinishReasonStop,
				}},
			},
		}

		final, err := aggregateStream(ctx, chunks)
		if err != nil {
			t.Fatalf("aggregateStream() error = %v", err)
		}
		want := []*genai.Part{
			{FunctionCall: &genai.FunctionCall{Name: "tool_a", ID: "fc_dup", Args: map[string]any{"attempt": 1.0}}},
			{FunctionCall: &genai.FunctionCall{Name: "tool_b", ID: "adk-u1", Args: map[string]any{"x": 1.0}}},
			{FunctionCall: &genai.FunctionCall{Name: "tool_b", ID: "adk-u2", Args: map[string]any{"x": 1.0}}},
		}
		if diff := cmp.Diff(want, final.Content.Parts); diff != "" {
			t.Errorf("Close() parts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("repeated_adk_prefixed_client_ids_are_not_deduplicated", func(t *testing.T) {
		ctx := platform.WithUUIDProvider(t.Context(), func() string { return "fixed" })
		chunks := []*genai.GenerateContentResponse{
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{Name: "tool_b", ID: "", Args: map[string]any{"x": 1.0}},
					}}},
				}},
			},
			{
				Candidates: []*genai.Candidate{{
					Content: &genai.Content{Role: "model", Parts: []*genai.Part{{
						FunctionCall: &genai.FunctionCall{Name: "tool_b", ID: "", Args: map[string]any{"x": 2.0}},
					}}},
					FinishReason: genai.FinishReasonStop,
				}},
			},
		}

		final, err := aggregateStream(ctx, chunks)
		if err != nil {
			t.Fatalf("aggregateStream() error = %v", err)
		}
		want := []*genai.Part{
			{FunctionCall: &genai.FunctionCall{Name: "tool_b", ID: "adk-fixed", Args: map[string]any{"x": 1.0}}},
			{FunctionCall: &genai.FunctionCall{Name: "tool_b", ID: "adk-fixed", Args: map[string]any{"x": 2.0}}},
		}
		if diff := cmp.Diff(want, final.Content.Parts); diff != "" {
			t.Errorf("Close() parts mismatch (-want +got):\n%s", diff)
		}
	})
}
