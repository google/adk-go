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

package completions

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"

	"google.golang.org/adk/v2/model/openaimodel/internal/shared"
)

// requestWire marshals the params the way the SDK sends them, so assertions read
// the bytes rather than the Go structs. omitzero and union arms are where this
// package's defects live.
func requestWire(t *testing.T, req *model.LLMRequest) map[string]any {
	t.Helper()
	params, err := buildParams("gpt-4o-mini", req)
	if err != nil {
		t.Fatalf("buildParams() err = %v", err)
	}
	raw, err := json.Marshal(params)
	if err != nil {
		t.Fatalf("marshal params: %v", err)
	}
	var out map[string]any
	if err := json.Unmarshal(raw, &out); err != nil {
		t.Fatalf("unmarshal params: %v", err)
	}
	return out
}

func wireMessages(t *testing.T, wire map[string]any) []map[string]any {
	t.Helper()
	raw, ok := wire["messages"].([]any)
	if !ok {
		t.Fatalf("messages missing or not an array: %#v", wire["messages"])
	}
	msgs := make([]map[string]any, 0, len(raw))
	for _, m := range raw {
		msg, ok := m.(map[string]any)
		if !ok {
			t.Fatalf("message is not an object: %#v", m)
		}
		msgs = append(msgs, msg)
	}
	return msgs
}

func userReq(parts ...*genai.Part) *model.LLMRequest {
	return &model.LLMRequest{Contents: []*genai.Content{{Role: "user", Parts: parts}}}
}

func TestBuildParams_Roles(t *testing.T) {
	tests := []struct {
		name     string
		role     string
		wantRole string
	}{
		{name: "empty defaults to user", role: "", wantRole: "user"},
		{name: "user", role: "user", wantRole: "user"},
		{name: "model becomes assistant", role: "model", wantRole: "assistant"},
		{name: "system survives", role: "system", wantRole: "system"},
		{name: "developer survives", role: "developer", wantRole: "developer"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wire := requestWire(t, &model.LLMRequest{Contents: []*genai.Content{
				{Role: tt.role, Parts: []*genai.Part{{Text: "hi"}}},
			}})
			msgs := wireMessages(t, wire)
			if len(msgs) != 1 {
				t.Fatalf("messages = %d, want 1", len(msgs))
			}
			if got := msgs[0]["role"]; got != tt.wantRole {
				t.Errorf("role = %v, want %v", got, tt.wantRole)
			}
			if got := msgs[0]["content"]; got != "hi" {
				t.Errorf("content = %v, want %q", got, "hi")
			}
		})
	}
}

func TestBuildParams_UnsupportedRole(t *testing.T) {
	_, err := buildParams("m", &model.LLMRequest{Contents: []*genai.Content{
		{Role: "wizard", Parts: []*genai.Part{{Text: "hi"}}},
	}})
	if err == nil || !strings.Contains(err.Error(), "wizard") {
		t.Fatalf("err = %v, want one naming the role", err)
	}
}

func TestBuildParams_SystemInstructionLeadsMessages(t *testing.T) {
	wire := requestWire(t, &model.LLMRequest{
		Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
		Config: &genai.GenerateContentConfig{
			SystemInstruction: genai.NewContentFromText("be terse", genai.RoleUser),
		},
	})
	msgs := wireMessages(t, wire)
	if len(msgs) != 2 {
		t.Fatalf("messages = %d, want 2", len(msgs))
	}
	if msgs[0]["role"] != "system" || msgs[0]["content"] != "be terse" {
		t.Errorf("first message = %#v, want the system instruction", msgs[0])
	}
	if msgs[1]["role"] != "user" {
		t.Errorf("second message role = %v, want user", msgs[1]["role"])
	}
	if _, ok := wire["instructions"]; ok {
		t.Error("instructions field sent; Chat Completions has no such field")
	}
}

func TestBuildParams_MultiTurnHistory(t *testing.T) {
	wire := requestWire(t, &model.LLMRequest{Contents: []*genai.Content{
		{Role: "user", Parts: []*genai.Part{{Text: "my locker is 8123"}}},
		{Role: "model", Parts: []*genai.Part{{Text: "noted"}}},
		{Role: "user", Parts: []*genai.Part{{Text: "which locker?"}}},
	}})
	msgs := wireMessages(t, wire)
	if len(msgs) != 3 {
		t.Fatalf("messages = %d, want 3", len(msgs))
	}
	wantRoles := []string{"user", "assistant", "user"}
	for i, want := range wantRoles {
		if got := msgs[i]["role"]; got != want {
			t.Errorf("message %d role = %v, want %v", i, got, want)
		}
	}
	// The assistant turn goes back as plain content. Nothing here resembles the
	// Responses API's output_text wrapper.
	if got := msgs[1]["content"]; got != "noted" {
		t.Errorf("assistant content = %v, want %q", got, "noted")
	}
}

// TestBuildParams_CodeExecutionAsText pins the regression for a Gemini
// code-execution turn replayed into a Chat Completions request. The parts
// used to fail the request; they now go out as the same fenced text the
// Responses path sends, rather than being dropped.
func TestBuildParams_CodeExecutionAsText(t *testing.T) {
	code := "Code:```python\nprint(1)\n```"
	result := "Execution Result:```code_output\n1\n```"
	tests := []struct {
		name     string
		req      *model.LLMRequest
		want     string
		wantRole string
	}{
		{
			name:     "user code",
			req:      userReq(&genai.Part{Text: "For context:"}, &genai.Part{ExecutableCode: &genai.ExecutableCode{Code: "print(1)"}}),
			want:     "For context:\n" + code,
			wantRole: "user",
		},
		{
			name: "model code and result",
			req: &model.LLMRequest{Contents: []*genai.Content{{
				Role: "model",
				Parts: []*genai.Part{
					{ExecutableCode: &genai.ExecutableCode{Code: "print(1)", Language: genai.LanguagePython}},
					{CodeExecutionResult: &genai.CodeExecutionResult{Outcome: genai.OutcomeOK, Output: "1"}},
				},
			}}},
			want:     code + "\n" + result,
			wantRole: "assistant",
		},
		{
			name: "thought text is dropped and the code remains",
			req: &model.LLMRequest{Contents: []*genai.Content{{
				Role: "model",
				Parts: []*genai.Part{{
					Thought:        true,
					Text:           "scratch",
					ExecutableCode: &genai.ExecutableCode{Code: "print(1)"},
				}},
			}}},
			want:     code,
			wantRole: "assistant",
		},
		{
			name:     "empty code is still sent",
			req:      userReq(&genai.Part{ExecutableCode: &genai.ExecutableCode{}}),
			want:     "Code:```python\n\n```",
			wantRole: "user",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			msgs := wireMessages(t, requestWire(t, tt.req))
			if len(msgs) != 1 {
				t.Fatalf("messages = %d, want 1: %#v", len(msgs), msgs)
			}
			if got := msgs[0]["role"]; got != tt.wantRole {
				t.Errorf("role = %v, want %v", got, tt.wantRole)
			}
			if got := msgs[0]["content"]; got != tt.want {
				t.Errorf("content = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestBuildParams_TextPartsJoin(t *testing.T) {
	wire := requestWire(t, userReq(&genai.Part{Text: "one"}, &genai.Part{Text: "  "}, &genai.Part{Text: "two"}))
	msgs := wireMessages(t, wire)
	if got := msgs[0]["content"]; got != "one\ntwo" {
		t.Errorf("content = %q, want %q; whitespace-only parts are dropped", got, "one\ntwo")
	}
}

func TestBuildParams_ToolCallAndResultPairing(t *testing.T) {
	wire := requestWire(t, &model.LLMRequest{Contents: []*genai.Content{
		{Role: "user", Parts: []*genai.Part{{Text: "weather?"}}},
		{Role: "model", Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
			ID: "call_1", Name: "get_weather", Args: map[string]any{"city": "Lisbon"},
		}}}},
		{Role: "user", Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
			ID: "call_1", Name: "get_weather", Response: map[string]any{"c": -7},
		}}}},
	}})
	msgs := wireMessages(t, wire)
	if len(msgs) != 3 {
		t.Fatalf("messages = %d, want 3", len(msgs))
	}

	calls, ok := msgs[1]["tool_calls"].([]any)
	if !ok || len(calls) != 1 {
		t.Fatalf("assistant tool_calls = %#v, want one", msgs[1]["tool_calls"])
	}
	call := calls[0].(map[string]any)
	if call["id"] != "call_1" || call["type"] != "function" {
		t.Errorf("tool call = %#v, want id call_1 and type function", call)
	}
	fn := call["function"].(map[string]any)
	if fn["name"] != "get_weather" {
		t.Errorf("function name = %v, want get_weather", fn["name"])
	}
	if fn["arguments"] != `{"city":"Lisbon"}` {
		t.Errorf("arguments = %v, want the JSON-encoded args", fn["arguments"])
	}

	// The result is its own tool-role message keyed to the call, not a part of
	// the user turn that carried it.
	if msgs[2]["role"] != "tool" {
		t.Errorf("result role = %v, want tool", msgs[2]["role"])
	}
	if msgs[2]["tool_call_id"] != "call_1" {
		t.Errorf("tool_call_id = %v, want call_1", msgs[2]["tool_call_id"])
	}
}

func TestBuildParams_ToolTrafficKeepsHTMLCharacters(t *testing.T) {
	wire := requestWire(t, &model.LLMRequest{Contents: []*genai.Content{
		{Role: "user", Parts: []*genai.Part{{Text: "fetch it"}}},
		{Role: "model", Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
			ID: "call_1", Name: "fetch", Args: map[string]any{"url": "https://example.com/?a=1&b=2"},
		}}}},
		{Role: "user", Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
			ID: "call_1", Name: "fetch", Response: map[string]any{"html": "<b>hi</b>"},
		}}}},
	}})
	msgs := wireMessages(t, wire)
	if len(msgs) != 3 {
		t.Fatalf("messages = %d, want 3", len(msgs))
	}
	call := msgs[1]["tool_calls"].([]any)[0].(map[string]any)
	if got, want := call["function"].(map[string]any)["arguments"], `{"url":"https://example.com/?a=1&b=2"}`; got != want {
		t.Errorf("arguments = %v, want %v", got, want)
	}
	if got, want := msgs[2]["content"], `{"html":"<b>hi</b>"}`; got != want {
		t.Errorf("tool result = %v, want %v", got, want)
	}
}

func TestBuildParams_ToolResultWithoutCallID(t *testing.T) {
	wire := requestWire(t, &model.LLMRequest{Contents: []*genai.Content{
		{Role: "model", Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "f"}}}},
		{Role: "user", Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{Name: "f"}}}},
	}})
	msgs := wireMessages(t, wire)
	calls := msgs[0]["tool_calls"].([]any)
	minted := calls[0].(map[string]any)["id"]
	if minted == "" {
		t.Fatal("no call id minted")
	}
	// A response with no ID pairs with the oldest outstanding call, so the two
	// still line up on the wire.
	if got := msgs[1]["tool_call_id"]; got != minted {
		t.Errorf("tool_call_id = %v, want the minted %v", got, minted)
	}
}

func TestBuildParams_UnknownToolResultIDRejected(t *testing.T) {
	_, err := buildParams("m", &model.LLMRequest{Contents: []*genai.Content{
		{Role: "user", Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{ID: "nope", Name: "f"}}}},
	}})
	if err == nil || !strings.Contains(err.Error(), "nope") {
		t.Fatalf("err = %v, want one naming the unknown call id", err)
	}
}

// TestBuildParams_ThoughtsNotReplayed pins that prior-turn reasoning is
// dropped rather than sent back as assistant text, as on the Responses path.
func TestBuildParams_ThoughtsNotReplayed(t *testing.T) {
	wire := requestWire(t, &model.LLMRequest{Contents: []*genai.Content{
		{Role: "model", Parts: []*genai.Part{
			{Text: "the user wants a joke", Thought: true},
			{Text: "here it is"},
		}},
	}})
	msgs := wireMessages(t, wire)
	if len(msgs) != 1 {
		t.Fatalf("messages = %d, want 1", len(msgs))
	}
	if got := msgs[0]["content"]; got != "here it is" {
		t.Errorf("content = %q, want only the answer", got)
	}
}

func TestBuildParams_ThoughtOnlyTurnProducesNoMessage(t *testing.T) {
	_, err := buildParams("m", &model.LLMRequest{Contents: []*genai.Content{
		{Role: "model", Parts: []*genai.Part{{Text: "thinking", Thought: true}}},
	}})
	if !errors.Is(err, shared.ErrNoContents) {
		t.Fatalf("err = %v, want %v", err, shared.ErrNoContents)
	}
}

func TestBuildParams_NoContents(t *testing.T) {
	_, err := buildParams("m", &model.LLMRequest{})
	if !errors.Is(err, shared.ErrNoContents) {
		t.Fatalf("err = %v, want %v", err, shared.ErrNoContents)
	}
}

func TestBuildParams_NilRequest(t *testing.T) {
	_, err := buildParams("m", nil)
	if !errors.Is(err, shared.ErrRequestNil) {
		t.Fatalf("err = %v, want %v", err, shared.ErrRequestNil)
	}
}

// TestBuildParams_UnsupportedPart pins that a payload this endpoint cannot
// send is rejected by name, including when text on the same part would
// otherwise have carried the request out without it.
func TestBuildParams_UnsupportedPart(t *testing.T) {
	for _, tt := range []struct {
		name    string
		part    *genai.Part
		wantErr string
	}{
		{
			name: "media resolution beside inline data",
			part: &genai.Part{
				InlineData:      &genai.Blob{MIMEType: "image/png", Data: []byte{1}},
				MediaResolution: &genai.PartMediaResolution{Level: genai.PartMediaResolutionLevelMediaResolutionHigh},
			},
			wantErr: "unsupported content part: MediaResolution",
		},
		{
			name: "video metadata beside file data",
			part: &genai.Part{
				FileData:      &genai.FileData{MIMEType: "video/mp4", FileURI: "https://example.com/v.mp4"},
				VideoMetadata: &genai.VideoMetadata{},
			},
			wantErr: "unsupported content part: VideoMetadata",
		},
		{
			name:    "empty part",
			part:    &genai.Part{},
			wantErr: "unsupported content part: carries nothing to send",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			_, err := buildParams("m", userReq(tt.part))
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("err = %v, want one containing %q", err, tt.wantErr)
			}
		})
	}
}

// TestBuildParams_PartFieldsReadIndependently pins that a call on a part
// also carrying text or the thought marker is still sent, rather than lost to
// whichever field matched first.
func TestBuildParams_PartFieldsReadIndependently(t *testing.T) {
	call := &genai.FunctionCall{ID: "call_1", Name: "get_weather", Args: map[string]any{"city": "Lisbon"}}
	result := &genai.Content{Role: "user", Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
		ID: "call_1", Name: "get_weather", Response: map[string]any{"c": -7},
	}}}}
	for _, tt := range []struct {
		name        string
		part        *genai.Part
		wantContent any
	}{
		{name: "text and call", part: &genai.Part{Text: "let me check", FunctionCall: call}, wantContent: "let me check"},
		{name: "thought text and call", part: &genai.Part{Text: "scratch", Thought: true, FunctionCall: call}, wantContent: nil},
		{name: "signed call", part: &genai.Part{FunctionCall: call, ThoughtSignature: []byte("sig")}, wantContent: nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			msgs := wireMessages(t, requestWire(t, &model.LLMRequest{Contents: []*genai.Content{
				{Role: "model", Parts: []*genai.Part{tt.part}},
				result,
			}}))
			if len(msgs) != 2 {
				t.Fatalf("messages = %d, want the assistant turn and its tool result", len(msgs))
			}
			if got := msgs[0]["content"]; got != tt.wantContent {
				t.Errorf("content = %#v, want %#v", got, tt.wantContent)
			}
			calls, _ := msgs[0]["tool_calls"].([]any)
			if len(calls) != 1 {
				t.Fatalf("tool_calls = %#v, want the call", msgs[0]["tool_calls"])
			}
			if id := calls[0].(map[string]any)["id"]; id != "call_1" {
				t.Errorf("tool call id = %v, want call_1", id)
			}
			if msgs[1]["tool_call_id"] != "call_1" {
				t.Errorf("tool result = %#v, want it paired with call_1", msgs[1])
			}
		})
	}
}

// TestBuildParams_SignatureOnlyPartDropped covers the part a Gemini
// thinking model leaves in shared history holding nothing but its signature,
// which Chat Completions has no field for.
func TestBuildParams_SignatureOnlyPartDropped(t *testing.T) {
	for _, tt := range []struct {
		name  string
		parts []*genai.Part
		want  []string
	}{
		{name: "after text", parts: []*genai.Part{{Text: "sunny"}, {ThoughtSignature: []byte("sig")}}, want: []string{"user", "assistant"}},
		{name: "marked as a thought", parts: []*genai.Part{{Thought: true, ThoughtSignature: []byte("sig")}}, want: []string{"user"}},
		{name: "alone", parts: []*genai.Part{{ThoughtSignature: []byte("sig")}}, want: []string{"user"}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			msgs := wireMessages(t, requestWire(t, &model.LLMRequest{Contents: []*genai.Content{
				{Role: "user", Parts: []*genai.Part{{Text: "weather?"}}},
				{Role: "model", Parts: tt.parts},
			}}))
			var roles []string
			for _, msg := range msgs {
				roles = append(roles, msg["role"].(string))
			}
			if !slices.Equal(roles, tt.want) {
				t.Errorf("roles = %v, want %v", roles, tt.want)
			}
		})
	}
}

// TestBuildParams_CallOutsideModelTurnRejected pins that a call only an
// assistant message could carry fails by name, rather than going missing and
// leaving its result to point at a call the request never declared.
func TestBuildParams_CallOutsideModelTurnRejected(t *testing.T) {
	for _, role := range []string{"user", "system", "developer"} {
		t.Run(role, func(t *testing.T) {
			_, err := buildParams("m", &model.LLMRequest{Contents: []*genai.Content{
				{Role: role, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "call_1", Name: "get_weather"}}}},
			}})
			if err == nil || !strings.Contains(err.Error(), "function call in a "+role+" turn") {
				t.Fatalf("err = %v, want one naming the misplaced call", err)
			}
		})
	}
}

// TestApplyGenerationConfig_EndpointOnlyFields covers the three settings
// Chat Completions honors that the Responses path rejects outright.
func TestApplyGenerationConfig_EndpointOnlyFields(t *testing.T) {
	wire := requestWire(t, &model.LLMRequest{
		Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
		Config: &genai.GenerateContentConfig{
			StopSequences:    []string{"STOP", "END"},
			Seed:             new(int32(42)),
			FrequencyPenalty: new(float32(0.5)),
			PresencePenalty:  new(float32(-0.25)),
		},
	})
	stop, ok := wire["stop"].([]any)
	if !ok || len(stop) != 2 || stop[0] != "STOP" {
		t.Errorf("stop = %#v, want the two sequences", wire["stop"])
	}
	if wire["seed"] != float64(42) {
		t.Errorf("seed = %v, want 42", wire["seed"])
	}
	if got := wire["frequency_penalty"].(float64); math.Abs(got-0.5) > 1e-6 {
		t.Errorf("frequency_penalty = %v, want 0.5", got)
	}
	if got := wire["presence_penalty"].(float64); math.Abs(got+0.25) > 1e-6 {
		t.Errorf("presence_penalty = %v, want -0.25", got)
	}
}

func TestApplyGenerationConfig_TranslatedFields(t *testing.T) {
	wire := requestWire(t, &model.LLMRequest{
		Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
		Config: &genai.GenerateContentConfig{
			Temperature:      new(float32(0.3)),
			TopP:             new(float32(0.9)),
			MaxOutputTokens:  256,
			ResponseLogprobs: true,
			Logprobs:         new(int32(3)),
			ServiceTier:      genai.ServiceTierFlex,
		},
	})
	// float32 config widened to float64 on the wire, so compare with tolerance.
	if got := wire["temperature"].(float64); math.Abs(got-0.3) > 1e-6 {
		t.Errorf("temperature = %v, want 0.3", got)
	}
	if got := wire["top_p"].(float64); math.Abs(got-0.9) > 1e-6 {
		t.Errorf("top_p = %v, want 0.9", got)
	}
	// The cap is max_completion_tokens here, not the Responses name.
	if wire["max_completion_tokens"] != float64(256) {
		t.Errorf("max_completion_tokens = %v, want 256", wire["max_completion_tokens"])
	}
	if _, ok := wire["max_output_tokens"]; ok {
		t.Error("max_output_tokens sent; that is the Responses field")
	}
	if wire["logprobs"] != true || wire["top_logprobs"] != float64(3) {
		t.Errorf("logprobs = %v, top_logprobs = %v", wire["logprobs"], wire["top_logprobs"])
	}
	if wire["service_tier"] != "flex" {
		t.Errorf("service_tier = %v, want flex", wire["service_tier"])
	}
}

// AutomaticContinuation has no effect on Chat Completions, which never pauses
// a generation with CONTINUATION, so a config shared with a Gemini model that
// sets it must be accepted.
func TestApplyGenerationConfig_AcceptsAutomaticContinuation(t *testing.T) {
	for _, on := range []bool{false, true} {
		t.Run(fmt.Sprint(on), func(t *testing.T) {
			_, err := buildParams("m", &model.LLMRequest{
				Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
				Config:   &genai.GenerateContentConfig{AutomaticContinuation: new(on)},
			})
			if err != nil {
				t.Errorf("buildParams() error = %v, want nil", err)
			}
		})
	}
}

func TestApplyGenerationConfig_RejectedFields(t *testing.T) {
	tests := []struct {
		name string
		cfg  *genai.GenerateContentConfig
		want error
	}{
		{name: "topK", cfg: &genai.GenerateContentConfig{TopK: new(float32(5))}, want: shared.ErrTopKNotSupported},
		{name: "candidate count", cfg: &genai.GenerateContentConfig{CandidateCount: 2}, want: shared.ErrMultipleCandidatesNotSupported},
		{name: "labels", cfg: &genai.GenerateContentConfig{Labels: map[string]string{"a": "b"}}, want: shared.ErrLabelsNotSupported},
		{name: "safety settings", cfg: &genai.GenerateContentConfig{SafetySettings: []*genai.SafetySetting{{}}}, want: shared.ErrSafetySettingsNotSupported},
		{name: "mime type", cfg: &genai.GenerateContentConfig{ResponseMIMEType: "text/csv"}, want: shared.ErrUnsupportedMIMEType},
		{name: "routing config", cfg: &genai.GenerateContentConfig{RoutingConfig: &genai.GenerationConfigRoutingConfig{}}, want: shared.ErrUnsupportedConfigField},
		{name: "model selection config", cfg: &genai.GenerateContentConfig{ModelSelectionConfig: &genai.ModelSelectionConfig{}}, want: shared.ErrUnsupportedConfigField},
		{name: "cached content", cfg: &genai.GenerateContentConfig{CachedContent: "c"}, want: shared.ErrUnsupportedConfigField},
		{name: "response modalities", cfg: &genai.GenerateContentConfig{ResponseModalities: []string{"AUDIO"}}, want: shared.ErrUnsupportedConfigField},
		{name: "media resolution", cfg: &genai.GenerateContentConfig{MediaResolution: genai.MediaResolutionLow}, want: shared.ErrUnsupportedConfigField},
		{name: "speech config", cfg: &genai.GenerateContentConfig{SpeechConfig: &genai.SpeechConfig{}}, want: shared.ErrUnsupportedConfigField},
		{name: "audio timestamp", cfg: &genai.GenerateContentConfig{AudioTimestamp: true}, want: shared.ErrUnsupportedConfigField},
		{name: "image config", cfg: &genai.GenerateContentConfig{ImageConfig: &genai.ImageConfig{}}, want: shared.ErrUnsupportedConfigField},
		{name: "enhanced civic answers", cfg: &genai.GenerateContentConfig{EnableEnhancedCivicAnswers: new(true)}, want: shared.ErrUnsupportedConfigField},
		{name: "model armor config", cfg: &genai.GenerateContentConfig{ModelArmorConfig: &genai.ModelArmorConfig{}}, want: shared.ErrUnsupportedConfigField},
		{name: "audio transcription config", cfg: &genai.GenerateContentConfig{AudioTranscriptionConfig: &genai.AudioTranscriptionConfig{}}, want: shared.ErrUnsupportedConfigField},
		{name: "continuation token", cfg: &genai.GenerateContentConfig{ContinuationToken: []byte("token")}, want: shared.ErrUnsupportedConfigField},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := buildParams("m", &model.LLMRequest{
				Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
				Config:   tt.cfg,
			})
			if !errors.Is(err, tt.want) {
				t.Fatalf("err = %v, want %v", err, tt.want)
			}
		})
	}
}

// TestApplyGenerationConfig_RefusesFieldsOutsideTheSupportedLists checks that a
// set field outside the supported lists is refused by name, whatever genai adds.
// Dropping a name from a list stands in for a field genai adds later. It swaps
// package variables, so it must not run in parallel with other tests.
func TestApplyGenerationConfig_RefusesFieldsOutsideTheSupportedLists(t *testing.T) {
	savedTop, savedHTTP, savedThinking := supportedConfigFields, shared.SupportedHTTPOptionFields, shared.SupportedThinkingConfigFields
	t.Cleanup(func() {
		supportedConfigFields, shared.SupportedHTTPOptionFields, shared.SupportedThinkingConfigFields = savedTop, savedHTTP, savedThinking
	})
	supportedConfigFields = slices.DeleteFunc(slices.Clone(savedTop), func(name string) bool { return name == "Temperature" })
	shared.SupportedHTTPOptionFields = nil
	shared.SupportedThinkingConfigFields = []string{"IncludeThoughts", "ThinkingBudget"}

	tests := []struct {
		field string
		cfg   *genai.GenerateContentConfig
	}{
		{"Temperature", &genai.GenerateContentConfig{Temperature: new(float32(0.5))}},
		{"HTTPOptions.Timeout", &genai.GenerateContentConfig{HTTPOptions: &genai.HTTPOptions{Timeout: new(time.Second)}}},
		{"ThinkingConfig.ThinkingLevel", &genai.GenerateContentConfig{
			ThinkingConfig: &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelLow},
		}},
	}
	for _, tt := range tests {
		t.Run(tt.field, func(t *testing.T) {
			_, err := buildParams("m", &model.LLMRequest{
				Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
				Config:   tt.cfg,
			})
			if want := shared.ErrUnsupportedConfigField.Error() + ": " + tt.field; !errors.Is(err, shared.ErrUnsupportedConfigField) || err.Error() != want {
				t.Errorf("err = %v, want %q", err, want)
			}
		})
	}
}

// TestApplyGenerationConfig_SeedAccepted is the counterpart of the rejected
// list: Seed is refused on Responses and must not be refused here.
func TestApplyGenerationConfig_SeedAccepted(t *testing.T) {
	_, err := buildParams("m", &model.LLMRequest{
		Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
		Config:   &genai.GenerateContentConfig{Seed: new(int32(7))},
	})
	if err != nil {
		t.Fatalf("buildParams() err = %v, want nil", err)
	}
}

func TestApplyGenerationConfig_ResponseFormat(t *testing.T) {
	t.Run("json object without a schema", func(t *testing.T) {
		wire := requestWire(t, &model.LLMRequest{
			Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
			Config:   &genai.GenerateContentConfig{ResponseMIMEType: "application/json"},
		})
		format, ok := wire["response_format"].(map[string]any)
		if !ok || format["type"] != "json_object" {
			t.Fatalf("response_format = %#v, want json_object", wire["response_format"])
		}
		if _, ok := wire["text"]; ok {
			t.Error("text field sent; that is the Responses slot")
		}
	})

	t.Run("json schema", func(t *testing.T) {
		wire := requestWire(t, &model.LLMRequest{
			Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
			Config: &genai.GenerateContentConfig{ResponseSchema: &genai.Schema{
				Title: "answer",
				Type:  genai.TypeObject,
				Properties: map[string]*genai.Schema{
					"city": {Type: genai.TypeString},
				},
			}},
		})
		format := wire["response_format"].(map[string]any)
		if format["type"] != "json_schema" {
			t.Fatalf("type = %v, want json_schema", format["type"])
		}
		schema := format["json_schema"].(map[string]any)
		if schema["name"] != "answer" || schema["strict"] != true {
			t.Errorf("json_schema = %#v, want name answer and strict true", schema)
		}
		body := schema["schema"].(map[string]any)
		if body["additionalProperties"] != false {
			t.Error("strict rewriting did not run on the schema")
		}
	})

	// OpenAI accepts only ^[a-zA-Z0-9_-]{1,64}$ in the name while genai puts no
	// constraint on Title, so an illegal title falls back to the default name
	// and the body keeps the title the caller wrote.
	t.Run("json schema title that is not a legal format name", func(t *testing.T) {
		wire := requestWire(t, &model.LLMRequest{
			Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
			Config: &genai.GenerateContentConfig{ResponseSchema: &genai.Schema{
				Title: "Weather Report",
				Type:  genai.TypeObject,
				Properties: map[string]*genai.Schema{
					"city": {Type: genai.TypeString},
				},
			}},
		})
		schema := wire["response_format"].(map[string]any)["json_schema"].(map[string]any)
		if schema["name"] != shared.DefaultResponseFormatName {
			t.Errorf("name = %v, want %v", schema["name"], shared.DefaultResponseFormatName)
		}
		body := schema["schema"].(map[string]any)
		if body["title"] != "Weather Report" {
			t.Errorf("schema title = %v, want the caller's title unchanged", body["title"])
		}
	})

	t.Run("response json schema", func(t *testing.T) {
		wire := requestWire(t, &model.LLMRequest{
			Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
			Config: &genai.GenerateContentConfig{ResponseJsonSchema: map[string]any{
				"type":       "object",
				"properties": map[string]any{"city": map[string]any{"type": "string"}},
			}},
		})
		format := wire["response_format"].(map[string]any)
		schema := format["json_schema"].(map[string]any)
		if schema["name"] != "adk_response" || schema["strict"] != true {
			t.Errorf("json_schema = %#v, want the default name and strict true", schema)
		}
		body := schema["schema"].(map[string]any)
		props, _ := body["properties"].(map[string]any)
		if _, ok := props["city"]; !ok {
			t.Errorf("schema = %#v, want the caller's city property", body)
		}
		if body["additionalProperties"] != false {
			t.Error("strict rewriting did not run on the schema")
		}
	})

	t.Run("recursive root ref response json schema", func(t *testing.T) {
		wire := requestWire(t, &model.LLMRequest{
			Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
			Config: &genai.GenerateContentConfig{ResponseJsonSchema: map[string]any{
				"$ref": "#/$defs/Node",
				"$defs": map[string]any{
					"Node": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"name": map[string]any{"type": "string"},
							"next": map[string]any{"$ref": "#/$defs/Node"},
						},
					},
				},
			}},
		})
		format := wire["response_format"].(map[string]any)
		schema := format["json_schema"].(map[string]any)
		body := schema["schema"].(map[string]any)
		if body["type"] != "object" || body["additionalProperties"] != false {
			t.Errorf("root schema = %#v, want inlined strict object", body)
		}
		if _, hasDefs := body["$defs"]; !hasDefs {
			t.Errorf("root schema = %#v, want $defs preserved", body)
		}
	})
}

func TestApplyThinkingConfig(t *testing.T) {
	budget := func(n int32) *int32 { return &n }
	tests := []struct {
		name   string
		cfg    *genai.ThinkingConfig
		want   string
		absent bool
	}{
		{name: "level low", cfg: &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelLow}, want: "low"},
		{name: "budget zero means none", cfg: &genai.ThinkingConfig{ThinkingBudget: budget(0)}, want: "none"},
		{name: "positive budget means medium", cfg: &genai.ThinkingConfig{ThinkingBudget: budget(1024)}, want: "medium"},
		{name: "dynamic budget defers to the model", cfg: &genai.ThinkingConfig{ThinkingBudget: budget(-1)}, absent: true},
		// No reasoning summary exists on this endpoint, so asking for thoughts
		// is accepted and changes nothing rather than failing the call.
		{name: "include thoughts alone is ignored", cfg: &genai.ThinkingConfig{IncludeThoughts: true}, absent: true},
		// Non-reasoning models reject reasoning_effort, so nothing asked for
		// must mean nothing sent.
		{name: "no thinking config sends nothing", cfg: nil, absent: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			wire := requestWire(t, &model.LLMRequest{
				Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
				Config:   &genai.GenerateContentConfig{ThinkingConfig: tt.cfg},
			})
			got, present := wire["reasoning_effort"]
			if tt.absent {
				if present {
					t.Fatalf("reasoning_effort = %v, want it absent", got)
				}
				return
			}
			if got != tt.want {
				t.Errorf("reasoning_effort = %v, want %v", got, tt.want)
			}
			if _, ok := wire["reasoning"]; ok {
				t.Error("reasoning object sent; this endpoint takes a scalar")
			}
		})
	}
}

func TestApplyThinkingConfig_RejectsNonsenseBudget(t *testing.T) {
	_, err := buildParams("m", &model.LLMRequest{
		Contents: []*genai.Content{{Role: "user", Parts: []*genai.Part{{Text: "hi"}}}},
		Config:   &genai.GenerateContentConfig{ThinkingConfig: &genai.ThinkingConfig{ThinkingBudget: new(int32(-5))}},
	})
	if !errors.Is(err, shared.ErrUnsupportedConfigField) {
		t.Fatalf("err = %v, want %v", err, shared.ErrUnsupportedConfigField)
	}
}

// TestBuildParams_InterleavedTextAndCall covers the shape a streamed turn
// actually leaves in the session. The aggregator starts a new text part
// whenever the content kind changes, so speech either side of a tool call
// arrives as two parts in one content
// (internal/llminternal/stream_aggregator.go:109, :140).
//
// A Chat Completions assistant message has one content string and one
// tool_calls array, so the interleaving has to flatten. What must not happen is
// either half of the speech going missing.
func TestBuildParams_InterleavedTextAndCall(t *testing.T) {
	wire := requestWire(t, &model.LLMRequest{Contents: []*genai.Content{
		{Role: "model", Parts: []*genai.Part{
			{Text: "thinking about it", Thought: true},
			{Text: "let me check"},
			{FunctionCall: &genai.FunctionCall{ID: "call_1", Name: "get_weather"}},
			{Text: "it is hailing at -7"},
		}},
		{Role: "user", Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
			ID: "call_1", Name: "get_weather", Response: map[string]any{"c": -7},
		}}}},
	}})
	msgs := wireMessages(t, wire)
	if len(msgs) != 2 {
		t.Fatalf("messages = %d, want the assistant turn and its tool result", len(msgs))
	}

	// Both text parts survive, joined, with the thought left out.
	got, _ := msgs[0]["content"].(string)
	if got != "let me check\nit is hailing at -7" {
		t.Errorf("content = %q, want both text parts joined and the thought dropped", got)
	}
	if calls, ok := msgs[0]["tool_calls"].([]any); !ok || len(calls) != 1 {
		t.Errorf("tool_calls = %#v, want the one call alongside the text", msgs[0]["tool_calls"])
	}
	if msgs[1]["role"] != "tool" || msgs[1]["tool_call_id"] != "call_1" {
		t.Errorf("second message = %#v, want the paired tool result", msgs[1])
	}
}

// TestBuildParams_NullableSchemaOnTheWire checks the serialized request: a nullable field
// accepts null in tool parameters and response schemas, whether set as a genai
// schema or a JSON schema, and a nullable nested object is still made strict.
func TestBuildParams_NullableSchemaOnTheWire(t *testing.T) {
	genaiSchema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{"address": {
			Type:       genai.TypeObject,
			Nullable:   new(true),
			Properties: map[string]*genai.Schema{"city": {Type: genai.TypeString, Nullable: new(true)}},
		}},
	}
	jsonSchema := map[string]any{
		"type": "object",
		"properties": map[string]any{"address": map[string]any{
			"type":       "object",
			"nullable":   true,
			"properties": map[string]any{"city": map[string]any{"type": "string", "nullable": true}},
		}},
	}
	wantTool := map[string]any{
		"type": "object",
		"properties": map[string]any{"address": map[string]any{
			"type":       []any{"object", "null"},
			"properties": map[string]any{"city": map[string]any{"type": []any{"string", "null"}}},
		}},
	}
	wantResponse := map[string]any{
		"type":                 "object",
		"required":             []any{"address"},
		"additionalProperties": false,
		"properties": map[string]any{"address": map[string]any{
			"type":                 []any{"object", "null"},
			"required":             []any{"city"},
			"additionalProperties": false,
			"properties":           map[string]any{"city": map[string]any{"type": []any{"string", "null"}}},
		}},
	}
	for _, tc := range []struct {
		name string
		decl *genai.FunctionDeclaration
		cfg  *genai.GenerateContentConfig
	}{
		{
			name: "genai schema",
			decl: &genai.FunctionDeclaration{Name: "save", Parameters: genaiSchema},
			cfg:  &genai.GenerateContentConfig{ResponseSchema: genaiSchema},
		},
		{
			name: "json schema",
			decl: &genai.FunctionDeclaration{Name: "save", ParametersJsonSchema: jsonSchema},
			cfg:  &genai.GenerateContentConfig{ResponseJsonSchema: jsonSchema},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tc.cfg.Tools = []*genai.Tool{{FunctionDeclarations: []*genai.FunctionDeclaration{tc.decl}}}
			wire := requestWire(t, &model.LLMRequest{
				Contents: []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)},
				Config:   tc.cfg,
			})
			tool := wire["tools"].([]any)[0].(map[string]any)["function"].(map[string]any)
			if got := tool["parameters"]; !reflect.DeepEqual(got, wantTool) {
				t.Errorf("tool parameters = %v, want %v", got, wantTool)
			}
			format := wire["response_format"].(map[string]any)["json_schema"].(map[string]any)
			if got := format["schema"]; !reflect.DeepEqual(got, wantResponse) {
				t.Errorf("response schema = %v, want %v", got, wantResponse)
			}
		})
	}
}

// TestBuildParams_NullableRootRefOnTheWire checks that a response schema whose
// root is a $ref to a nullable definition is sent with an object root.
func TestBuildParams_NullableRootRefOnTheWire(t *testing.T) {
	req := &model.LLMRequest{
		Contents: []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)},
		Config: &genai.GenerateContentConfig{ResponseJsonSchema: map[string]any{
			"$ref":  "#/$defs/Root",
			"$defs": map[string]any{"Root": map[string]any{"type": "object", "nullable": true}},
		}},
	}
	format := requestWire(t, req)["response_format"].(map[string]any)["json_schema"].(map[string]any)
	schema := format["schema"].(map[string]any)
	if got := schema["type"]; got != "object" {
		t.Errorf("root type = %v, want object", got)
	}
}
