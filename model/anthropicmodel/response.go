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

package anthropicmodel

import (
	"bytes"
	"encoding/json"
	"fmt"

	"github.com/anthropics/anthropic-sdk-go"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/modelmetadata"
	"google.golang.org/adk/v2/model"
)

const (
	// StopReasonMetadataKey is the key in [model.LLMResponse.CustomMetadata] holding
	// the raw Claude stop_reason when it does not map 1:1 to a [genai.FinishReason]
	// (such as "pause_turn", "refusal", "model_context_window_exceeded", or unknown values).
	StopReasonMetadataKey = "anthropic_stop_reason"

	// CacheCreationInputTokensMetadataKey is the key in [model.LLMResponse.CustomMetadata]
	// holding the int64 count of prompt-cache creation tokens when > 0.
	CacheCreationInputTokensMetadataKey = modelmetadata.AnthropicCacheCreationInputTokens
)

// contentBlockTypeMetadataKey is the key in [genai.Part.PartMetadata] recording
// the Anthropic content block type a thought part was converted from. A
// `thinking` block with empty text and a `redacted_thinking` block otherwise
// produce identical parts — Thought set, no text, only a signature — so the
// request conversion reads this key to replay the part as the block type it
// came from. Parts without the key, built by callers or stored before it was
// recorded, keep the historical replay as `redacted_thinking`.
const contentBlockTypeMetadataKey = "anthropic_content_block_type"

func convertMessageToLLMResponse(msg *anthropic.Message, unwrapOutput bool) (*model.LLMResponse, error) {
	if msg == nil {
		return nil, fmt.Errorf("%w: received nil message from API", ErrAPIStatus)
	}

	truncatedByTokenLimit := msg.StopReason == anthropic.StopReasonMaxTokens ||
		msg.StopReason == anthropic.StopReasonModelContextWindowExceeded

	parts := make([]*genai.Part, 0, len(msg.Content))
	for i := range msg.Content {
		if truncatedByTokenLimit && msg.Content[i].Type == "tool_use" {
			// Do not emit a FunctionCall part from a turn cut off by the token limit,
			// as its arguments may be incomplete or empty.
			continue
		}
		part, ok, err := convertContentBlock(&msg.Content[i], unwrapOutput)
		if err != nil {
			return nil, err
		}
		if ok {
			parts = append(parts, part)
		}
	}

	finishReason, rawStopReason := mapStopReason(msg.StopReason)
	errorCode, errorMessage := emptyResponseError(msg.StopReason, finishReason, parts)
	usageMeta, cacheCreationTokens := extractUsageMetadata(msg.Usage)

	var customMeta map[string]any
	if rawStopReason != "" {
		customMeta = make(map[string]any)
		customMeta[StopReasonMetadataKey] = rawStopReason
	}
	if cacheCreationTokens > 0 {
		if customMeta == nil {
			customMeta = make(map[string]any)
		}
		customMeta[CacheCreationInputTokensMetadataKey] = cacheCreationTokens
	}

	return &model.LLMResponse{
		Content: &genai.Content{
			Role:  genai.RoleModel,
			Parts: parts,
		},
		UsageMetadata:  usageMeta,
		FinishReason:   finishReason,
		ErrorCode:      errorCode,
		ErrorMessage:   errorMessage,
		ModelVersion:   msg.Model,
		Partial:        false,
		TurnComplete:   true,
		CustomMetadata: customMeta,
	}, nil
}

// emptyResponseError returns the ErrorCode and ErrorMessage for a turn that
// stopped for a reason other than [genai.FinishReasonStop] without producing
// anything to act on, such as a refusal or a turn cut off by max_tokens before
// any output. Only non-thought text and function calls count as content, so a
// turn holding nothing but thinking is reported too. It returns empty strings
// when the turn has content or no stop reason, and for a stop reason that maps
// to [genai.FinishReasonStop].
//
// This matches adk-python's _empty_response_error in models/anthropic_llm.py,
// and model/gemini, which reports a candidate with no parts and a non-STOP
// finish reason the same way.
func emptyResponseError(stopReason anthropic.StopReason, finishReason genai.FinishReason, parts []*genai.Part) (code, message string) {
	if stopReason == "" || finishReason == genai.FinishReasonStop {
		return "", ""
	}
	for _, p := range parts {
		if !p.Thought && (p.Text != "" || p.FunctionCall != nil) {
			return "", ""
		}
	}
	return string(finishReason), fmt.Sprintf("Claude stopped with %s (stop_reason %q) and no content", finishReason, stopReason)
}

func convertContentBlock(block *anthropic.ContentBlockUnion, unwrapOutput bool) (*genai.Part, bool, error) {
	switch block.Type {
	case "thinking":
		part := &genai.Part{
			Thought: true,
			Text:    block.Thinking,
		}
		if block.Signature != "" {
			part.ThoughtSignature = []byte(block.Signature)
		}
		if block.Thinking == "" && block.Signature != "" {
			// With no text, this part is indistinguishable from one converted
			// from a redacted_thinking block; record where it came from so
			// the request conversion replays it as a thinking block.
			part.PartMetadata = map[string]any{contentBlockTypeMetadataKey: block.Type}
		}
		return part, true, nil

	case "redacted_thinking":
		return &genai.Part{
			Thought:          true,
			ThoughtSignature: []byte(block.Data),
		}, true, nil

	case "text":
		text := block.Text
		if unwrapOutput {
			text = unwrapOutputSchemaText(text)
		}
		return genai.NewPartFromText(text), true, nil

	case "tool_use":
		args := make(map[string]any)
		trimmed := bytes.TrimSpace(block.Input)
		if len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null")) {
			if err := json.Unmarshal(trimmed, &args); err != nil {
				return nil, false, fmt.Errorf("anthropicmodel: failed to decode tool_use input for %q", block.Name)
			}
		}
		return &genai.Part{
			FunctionCall: &genai.FunctionCall{
				ID:   block.ID,
				Name: block.Name,
				Args: args,
			},
		}, true, nil

	default:
		return nil, false, nil
	}
}

func unwrapOutputSchemaText(text string) string {
	var wrapper map[string]json.RawMessage
	if err := json.Unmarshal([]byte(text), &wrapper); err != nil {
		return text
	}
	raw, ok := wrapper[wrappedOutputSchemaKey]
	if !ok || len(wrapper) != 1 {
		return text
	}
	return string(bytes.TrimSpace(raw))
}

func mapStopReason(stopReason anthropic.StopReason) (genai.FinishReason, string) {
	switch stopReason {
	case "":
		return genai.FinishReasonUnspecified, ""
	case anthropic.StopReasonEndTurn, anthropic.StopReasonStopSequence, anthropic.StopReasonToolUse:
		return genai.FinishReasonStop, ""
	case anthropic.StopReasonMaxTokens:
		return genai.FinishReasonMaxTokens, ""
	case anthropic.StopReasonModelContextWindowExceeded:
		return genai.FinishReasonMaxTokens, string(stopReason)
	case anthropic.StopReasonRefusal:
		return genai.FinishReasonSafety, string(stopReason)
	case anthropic.StopReasonPauseTurn:
		return genai.FinishReasonStop, string(stopReason)
	default:
		return genai.FinishReasonOther, string(stopReason)
	}
}

func extractUsageMetadata(usage anthropic.Usage) (*genai.GenerateContentResponseUsageMetadata, int64) {
	inputTokens := max(usage.InputTokens, 0)
	cacheRead := max(usage.CacheReadInputTokens, 0)
	cacheCreate := max(usage.CacheCreationInputTokens, 0)
	outputTokens := max(usage.OutputTokens, 0)

	promptTotal := inputTokens + cacheRead + cacheCreate

	var thinkingTokens int64
	if usage.OutputTokensDetails.ThinkingTokens > 0 || usage.OutputTokensDetails.JSON.ThinkingTokens.Valid() {
		thinkingTokens = min(max(usage.OutputTokensDetails.ThinkingTokens, 0), outputTokens)
	}

	candidatesTokens := outputTokens - thinkingTokens

	return &genai.GenerateContentResponseUsageMetadata{
		PromptTokenCount:        int32(promptTotal),
		CandidatesTokenCount:    int32(candidatesTokens),
		TotalTokenCount:         int32(promptTotal + outputTokens),
		CachedContentTokenCount: int32(cacheRead),
		ThoughtsTokenCount:      int32(thinkingTokens),
	}, cacheCreate
}
