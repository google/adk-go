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

// Package tokenusage works out the tokens one model call spent, the way the
// client inference metrics report them, and accumulates them across calls.
package tokenusage

import (
	"slices"
	"sync"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/modelmetadata"
	"google.golang.org/adk/v2/model"
)

// Usage is what one model call spent, split the way the client inference
// metrics report it.
type Usage struct {
	Input      int64 // includes tool-use prompt tokens
	Output     int64 // includes reasoning tokens
	CacheRead  int64
	CacheWrite int64
	Reasoning  int64
	ToolInput  int64

	// Per-modality breakdowns of Input, Output and CacheRead, if the model
	// gives them.
	InputDetails     []*genai.ModalityTokenCount
	OutputDetails    []*genai.ModalityTokenCount
	CacheReadDetails []*genai.ModalityTokenCount
}

// Total returns Input plus Output rather than the model-reported total so it
// always agrees with the two directions.
func (u Usage) Total() int64 {
	return u.Input + u.Output
}

// Reported reports whether this usage carries any input or output tokens.
// Because genai.GenerateContentResponseUsageMetadata uses plain int32 fields,
// explicit zeros are indistinguishable from omitted counts.
func (u Usage) Reported() bool {
	return u.Input != 0 || u.Output != 0
}

// Add folds another call's scalar token counts into u. Per-modality details
// describe a single call and are left unchanged.
func (u *Usage) Add(other Usage) {
	u.Input += other.Input
	u.Output += other.Output
	u.CacheRead += other.CacheRead
	u.CacheWrite += other.CacheWrite
	u.Reasoning += other.Reasoning
	u.ToolInput += other.ToolInput
}

// Accumulator sums reported token usage across concurrent calls in one scope.
// The zero value is ready to use and safe for concurrent use.
type Accumulator struct {
	mu     sync.Mutex
	totals Usage
}

// Add folds u into the running totals when u reports input or output tokens.
func (a *Accumulator) Add(u Usage) {
	if !u.Reported() {
		return
	}
	a.mu.Lock()
	a.totals.Add(u)
	a.mu.Unlock()
}

// Snapshot returns the accumulated token totals and reports whether any call
// reported usage.
func (a *Accumulator) Snapshot() (Usage, bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.totals, a.totals.Reported()
}

func fromMetadata(u *genai.GenerateContentResponseUsageMetadata) Usage {
	return Usage{
		Input:            int64(u.PromptTokenCount) + int64(u.ToolUsePromptTokenCount),
		Output:           int64(u.CandidatesTokenCount) + int64(u.ThoughtsTokenCount),
		CacheRead:        int64(u.CachedContentTokenCount),
		Reasoning:        int64(u.ThoughtsTokenCount),
		ToolInput:        int64(u.ToolUsePromptTokenCount),
		InputDetails:     slices.Concat(u.PromptTokensDetails, u.ToolUsePromptTokensDetails),
		OutputDetails:    u.CandidatesTokensDetails,
		CacheReadDetails: u.CacheTokensDetails,
	}
}

// FromResponses returns what one model call spent: its newest usage
// report, as each report covers the whole call so far. It returns the zero
// value when no response reports usage, or when the newest report counts
// neither input nor output tokens.
func FromResponses(responses []*model.LLMResponse) Usage {
	for _, r := range slices.Backward(responses) {
		if r.UsageMetadata == nil {
			continue
		}
		if u := fromMetadata(r.UsageMetadata); u.Reported() {
			u.CacheWrite, _ = r.CustomMetadata[modelmetadata.AnthropicCacheCreationInputTokens].(int64)
			return u
		}
		return Usage{}
	}
	return Usage{}
}
