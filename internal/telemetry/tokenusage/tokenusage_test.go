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

package tokenusage

import (
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/anthropicmodel"
)

func TestFromMetadata(t *testing.T) {
	text := func(n int32) []*genai.ModalityTokenCount {
		return []*genai.ModalityTokenCount{{Modality: genai.MediaModalityText, TokenCount: n}}
	}
	image := func(n int32) []*genai.ModalityTokenCount {
		return []*genai.ModalityTokenCount{{Modality: genai.MediaModalityImage, TokenCount: n}}
	}
	for _, tc := range []struct {
		name string
		in   genai.GenerateContentResponseUsageMetadata
		want Usage
	}{
		{"input all present", genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 10, ToolUsePromptTokenCount: 5}, Usage{Input: 15, ToolInput: 5}},
		{"input only prompt", genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 10}, Usage{Input: 10}},
		{"input only tool", genai.GenerateContentResponseUsageMetadata{ToolUsePromptTokenCount: 5}, Usage{Input: 5, ToolInput: 5}},
		{"output all present", genai.GenerateContentResponseUsageMetadata{CandidatesTokenCount: 20, ThoughtsTokenCount: 8}, Usage{Output: 28, Reasoning: 8}},
		{"output only candidates", genai.GenerateContentResponseUsageMetadata{CandidatesTokenCount: 20}, Usage{Output: 20}},
		{"output only thoughts", genai.GenerateContentResponseUsageMetadata{ThoughtsTokenCount: 8}, Usage{Output: 8, Reasoning: 8}},
		{"nothing", genai.GenerateContentResponseUsageMetadata{}, Usage{}},
		{
			"every count",
			genai.GenerateContentResponseUsageMetadata{PromptTokenCount: 100, ToolUsePromptTokenCount: 20, CandidatesTokenCount: 30, ThoughtsTokenCount: 15, CachedContentTokenCount: 60, TotalTokenCount: 9999},
			Usage{Input: 120, Output: 45, CacheRead: 60, Reasoning: 15, ToolInput: 20},
		},
		{
			// The input details cover both prompt and tool-use tokens.
			"details",
			genai.GenerateContentResponseUsageMetadata{
				PromptTokenCount: 20, PromptTokensDetails: text(20),
				ToolUsePromptTokenCount: 5, ToolUsePromptTokensDetails: image(5),
				CandidatesTokenCount: 30, CandidatesTokensDetails: text(30),
				CachedContentTokenCount: 8, CacheTokensDetails: text(8),
			},
			Usage{
				Input: 25, Output: 30, CacheRead: 8, ToolInput: 5,
				InputDetails:     append(text(20), image(5)...),
				OutputDetails:    text(30),
				CacheReadDetails: text(8),
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if diff := cmp.Diff(tc.want, fromMetadata(&tc.in)); diff != "" {
				t.Errorf("fromMetadata() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestFromResponses(t *testing.T) {
	usage := func(prompt, candidates int32) *genai.GenerateContentResponseUsageMetadata {
		return &genai.GenerateContentResponseUsageMetadata{PromptTokenCount: prompt, CandidatesTokenCount: candidates}
	}
	for _, tc := range []struct {
		name      string
		responses []*model.LLMResponse
		want      Usage
	}{
		{
			"keeps usage a trailing response omits",
			[]*model.LLMResponse{{UsageMetadata: usage(10, 4)}, {Partial: true}},
			Usage{Input: 10, Output: 4},
		},
		{
			"takes the newest report",
			[]*model.LLMResponse{{UsageMetadata: usage(10, 1)}, {UsageMetadata: usage(10, 4)}},
			Usage{Input: 10, Output: 4},
		},
		{
			"cache writes reported with the newest report",
			[]*model.LLMResponse{
				{UsageMetadata: usage(10, 1), CustomMetadata: map[string]any{anthropicmodel.CacheCreationInputTokensMetadataKey: int64(5)}},
				{UsageMetadata: usage(10, 4), CustomMetadata: map[string]any{anthropicmodel.CacheCreationInputTokensMetadataKey: int64(6)}},
			},
			Usage{Input: 10, Output: 4, CacheWrite: 6},
		},
		{
			"cache writes of an older report",
			[]*model.LLMResponse{
				{UsageMetadata: usage(10, 1), CustomMetadata: map[string]any{anthropicmodel.CacheCreationInputTokensMetadataKey: int64(5)}},
				{UsageMetadata: usage(10, 4)},
			},
			Usage{Input: 10, Output: 4},
		},
		{"no responses", nil, Usage{}},
		{"no report", []*model.LLMResponse{{}}, Usage{}},
		{
			"report counting no tokens",
			[]*model.LLMResponse{{UsageMetadata: &genai.GenerateContentResponseUsageMetadata{TotalTokenCount: 7}}},
			Usage{},
		},
		{
			// The newest report decides, even when it counts nothing and an
			// older one did. Its other counts are dropped.
			"newest report counting no tokens",
			[]*model.LLMResponse{{UsageMetadata: usage(10, 4)}, {UsageMetadata: &genai.GenerateContentResponseUsageMetadata{CachedContentTokenCount: 3}}},
			Usage{},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if diff := cmp.Diff(tc.want, FromResponses(tc.responses)); diff != "" {
				t.Errorf("FromResponses() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestUsageReported(t *testing.T) {
	for _, tc := range []struct {
		name string
		in   Usage
		want bool
	}{
		{"zero value", Usage{}, false},
		{"input only", Usage{Input: 1}, true},
		{"output only", Usage{Output: 1}, true},
		{"cache and tool without input or output", Usage{CacheRead: 5, ToolInput: 3}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.in.Reported(); got != tc.want {
				t.Errorf("%+v.Reported() = %t, want %t", tc.in, got, tc.want)
			}
		})
	}
}

func TestUsageTotalAndAdd(t *testing.T) {
	var total Usage
	if got := total.Total(); got != 0 {
		t.Errorf("zero Usage.Total() = %d, want 0", got)
	}
	total.Add(Usage{
		Input:        120,
		Output:       45,
		CacheRead:    60,
		CacheWrite:   10,
		Reasoning:    15,
		ToolInput:    20,
		InputDetails: []*genai.ModalityTokenCount{{Modality: genai.MediaModalityText, TokenCount: 120}},
	})
	total.Add(Usage{
		Input:         80,
		Output:        25,
		CacheRead:     30,
		CacheWrite:    5,
		Reasoning:     7,
		ToolInput:     12,
		OutputDetails: []*genai.ModalityTokenCount{{Modality: genai.MediaModalityText, TokenCount: 25}},
	})
	want := Usage{
		Input:      200,
		Output:     70,
		CacheRead:  90,
		CacheWrite: 15,
		Reasoning:  22,
		ToolInput:  32,
	}
	if diff := cmp.Diff(want, total); diff != "" {
		t.Errorf("Add() mismatch (-want +got):\n%s", diff)
	}
	if got := total.Total(); got != 270 {
		t.Errorf("Total() = %d, want 270", got)
	}
}

func TestAccumulator(t *testing.T) {
	var acc Accumulator
	if got, ok := acc.Snapshot(); ok || !cmp.Equal(got, Usage{}) {
		t.Fatalf("empty Snapshot() = (%+v, %t), want (zero, false)", got, ok)
	}

	const workers = 4
	var wg sync.WaitGroup
	for range workers {
		wg.Go(func() {
			acc.Add(Usage{Input: 10, Output: 3, CacheRead: 2, Reasoning: 1, ToolInput: 1})
			acc.Add(Usage{CacheRead: 99, ToolInput: 99}) // unreported: ignored
		})
	}
	wg.Wait()

	got, ok := acc.Snapshot()
	if !ok {
		t.Fatal("Snapshot() reported = false, want true")
	}
	want := Usage{Input: 40, Output: 12, CacheRead: 8, Reasoning: 4, ToolInput: 4}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Snapshot() mismatch (-want +got):\n%s", diff)
	}

	var outOnly Accumulator
	outOnly.Add(Usage{Output: 15, Reasoning: 4})
	if got, ok := outOnly.Snapshot(); !ok || got.Output != 15 || got.Total() != 15 {
		t.Errorf("output-only Snapshot() = (%+v, %t), want (Output=15 Total=15, true)", got, ok)
	}
}
