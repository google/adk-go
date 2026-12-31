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

package llminternal_test

import (
	"encoding/json"
	"slices"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/llminternal"
)

func TestStreamedArgumentCarry(t *testing.T) {
	const lead = `{"text":"Checking.","thoughtSignature":"c2ln"}`
	const first = `{"functionCall":{"name":"weather","id":"a","args":{"city":"Paris"}}}`
	const start = `{"functionCall":{"name":"weather","id":"a","willContinue":true}}`
	const signed = `{"thoughtSignature":"b3du","functionCall":{"name":"weather","id":"a","willContinue":true}}`
	const mid = `{"functionCall":{"partialArgs":[{"jsonPath":"$.city","stringValue":"Paris"}],"willContinue":true}}`
	const end = `{"functionCall":{"willContinue":false}}`
	const next = `{"functionCall":{"name":"time","id":"b","args":{"city":"Paris"}}}`
	for _, tc := range []struct {
		name  string
		parts []string
		want  []string
	}{
		{"complete", []string{lead, first, next}, []string{"sig", ""}},
		{"split", []string{lead, start, mid, end, next}, []string{"sig", ""}},
		{"one", []string{lead, start, mid, end}, []string{"sig"}},
		{"direct", []string{signed, mid, end, next}, []string{"own", ""}},
		// The carried signature is consumed by the first call even when that
		// call has one of its own, so it cannot reach the second call.
		{"signed_text_then_direct", []string{lead, signed, mid, end, next}, []string{"own", ""}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			agg := llminternal.NewStreamingResponseAggregator()
			for _, raw := range tc.parts {
				var p genai.Part
				if err := json.Unmarshal([]byte(raw), &p); err != nil {
					t.Fatal(err)
				}
				chunk := &genai.GenerateContentResponse{Candidates: []*genai.Candidate{{Content: &genai.Content{Role: "model", Parts: []*genai.Part{&p}}}}}
				for _, err := range agg.ProcessResponse(t.Context(), chunk) {
					if err != nil {
						t.Fatal(err)
					}
				}
			}
			last := agg.Close()
			if last == nil || last.Content == nil {
				t.Fatal("no aggregate")
			}
			var calls []string
			for _, p := range last.Content.Parts {
				if fc := p.FunctionCall; fc != nil {
					if fc.Args["city"] != "Paris" {
						t.Fatalf("args=%v", fc.Args)
					}
					t.Logf("tool=%s id=%s city=%v marker=%q", fc.Name, fc.ID, fc.Args["city"], p.ThoughtSignature)
					calls = append(calls, string(p.ThoughtSignature))
				}
			}
			if !slices.Equal(calls, tc.want) {
				t.Errorf("call signatures = %q, want %q", calls, tc.want)
			}
		})
	}
}
