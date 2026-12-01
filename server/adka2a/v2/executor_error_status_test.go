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
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// TestExecute_ErrorEventStatusTextDefault checks that only an empty error
// message gives the default failed status text; any other message, blank ones
// included, is the text as it is.
func TestExecute_ErrorEventStatusTextDefault(t *testing.T) {
	tests := []struct {
		name      string
		resp      model.LLMResponse
		wantTexts []string
	}{
		{
			name:      "code without message",
			resp:      model.LLMResponse{ErrorCode: "E"},
			wantTexts: []string{"An error occurred during processing"},
		},
		{
			name:      "whitespace-only message",
			resp:      model.LLMResponse{ErrorMessage: " \n"},
			wantTexts: []string{" \n"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			run := newScriptedRun(&session.Event{LLMResponse: tc.resp})
			executor := NewExecutor(ExecutorConfig{RunnerProvider: run.provider()})

			res := collect(requestADKExtension(t.Context()), executor, newHookRequest())

			final := lastStatus(t, res.events)
			if final.Status.State != a2a.TaskStateFailed {
				t.Fatalf("final state = %s, want %s", final.Status.State, a2a.TaskStateFailed)
			}
			if diff := cmp.Diff(tc.wantTexts, statusTexts(final)); diff != "" {
				t.Errorf("failed texts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
