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
	"time"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
)

type fakeNilStateLLMAgent struct {
	agent.Agent
	state *State
}

func (a *fakeNilStateLLMAgent) internal() *State { return a.state }

type fakeModel struct{}

func (fakeModel) Name() string                     { return "fake" }
func (fakeModel) Capabilities() model.Capabilities { return model.Capabilities{} }
func (fakeModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(func(*model.LLMResponse, error) bool) {}
}

func TestNewDefaultCompactionSummarizerGuards(t *testing.T) {
	t.Parallel()

	var typedNil *fakeNilStateLLMAgent
	cases := []struct {
		name     string
		llmAgent Agent
		m        model.LLM
		wantErr  bool
	}{
		{name: "nil_agent", llmAgent: nil, m: fakeModel{}, wantErr: true},
		{name: "typed_nil_agent", llmAgent: typedNil, m: fakeModel{}, wantErr: true},
		{name: "nil_state_agent", llmAgent: &fakeNilStateLLMAgent{state: nil}, m: fakeModel{}, wantErr: true},
		{name: "nil_model", llmAgent: &fakeNilStateLLMAgent{state: &State{}}, m: nil, wantErr: true},
		{name: "valid", llmAgent: &fakeNilStateLLMAgent{state: &State{}}, m: fakeModel{}, wantErr: false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sum, err := NewDefaultCompactionSummarizer(tc.llmAgent, tc.m, 5*time.Second)
			if tc.wantErr {
				if err == nil {
					t.Errorf("NewDefaultCompactionSummarizer() = (%v, nil), want error", sum)
				}
				return
			}
			if err != nil || sum == nil {
				t.Errorf("NewDefaultCompactionSummarizer() = (%v, %v), want (non-nil, nil)", sum, err)
			}
		})
	}
}
