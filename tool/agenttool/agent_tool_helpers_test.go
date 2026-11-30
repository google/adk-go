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

package agenttool_test

import (
	"context"
	"errors"
	"iter"
	"sync"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
)

// scriptedTurnModel answers each call with the next of its turns and fails
// once it runs out.
type scriptedTurnModel struct {
	mu    sync.Mutex
	turns []*genai.Content
}

func (m *scriptedTurnModel) Name() string { return "scripted-turn-model" }

func (m *scriptedTurnModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *scriptedTurnModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		m.mu.Lock()
		if len(m.turns) == 0 {
			m.mu.Unlock()
			yield(nil, errors.New("scriptedTurnModel: out of turns"))
			return
		}
		turn := m.turns[0]
		m.turns = m.turns[1:]
		m.mu.Unlock()
		yield(&model.LLMResponse{Content: turn, FinishReason: genai.FinishReasonStop}, nil)
	}
}

// callTurn is a model turn that calls the tool name with args under id.
func callTurn(id, name string, args map[string]any) *genai.Content {
	return &genai.Content{
		Role:  genai.RoleModel,
		Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: id, Name: name, Args: args}}},
	}
}

// streamingTurnModel emits Partial chunks followed by the combined text when
// stream is true, and only the combined final response when stream is false.
type streamingTurnModel struct {
	chunks []string
	final  string
}

func (m *streamingTurnModel) Name() string { return "streaming-turn-model" }

func (m *streamingTurnModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *streamingTurnModel) GenerateContent(_ context.Context, _ *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		if stream {
			for _, chunk := range m.chunks {
				if !yield(&model.LLMResponse{
					Content: genai.NewContentFromText(chunk, genai.RoleModel),
					Partial: true,
				}, nil) {
					return
				}
			}
		}
		yield(&model.LLMResponse{
			Content:      genai.NewContentFromText(m.final, genai.RoleModel),
			Partial:      false,
			TurnComplete: true,
			FinishReason: genai.FinishReasonStop,
		}, nil)
	}
}
