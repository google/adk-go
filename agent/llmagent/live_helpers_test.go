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

package llmagent_test

import (
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

type wireMessage struct {
	RealtimeInput *struct {
		MediaChunks []struct {
			Data []byte `json:"data"`
		} `json:"mediaChunks"`
		Audio *struct {
			Data []byte `json:"data"`
		} `json:"audio"`
	} `json:"realtimeInput"`
	ClientContent *struct {
		Turns []*genai.Content `json:"turns"`
	} `json:"clientContent"`
	ToolResponse *struct {
		FunctionResponses []*genai.FunctionResponse `json:"functionResponses"`
	} `json:"toolResponse"`
}

func newLiveAgent(t *testing.T, cfg llmagent.Config) agent.Agent {
	t.Helper()
	a, err := llmagent.New(cfg)
	if err != nil {
		t.Fatalf("llmagent.New(%q): %v", cfg.Name, err)
	}
	return a
}

func seedHistoryEvent(t *testing.T, author string, content *genai.Content) *session.Event {
	t.Helper()
	ev := session.NewEvent(t.Context(), "inv-seed")
	ev.Author = author
	ev.LLMResponse = model.LLMResponse{Content: content}
	return ev
}
