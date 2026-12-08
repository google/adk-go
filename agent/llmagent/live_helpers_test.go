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
	"context"
	"encoding/json"
	"fmt"
	"iter"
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

func (m wireMessage) realtimeData() (string, bool) {
	if m.RealtimeInput == nil {
		return "", false
	}
	if m.RealtimeInput.Audio != nil {
		return string(m.RealtimeInput.Audio.Data), true
	}
	if len(m.RealtimeInput.MediaChunks) > 0 {
		return string(m.RealtimeInput.MediaChunks[0].Data), true
	}
	return "", false
}

func now() func([]wireMessage) bool { return func([]wireMessage) bool { return true } }

func afterRealtime(n int) func([]wireMessage) bool {
	return func(received []wireMessage) bool { return len(realtimeData(received)) >= n }
}

func afterContentText(text string) func([]wireMessage) bool {
	return func(received []wireMessage) bool {
		for _, c := range clientContents(received) {
			for _, turn := range c {
				for _, p := range turn.Parts {
					if p != nil && p.Text == text {
						return true
					}
				}
			}
		}
		return false
	}
}

func realtimeData(received []wireMessage) []string {
	var out []string
	for _, m := range received {
		if d, ok := m.realtimeData(); ok {
			out = append(out, d)
		}
	}
	return out
}

func clientContents(received []wireMessage) [][]*genai.Content {
	var out [][]*genai.Content
	for _, m := range received {
		if m.ClientContent != nil {
			out = append(out, m.ClientContent.Turns)
		}
	}
	return out
}

func toolCall(id, name, args string) string {
	return fmt.Sprintf(`{"toolCall":{"functionCalls":[{"id":%q,"name":%q,"args":%s}]}}`, id, name, args)
}

func blobRequest(data string) agent.LiveRequest {
	return agent.LiveRequest{RealtimeInput: &genai.Blob{Data: []byte(data), MIMEType: "audio/pcm"}}
}

func newLiveAgent(t *testing.T, cfg llmagent.Config) agent.Agent {
	t.Helper()
	a, err := llmagent.New(cfg)
	if err != nil {
		t.Fatalf("llmagent.New(%q): %v", cfg.Name, err)
	}
	return a
}

type liveModel struct{ client *genai.Client }

func (*liveModel) Name() string { return "live-model" }

func (*liveModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (*liveModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(func(*model.LLMResponse, error) bool) {}
}

func (m *liveModel) Client() *genai.Client { return m.client }

func seedHistoryEvent(t *testing.T, author string, content *genai.Content) *session.Event {
	t.Helper()
	ev := session.NewEvent(t.Context(), "inv-seed")
	ev.Author = author
	ev.LLMResponse = model.LLMResponse{Content: content}
	return ev
}

func functionResponseIDs(events []*session.Event, name string) []string {
	var ids []string
	for _, ev := range events {
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p != nil && p.FunctionResponse != nil && p.FunctionResponse.Name == name {
				ids = append(ids, p.FunctionResponse.ID)
			}
		}
	}
	return ids
}

func jsonString(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

func liveText(text string, turnComplete bool) string {
	content := `{"modelTurn":{"parts":[{"text":` + jsonString(text) + `}],"role":"model"}`
	if turnComplete {
		content += `,"turnComplete":true`
	}
	return `{"serverContent":` + content + `}}`
}

func hasEventWithText(events []*session.Event, text string) bool {
	for _, ev := range events {
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p != nil && p.Text == text {
				return true
			}
		}
	}
	return false
}
