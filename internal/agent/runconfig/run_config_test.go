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

package runconfig

import (
	"context"
	"errors"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
)

func TestWithLiveRequestQueueAndForNewLiveSession(t *testing.T) {
	var nilRC *RunConfig
	if got := nilRC.WithLiveRequestQueue(nil); got != nil {
		t.Fatalf("(*RunConfig)(nil).WithLiveRequestQueue(nil) = %+v, want nil", got)
	}
	nilRC.PushUnreadLiveRequest(agent.LiveRequest{Close: true})
	if _, ok := nilRC.PopUnreadLiveRequest(); ok {
		t.Fatalf("(*RunConfig)(nil).PopUnreadLiveRequest() = true, want false")
	}
	nilSessionCfg := &agent.LiveRunConfig{SaveLiveBlob: true}
	if got := nilRC.ForNewLiveSession(nilSessionCfg); got == nil || got.StreamingMode != StreamingModeBidi || got.Live != nilSessionCfg {
		t.Fatalf("(*RunConfig)(nil).ForNewLiveSession(...) = %+v, want Bidi RunConfig carrying live", got)
	}

	q1 := agent.NewLiveRequestQueue()
	q2 := agent.NewLiveRequestQueue()

	direct := nilRC.WithLiveRequestQueue(q1)
	if direct == nil || direct.StreamingMode != StreamingModeBidi || direct.LiveRequestQueue != q1 {
		t.Fatalf("nilRC.WithLiveRequestQueue(q1) = %+v, want Bidi RunConfig with q1", direct)
	}
	if clearedDirect := direct.WithLiveRequestQueue(nil); clearedDirect != nil {
		t.Errorf("direct.WithLiveRequestQueue(nil) = %+v, want nil when no other config is set", clearedDirect)
	}

	liveCfg := &agent.LiveRunConfig{SaveLiveBlob: true}
	root := &RunConfig{
		StreamingMode:           StreamingModeBidi,
		Live:                    liveCfg,
		LiveRequestQueue:        q1,
		RunnerQueueLocked:       true,
		RunnerManagedLive:       true,
		OnLiveRequestRead:       func(*agent.LiveRequest) error { return nil },
		OnLiveRequestSend:       func(agent.LiveRequest) error { return nil },
		WaitLiveTransferPersist: func(context.Context, string) bool { return true },
		MaxLLMCalls:             2,
	}

	sameQueueChild := root.WithLiveRequestQueue(q1)
	otherQueueChild := root.WithLiveRequestQueue(q2)
	transferChild := root.ForNewLiveSession(&agent.LiveRunConfig{})

	root.PushUnreadLiveRequest(agent.LiveRequest{Content: genai.NewContentFromText("shared", genai.RoleUser)})
	if _, ok := otherQueueChild.PopUnreadLiveRequest(); ok {
		t.Errorf("otherQueueChild shared unread buffer across distinct queues")
	}
	if got, ok := sameQueueChild.PopUnreadLiveRequest(); !ok || got.Content.Parts[0].Text != "shared" {
		t.Errorf("sameQueueChild.PopUnreadLiveRequest() = (%+v, %v), want shared", got, ok)
	}

	root.PushUnreadLiveRequest(agent.LiveRequest{Content: genai.NewContentFromText("handoff", genai.RoleUser)})
	if got, ok := transferChild.PopUnreadLiveRequest(); !ok || got.Content.Parts[0].Text != "handoff" {
		t.Errorf("transferChild.PopUnreadLiveRequest() = (%+v, %v), want handoff", got, ok)
	}

	// Shared llmCalls budget across root and derived RunConfigs.
	if err := root.IncrementAndEnforceLLMCallsLimit(); err != nil {
		t.Fatalf("call 1 error = %v", err)
	}
	if err := sameQueueChild.IncrementAndEnforceLLMCallsLimit(); err != nil {
		t.Fatalf("call 2 error = %v", err)
	}
	if err := transferChild.IncrementAndEnforceLLMCallsLimit(); !errors.Is(err, agent.ErrLLMCallsLimitExceeded) {
		t.Errorf("call 3 error = %v, want ErrLLMCallsLimitExceeded", err)
	}
}
