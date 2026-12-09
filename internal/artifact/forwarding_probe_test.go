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

package artifact_test

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	artifactinternal "google.golang.org/adk/v2/internal/artifact"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/session"
)

type delayedArtifactService struct {
	artifact.Service
	active atomic.Int32
	peak   atomic.Int32
}

func (s *delayedArtifactService) Save(ctx context.Context, req *artifact.SaveRequest) (*artifact.SaveResponse, error) {
	active := s.active.Add(1)
	defer s.active.Add(-1)
	for peak := s.peak.Load(); active > peak; peak = s.peak.Load() {
		if s.peak.CompareAndSwap(peak, active) {
			break
		}
	}
	time.Sleep(25 * time.Millisecond)
	return s.Service.Save(ctx, req)
}

func TestForwardedSavesOverlap(t *testing.T) {
	backend := &delayedArtifactService{Service: artifact.InMemoryService()}
	ic := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Artifacts: &artifactinternal.Artifacts{
			Service: backend, AppName: "a", UserID: "u", SessionID: "s",
		},
	})
	actions := &session.EventActions{}
	parent := agent.NewToolContext(ic, "call", actions, nil).Artifacts()
	service := artifactinternal.NewForwardingService(parent)

	var wg sync.WaitGroup
	start := make(chan struct{})
	for n := range 8 {
		wg.Go(func() {
			<-start
			name := fmt.Sprintf("report-%d.txt", n)
			if _, err := service.Save(t.Context(), &artifact.SaveRequest{
				FileName: name, Part: genai.NewPartFromText("result"),
			}); err != nil {
				t.Errorf("save failed: %T", err)
			}
		})
	}
	begin := time.Now()
	close(start)
	wg.Wait()

	t.Logf("peak backend saves: %d; elapsed: %v", backend.peak.Load(), time.Since(begin))
	if got := len(actions.ArtifactDelta); got != 8 {
		t.Errorf("artifact delta has %d entries, want 8", got)
	}
	if got := backend.peak.Load(); got < 2 {
		t.Errorf("peak backend saves = %d, want at least 2", got)
	}
}
