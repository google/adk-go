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

package vertexai

import (
	"errors"
	"fmt"
	"testing"

	"google.golang.org/adk/v2/session"
)

// A negative NumRecentEvents fails before any RPC, with ExcludeEvents too.
func TestVertexAIService_Get_NegativeNumRecentEvents(t *testing.T) {
	for _, exclude := range []bool{false, true} {
		t.Run(fmt.Sprintf("negative NumRecentEvents, ExcludeEvents %t", exclude), func(t *testing.T) {
			s, fake := newFakeService(t)
			_, err := s.Get(t.Context(), &session.GetRequest{
				AppName: "123", UserID: "user1", SessionID: "owned",
				NumRecentEvents: -1, ExcludeEvents: exclude,
			})
			const want = "num_recent_events must not be negative, got -1"
			if err == nil || err.Error() != want {
				t.Errorf("Get with ExcludeEvents %t: error = %v, want %q", exclude, err, want)
			}
			if errors.Is(err, session.ErrNotFound) {
				t.Errorf("Get with ExcludeEvents %t: error is session.ErrNotFound, want a plain error", exclude)
			}
			if got := fake.gets.Load() + fake.listEvents.Load(); got != 0 {
				t.Errorf("Get with ExcludeEvents %t: sent %d RPCs, want 0", exclude, got)
			}
		})
	}
}
