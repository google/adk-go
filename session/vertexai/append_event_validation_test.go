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
	"testing"
	"time"

	"google.golang.org/adk/v2/session"
)

type foreignSession struct {
	id      string
	appName string
	userID  string
}

func (s *foreignSession) ID() string                { return s.id }
func (s *foreignSession) AppName() string           { return s.appName }
func (s *foreignSession) UserID() string            { return s.userID }
func (s *foreignSession) State() session.State      { return nil }
func (s *foreignSession) Events() session.Events    { return nil }
func (s *foreignSession) LastUpdateTime() time.Time { return time.Time{} }

var _ session.Session = (*foreignSession)(nil)

func TestAppendEvent_ValidationBeforeRPC(t *testing.T) {
	t.Parallel()

	t.Run("nil session returns error without panic or RPC", func(t *testing.T) {
		t.Parallel()
		s, fake := newFakeService(t)
		err := s.AppendEvent(t.Context(), nil, &session.Event{ID: "e1", Author: "user"})
		if err == nil {
			t.Fatal("AppendEvent(nil session) error = nil, want error")
		}
		if got := fake.appends.Load(); got != 0 {
			t.Errorf("AppendEvent RPCs = %d, want 0", got)
		}
	})

	t.Run("foreign session returns error without calling AppendEvent RPC", func(t *testing.T) {
		t.Parallel()
		s, fake := newFakeService(t)
		foreign := &foreignSession{id: "owned", appName: "123", userID: "user1"}
		err := s.AppendEvent(t.Context(), foreign, &session.Event{ID: "e1", Author: "user"})
		if err == nil {
			t.Fatal("AppendEvent(foreign session) error = nil, want error")
		}
		if got := fake.appends.Load(); got != 0 {
			t.Errorf("AppendEvent RPCs = %d, want 0 (must validate session type before remote RPC)", got)
		}
	})

	t.Run("nil event returns error without calling AppendEvent RPC", func(t *testing.T) {
		t.Parallel()
		s, fake := newFakeService(t)
		sess := &localSession{appName: "123", userID: "user1", sessionID: "owned", state: map[string]any{}}
		err := s.AppendEvent(t.Context(), sess, nil)
		if err == nil {
			t.Fatal("AppendEvent(nil event) error = nil, want error")
		}
		if got := fake.appends.Load(); got != 0 {
			t.Errorf("AppendEvent RPCs = %d, want 0", got)
		}
	})
}
