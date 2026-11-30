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

package session_test

import (
	"errors"
	"testing"

	"google.golang.org/adk/v2/session"
)

func TestInMemoryService_Get_NegativeNumRecentEvents(t *testing.T) {
	ctx := t.Context()
	svc := session.InMemoryService()
	if _, err := svc.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "u1", SessionID: "s1"}); err != nil {
		t.Fatalf("Create() error = %v", err)
	}

	tests := []struct {
		name    string
		req     *session.GetRequest
		wantErr string
	}{
		{
			name:    "minus one",
			req:     &session.GetRequest{AppName: "app", UserID: "u1", SessionID: "s1", NumRecentEvents: -1},
			wantErr: "num_recent_events must not be negative, got -1",
		},
		{
			name:    "checked with exclude events",
			req:     &session.GetRequest{AppName: "app", UserID: "u1", SessionID: "s1", NumRecentEvents: -2, ExcludeEvents: true},
			wantErr: "num_recent_events must not be negative, got -2",
		},
		{
			// The count is checked before the lookup, so a missing session
			// reports the count, not ErrNotFound.
			name:    "checked before lookup",
			req:     &session.GetRequest{AppName: "app", UserID: "u1", SessionID: "nonexistent", NumRecentEvents: -1},
			wantErr: "num_recent_events must not be negative, got -1",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := svc.Get(ctx, tt.req)
			if err == nil {
				t.Fatalf("Get() = %v, want error %q", got, tt.wantErr)
			}
			if err.Error() != tt.wantErr {
				t.Errorf("Get() error = %q, want %q", err, tt.wantErr)
			}
			if errors.Is(err, session.ErrNotFound) {
				t.Errorf("Get() error = %v wraps %v, want a plain validation error", err, session.ErrNotFound)
			}
		})
	}
}
