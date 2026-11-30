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

	"google.golang.org/adk/v2/session"
)

// List sends the filter userId="" for user "" when FilterEmptyUserID is set,
// and no filter for an empty UserID without it.
func TestVertexAIService_List_FilterEmptyUserID(t *testing.T) {
	for _, tc := range []struct {
		name       string
		req        session.ListRequest
		wantFilter string
	}{
		{"every user", session.ListRequest{AppName: "123"}, ""},
		{"user empty", session.ListRequest{AppName: "123", FilterEmptyUserID: true}, `userId=""`},
		{"user u1", session.ListRequest{AppName: "123", UserID: "u1", FilterEmptyUserID: true}, `userId="u1"`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, fake := newFakeService(t)
			if _, err := s.List(t.Context(), &tc.req); err != nil {
				t.Fatalf("List error = %v", err)
			}
			got := fake.listFilter.Load()
			if got == nil {
				t.Fatal("List sent no ListSessions RPC")
			}
			if *got != tc.wantFilter {
				t.Errorf("ListSessions filter = %q, want %q", *got, tc.wantFilter)
			}
		})
	}
}
