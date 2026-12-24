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

package controllers_test

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/server/adkrest/controllers"
)

type stubAppsLoader struct {
	agents []string
}

func (s stubAppsLoader) ListAgents() []string                  { return s.agents }
func (s stubAppsLoader) LoadAgent(string) (agent.Agent, error) { return nil, nil }
func (s stubAppsLoader) RootAgent() agent.Agent                { return nil }

func TestListAppsHandler(t *testing.T) {
	tests := []struct {
		name       string
		loader     agent.Loader
		wantStatus int
		wantBody   string
	}{
		{
			name:       "nil agentLoader returns 503",
			loader:     nil,
			wantStatus: http.StatusServiceUnavailable,
			wantBody:   "no agent loader configured",
		},
		{
			name:       "nil ListAgents slice encodes as JSON empty array",
			loader:     stubAppsLoader{agents: nil},
			wantStatus: http.StatusOK,
			wantBody:   "[]",
		},
		{
			name:       "non-empty ListAgents encodes as JSON array",
			loader:     stubAppsLoader{agents: []string{"app_a", "app_b"}},
			wantStatus: http.StatusOK,
			wantBody:   `["app_a","app_b"]`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctrl := controllers.NewAppsAPIController(tc.loader)
			req := httptest.NewRequest(http.MethodGet, "/list-apps", nil)
			rr := httptest.NewRecorder()

			ctrl.ListAppsHandler(rr, req)

			if rr.Code != tc.wantStatus {
				t.Errorf("ListAppsHandler() status = %d, want %d (body %q)", rr.Code, tc.wantStatus, rr.Body.String())
			}
			if got := strings.TrimSpace(rr.Body.String()); got != tc.wantBody {
				t.Errorf("ListAppsHandler() body = %q, want %q", got, tc.wantBody)
			}
		})
	}
}
