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

package testutil_test

import (
	"io"
	"net/http"
	"testing"

	"google.golang.org/adk/v2/internal/testutil"
)

func TestHandlerTransport(t *testing.T) {
	for _, tc := range []struct {
		name  string
		serve http.HandlerFunc
		want  string
	}{
		{name: "no request body", serve: func(w http.ResponseWriter, r *http.Request) { _, _ = io.Copy(w, r.Body) }},
		{name: "text", serve: func(w http.ResponseWriter, _ *http.Request) { _, _ = io.WriteString(w, "seven") }, want: "seven"},
		{name: "nothing written", serve: func(http.ResponseWriter, *http.Request) {}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			client := &http.Client{Transport: testutil.HandlerTransport{Handler: tc.serve}}
			resp, err := client.Get("https://agent.example.test/rpc")
			if err != nil {
				t.Fatalf("Get() error = %v", err)
			}
			defer func() { _ = resp.Body.Close() }()
			got, err := io.ReadAll(resp.Body)
			if err != nil {
				t.Fatalf("reading the body: %v", err)
			}
			if resp.StatusCode != http.StatusOK || string(got) != tc.want {
				t.Errorf("Get() = %d %q, want 200 %q", resp.StatusCode, got, tc.want)
			}
		})
	}
}
