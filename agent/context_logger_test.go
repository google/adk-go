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

package agent

import (
	"log/slog"
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/internal/adklog"
	"google.golang.org/adk/v2/internal/adklog/adklogtest"
)

// TestContextWrappersLogThroughInvocationLogger pins that the callback and tool
// context wrappers report an unsupported method to the logger the invocation
// carries, rather than to a process-wide sink.
func TestContextWrappersLogThroughInvocationLogger(t *testing.T) {
	for _, tc := range []struct {
		name    string
		call    func(ic InvocationContext)
		wantMsg string
		method  string
	}{
		{
			name:    "callback context",
			call:    func(ic InvocationContext) { NewCallbackContext(ic, nil).Actions() },
			wantMsg: "method is not supported on a callback context",
			method:  "Actions",
		},
		{
			name:    "tool context",
			call:    func(ic InvocationContext) { NewToolContext(ic, "call-1", nil, nil).RunID() },
			wantMsg: "method is not supported on a tool context",
			method:  "RunID",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			logger, rec := adklogtest.New()
			ic := &invocationContext{Context: adklog.NewContext(t.Context(), logger)}

			tc.call(ic)

			want := []adklogtest.Record{{
				Level:   slog.LevelWarn,
				Message: tc.wantMsg,
				Attrs:   map[string]any{"method": tc.method},
			}}
			if diff := cmp.Diff(want, rec.Records()); diff != "" {
				t.Errorf("log records mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
