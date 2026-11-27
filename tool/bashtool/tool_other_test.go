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

//go:build !unix

package bashtool_test

import (
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/tool/bashtool"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

func TestRun_NonUnixReturnsPosixOnlyErrorAfterConfirmation(t *testing.T) {
	tests := []struct {
		name         string
		confirmation *toolconfirmation.ToolConfirmation
		want         map[string]any
	}{
		{
			name: "not confirmed yet",
			want: map[string]any{"error": "This tool call requires confirmation, please approve or reject."},
		},
		{
			name:         "rejected",
			confirmation: &toolconfirmation.ToolConfirmation{Confirmed: false},
			want:         map[string]any{"error": "This tool call is rejected."},
		},
		{
			name:         "approved",
			confirmation: &toolconfirmation.ToolConfirmation{Confirmed: true},
			want:         map[string]any{"error": "ExecuteBashTool is only supported on POSIX systems."},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tl := mustNew(t, bashtool.Config{})

			got := runCmd(t, tl, newCtx(t, tc.confirmation), "echo hi")

			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("Run() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
