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

package functiontool_test

import (
	"iter"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// TestFunctionTool_ResponseScheduling checks that tools built with New and
// NewStreaming answer tool.ResponseScheduler with Config.ResponseScheduling,
// and with "" when it is unset.
func TestFunctionTool_ResponseScheduling(t *testing.T) {
	newTool := func(s genai.FunctionResponseScheduling) tool.Tool {
		tl, err := functiontool.New(functiontool.Config{Name: "t", ResponseScheduling: s},
			func(agent.Context, struct{}) (string, error) { return "", nil })
		if err != nil {
			t.Fatal(err)
		}
		return tl
	}
	newStreaming := func(s genai.FunctionResponseScheduling) tool.Tool {
		tl, err := functiontool.NewStreaming(functiontool.Config{Name: "s", ResponseScheduling: s},
			func(agent.Context, struct{}) iter.Seq2[string, error] { return func(func(string, error) bool) {} })
		if err != nil {
			t.Fatal(err)
		}
		return tl
	}
	tests := []struct {
		name string
		tool tool.Tool
		want genai.FunctionResponseScheduling
	}{
		{name: "New with WHEN_IDLE", tool: newTool(genai.FunctionResponseSchedulingWhenIdle), want: genai.FunctionResponseSchedulingWhenIdle},
		{name: "New unset", tool: newTool(""), want: ""},
		{name: "NewStreaming with SILENT", tool: newStreaming(genai.FunctionResponseSchedulingSilent), want: genai.FunctionResponseSchedulingSilent},
		{name: "NewStreaming unset", tool: newStreaming(""), want: ""},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s, ok := tc.tool.(tool.ResponseScheduler)
			if !ok {
				t.Fatalf("%T does not implement tool.ResponseScheduler", tc.tool)
			}
			if got := s.ResponseScheduling(); got != tc.want {
				t.Errorf("ResponseScheduling() = %q, want %q", got, tc.want)
			}
		})
	}
}
