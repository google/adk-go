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

package tool_test

import (
	"iter"
	"reflect"
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

type metadataArgs struct{}

func newMetadataFunctionTool(t *testing.T, cfg functiontool.Config) tool.Tool {
	t.Helper()
	ft, err := functiontool.New(cfg, func(agent.Context, metadataArgs) (map[string]any, error) {
		return nil, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New() error = %v", err)
	}
	return ft
}

func newMetadataStreamingTool(t *testing.T, cfg functiontool.Config) tool.Tool {
	t.Helper()
	st, err := functiontool.NewStreaming(cfg, func(agent.Context, metadataArgs) iter.Seq2[string, error] {
		return func(func(string, error) bool) {}
	})
	if err != nil {
		t.Fatalf("functiontool.NewStreaming() error = %v", err)
	}
	return st
}

// noMetadataTool is a tool without a CustomMetadata method.
type noMetadataTool struct{}

func (noMetadataTool) Name() string        { return "plain" }
func (noMetadataTool) Description() string { return "A plain tool." }
func (noMetadataTool) IsLongRunning() bool { return false }

func TestCustomMetadata_ReturnsMetadata(t *testing.T) {
	m := map[string]any{"security": []any{}}
	tests := []struct {
		name string
		tool tool.Tool
		want map[string]any
	}{
		{
			name: "function tool",
			tool: newMetadataFunctionTool(t, functiontool.Config{Name: "f", CustomMetadata: m}),
			want: map[string]any{"security": []any{}},
		},
		{
			name: "streaming function tool",
			tool: newMetadataStreamingTool(t, functiontool.Config{Name: "f", CustomMetadata: m}),
			want: map[string]any{"security": []any{}},
		},
		{
			name: "function tool without metadata",
			tool: newMetadataFunctionTool(t, functiontool.Config{Name: "f"}),
			want: nil,
		},
		{
			name: "tool without the method",
			tool: noMetadataTool{},
			want: nil,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := tool.CustomMetadata(tc.tool)
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("tool.CustomMetadata() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestCustomMetadata_SharesConfigMap(t *testing.T) {
	tests := []struct {
		name    string
		newTool func(*testing.T, functiontool.Config) tool.Tool
	}{
		{name: "function tool", newTool: newMetadataFunctionTool},
		{name: "streaming function tool", newTool: newMetadataStreamingTool},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			m := map[string]any{"security": []any{}}
			ft := tc.newTool(t, functiontool.Config{Name: "f", CustomMetadata: m})
			m["owner"] = "caller"

			got := tool.CustomMetadata(ft)
			want := map[string]any{"security": []any{}, "owner": "caller"}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("tool.CustomMetadata() after changing the config map mismatch (-want +got):\n%s", diff)
			}
			if reflect.ValueOf(got).UnsafePointer() != reflect.ValueOf(m).UnsafePointer() {
				t.Error("tool.CustomMetadata() returned a copy of Config.CustomMetadata, want the map itself")
			}
		})
	}
}

func onlyTool(t *testing.T, ts tool.Toolset) tool.Tool {
	t.Helper()
	tools, err := ts.Tools(nil)
	if err != nil {
		t.Fatalf("Toolset.Tools() error = %v", err)
	}
	if len(tools) != 1 {
		t.Fatalf("Toolset.Tools() returned %d tools, want 1", len(tools))
	}
	return tools[0]
}

type singleToolset struct{ t tool.Tool }

func (s singleToolset) Name() string { return "single" }
func (s singleToolset) Tools(agent.ReadonlyContext) ([]tool.Tool, error) {
	return []tool.Tool{s.t}, nil
}

func TestCustomMetadata_ForwardedByWrappers(t *testing.T) {
	m := map[string]any{"security": []any{map[string]any{"oauth2": []any{"r"}}}}
	cfg := functiontool.Config{Name: "f", CustomMetadata: m}
	tests := []struct {
		name    string
		toolset tool.Toolset
	}{
		{
			name:    "confirmation over a function tool",
			toolset: tool.WithConfirmation(singleToolset{t: newMetadataFunctionTool(t, cfg)}, true, nil),
		},
		{
			name:    "confirmation over a streaming function tool",
			toolset: tool.WithConfirmation(singleToolset{t: newMetadataStreamingTool(t, cfg)}, true, nil),
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := tool.CustomMetadata(onlyTool(t, tc.toolset))
			want := map[string]any{"security": []any{map[string]any{"oauth2": []any{"r"}}}}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("tool.CustomMetadata() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
