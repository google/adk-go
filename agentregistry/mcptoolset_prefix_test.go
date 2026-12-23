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

package agentregistry

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/toolinternal"
)

func TestWithMCPToolNamePrefixOption(t *testing.T) {
	for _, tc := range []struct {
		name string
		opts []MCPToolsetOption
		want bool
	}{
		{name: "no option", want: false},
		{name: "true", opts: []MCPToolsetOption{WithMCPToolNamePrefix(true)}, want: true},
		{name: "false", opts: []MCPToolsetOption{WithMCPToolNamePrefix(false)}, want: false},
		{name: "false then true", opts: []MCPToolsetOption{WithMCPToolNamePrefix(false), WithMCPToolNamePrefix(true)}, want: true},
		{name: "true then false", opts: []MCPToolsetOption{WithMCPToolNamePrefix(true), WithMCPToolNamePrefix(false)}, want: false},
		{name: "other options leave it set", opts: []MCPToolsetOption{WithMCPToolNamePrefix(true), WithMCPHeaders(map[string]string{"X": "y"})}, want: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := applyMCPToolsetOptions(tc.opts).toolNamePrefix; got != tc.want {
				t.Errorf("toolNamePrefix = %t, want %t", got, tc.want)
			}
		})
	}
	t.Run("leaves earlier options set", func(t *testing.T) {
		hc := &http.Client{}
		ec := applyMCPToolsetOptions([]MCPToolsetOption{WithMCPHTTPClient(hc), WithMCPHeaders(map[string]string{"X": "y"}), WithMCPToolNamePrefix(true)})
		if ec.httpClient != hc || ec.headers["X"] != "y" || !ec.toolNamePrefix {
			t.Errorf("applyMCPToolsetOptions() = {httpClient set: %t, headers: %d, toolNamePrefix: %t}, want the client, 1 header and true",
				ec.httpClient == hc, len(ec.headers), ec.toolNamePrefix)
		}
	})
}

// TestMCPToolset_ToolNamePrefix pins the exposed tool names, which adk-python
// derives from the registry display name (test_agent_registry.py:763 asserts
// tool_name_prefix == "TestPrefix"). The server's own tool is "search".
func TestMCPToolset_ToolNamePrefix(t *testing.T) {
	const resourceName = "projects/p/locations/l/mcpServers/data"
	on := []MCPToolsetOption{WithMCPToolNamePrefix(true)}
	str := func(s string) *string { return &s }

	tests := []struct {
		name        string
		displayName *string // nil leaves displayName out of the record
		opts        []MCPToolsetOption
		want        string
		wantErr     bool
	}{
		{name: "display name", displayName: str("Data MCP"), opts: on, want: "Data_MCP_search"},
		{name: "empty display name falls back to the resource name", displayName: str(""), opts: on, want: "projects_p_locations_l_mcpServers_data_search"},
		{name: "absent display name falls back to the resource name", opts: on, want: "projects_p_locations_l_mcpServers_data_search"},
		{name: "display name starting with a digit", displayName: str("9 lives"), opts: on, want: "_9_lives_search"},
		{name: "non-ASCII letter", displayName: str("Café"), opts: on, want: "Caf_search"},
		{name: "symbols only is an error", displayName: str("!!!"), opts: on, wantErr: true},
		{name: "CJK only is an error", displayName: str("数据"), opts: on, wantErr: true},
		{name: "spaces only is an error", displayName: str("   "), opts: on, wantErr: true},

		{name: "no option", displayName: str("Data MCP"), want: "search"},
		{name: "false", displayName: str("Data MCP"), opts: []MCPToolsetOption{WithMCPToolNamePrefix(false)}, want: "search"},
		{name: "false then true", displayName: str("Data MCP"), opts: []MCPToolsetOption{WithMCPToolNamePrefix(false), WithMCPToolNamePrefix(true)}, want: "Data_MCP_search"},
		{name: "true then false", displayName: str("Data MCP"), opts: []MCPToolsetOption{WithMCPToolNamePrefix(true), WithMCPToolNamePrefix(false)}, want: "search"},
		{name: "off with an empty display name", displayName: str(""), want: "search"},
		{name: "off with symbols only", displayName: str("!!!"), want: "search"},
		{name: "off with CJK only", displayName: str("数据"), want: "search"},
		{name: "off with spaces only", displayName: str("   "), want: "search"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			mcpServer := mcp.NewServer(&mcp.Implementation{Name: "data_mcp", Version: "v1.0.0"}, nil)
			mcp.AddTool(mcpServer, &mcp.Tool{Name: "search", Description: "searches data"},
				func(context.Context, *mcp.CallToolRequest, struct{}) (*mcp.CallToolResult, struct{}, error) {
					return &mcp.CallToolResult{}, struct{}{}, nil
				})
			mcpSrv := httptest.NewServer(mcp.NewStreamableHTTPHandler(
				func(*http.Request) *mcp.Server { return mcpServer }, nil))
			defer mcpSrv.Close()

			// A raw record, so that an empty displayName and an absent one
			// both reach the client as the registry would send them.
			rec := map[string]any{
				"interfaces": []map[string]string{{"url": mcpSrv.URL, "protocolBinding": bindingJSONRPC}},
			}
			if tc.displayName != nil {
				rec["displayName"] = *tc.displayName
			}
			regSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if err := json.NewEncoder(w).Encode(rec); err != nil {
					t.Errorf("encoding registry record: %v", err)
				}
			}))
			defer regSrv.Close()

			ts, err := newTestClient(regSrv).MCPToolset(t.Context(), resourceName, tc.opts...)
			if tc.wantErr {
				if err == nil {
					t.Fatal("MCPToolset() error = nil, want an error for a name that cleans to nothing")
				}
				if !strings.Contains(err.Error(), resourceName) || !strings.Contains(err.Error(), "tool name prefix") {
					t.Errorf("MCPToolset() error does not name the resource %q and the tool name prefix", resourceName)
				}
				if tc.displayName != nil && *tc.displayName != "" && strings.Contains(err.Error(), *tc.displayName) {
					t.Error("MCPToolset() error contains the display name")
				}
				return
			}
			if err != nil {
				t.Fatalf("MCPToolset() error = %v", err)
			}
			defer func() {
				if err := ts.(io.Closer).Close(); err != nil {
					t.Errorf("Close() error = %v", err)
				}
			}()

			tools, err := ts.Tools(readonlyContext(t))
			if err != nil {
				t.Fatalf("Tools() error = %v", err)
			}
			var names []string
			for _, tl := range tools {
				names = append(names, tl.Name())
			}
			if want := []string{tc.want}; !slices.Equal(names, want) {
				t.Errorf("tool names = %v, want %v", names, want)
			}
		})
	}
}

// TestMCPToolset_ToolNamePrefixCallsServerName is an end-to-end call through a
// prefixed tool: the model sees "Data_MCP_get_data", and the MCP server
// receives a tools/call for its own name, "get_data".
func TestMCPToolset_ToolNamePrefixCallsServerName(t *testing.T) {
	var (
		mu    sync.Mutex
		calls []string
	)
	server := mcp.NewServer(&mcp.Implementation{Name: "data_mcp", Version: "v1.0.0"}, nil)
	mcp.AddTool(server, &mcp.Tool{Name: mcpToolName, Description: "returns data"},
		func(_ context.Context, req *mcp.CallToolRequest, _ struct{}) (*mcp.CallToolResult, struct{}, error) {
			mu.Lock()
			calls = append(calls, req.Params.Name)
			mu.Unlock()
			return &mcp.CallToolResult{}, struct{}{}, nil
		})
	mcpSrv := httptest.NewServer(mcp.NewStreamableHTTPHandler(
		func(*http.Request) *mcp.Server { return server }, nil))
	t.Cleanup(mcpSrv.Close)
	c := &Client{requester: recordRequester{rec: mcpRecord(mcpSrv.URL)}}

	ts, err := c.MCPToolset(t.Context(), mcpServerName, WithMCPToolNamePrefix(true))
	if err != nil {
		t.Fatalf("MCPToolset() error = %v", err)
	}
	defer func() {
		if err := ts.(io.Closer).Close(); err != nil {
			t.Errorf("Close() error = %v", err)
		}
	}()

	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	tools, err := ts.Tools(icontext.NewReadonlyContext(invCtx))
	if err != nil {
		t.Fatalf("Tools() error = %v", err)
	}
	if len(tools) != 1 || tools[0].Name() != "Data_MCP_"+mcpToolName {
		t.Fatalf("Tools() = %v, want one tool named Data_MCP_%s", tools, mcpToolName)
	}
	if decl := tools[0].(toolinternal.FunctionTool).Declaration(); decl.Name != tools[0].Name() {
		t.Errorf("Declaration().Name = %q, want %q", decl.Name, tools[0].Name())
	}
	if _, err := tools[0].(toolinternal.FunctionTool).Run(agent.NewToolContext(invCtx, "", nil, nil), map[string]any{}); err != nil {
		t.Fatalf("Run() error = %v", err)
	}

	mu.Lock()
	defer mu.Unlock()
	if want := []string{mcpToolName}; !slices.Equal(calls, want) {
		t.Errorf("the MCP server received calls for %v, want %v", calls, want)
	}
}
