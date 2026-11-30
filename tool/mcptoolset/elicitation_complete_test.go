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

package mcptoolset_test

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/tool/mcptoolset"
)

func TestElicitationCompleteHandler(t *testing.T) {
	const elicitationID = "elicitation-1"
	entered := make(chan struct{})
	completed := make(chan string, 1)
	server := mcp.NewServer(&mcp.Implementation{Name: "test_server", Version: "v1.0.0"}, nil)
	server.AddTool(&mcp.Tool{Name: "login", InputSchema: json.RawMessage(`{"type":"object"}`)},
		func(ctx context.Context, request *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			notified := make(chan error, 1)
			go func() {
				select {
				case <-entered:
					notified <- request.Session.NotifyElicitationComplete(ctx, &mcp.ElicitationCompleteParams{ElicitationID: elicitationID})
				case <-ctx.Done():
					notified <- ctx.Err()
				}
			}()
			result, err := request.Session.Elicit(ctx, &mcp.ElicitParams{
				Mode: "url", Message: "log in", URL: "https://idp.example.com/login", ElicitationID: elicitationID,
			})
			if err != nil {
				return nil, err
			}
			if err := <-notified; err != nil {
				return nil, err
			}
			return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: result.Action}}}, nil
		})
	httpServer := httptest.NewServer(mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return server }, nil))
	t.Cleanup(httpServer.Close)

	toolset, err := mcptoolset.New(mcptoolset.Config{
		Endpoint: httpServer.URL,
		ElicitationHandler: func(ctx context.Context, request *mcp.ElicitRequest) (*mcp.ElicitResult, error) {
			close(entered)
			timeoutContext, cancel := context.WithTimeout(ctx, 10*time.Second)
			defer cancel()
			select {
			case identifier := <-completed:
				if identifier != request.Params.ElicitationID {
					t.Error("completion identifier does not match elicitation")
					return &mcp.ElicitResult{Action: "cancel"}, nil
				}
				return &mcp.ElicitResult{Action: "accept"}, nil
			case <-timeoutContext.Done():
				return nil, timeoutContext.Err()
			}
		},
		ElicitationCompleteHandler: func(_ context.Context, request *mcp.ElicitationCompleteNotificationRequest) {
			completed <- request.Params.ElicitationID
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = toolset.(io.Closer).Close() })

	invocation := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	tools, err := toolset.Tools(icontext.NewReadonlyContext(invocation))
	if err != nil {
		t.Fatal(err)
	}
	result, err := tools[0].(toolinternal.FunctionTool).Run(agent.NewToolContext(invocation, "", nil, nil), map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	if result["output"] != "accept" {
		t.Fatal("tool did not receive accepted elicitation result")
	}
}

func TestElicitationFormOverHTTP(t *testing.T) {
	server := mcp.NewServer(&mcp.Implementation{Name: "test_server", Version: "v1.0.0"}, nil)
	server.AddTool(&mcp.Tool{Name: "form", InputSchema: json.RawMessage(`{"type":"object"}`)},
		func(ctx context.Context, request *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
			capabilities := request.Session.InitializeParams().Capabilities
			if capabilities.Elicitation == nil || capabilities.Elicitation.Form == nil || capabilities.Elicitation.URL == nil {
				t.Error("client must advertise form and URL elicitation")
			}
			if capabilities.RootsV2 == nil || !capabilities.RootsV2.ListChanged {
				t.Error("client must retain roots list-change capability")
			}
			result, err := request.Session.Elicit(ctx, &mcp.ElicitParams{
				Mode: "form", Message: "choose a name",
				RequestedSchema: json.RawMessage(`{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}`),
			})
			if err != nil {
				return nil, err
			}
			return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: result.Action}}}, nil
		})
	httpServer := httptest.NewServer(mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return server }, nil))
	t.Cleanup(httpServer.Close)
	toolset, err := mcptoolset.New(mcptoolset.Config{
		Endpoint: httpServer.URL,
		ElicitationHandler: func(_ context.Context, request *mcp.ElicitRequest) (*mcp.ElicitResult, error) {
			if request.Params.Mode != "form" || request.Params.RequestedSchema == nil {
				t.Error("handler must receive form schema")
			}
			return &mcp.ElicitResult{Action: "accept", Content: map[string]any{"name": "Alice"}}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = toolset.(io.Closer).Close() })
	invocation := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	tools, err := toolset.Tools(icontext.NewReadonlyContext(invocation))
	if err != nil {
		t.Fatal(err)
	}
	result, err := tools[0].(toolinternal.FunctionTool).Run(agent.NewToolContext(invocation, "", nil, nil), map[string]any{})
	if err != nil {
		t.Fatal(err)
	}
	if result["output"] != "accept" {
		t.Fatal("tool did not receive accepted form result")
	}
}
