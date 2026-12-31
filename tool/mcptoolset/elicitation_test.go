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
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/auth"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/tool/mcptoolset"
)

func TestHTTPElicitation(t *testing.T) {
	for _, mode := range []string{"", "form", "url"} {
		for _, action := range []string{"accept", "decline", "cancel"} {
			t.Run(mode+"/"+action, func(t *testing.T) {
				ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
				defer cancel()
				server := mcp.NewServer(&mcp.Implementation{Name: "elicitation_test", Version: "1"}, nil)
				server.AddTool(&mcp.Tool{Name: "ask", InputSchema: json.RawMessage(`{"type":"object"}`)},
					func(ctx context.Context, request *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
						capabilities := request.Session.InitializeParams().Capabilities
						if capabilities.Elicitation == nil || capabilities.Elicitation.Form == nil || capabilities.Elicitation.URL == nil {
							t.Error("client must advertise form and URL elicitation")
						}
						if capabilities.RootsV2 == nil || !capabilities.RootsV2.ListChanged {
							t.Error("client must preserve roots/listChanged")
						}
						params := &mcp.ElicitParams{Mode: mode, Message: "Please respond"}
						if mode == "url" {
							params.URL = "https://example.com/consent"
							params.ElicitationID = "consent-1"
						} else {
							params.RequestedSchema = json.RawMessage(`{"type":"object","properties":{"name":{"type":"string"}},"required":["name"]}`)
						}
						result, err := request.Session.Elicit(ctx, params)
						if err != nil {
							return nil, err
						}
						if mode != "url" && action == "accept" && result.Content["name"] != "Test User" {
							t.Error("form response was not delivered")
						}
						return &mcp.CallToolResult{Content: []mcp.Content{&mcp.TextContent{Text: result.Action}}}, nil
					})
				httpServer := httptest.NewServer(mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return server }, nil))
				t.Cleanup(httpServer.Close)
				toolset, err := mcptoolset.New(mcptoolset.Config{
					Endpoint: httpServer.URL,
					ElicitationHandler: func(_ context.Context, request *mcp.ElicitRequest) (*mcp.ElicitResult, error) {
						if mode == "url" && (request.Params.Mode != "url" || request.Params.ElicitationID != "consent-1") {
							t.Error("URL elicitation parameters were not delivered")
						}
						result := &mcp.ElicitResult{Action: action}
						if mode != "url" && action == "accept" {
							result.Content = map[string]any{"name": "Test User"}
						}
						return result, nil
					},
				})
				if err != nil {
					t.Fatal(err)
				}
				t.Cleanup(func() { _ = toolset.(io.Closer).Close() })
				invocationContext := icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{})
				tools, err := toolset.Tools(icontext.NewReadonlyContext(invocationContext))
				if err != nil {
					t.Fatal(err)
				}
				result, err := tools[0].(toolinternal.FunctionTool).Run(agent.NewToolContext(invocationContext, "", nil, nil), map[string]any{})
				if err != nil {
					t.Fatal(err)
				}
				if result["output"] != action {
					t.Error("tool did not receive the selected action")
				}
			})
		}
	}
}

func TestCloseWaitsForMultiRoundTripElicitation(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		server := mcp.NewServer(&mcp.Implementation{Name: "elicitation_test", Version: "1"}, nil)
		server.AddTool(&mcp.Tool{Name: "ask", InputSchema: json.RawMessage(`{"type":"object"}`)},
			func(context.Context, *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
				return &mcp.CallToolResult{InputRequests: mcp.InputRequestMap{
					"consent": &mcp.ElicitParams{
						Mode: "url", Message: "Please respond", URL: "https://example.com/consent", ElicitationID: "consent-1",
					},
				}}, nil
			})
		clientTransport, serverTransport := mcp.NewInMemoryTransports()
		serverSession, err := server.Connect(t.Context(), serverTransport, nil)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = serverSession.Close() })
		entered := make(chan struct{})
		canceled := make(chan struct{})
		release := make(chan struct{})
		var releaseOnce sync.Once
		toolset, err := mcptoolset.New(mcptoolset.Config{
			Transport: clientTransport,
			ElicitationHandler: func(ctx context.Context, _ *mcp.ElicitRequest) (*mcp.ElicitResult, error) {
				close(entered)
				<-ctx.Done()
				close(canceled)
				<-release
				return nil, ctx.Err()
			},
		})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			releaseOnce.Do(func() { close(release) })
			_ = toolset.(io.Closer).Close()
		})
		invocationContext := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
		tools, err := toolset.Tools(icontext.NewReadonlyContext(invocationContext))
		if err != nil {
			t.Fatal(err)
		}
		callDone := make(chan error, 1)
		go func() {
			_, err := tools[0].(toolinternal.FunctionTool).Run(agent.NewToolContext(invocationContext, "", nil, nil), map[string]any{})
			callDone <- err
		}()
		<-entered
		closed := make(chan error, 1)
		go func() { closed <- toolset.(io.Closer).Close() }()
		<-canceled
		synctest.Wait()
		select {
		case err := <-closed:
			t.Fatalf("Close returned before the elicitation handler finished: %v", err)
		default:
		}
		releaseOnce.Do(func() { close(release) })
		if err := <-closed; err != nil {
			t.Errorf("Close() error = %v", err)
		}
		if err := <-callDone; !errors.Is(err, context.Canceled) {
			t.Errorf("tool call error = %v, want context.Canceled", err)
		}
	})
}

func TestCloseAfterCancelledURLElicitation(t *testing.T) {
	for _, authenticated := range []bool{false, true} {
		t.Run(map[bool]string{false: "shared", true: "authenticated"}[authenticated], func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			server := mcp.NewServer(&mcp.Implementation{Name: "elicitation_test", Version: "1"}, nil)
			server.AddTool(&mcp.Tool{Name: "login", InputSchema: json.RawMessage(`{"type":"object"}`)},
				func(ctx context.Context, request *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
					_, err := request.Session.Elicit(ctx, &mcp.ElicitParams{
						Mode: "url", Message: "Please log in", URL: "https://example.com/login", ElicitationID: "login-1",
					})
					return &mcp.CallToolResult{}, err
				})
			httpServer := httptest.NewServer(mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return server }, nil))
			t.Cleanup(httpServer.Close)
			entered := make(chan struct{})
			exited := make(chan struct{})
			// Cleanup must be able to release a handler independently of cancellation.
			release := make(chan struct{})
			var releaseOnce sync.Once
			config := mcptoolset.Config{
				Endpoint: httpServer.URL,
				ElicitationHandler: func(ctx context.Context, _ *mcp.ElicitRequest) (*mcp.ElicitResult, error) {
					defer close(exited)
					close(entered)
					select {
					case <-ctx.Done():
						return nil, ctx.Err()
					case <-release:
						return &mcp.ElicitResult{Action: "cancel"}, nil
					}
				},
			}
			if authenticated {
				config.Auth = auth.StaticToken("test-token")
			}
			toolset, err := mcptoolset.New(config)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				releaseOnce.Do(func() { close(release) })
				_ = toolset.(io.Closer).Close()
			})
			callContext, cancelCall := context.WithCancel(ctx)
			defer cancelCall()
			invocationContext := icontext.NewInvocationContext(callContext, icontext.InvocationContextParams{})
			tools, err := toolset.Tools(icontext.NewReadonlyContext(invocationContext))
			if err != nil {
				t.Fatal(err)
			}
			result := make(chan error, 1)
			go func() {
				_, err := tools[0].(toolinternal.FunctionTool).Run(agent.NewToolContext(invocationContext, "", nil, nil), map[string]any{})
				result <- err
			}()
			select {
			case <-entered:
			case <-ctx.Done():
				t.Fatal("handler never started")
			}
			cancelCall()
			select {
			case err := <-result:
				if !errors.Is(err, context.Canceled) {
					t.Errorf("tool call error = %v, want context.Canceled", err)
				}
			case <-ctx.Done():
				t.Fatal("tool call did not cancel")
			}
			closed := make(chan error, 1)
			go func() { closed <- toolset.(io.Closer).Close() }()
			select {
			case err := <-closed:
				if err != nil {
					t.Errorf("Close() error = %v", err)
				}
			case <-ctx.Done():
				t.Fatal("Close did not cancel the elicitation handler")
			}
			select {
			case <-exited:
			default:
				t.Error("Close returned before the handler exited")
			}
		})
	}
}
