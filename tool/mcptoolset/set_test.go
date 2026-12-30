// Copyright 2025 Google LLC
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
	"fmt"
	"io"
	"log"
	"maps"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"github.com/modelcontextprotocol/go-sdk/jsonrpc"
	"github.com/modelcontextprotocol/go-sdk/mcp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/auth"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/httprr"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/internal/version"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/mcptoolset"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

type Input struct {
	City string `json:"city" jsonschema:"city name"`
}

type Output struct {
	WeatherSummary string `json:"weather_summary" jsonschema:"weather summary in the given city"`
}

func weatherFunc(ctx context.Context, req *mcp.CallToolRequest, input Input) (*mcp.CallToolResult, Output, error) {
	return nil, Output{
		WeatherSummary: fmt.Sprintf("Today in %q is sunny", input.City),
	}, nil
}

const modelName = "gemini-2.5-flash"

//go:generate go test -v -httprecord=.*

func TestMCPToolSet(t *testing.T) {
	const (
		toolName        = "get_weather"
		toolDescription = "returns weather in the given city"
	)

	clientTransport, serverTransport := mcp.NewInMemoryTransports()

	// Run in-memory MCP server.
	server := mcp.NewServer(&mcp.Implementation{Name: "weather_server", Version: "v1.0.0"}, nil)
	mcp.AddTool(server, &mcp.Tool{Name: toolName, Description: toolDescription}, weatherFunc)
	_, err := server.Connect(t.Context(), serverTransport, nil)
	if err != nil {
		t.Fatal(err)
	}

	ts, err := mcptoolset.New(mcptoolset.Config{
		Transport: clientTransport,
	})
	if err != nil {
		t.Fatalf("Failed to create MCP tool set: %v", err)
	}

	agent, err := llmagent.New(llmagent.Config{
		Name:        "weather_time_agent",
		Model:       newGeminiModel(t, modelName),
		Description: "Agent to answer questions about the time and weather in a city.",
		Instruction: "I can answer your questions about the time and weather in a city.",
		Toolsets: []tool.Toolset{
			ts,
		},
	})
	if err != nil {
		log.Fatalf("Failed to create agent: %v", err)
	}

	prompt := "what is the weather in london?"
	runner := testutil.NewTestAgentRunner(t, agent)

	var gotEvents []*session.Event
	for event, err := range runner.Run(t, "session1", prompt) {
		if err != nil {
			t.Fatal(err)
		}
		gotEvents = append(gotEvents, event)
	}

	wantEvents := []*session.Event{
		{
			Author:   "weather_time_agent",
			NodeInfo: &session.NodeInfo{Path: "weather_time_agent"},
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Parts: []*genai.Part{
						{
							FunctionCall: &genai.FunctionCall{
								Name: toolName,
								Args: map[string]any{"city": "london"},
							},
						},
					},
					Role: genai.RoleModel,
				},
				ModelVersion: "gemini-2.5-flash",
			},
		},
		{
			Author:   "weather_time_agent",
			NodeInfo: &session.NodeInfo{Path: "weather_time_agent"},
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Parts: []*genai.Part{
						{
							FunctionResponse: &genai.FunctionResponse{
								Name: toolName,
								Response: map[string]any{
									"output": map[string]any{"weather_summary": string(`Today in "london" is sunny`)},
								},
							},
						},
					},
					Role: genai.RoleUser,
				},
			},
		},
		{
			Author:   "weather_time_agent",
			NodeInfo: &session.NodeInfo{Path: "weather_time_agent"},
			LLMResponse: model.LLMResponse{
				Content: &genai.Content{
					Parts: []*genai.Part{
						{
							Text: `The weather in London is sunny.`,
						},
					},
					Role: genai.RoleModel,
				},
				ModelVersion: "gemini-2.5-flash",
			},
		},
	}

	if diff := cmp.Diff(wantEvents, gotEvents,
		cmpopts.IgnoreFields(session.Event{}, "ID", "Timestamp", "InvocationID"),
		cmpopts.IgnoreFields(session.EventActions{}, "StateDelta", "ArtifactDelta"),
		cmpopts.IgnoreFields(model.LLMResponse{}, "UsageMetadata", "AvgLogprobs", "FinishReason"),
		cmpopts.IgnoreFields(genai.FunctionCall{}, "ID"),
		cmpopts.IgnoreFields(genai.FunctionResponse{}, "ID"),
		cmpopts.IgnoreFields(genai.Part{}, "ThoughtSignature")); diff != "" {
		t.Errorf("event[i] mismatch (-want +got):\n%s", diff)
	}
}

func newGeminiTestClientConfig(t *testing.T, rrfile string) (http.RoundTripper, bool) {
	t.Helper()
	rr, err := testutil.NewGeminiTransport(rrfile)
	if err != nil {
		t.Fatal(err)
	}

	// Ensure the transport is closed to flush data and release locks
	if c, ok := rr.(io.Closer); ok {
		t.Cleanup(func() {
			if err := c.Close(); err != nil {
				t.Errorf("failed to close transport: %v", err)
			}
		})
	}

	recording, _ := httprr.Recording(rrfile)
	return rr, recording
}

func newGeminiModel(t *testing.T, modelName string) model.LLM {
	apiKey := "fakeKey"
	trace := filepath.Join("testdata", strings.ReplaceAll(t.Name()+".httprr", "/", "_"))
	transport, recording := newGeminiTestClientConfig(t, trace)
	if recording { // if we are recording httprr trace, don't use the fakeKey.
		apiKey = ""
	}

	model, err := gemini.NewModel(t.Context(), modelName, &genai.ClientConfig{
		HTTPClient: &http.Client{Transport: transport},
		APIKey:     apiKey,
	})
	if err != nil {
		t.Fatalf("failed to create model: %v", err)
	}
	return model
}

func TestToolFilter(t *testing.T) {
	const toolDescription = "returns weather in the given city"

	clientTransport, serverTransport := mcp.NewInMemoryTransports()

	server := mcp.NewServer(&mcp.Implementation{Name: "weather_server", Version: "v1.0.0"}, nil)
	mcp.AddTool(server, &mcp.Tool{Name: "get_weather", Description: toolDescription}, weatherFunc)
	mcp.AddTool(server, &mcp.Tool{Name: "get_weather1", Description: toolDescription}, weatherFunc)
	_, err := server.Connect(t.Context(), serverTransport, nil)
	if err != nil {
		t.Fatal(err)
	}

	ts, err := mcptoolset.New(mcptoolset.Config{
		Transport:  clientTransport,
		ToolFilter: tool.StringPredicate([]string{"get_weather"}),
	})
	if err != nil {
		t.Fatalf("Failed to create MCP tool set: %v", err)
	}

	tools, err := ts.Tools(icontext.NewReadonlyContext(
		icontext.NewInvocationContext(
			t.Context(),
			icontext.InvocationContextParams{},
		),
	))
	if err != nil {
		t.Fatalf("Failed to get tools: %v", err)
	}

	gotToolNames := make([]string, len(tools))
	for i, tool := range tools {
		gotToolNames[i] = tool.Name()
	}
	wantToolNames := []string{"get_weather"}

	if diff := cmp.Diff(wantToolNames, gotToolNames); diff != "" {
		t.Errorf("tools mismatch (-want +got):\n%s", diff)
	}
}

func TestMCPToolSetClose(t *testing.T) {
	for _, connected := range []bool{false, true} {
		t.Run(fmt.Sprintf("connected=%t", connected), func(t *testing.T) {
			server := mcp.NewServer(&mcp.Implementation{Name: "test_server", Version: "1"}, nil)
			mcp.AddTool(server, &mcp.Tool{Name: "get_weather"}, weatherFunc)
			transport := &spyTransport{Transport: &reconnectableTransport{server: server}}
			ts, err := mcptoolset.New(mcptoolset.Config{Transport: transport})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				for session := range server.Sessions() {
					_ = session.Close()
				}
			})
			closer, ok := ts.(io.Closer)
			if !ok {
				t.Fatal("MCP toolset does not implement io.Closer")
			}
			invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
			ctx := icontext.NewReadonlyContext(invCtx)
			var tools []tool.Tool
			var sessionClosed <-chan struct{}
			if connected {
				tools, err = ts.Tools(ctx)
				if err != nil {
					t.Fatal(err)
				}
				for session := range server.Sessions() {
					done := make(chan struct{})
					sessionClosed = done
					go func() {
						_ = session.Wait()
						close(done)
					}()
				}
			}
			var wg sync.WaitGroup
			for range 2 {
				wg.Go(func() {
					if err := closer.Close(); err != nil {
						t.Errorf("Close() failed: %v", err)
					}
				})
			}
			wg.Wait()
			if connected {
				select {
				case <-sessionClosed:
				case <-time.After(5 * time.Second):
					t.Fatal("Close() left the MCP session open")
				}
				fnTool := tools[0].(toolinternal.FunctionTool)
				if _, err := fnTool.Run(agent.NewToolContext(invCtx, "", nil, nil), map[string]any{"city": "Paris"}); !errors.Is(err, mcp.ErrConnectionClosed) {
					t.Errorf("Run() after Close() error = %v, want ErrConnectionClosed", err)
				}
			}
			if _, err := ts.Tools(ctx); !errors.Is(err, mcp.ErrConnectionClosed) {
				t.Errorf("Tools() after Close() error = %v, want ErrConnectionClosed", err)
			}
			wantConnections := 0
			if connected {
				wantConnections = 1
			}
			if transport.connectCount != wantConnections {
				t.Errorf("Connect() called %d times, want %d", transport.connectCount, wantConnections)
			}
		})
	}
}

func TestListToolsReconnection(t *testing.T) {
	server := mcp.NewServer(&mcp.Implementation{Name: "test_server", Version: "v1.0.0"}, nil)
	mcp.AddTool(server, &mcp.Tool{Name: "get_weather", Description: "returns weather in the given city"}, weatherFunc)

	rt := &reconnectableTransport{server: server}
	spyTransport := &spyTransport{Transport: rt}

	ts, err := mcptoolset.New(mcptoolset.Config{
		Transport: spyTransport,
	})
	if err != nil {
		t.Fatalf("Failed to create MCP tool set: %v", err)
	}

	ctx := icontext.NewReadonlyContext(icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{}))

	// First call to Tools should create a session.
	_, err = ts.Tools(ctx)
	if err != nil {
		t.Fatalf("First Tools call failed: %v", err)
	}

	// Kill the transport by closing the connection.
	if err := spyTransport.lastConn.Close(); err != nil {
		t.Fatalf("Failed to close connection: %v", err)
	}

	// Second call should detect the closed connection and reconnect.
	_, err = ts.Tools(ctx)
	if err != nil {
		t.Fatalf("Second Tools call failed: %v", err)
	}

	// Verify that we reconnected (should have 2 connections).
	if spyTransport.connectCount != 2 {
		t.Errorf("Expected 2 Connect calls (reconnect after close), got %d", spyTransport.connectCount)
	}
}

func TestToolsStopsOnBadPagination(t *testing.T) {
	for _, tc := range []struct {
		name      string
		next      func(page int) string
		wantTools int
	}{
		{"last page", func(page int) string {
			if page == 3 {
				return ""
			}
			return strconv.Itoa(page)
		}, 3},
		{"same cursor every page", func(int) string { return "same" }, 1},
		{"cursors in a cycle", func(page int) string { return strconv.Itoa(page % 3) }, 3},
		{"new cursor every page", strconv.Itoa, 100},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()

			server := mcp.NewServer(&mcp.Implementation{Name: "test_server", Version: "v1.0.0"}, nil)
			mcp.AddTool(server, &mcp.Tool{Name: "get_weather"}, weatherFunc)
			page := 0
			server.AddReceivingMiddleware(func(next mcp.MethodHandler) mcp.MethodHandler {
				return func(ctx context.Context, method string, req mcp.Request) (mcp.Result, error) {
					if method != "tools/list" {
						return next(ctx, method, req)
					}
					page++
					return &mcp.ListToolsResult{
						Tools:      []*mcp.Tool{{Name: fmt.Sprintf("tool_%d", page), InputSchema: map[string]any{"type": "object"}}},
						NextCursor: tc.next(page),
					}, nil
				}
			})
			clientTransport, serverTransport := mcp.NewInMemoryTransports()
			if _, err := server.Connect(ctx, serverTransport, nil); err != nil {
				t.Fatalf("server.Connect() error = %v", err)
			}
			ts, err := mcptoolset.New(mcptoolset.Config{Transport: clientTransport})
			if err != nil {
				t.Fatalf("New() error = %v", err)
			}

			tools, err := ts.Tools(icontext.NewReadonlyContext(icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{})))
			if err != nil {
				t.Fatalf("Tools() error = %v", err)
			}
			if len(tools) != tc.wantTools {
				t.Errorf("Tools() returned %d tools, want %d", len(tools), tc.wantTools)
			}
		})
	}
}

func TestCallToolDoesNotReplayAfterConnectionFailure(t *testing.T) {
	// Each error makes the client refresh its connection. Arriving after the
	// request was sent, none tells the client whether the server ran the
	// call, so none may cause the call to be resent. ErrSessionMissing is
	// included because the SDK reports it to every call in flight when any
	// request on the connection gets a 404.
	tests := []struct {
		name string
		err  error
	}{
		{name: "EOF", err: io.EOF},
		{name: "closed pipe", err: io.ErrClosedPipe},
		{name: "session missing", err: mcp.ErrSessionMissing},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			server := mcp.NewServer(&mcp.Implementation{Name: "test_server", Version: "v1.0.0"}, nil)
			var callCount atomic.Int32
			mcp.AddTool(server, &mcp.Tool{Name: "get_weather", Description: "returns weather in the given city"},
				func(ctx context.Context, req *mcp.CallToolRequest, input Input) (*mcp.CallToolResult, Output, error) {
					callCount.Add(1)
					return weatherFunc(ctx, req, input)
				})

			rt := &reconnectableTransport{server: server}
			failingTransport := &failToolResponseOnceTransport{Transport: rt, err: tc.err}
			spyTransport := &spyTransport{Transport: failingTransport}

			ts, err := mcptoolset.New(mcptoolset.Config{
				Transport: spyTransport,
			})
			if err != nil {
				t.Fatalf("Failed to create MCP tool set: %v", err)
			}
			t.Cleanup(func() { _ = ts.(io.Closer).Close() })

			invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
			toolCtx := agent.NewToolContext(invCtx, "", nil, nil)

			// Get tools first to establish a session.
			tools, err := ts.Tools(icontext.NewReadonlyContext(invCtx))
			if err != nil {
				t.Fatalf("Tools call failed: %v", err)
			}

			// The server runs the call, but the client receives a connection
			// failure instead of the result.
			fnTool := tools[0].(toolinternal.FunctionTool)
			if _, err := fnTool.Run(toolCtx, map[string]any{"city": "Paris"}); !errors.Is(err, tc.err) {
				t.Fatalf("Tool call with a failed response: got error %v, want one wrapping %v", err, tc.err)
			}
			if got := callCount.Load(); got != 1 {
				t.Fatalf("Server tool executions after failed response = %d, want 1", got)
			}

			// The failed call repairs the connection for the next invocation.
			if spyTransport.connectCount != 2 {
				t.Fatalf("Connect calls after failed response = %d, want 2", spyTransport.connectCount)
			}
			result, err := fnTool.Run(toolCtx, map[string]any{"city": "Paris"})
			if err != nil {
				t.Fatalf("Tool call on refreshed connection failed: %v", err)
			}
			if result == nil {
				t.Fatal("Tool call on refreshed connection returned a nil result")
			}
			if got := callCount.Load(); got != 2 {
				t.Errorf("Server tool executions after second call = %d, want 2", got)
			}
			if spyTransport.connectCount != 2 {
				t.Errorf("Connect calls after second call = %d, want 2", spyTransport.connectCount)
			}
		})
	}
}

func TestCallToolDoesNotReplayServerConnectionError(t *testing.T) {
	server := mcp.NewServer(&mcp.Implementation{Name: "test_server", Version: "v1.0.0"}, nil)
	var callCount atomic.Int32
	mcp.AddTool(server, &mcp.Tool{Name: "get_weather", Description: "returns weather in the given city"},
		func(context.Context, *mcp.CallToolRequest, Input) (*mcp.CallToolResult, Output, error) {
			callCount.Add(1)
			return nil, Output{}, &jsonrpc.Error{Code: -32004, Message: "busy"}
		})

	spyTransport := &spyTransport{Transport: &reconnectableTransport{server: server}}
	ts, err := mcptoolset.New(mcptoolset.Config{Transport: spyTransport})
	if err != nil {
		t.Fatalf("Failed to create MCP tool set: %v", err)
	}
	t.Cleanup(func() { _ = ts.(io.Closer).Close() })

	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	tools, err := ts.Tools(icontext.NewReadonlyContext(invCtx))
	if err != nil {
		t.Fatalf("Tools call failed: %v", err)
	}

	fnTool := tools[0].(toolinternal.FunctionTool)
	_, err = fnTool.Run(agent.NewToolContext(invCtx, "", nil, nil), map[string]any{"city": "Paris"})
	if !errors.Is(err, mcp.ErrConnectionClosed) {
		t.Fatalf("Tool call error = %v, want one wrapping %v", err, mcp.ErrConnectionClosed)
	}
	if got := callCount.Load(); got != 1 {
		t.Errorf("Server tool executions = %d, want 1", got)
	}
	if spyTransport.connectCount != 2 {
		t.Errorf("Connect calls = %d, want 2", spyTransport.connectCount)
	}
}

type spyTransport struct {
	mcp.Transport
	connectCount int
	lastConn     mcp.Connection
}

func (t *spyTransport) Connect(ctx context.Context) (mcp.Connection, error) {
	t.connectCount++
	conn, err := t.Transport.Connect(ctx)
	t.lastConn = conn
	return conn, err
}

type reconnectableTransport struct {
	server *mcp.Server
}

func (rt *reconnectableTransport) Connect(ctx context.Context) (mcp.Connection, error) {
	ct, st := mcp.NewInMemoryTransports()
	_, err := rt.server.Connect(ctx, st, nil)
	if err != nil {
		return nil, err
	}
	return ct.Connect(ctx)
}

// failToolResponseOnceTransport lets the first tools/call reach the server,
// then replaces its response with err, as when a connection fails after the
// server has run the call.
type failToolResponseOnceTransport struct {
	mcp.Transport
	err    error
	failed atomic.Bool
}

func (t *failToolResponseOnceTransport) Connect(ctx context.Context) (mcp.Connection, error) {
	conn, err := t.Transport.Connect(ctx)
	if err != nil {
		return nil, err
	}
	return &failToolResponseOnceConnection{Connection: conn, transport: t}, nil
}

type failToolResponseOnceConnection struct {
	mcp.Connection
	transport    *failToolResponseOnceTransport
	failNextRead atomic.Bool
}

func (c *failToolResponseOnceConnection) Write(ctx context.Context, msg jsonrpc.Message) error {
	req, ok := msg.(*jsonrpc.Request)
	if ok && req.Method == "tools/call" && c.transport.failed.CompareAndSwap(false, true) {
		c.failNextRead.Store(true)
	}
	return c.Connection.Write(ctx, msg)
}

func (c *failToolResponseOnceConnection) Read(ctx context.Context) (jsonrpc.Message, error) {
	msg, err := c.Connection.Read(ctx)
	if err == nil && c.failNextRead.Swap(false) {
		if closeErr := c.Connection.Close(); closeErr != nil {
			return nil, closeErr
		}
		return nil, c.transport.err
	}
	return msg, err
}

func TestMCPToolSetConfirmation(t *testing.T) {
	const (
		toolName        = "get_weather"
		toolDescription = "returns weather in the given city"
	)

	requireConfirmationProvider := func(name string, args any) bool {
		if name != toolName {
			return false
		}

		if input, ok := args.(Input); ok {
			return input.City == "Lisbon"
		}

		if m, ok := args.(map[string]any); ok {
			if cityVal, found := m["city"]; found {
				if cityStr, isStr := cityVal.(string); isStr {
					return cityStr == "Lisbon"
				}
			}
		}

		return true
	}

	testCases := []struct {
		name                    string
		toolSetConfig           mcptoolset.Config
		city                    string
		confirmFunctionResponse *genai.FunctionResponse // User's confirmation response
		want                    []*genai.Content
	}{
		{
			name:          "No Confirmation Required",
			toolSetConfig: mcptoolset.Config{},
			city:          "Lisbon",
			want: []*genai.Content{
				genai.NewContentFromFunctionCall(toolName, map[string]any{"city": "Lisbon"}, "model"),
				genai.NewContentFromFunctionResponse(toolName, map[string]any{
					"output": map[string]any{"weather_summary": string(`Today in "Lisbon" is sunny`)},
				}, "user"),
				genai.NewContentFromText(`Today in "Lisbon" is sunny`, "model"),
			},
		},
		{
			name: "Confirmation Required",
			toolSetConfig: mcptoolset.Config{
				RequireConfirmation: true,
			},
			city: "Lisbon",
			want: []*genai.Content{
				genai.NewContentFromFunctionCall(toolName, map[string]any{"city": "Lisbon"}, "model"),
				genai.NewContentFromFunctionResponse(toolName, map[string]any{
					"error": errors.New("error tool \"get_weather\" requires confirmation, please approve or reject"),
				}, "user"),
				genai.NewContentFromFunctionCall(toolconfirmation.FunctionCallName, map[string]any{
					"originalFunctionCall": &genai.FunctionCall{
						Args: map[string]any{"city": "Lisbon"},
						Name: toolName,
					},
					"toolConfirmation": toolconfirmation.ToolConfirmation{
						Hint: "Please approve or reject the tool call get_weather() by responding with a FunctionResponse with an expected ToolConfirmation payload.",
					},
				}, "model"),
			},
		},
		{
			name: "Confirmation Required and is confirmed",
			toolSetConfig: mcptoolset.Config{
				RequireConfirmation: true,
			},
			city:                    "Lisbon",
			confirmFunctionResponse: &genai.FunctionResponse{Name: toolconfirmation.FunctionCallName, Response: map[string]any{"confirmed": true}},
			want: []*genai.Content{
				genai.NewContentFromFunctionCall(toolName, map[string]any{"city": "Lisbon"}, "model"),
				genai.NewContentFromFunctionResponse(toolName, map[string]any{
					"error": errors.New("error tool \"get_weather\" requires confirmation, please approve or reject"),
				}, "user"),
				genai.NewContentFromFunctionCall(toolconfirmation.FunctionCallName, map[string]any{
					"originalFunctionCall": &genai.FunctionCall{
						Args: map[string]any{"city": "Lisbon"},
						Name: toolName,
					},
					"toolConfirmation": toolconfirmation.ToolConfirmation{
						Hint: "Please approve or reject the tool call get_weather() by responding with a FunctionResponse with an expected ToolConfirmation payload.",
					},
				}, "model"),
				genai.NewContentFromFunctionResponse(toolName, map[string]any{
					"output": map[string]any{"weather_summary": string(`Today in "Lisbon" is sunny`)},
				}, "user"),
				genai.NewContentFromText(`Today in "Lisbon" is sunny`, "model"),
			},
		},
		{
			name: "Confirmation Required and is rejected",
			toolSetConfig: mcptoolset.Config{
				RequireConfirmation: true,
			},
			city:                    "Lisbon",
			confirmFunctionResponse: &genai.FunctionResponse{Name: toolconfirmation.FunctionCallName, Response: map[string]any{"confirmed": false}},
			want: []*genai.Content{
				genai.NewContentFromFunctionCall(toolName, map[string]any{"city": "Lisbon"}, "model"),
				genai.NewContentFromFunctionResponse(toolName, map[string]any{
					"error": errors.New("error tool \"get_weather\" requires confirmation, please approve or reject"),
				}, "user"),
				genai.NewContentFromFunctionCall(toolconfirmation.FunctionCallName, map[string]any{
					"originalFunctionCall": &genai.FunctionCall{
						Args: map[string]any{"city": "Lisbon"},
						Name: toolName,
					},
					"toolConfirmation": toolconfirmation.ToolConfirmation{
						Hint: "Please approve or reject the tool call get_weather() by responding with a FunctionResponse with an expected ToolConfirmation payload.",
					},
				}, "model"),
				genai.NewContentFromFunctionResponse(toolName, map[string]any{
					"error": errors.New("error tool \"get_weather\" call is rejected"),
				}, "user"),
				genai.NewContentFromText("I am sorry, I cannot get the weather in Lisbon.", "model"),
			},
		},
		{
			name: "Conditional Confirmation Not Required",
			toolSetConfig: mcptoolset.Config{
				RequireConfirmationProvider: requireConfirmationProvider,
			},
			city: "Porto",
			want: []*genai.Content{
				genai.NewContentFromFunctionCall(toolName, map[string]any{"city": "Porto"}, "model"),
				genai.NewContentFromFunctionResponse(toolName, map[string]any{
					"output": map[string]any{"weather_summary": string(`Today in "Porto" is sunny`)},
				}, "user"),
				genai.NewContentFromText(`Today in "Porto" is sunny`, "model"),
			},
		},
		{
			name: "Conditional Confirmation Not Required For This Tool",
			toolSetConfig: mcptoolset.Config{
				RequireConfirmationProvider: func(name string, args any) bool {
					return name != toolName
				},
			},
			city: "Lisbon",
			want: []*genai.Content{
				genai.NewContentFromFunctionCall(toolName, map[string]any{"city": "Lisbon"}, "model"),
				genai.NewContentFromFunctionResponse(toolName, map[string]any{
					"output": map[string]any{"weather_summary": string(`Today in "Lisbon" is sunny`)},
				}, "user"),
				genai.NewContentFromText(`Today in "Lisbon" is sunny`, "model"),
			},
		},
		{
			name: "Conditional Confirmation Required For This Tool",
			toolSetConfig: mcptoolset.Config{
				RequireConfirmationProvider: func(name string, args any) bool {
					return name == toolName
				},
			},
			city: "Lisbon",
			want: []*genai.Content{
				genai.NewContentFromFunctionCall(toolName, map[string]any{"city": "Lisbon"}, "model"),
				genai.NewContentFromFunctionResponse(toolName, map[string]any{
					"error": errors.New("error tool \"get_weather\" requires confirmation, please approve or reject"),
				}, "user"),
				genai.NewContentFromFunctionCall(toolconfirmation.FunctionCallName, map[string]any{
					"originalFunctionCall": &genai.FunctionCall{
						Args: map[string]any{"city": "Lisbon"},
						Name: toolName,
					},
					"toolConfirmation": toolconfirmation.ToolConfirmation{
						Hint: "Please approve or reject the tool call get_weather() by responding with a FunctionResponse with an expected ToolConfirmation payload.",
					},
				}, "model"),
			},
		},
		{
			name: "Conditional Confirmation Required",
			toolSetConfig: mcptoolset.Config{
				RequireConfirmationProvider: requireConfirmationProvider,
			},
			city: "Lisbon",
			want: []*genai.Content{
				genai.NewContentFromFunctionCall(toolName, map[string]any{"city": "Lisbon"}, "model"),
				genai.NewContentFromFunctionResponse(toolName, map[string]any{
					"error": errors.New("error tool \"get_weather\" requires confirmation, please approve or reject"),
				}, "user"),
				genai.NewContentFromFunctionCall(toolconfirmation.FunctionCallName, map[string]any{
					"originalFunctionCall": &genai.FunctionCall{
						Args: map[string]any{"city": "Lisbon"},
						Name: toolName,
					},
					"toolConfirmation": toolconfirmation.ToolConfirmation{
						Hint: "Please approve or reject the tool call get_weather() by responding with a FunctionResponse with an expected ToolConfirmation payload.",
					},
				}, "model"),
			},
		},
		{
			name: "Conditional Confirmation Required and is confirmed",
			toolSetConfig: mcptoolset.Config{
				RequireConfirmationProvider: requireConfirmationProvider,
			},
			city:                    "Lisbon",
			confirmFunctionResponse: &genai.FunctionResponse{Name: toolconfirmation.FunctionCallName, Response: map[string]any{"confirmed": true}},
			want: []*genai.Content{
				genai.NewContentFromFunctionCall(toolName, map[string]any{"city": "Lisbon"}, "model"),
				genai.NewContentFromFunctionResponse(toolName, map[string]any{
					"error": errors.New("error tool \"get_weather\" requires confirmation, please approve or reject"),
				}, "user"),
				genai.NewContentFromFunctionCall(toolconfirmation.FunctionCallName, map[string]any{
					"originalFunctionCall": &genai.FunctionCall{
						Args: map[string]any{"city": "Lisbon"},
						Name: toolName,
					},
					"toolConfirmation": toolconfirmation.ToolConfirmation{
						Hint: "Please approve or reject the tool call get_weather() by responding with a FunctionResponse with an expected ToolConfirmation payload.",
					},
				}, "model"),
				genai.NewContentFromFunctionResponse(toolName, map[string]any{
					"output": map[string]any{"weather_summary": string(`Today in "Lisbon" is sunny`)},
				}, "user"),
				genai.NewContentFromText(`Today in "Lisbon" is sunny`, "model"),
			},
		},
		{
			name: "Conditional Confirmation Required and is rejected",
			toolSetConfig: mcptoolset.Config{
				RequireConfirmationProvider: requireConfirmationProvider,
			},
			city:                    "Lisbon",
			confirmFunctionResponse: &genai.FunctionResponse{Name: toolconfirmation.FunctionCallName, Response: map[string]any{"confirmed": false}},
			want: []*genai.Content{
				genai.NewContentFromFunctionCall(toolName, map[string]any{"city": "Lisbon"}, "model"),
				genai.NewContentFromFunctionResponse(toolName, map[string]any{
					"error": errors.New("error tool \"get_weather\" requires confirmation, please approve or reject"),
				}, "user"),
				genai.NewContentFromFunctionCall(toolconfirmation.FunctionCallName, map[string]any{
					"originalFunctionCall": &genai.FunctionCall{
						Args: map[string]any{"city": "Lisbon"},
						Name: toolName,
					},
					"toolConfirmation": toolconfirmation.ToolConfirmation{
						Hint: "Please approve or reject the tool call get_weather() by responding with a FunctionResponse with an expected ToolConfirmation payload.",
					},
				}, "model"),
				genai.NewContentFromFunctionResponse(toolName, map[string]any{
					"error": errors.New("error tool \"get_weather\" call is rejected"),
				}, "user"),
				genai.NewContentFromText("I am sorry, I cannot get the weather in Lisbon.", "model"),
			},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			clientTransport, serverTransport := mcp.NewInMemoryTransports()

			// Run in-memory MCP server.
			server := mcp.NewServer(&mcp.Implementation{Name: "weather_server", Version: "v1.0.0"}, nil)
			mcp.AddTool(server, &mcp.Tool{Name: toolName, Description: toolDescription}, weatherFunc)
			_, err := server.Connect(t.Context(), serverTransport, nil)
			if err != nil {
				t.Fatal(err)
			}

			tc.toolSetConfig.Transport = clientTransport
			ts, err := mcptoolset.New(tc.toolSetConfig)
			if err != nil {
				t.Fatalf("Failed to create MCP tool set: %v", err)
			}

			agent, err := llmagent.New(llmagent.Config{
				Name:        "weather_time_agent",
				Model:       newGeminiModel(t, modelName),
				Description: "Agent to answer questions about the time and weather in a city.",
				Instruction: "I can answer your questions about the time and weather in a city.",
				Toolsets: []tool.Toolset{
					ts,
				},
			})
			if err != nil {
				log.Fatalf("Failed to create agent: %v", err)
			}

			prompt := fmt.Sprintf("what is the weather in %s?", tc.city)
			runner := testutil.NewTestAgentRunner(t, agent)

			ev := runner.Run(t, "session1", prompt)

			comptsList := []cmp.Option{
				cmpopts.IgnoreFields(session.Event{}, "ID", "Timestamp", "InvocationID"),
				cmpopts.IgnoreFields(session.EventActions{}, "StateDelta"),
				cmpopts.IgnoreFields(model.LLMResponse{}, "UsageMetadata", "AvgLogprobs", "FinishReason"),
				cmpopts.IgnoreFields(genai.FunctionCall{}, "ID"),
				cmpopts.IgnoreFields(genai.FunctionResponse{}, "ID"),
				cmpopts.IgnoreFields(genai.Part{}, "ThoughtSignature"),
				cmp.Transformer("StringifyMapErrors", func(m map[string]any) map[string]any {
					out := make(map[string]any, len(m))
					for k, v := range m {
						// Check if the value inside the map is an error
						if err, ok := v.(error); ok {
							out[k] = err.Error() // Convert to string
						} else {
							out[k] = v // Keep as is
						}
					}
					return out
				}),
			}

			eventCount := 0
			var confirmFunctionCall *genai.FunctionCall
			for got, err := range ev {
				if err != nil && err.Error() == "no data" {
					break
				}
				if err != nil {
					// Check if an error was expected
					t.Fatalf("runner returned unexpected error: %v", err)
					// If error was expected, we can stop here or check for a specific error type.
					return
				}

				if eventCount >= len(tc.want) {
					t.Fatalf("stream generated more values than the expected %d. Got: %+v", len(tc.want), got.Content)
				}

				if diff := cmp.Diff(tc.want[eventCount], got.Content, comptsList...); diff != "" {
					t.Errorf("LoopAgent Run() mismatch (-want +got):\n%s", diff)
				}
				for _, p := range got.Content.Parts {
					if p.FunctionCall != nil && p.FunctionCall.Name == toolconfirmation.FunctionCallName {
						confirmFunctionCall = p.FunctionCall
					}
				}
				eventCount++
			}

			if confirmFunctionCall != nil && tc.confirmFunctionResponse != nil {
				tc.confirmFunctionResponse.ID = confirmFunctionCall.ID
				ev := runner.RunContent(t, "session1", &genai.Content{
					Parts: []*genai.Part{{FunctionResponse: tc.confirmFunctionResponse}},
				})
				for got, err := range ev {
					if err != nil && err.Error() == "no data" {
						break
					}
					if err != nil {
						// Check if an error was expected
						t.Fatalf("runner returned unexpected error: %v", err)
						// If error was expected, we can stop here or check for a specific error type.
						return
					}

					if eventCount >= len(tc.want) {
						t.Fatalf("stream generated more values than the expected %d. Got: %+v", len(tc.want), got.Content)
					}

					if diff := cmp.Diff(tc.want[eventCount], got.Content, comptsList...); diff != "" {
						t.Errorf("LoopAgent Run() mismatch (-want +got):\n%s", diff)
					}
					for _, p := range got.Content.Parts {
						if p.FunctionCall != nil && p.FunctionCall.Name == toolconfirmation.FunctionCallName {
							confirmFunctionCall = p.FunctionCall
						}
					}
					eventCount++
				}
			}

			// Final check on the number of events
			if eventCount != len(tc.want) {
				t.Errorf("unexpected stream length, want %d got %d", len(tc.want), eventCount)
			}
		})
	}
}

// Mock types for TArgs and TResults
type TestArgs struct {
	Name string
}

type TestResult struct {
	Value int
}

func TestNewToolSet_RequireConfirmationProvider_Validation(t *testing.T) {
	tests := []struct {
		name     string
		provider tool.ConfirmationProvider // The provider to test
	}{
		// --- Happy Paths ---
		{
			name:     "Valid: Nil provider is allowed",
			provider: nil,
		},
		{
			name:     "Valid: Correct function signature",
			provider: func(name string, args any) bool { return true },
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Construct config with the provider under test
			clientTransport, serverTransport := mcp.NewInMemoryTransports()

			// Run in-memory MCP server.
			server := mcp.NewServer(&mcp.Implementation{Name: "test", Version: "v1.0.0"}, nil)
			mcp.AddTool(server, &mcp.Tool{Name: "test", Description: "test"}, weatherFunc)
			_, err := server.Connect(t.Context(), serverTransport, nil)
			if err != nil {
				t.Fatal(err)
			}

			toolSetConfig := mcptoolset.Config{
				Transport:                   clientTransport,
				RequireConfirmationProvider: tt.provider,
			}
			toolset, err := mcptoolset.New(toolSetConfig)
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if toolset == nil {
				t.Error("expected valid toolset, got nil")
			}
		})
	}
}

func TestMCPTool_EmptyTextResponse(t *testing.T) {
	clientTransport, serverTransport := mcp.NewInMemoryTransports()

	server := mcp.NewServer(&mcp.Implementation{Name: "test_server", Version: "v1.0.0"}, nil)
	mcp.AddTool(server, &mcp.Tool{Name: "empty_tool", Description: "returns empty response"}, func(ctx context.Context, req *mcp.CallToolRequest, args any) (*mcp.CallToolResult, any, error) {
		return &mcp.CallToolResult{
			Content: []mcp.Content{&mcp.TextContent{Text: ""}},
		}, nil, nil
	})
	_, err := server.Connect(t.Context(), serverTransport, nil)
	if err != nil {
		t.Fatal(err)
	}

	ts, err := mcptoolset.New(mcptoolset.Config{
		Transport: clientTransport,
	})
	if err != nil {
		t.Fatalf("Failed to create MCP tool set: %v", err)
	}

	tools, err := ts.Tools(icontext.NewReadonlyContext(
		icontext.NewInvocationContext(
			t.Context(),
			icontext.InvocationContextParams{},
		),
	))
	if err != nil {
		t.Fatalf("Failed to get tools: %v", err)
	}
	if len(tools) != 1 {
		t.Fatalf("Expected 1 tool, got %d", len(tools))
	}

	toolCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	tc := agent.NewToolContext(toolCtx, "", nil, nil)

	fnTool, ok := tools[0].(toolinternal.FunctionTool)
	if !ok {
		t.Fatalf("Expected tool to implement toolinternal.FunctionTool")
	}

	res, err := fnTool.Run(tc, map[string]any{})
	if err != nil {
		t.Fatalf("Expected Run to succeed on empty text response, got: %v", err)
	}
	if res["output"] != "" {
		t.Fatalf("Expected output to be empty string, got: %v", res["output"])
	}
}

func TestMCPTool_NonTextContentRoundTrip(t *testing.T) {
	clientTransport, serverTransport := mcp.NewInMemoryTransports()
	resourceSize := int64(42)

	server := mcp.NewServer(&mcp.Implementation{Name: "test_server", Version: "v1.0.0"}, nil)
	mcp.AddTool(server, &mcp.Tool{Name: "content_tool", Description: "returns non-text content"}, func(ctx context.Context, req *mcp.CallToolRequest, args any) (*mcp.CallToolResult, any, error) {
		return &mcp.CallToolResult{
			Content: []mcp.Content{
				&mcp.EmbeddedResource{Resource: &mcp.ResourceContents{
					URI:      "repo://owner/project/main/file.go",
					MIMEType: "text/plain",
					Blob:     []byte("package example\n"),
				}},
				&mcp.ResourceLink{
					URI:      "https://example.com/report.pdf",
					Name:     "report.pdf",
					MIMEType: "application/pdf",
					Size:     &resourceSize,
				},
				&mcp.ImageContent{MIMEType: "image/png", Data: []byte{1, 2, 3, 4}},
				&mcp.AudioContent{MIMEType: "audio/wav", Data: []byte{1, 2, 3}},
			},
		}, nil, nil
	})
	_, err := server.Connect(t.Context(), serverTransport, nil)
	if err != nil {
		t.Fatal(err)
	}

	ts, err := mcptoolset.New(mcptoolset.Config{Transport: clientTransport})
	if err != nil {
		t.Fatalf("Failed to create MCP tool set: %v", err)
	}

	tools, err := ts.Tools(icontext.NewReadonlyContext(
		icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{}),
	))
	if err != nil {
		t.Fatalf("Failed to get tools: %v", err)
	}
	if len(tools) != 1 {
		t.Fatalf("Expected 1 tool, got %d", len(tools))
	}

	fnTool, ok := tools[0].(toolinternal.FunctionTool)
	if !ok {
		t.Fatalf("Expected tool to implement toolinternal.FunctionTool")
	}
	toolCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	got, err := fnTool.Run(agent.NewToolContext(toolCtx, "", nil, nil), map[string]any{})
	if err != nil {
		t.Fatalf("Run() failed: %v", err)
	}

	want := map[string]any{"output": "[MCP embedded resource: " +
		"uri=\"repo://owner/project/main/file.go\", mimeType=\"text/plain\"]\n" +
		"package example\n" +
		"[MCP resource link: uri=\"https://example.com/report.pdf\", mimeType=\"application/pdf\", " +
		"name=\"report.pdf\", size=42 bytes]\n" +
		"[MCP image: mimeType=\"image/png\", size=4 bytes]\n" +
		"[MCP audio: mimeType=\"audio/wav\", size=3 bytes]"}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Run() result mismatch (-want +got):\n%s", diff)
	}
}

// metaCapture records the `_meta` an MCP server received on tool calls.
type metaCapture struct {
	called bool
	meta   map[string]any
	metas  []map[string]any
}

// mcpClientMetaKeys are the `_meta` entries the MCP client puts on every
// outgoing request. They are not what a MetadataProvider contributed, so the
// tests below filter them out before comparing.
var mcpClientMetaKeys = []string{
	mcp.MetaKeyProtocolVersion,
	mcp.MetaKeyClientInfo,
	mcp.MetaKeyClientCapabilities,
}

// providerMeta returns the received `_meta` without the client's own entries.
func providerMeta(meta map[string]any) map[string]any {
	got := maps.Clone(meta)
	for _, k := range mcpClientMetaKeys {
		delete(got, k)
	}
	return got
}

// startMetaEchoServer runs an in-memory MCP server with a single tool that
// records the `_meta` of each call, and returns a toolset wired to it.
func startMetaEchoServer(t *testing.T, provider mcptoolset.MetadataProvider) (tool.Toolset, *metaCapture) {
	t.Helper()
	clientTransport, serverTransport := mcp.NewInMemoryTransports()

	got := &metaCapture{}
	server := mcp.NewServer(&mcp.Implementation{Name: "meta_server", Version: "v1.0.0"}, nil)
	mcp.AddTool(server,
		&mcp.Tool{Name: "get_weather", Description: "returns weather in the given city"},
		func(ctx context.Context, req *mcp.CallToolRequest, input Input) (*mcp.CallToolResult, Output, error) {
			got.called = true
			got.meta = req.Params.Meta
			got.metas = append(got.metas, req.Params.Meta)
			return nil, Output{WeatherSummary: "sunny"}, nil
		})
	if _, err := server.Connect(t.Context(), serverTransport, nil); err != nil {
		t.Fatalf("server.Connect() err = %v", err)
	}

	ts, err := mcptoolset.New(mcptoolset.Config{
		Transport:        clientTransport,
		MetadataProvider: provider,
	})
	if err != nil {
		t.Fatalf("mcptoolset.New() err = %v", err)
	}
	return ts, got
}

// runSingleTool invokes the toolset's only tool with a fixed argument.
func runSingleTool(t *testing.T, ctx context.Context, ts tool.Toolset) (agent.InvocationContext, error) {
	t.Helper()
	invCtx := icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{})
	tools, err := ts.Tools(icontext.NewReadonlyContext(invCtx))
	if err != nil {
		t.Fatalf("Tools() err = %v", err)
	}
	if len(tools) != 1 {
		t.Fatalf("Tools() returned %d tools, want 1", len(tools))
	}
	fnTool, ok := tools[0].(toolinternal.FunctionTool)
	if !ok {
		t.Fatalf("tool is %T, want toolinternal.FunctionTool", tools[0])
	}
	_, err = fnTool.Run(agent.NewToolContext(invCtx, "", nil, nil), map[string]any{"city": "Paris"})
	return invCtx, err
}

func TestMetadataProvider(t *testing.T) {
	tests := []struct {
		name     string
		provider mcptoolset.MetadataProvider
		wantMeta map[string]any
	}{
		{
			name: "provider metadata reaches the server",
			provider: func(ctx agent.Context) (map[string]any, error) {
				return map[string]any{"trace_id": "abc-123", "tenant": "acme"}, nil
			},
			wantMeta: map[string]any{"trace_id": "abc-123", "tenant": "acme"},
		},
		{
			name:     "no provider configured sends no metadata",
			provider: nil,
			wantMeta: nil,
		},
		{
			name: "provider returning nil sends no metadata",
			provider: func(ctx agent.Context) (map[string]any, error) {
				return nil, nil
			},
			wantMeta: nil,
		},
		{
			name: "provider returning an empty map sends no metadata",
			provider: func(ctx agent.Context) (map[string]any, error) {
				return map[string]any{}, nil
			},
			wantMeta: nil,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ts, got := startMetaEchoServer(t, tc.provider)
			if _, err := runSingleTool(t, t.Context(), ts); err != nil {
				t.Fatalf("Run() err = %v, want nil", err)
			}
			if !got.called {
				t.Fatal("the MCP tool was never invoked")
			}
			if diff := cmp.Diff(tc.wantMeta, providerMeta(got.meta), cmpopts.EquateEmpty()); diff != "" {
				t.Errorf("server-side _meta mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestMetadataProviderError checks that a provider failure aborts the call
// rather than silently sending the tool request without its metadata, which
// would defeat the point for auth- or tenant-scoped metadata.
func TestMetadataProviderError(t *testing.T) {
	wantErr := errors.New("no trace id in context")
	ts, got := startMetaEchoServer(t, func(ctx agent.Context) (map[string]any, error) {
		return nil, wantErr
	})

	_, err := runSingleTool(t, t.Context(), ts)
	if err == nil {
		t.Fatal("Run() err = nil, want the provider error")
	}
	if !errors.Is(err, wantErr) {
		t.Errorf("Run() err = %v, want it to wrap %v", err, wantErr)
	}
	if !strings.Contains(err.Error(), "get_weather") {
		t.Errorf("Run() err = %q, want it to name the tool", err)
	}
	if got.called {
		t.Error("the MCP tool ran despite the metadata provider failing")
	}
}

func TestMetadataProviderRejectsReservedKeys(t *testing.T) {
	tests := []struct {
		key string
		val any
	}{
		{key: "progressToken", val: "spoofed"},
		{key: mcp.MetaKeyProtocolVersion, val: "2025-06-18"},
		{key: mcp.MetaKeyClientInfo, val: map[string]any{"name": "spoofed", "version": "0.0.1"}},
		{key: mcp.MetaKeyClientCapabilities, val: map[string]any{}},
		{key: "io.modelcontextprotocol/custom", val: "spoofed"},
	}

	for _, tc := range tests {
		t.Run(tc.key, func(t *testing.T) {
			ts, got := startMetaEchoServer(t, func(ctx agent.Context) (map[string]any, error) {
				return map[string]any{
					"trace_id": "abc-123",
					tc.key:     tc.val,
				}, nil
			})

			_, err := runSingleTool(t, t.Context(), ts)
			if err == nil {
				t.Fatalf("Run() err = nil, want error for reserved key %q", tc.key)
			}
			if !strings.Contains(err.Error(), tc.key) {
				t.Errorf("Run() err = %q, want it to name reserved key %q", err, tc.key)
			}
			if !strings.Contains(err.Error(), "get_weather") {
				t.Errorf("Run() err = %q, want it to name the tool", err)
			}
			if got.called {
				t.Error("the MCP tool ran despite the metadata provider returning a reserved key")
			}
		})
	}
}

func TestMetadataProviderAllowsNonReservedKeys(t *testing.T) {
	tests := []struct {
		key string
		val any
	}{
		{key: "com.example/tenant", val: "acme"},
		{key: "io.modelcontextprotocolx", val: "custom"},
		{key: "ProgressToken", val: "tok-1"},
	}

	for _, tc := range tests {
		t.Run(tc.key, func(t *testing.T) {
			wantMeta := map[string]any{tc.key: tc.val}
			ts, got := startMetaEchoServer(t, func(ctx agent.Context) (map[string]any, error) {
				return wantMeta, nil
			})

			if _, err := runSingleTool(t, t.Context(), ts); err != nil {
				t.Fatalf("Run() err = %v, want nil", err)
			}
			if !got.called {
				t.Fatal("the MCP tool was never invoked")
			}
			if diff := cmp.Diff(wantMeta, providerMeta(got.meta)); diff != "" {
				t.Errorf("server-side _meta mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestMetadataProviderKeepsClientMeta checks that the server receives both the
// provider's metadata and the `_meta` entries the MCP client sets for itself,
// including the adk-mcp-client implementation info.
func TestMetadataProviderKeepsClientMeta(t *testing.T) {
	ts, got := startMetaEchoServer(t, func(ctx agent.Context) (map[string]any, error) {
		return map[string]any{"trace_id": "abc-123"}, nil
	})
	if _, err := runSingleTool(t, t.Context(), ts); err != nil {
		t.Fatalf("Run() err = %v", err)
	}
	if diff := cmp.Diff(map[string]any{"trace_id": "abc-123"}, providerMeta(got.meta)); diff != "" {
		t.Errorf("provider _meta mismatch (-want +got):\n%s", diff)
	}
	for _, key := range mcpClientMetaKeys {
		if _, ok := got.meta[key]; !ok {
			t.Errorf("received _meta is missing the client's own %q, got keys %v", key, slices.Sorted(maps.Keys(got.meta)))
		}
	}
	wantClientInfo := map[string]any{
		"name":    "adk-mcp-client",
		"version": version.Version,
	}
	if diff := cmp.Diff(wantClientInfo, got.meta[mcp.MetaKeyClientInfo]); diff != "" {
		t.Errorf("received _meta[%q] mismatch (-want +got):\n%s", mcp.MetaKeyClientInfo, diff)
	}
}

// TestMetadataProviderMapIsCopied checks the map a provider returns is not
// written to, so a provider may hand back one it reuses between invocations.
func TestMetadataProviderMapIsCopied(t *testing.T) {
	reused := map[string]any{"trace_id": "abc-123"}
	ts, _ := startMetaEchoServer(t, func(ctx agent.Context) (map[string]any, error) {
		return reused, nil
	})
	if _, err := runSingleTool(t, t.Context(), ts); err != nil {
		t.Fatalf("Run() err = %v", err)
	}
	if diff := cmp.Diff(map[string]any{"trace_id": "abc-123"}, reused); diff != "" {
		t.Errorf("the provider's own map was modified (-want +got):\n%s", diff)
	}
}

func TestMetadataProviderPerCall(t *testing.T) {
	calls := 0
	ts, got := startMetaEchoServer(t, func(ctx agent.Context) (map[string]any, error) {
		calls++
		return map[string]any{"trace_id": fmt.Sprintf("call-%d", calls)}, nil
	})

	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	tools, err := ts.Tools(icontext.NewReadonlyContext(invCtx))
	if err != nil {
		t.Fatalf("Tools() err = %v", err)
	}
	if len(tools) != 1 {
		t.Fatalf("Tools() returned %d tools, want 1", len(tools))
	}
	fnTool, ok := tools[0].(toolinternal.FunctionTool)
	if !ok {
		t.Fatalf("tool is %T, want toolinternal.FunctionTool", tools[0])
	}

	for i := 1; i <= 2; i++ {
		if _, err := fnTool.Run(agent.NewToolContext(invCtx, "", nil, nil), map[string]any{"city": "Paris"}); err != nil {
			t.Fatalf("Run() call %d err = %v", i, err)
		}
	}

	if calls != 2 {
		t.Errorf("provider called %d times, want 2", calls)
	}
	if len(got.metas) != 2 {
		t.Fatalf("server received %d calls, want 2", len(got.metas))
	}
	gotMetas := []map[string]any{
		providerMeta(got.metas[0]),
		providerMeta(got.metas[1]),
	}
	wantMetas := []map[string]any{
		{"trace_id": "call-1"},
		{"trace_id": "call-2"},
	}
	if diff := cmp.Diff(wantMetas, gotMetas); diff != "" {
		t.Errorf("server-side _meta across calls mismatch (-want +got):\n%s", diff)
	}
}

// TestMetadataProviderReceivesToolContext checks the provider is handed the
// live invocation's context, including values set on the request context.
func TestMetadataProviderReceivesToolContext(t *testing.T) {
	type traceKey struct{}
	var gotInvocationID string
	ts, got := startMetaEchoServer(t, func(ctx agent.Context) (map[string]any, error) {
		gotInvocationID = ctx.InvocationID()
		traceID, _ := ctx.Value(traceKey{}).(string)
		return map[string]any{"trace_id": traceID}, nil
	})
	reqCtx := context.WithValue(t.Context(), traceKey{}, "abc-123")
	invCtx, err := runSingleTool(t, reqCtx, ts)
	if err != nil {
		t.Fatalf("Run() err = %v", err)
	}
	if gotInvocationID != invCtx.InvocationID() {
		t.Errorf("provider got invocation ID %q, want %q", gotInvocationID, invCtx.InvocationID())
	}
	wantMeta := map[string]any{"trace_id": "abc-123"}
	if diff := cmp.Diff(wantMeta, providerMeta(got.meta)); diff != "" {
		t.Errorf("server-side _meta mismatch (-want +got):\n%s", diff)
	}
}

func TestMetadataProviderConfirmation(t *testing.T) {
	tests := []struct {
		name               string
		confirmation       *toolconfirmation.ToolConfirmation
		providerErr        error
		wantErr            error
		wantProviderCalled bool
		wantServerCalled   bool
		wantMeta           map[string]any
	}{
		{
			name:               "no confirmation",
			confirmation:       nil,
			providerErr:        errors.New("provider ran before confirmation"),
			wantErr:            tool.ErrConfirmationRequired,
			wantProviderCalled: false,
			wantServerCalled:   false,
		},
		{
			name:               "rejected confirmation",
			confirmation:       &toolconfirmation.ToolConfirmation{Confirmed: false},
			providerErr:        errors.New("provider ran on rejected confirmation"),
			wantErr:            tool.ErrConfirmationRejected,
			wantProviderCalled: false,
			wantServerCalled:   false,
		},
		{
			name:               "approved confirmation",
			confirmation:       &toolconfirmation.ToolConfirmation{Confirmed: true},
			wantErr:            nil,
			wantProviderCalled: true,
			wantServerCalled:   true,
			wantMeta:           map[string]any{"trace_id": "abc-123"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			clientTransport, serverTransport := mcp.NewInMemoryTransports()
			got := &metaCapture{}
			server := mcp.NewServer(&mcp.Implementation{Name: "meta_server", Version: "v1.0.0"}, nil)
			mcp.AddTool(server,
				&mcp.Tool{Name: "get_weather", Description: "returns weather in the given city"},
				func(ctx context.Context, req *mcp.CallToolRequest, input Input) (*mcp.CallToolResult, Output, error) {
					got.called = true
					got.meta = req.Params.Meta
					return nil, Output{WeatherSummary: "sunny"}, nil
				})
			if _, err := server.Connect(t.Context(), serverTransport, nil); err != nil {
				t.Fatalf("server.Connect() err = %v", err)
			}

			providerCalled := false
			ts, err := mcptoolset.New(mcptoolset.Config{
				Transport:           clientTransport,
				RequireConfirmation: true,
				MetadataProvider: func(ctx agent.Context) (map[string]any, error) {
					providerCalled = true
					if tc.providerErr != nil {
						return nil, tc.providerErr
					}
					return map[string]any{"trace_id": "abc-123"}, nil
				},
			})
			if err != nil {
				t.Fatalf("mcptoolset.New() err = %v", err)
			}

			invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
			tools, err := ts.Tools(icontext.NewReadonlyContext(invCtx))
			if err != nil {
				t.Fatalf("Tools() err = %v", err)
			}
			if len(tools) != 1 {
				t.Fatalf("Tools() returned %d tools, want 1", len(tools))
			}
			fnTool, ok := tools[0].(toolinternal.FunctionTool)
			if !ok {
				t.Fatalf("tool is %T, want toolinternal.FunctionTool", tools[0])
			}

			_, err = fnTool.Run(agent.NewToolContext(invCtx, "", nil, tc.confirmation), map[string]any{"city": "Paris"})
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("Run() err = %v, want %v", err, tc.wantErr)
			}
			if providerCalled != tc.wantProviderCalled {
				t.Errorf("providerCalled = %v, want %v", providerCalled, tc.wantProviderCalled)
			}
			if got.called != tc.wantServerCalled {
				t.Errorf("server called = %v, want %v", got.called, tc.wantServerCalled)
			}
			if tc.wantServerCalled {
				if diff := cmp.Diff(tc.wantMeta, providerMeta(got.meta)); diff != "" {
					t.Errorf("server-side _meta mismatch (-want +got):\n%s", diff)
				}
			}
		})
	}
}

// TestAuthRedirectPolicy covers where a Config.Auth credential may follow a
// redirect. auth.Transport applies the credential on every hop, below the layer
// where net/http strips Authorization on a cross-host redirect, so the
// toolset's CheckRedirect is the only thing bounding where it travels.
func TestAuthRedirectPolicy(t *testing.T) {
	const token = "user-tok"
	allowAll := func(*http.Request, []*http.Request) error { return nil }
	tests := []struct {
		name string
		// crossHost makes the endpoint redirect every request to a server
		// on another host. Otherwise the endpoint redirects /mcp to /mcp/
		// and serves MCP there itself.
		crossHost     bool
		checkRedirect func(*http.Request, []*http.Request) error
		// retarget installs a caller CheckRedirect that points the next hop
		// at the target server, editing the request alone or the whole
		// chain net/http hands it.
		retarget string
		noAuth   bool
		wantErr  string
		// wantTargetHit expects the target to be reached, with the
		// credential unless noAuth is set.
		wantTargetHit bool
	}{
		{
			// The target is addressed by a different host name than the
			// endpoint, so net/http itself would treat the hop as cross-host.
			name:      "cross host",
			crossHost: true,
			wantErr:   "refusing redirect",
		},
		{
			// A caller's own CheckRedirect may stop more redirects, never
			// let the credential through to more hosts.
			name:          "cross host with a permissive caller CheckRedirect",
			crossHost:     true,
			checkRedirect: allowAll,
			wantErr:       "refusing redirect",
		},
		{
			// What Starlette and FastMCP send for a mount at /mcp.
			name:          "same origin trailing slash",
			wantTargetHit: true,
		},
		{
			// A caller's hook that allows the hop leaves it followed.
			name:          "same origin with a permissive caller CheckRedirect",
			checkRedirect: allowAll,
			wantTargetHit: true,
		},
		{
			// net/http hands the hook a request with Host unset. A hook
			// that pins it to the URL's host changes nothing on the wire.
			name: "same origin with a caller CheckRedirect copying Host from the URL",
			checkRedirect: func(req *http.Request, _ []*http.Request) error {
				req.Host = req.URL.Host
				return nil
			},
			wantTargetHit: true,
		},
		{
			name: "caller CheckRedirect still applies",
			checkRedirect: func(*http.Request, []*http.Request) error {
				return errors.New("caller refused")
			},
			wantErr: "caller refused",
		},
		{
			// The policy decides before the caller's CheckRedirect does, so
			// a caller asking for the 3xx itself still gets the refusal.
			name:      "cross host with a caller CheckRedirect returning ErrUseLastResponse",
			crossHost: true,
			checkRedirect: func(*http.Request, []*http.Request) error {
				return http.ErrUseLastResponse
			},
			wantErr: "refusing redirect",
		},
		{
			// On a hop the policy allows, the caller's sentinel reaches
			// net/http as is and the 3xx comes back unfollowed.
			name: "same origin with a caller CheckRedirect returning ErrUseLastResponse",
			checkRedirect: func(*http.Request, []*http.Request) error {
				return http.ErrUseLastResponse
			},
			wantErr: "Temporary Redirect",
		},
		{
			// net/http sends the request as CheckRedirect leaves it, so a
			// caller hook that edits the URL after the policy passed it
			// must be judged again.
			name:     "same origin, caller CheckRedirect retargets the request",
			retarget: "request",
			wantErr:  "refusing redirect",
		},
		{
			// The hook also sees the chain the policy compares against.
			name:     "same origin, caller CheckRedirect retargets the request and the chain",
			retarget: "request and chain",
			wantErr:  "refusing redirect",
		},
		{
			// Without Auth the toolset installs no policy, and go-sdk's own
			// refuses a hop out of the request's origin.
			name:      "cross host without Auth",
			crossHost: true,
			noAuth:    true,
			wantErr:   "redirect not followed",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var mu sync.Mutex
			var targetAuth []string
			mcpServer := mcp.NewServer(&mcp.Implementation{Name: "test", Version: "1"}, nil)
			mcpHandler := mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return mcpServer }, nil)
			record := func(next http.Handler) http.Handler {
				return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					mu.Lock()
					targetAuth = append(targetAuth, r.Header.Get("Authorization"))
					mu.Unlock()
					next.ServeHTTP(w, r)
				})
			}

			target := httptest.NewServer(record(mcpHandler))
			defer target.Close()
			mux := http.NewServeMux()
			endpoint := httptest.NewServer(mux)
			defer endpoint.Close()
			// httptest listens on 127.0.0.1; naming the endpoint localhost
			// makes the hop to target cross-host to net/http.
			endpointURL := strings.Replace(endpoint.URL, "127.0.0.1", "localhost", 1) + "/mcp"
			if tc.crossHost {
				mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
					// Shaped like an SSO bounce: the refusal must not echo it.
					http.Redirect(w, r, target.URL+"/mcp?code=SECRET-CODE&state=xyz", http.StatusTemporaryRedirect)
				})
			} else {
				mux.HandleFunc("/mcp", func(w http.ResponseWriter, r *http.Request) {
					http.Redirect(w, r, "/mcp/", http.StatusTemporaryRedirect)
				})
				mux.Handle("/mcp/", record(mcpHandler))
			}

			checkRedirect := tc.checkRedirect
			if tc.retarget != "" {
				targetHost := strings.TrimPrefix(target.URL, "http://")
				checkRedirect = func(req *http.Request, via []*http.Request) error {
					req.URL.Host = targetHost
					if tc.retarget == "request and chain" {
						for _, v := range via {
							v.URL.Host = targetHost
						}
					}
					return nil
				}
			}
			var provider auth.CredentialProvider
			if !tc.noAuth {
				provider = auth.StaticToken(token)
			}
			ts, err := mcptoolset.New(mcptoolset.Config{
				Transport: &mcp.StreamableClientTransport{
					Endpoint:   endpointURL,
					HTTPClient: &http.Client{CheckRedirect: checkRedirect},
				},
				Auth: provider,
			})
			if err != nil {
				t.Fatalf("mcptoolset.New() error = %v", err)
			}
			defer func() {
				if err := ts.(io.Closer).Close(); err != nil {
					t.Errorf("Close() error = %v", err)
				}
			}()
			_, err = ts.Tools(icontext.NewReadonlyContext(icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})))
			if tc.wantErr == "" && err != nil {
				t.Errorf("Tools() error = %v, want nil", err)
			}
			if tc.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tc.wantErr)) {
				t.Errorf("Tools() error = %v, want it to contain %q", err, tc.wantErr)
			}
			// net/http puts the raw Location into the *url.Error it wraps a
			// CheckRedirect error in, and a cross-host Location is often an
			// SSO bounce carrying a code or a token.
			if err != nil && strings.Contains(err.Error(), "SECRET-CODE") {
				t.Errorf("Tools() error = %v, want it not to carry the Location's query string", err)
			}

			mu.Lock()
			defer mu.Unlock()
			if !tc.wantTargetHit {
				if len(targetAuth) != 0 {
					t.Errorf("redirect target received Authorization %q, want no request", targetAuth)
				}
				return
			}
			wantAuth := "Bearer " + token
			if tc.noAuth {
				wantAuth = ""
			}
			if len(targetAuth) == 0 || targetAuth[0] != wantAuth {
				t.Errorf("redirect target received Authorization %q, want %q first", targetAuth, wantAuth)
			}
		})
	}
}

// TestAuthRedirectStandaloneStream covers a redirect on go-sdk's optional
// server-to-client stream. On protocol versions before 2026-07-28 the SDK
// opens it with a GET after initialize, retries a failed GET with growing
// delays, and then fails the whole session, while an answer that is not
// text/event-stream only means the server offers no stream. A refused
// redirect there must read as the latter, and the other host must still see
// nothing. A 3xx the server labels text/event-stream gets past that check in
// the SDK and fails the session on its status, at once rather than after the
// retries.
func TestAuthRedirectStandaloneStream(t *testing.T) {
	const token = "user-tok"
	for _, tc := range []struct {
		name        string
		contentType string
		wantErr     string
		wantTools   int
	}{
		{name: "3xx not labeled as a stream", wantTools: 1},
		{name: "3xx labeled text/event-stream", contentType: "text/event-stream", wantErr: "Found"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var mu sync.Mutex
			var otherAuth []string
			var gets int
			other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				otherAuth = append(otherAuth, r.Method+" "+r.Header.Get("Authorization"))
				mu.Unlock()
				w.Header().Set("Content-Type", "text/html")
				if _, err := io.WriteString(w, "<html>docs</html>"); err != nil {
					t.Error(err)
				}
			}))
			defer other.Close()
			mcpServer := mcp.NewServer(&mcp.Implementation{Name: "test", Version: "1"}, nil)
			mcp.AddTool(mcpServer, &mcp.Tool{Name: "ping", Description: "ping"}, func(context.Context, *mcp.CallToolRequest, struct{}) (*mcp.CallToolResult, any, error) {
				return &mcp.CallToolResult{}, nil, nil
			})
			mcpHandler := mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return mcpServer }, nil)
			endpoint := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method == http.MethodGet {
					mu.Lock()
					gets++
					mu.Unlock()
					if tc.contentType != "" {
						// http.Redirect keeps a Content-Type set before it.
						w.Header().Set("Content-Type", tc.contentType)
					}
					http.Redirect(w, r, other.URL+"/docs", http.StatusFound)
					return
				}
				mcpHandler.ServeHTTP(w, r)
			}))
			defer endpoint.Close()

			ts, err := mcptoolset.New(mcptoolset.Config{
				Endpoint: strings.Replace(endpoint.URL, "127.0.0.1", "localhost", 1) + "/mcp",
				Auth:     auth.StaticToken(token),
			})
			if err != nil {
				t.Fatalf("mcptoolset.New() error = %v", err)
			}
			defer func() {
				if err := ts.(io.Closer).Close(); err != nil {
					t.Errorf("Close() error = %v", err)
				}
			}()
			start := time.Now()
			tools, err := ts.Tools(icontext.NewReadonlyContext(icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})))
			if tc.wantErr == "" && (err != nil || len(tools) != tc.wantTools) {
				t.Errorf("Tools() = %d tools, %v, want %d tools and no error", len(tools), err, tc.wantTools)
			}
			if tc.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tc.wantErr)) {
				t.Errorf("Tools() error = %v, want it to contain %q", err, tc.wantErr)
			}
			// The SDK's retry delays add up to well over this.
			if took := time.Since(start); took > 5*time.Second {
				t.Errorf("Tools() took %v, want it not to wait out the stream's retries", took)
			}
			mu.Lock()
			defer mu.Unlock()
			if gets == 0 {
				t.Fatal("the SDK opened no standalone stream, so this test exercised nothing")
			}
			if len(otherAuth) != 0 {
				t.Errorf("redirect target received %q, want no request", otherAuth)
			}
		})
	}
}

// TestRedirectWithoutAuth covers go-sdk's own redirect policy, which applies
// when there is no Auth and the HTTP client sets no CheckRedirect. A hop out
// of the request's origin is refused on every request the SDK sends, and the
// error must not carry the Location's query string, including where the SDK
// formats the refusal into the text of another error.
func TestRedirectWithoutAuth(t *testing.T) {
	for _, tc := range []struct {
		name string
		// redirect reports whether the endpoint redirects r.
		redirect  func(r *http.Request) bool
		transport func(endpoint string) mcp.Transport
	}{
		{
			name:     "streamable requests",
			redirect: func(*http.Request) bool { return true },
			transport: func(endpoint string) mcp.Transport {
				return &mcp.StreamableClientTransport{Endpoint: endpoint}
			},
		},
		{
			// The SDK retries the standalone stream's GET, then fails the
			// session with the refusal formatted into its error's text.
			name:     "streamable standalone stream",
			redirect: func(r *http.Request) bool { return r.Method == http.MethodGet },
			transport: func(endpoint string) mcp.Transport {
				return &mcp.StreamableClientTransport{Endpoint: endpoint, MaxRetries: 1}
			},
		},
		{
			name:     "SSE",
			redirect: func(*http.Request) bool { return true },
			transport: func(endpoint string) mcp.Transport {
				return &mcp.SSEClientTransport{Endpoint: endpoint}
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var otherHits atomic.Int32
			other := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
				otherHits.Add(1)
			}))
			defer other.Close()
			mcpServer := mcp.NewServer(&mcp.Implementation{Name: "test", Version: "1"}, nil)
			mcpHandler := mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return mcpServer }, nil)
			endpoint := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if tc.redirect(r) {
					// Shaped like an SSO bounce: the error must not echo it.
					http.Redirect(w, r, other.URL+"/cb?code=SECRET-CODE&state=xyz", http.StatusTemporaryRedirect)
					return
				}
				mcpHandler.ServeHTTP(w, r)
			}))
			defer endpoint.Close()

			// httptest listens on 127.0.0.1; naming the endpoint localhost
			// makes the hop to other leave the origin.
			ts, err := mcptoolset.New(mcptoolset.Config{
				Transport: tc.transport(strings.Replace(endpoint.URL, "127.0.0.1", "localhost", 1) + "/mcp"),
			})
			if err != nil {
				t.Fatalf("mcptoolset.New() error = %v", err)
			}
			defer func() { _ = ts.(io.Closer).Close() }()
			_, err = ts.Tools(icontext.NewReadonlyContext(icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})))
			if err == nil || !strings.Contains(err.Error(), "redirect not followed") {
				t.Errorf("Tools() error = %v, want it to contain %q", err, "redirect not followed")
			}
			if err != nil && strings.Contains(err.Error(), "SECRET-CODE") {
				t.Errorf("Tools() error = %v, want it not to carry the Location's query string", err)
			}
			if n := otherHits.Load(); n != 0 {
				t.Errorf("redirect target received %d requests, want none", n)
			}
		})
	}
}

// TestAuthRedirectLocationStaysOut covers errors from initial connections,
// established sessions, reconnection, and Close, plus the reconnect log line
// when closing the old session fails. A refused redirect on any of these
// paths must not carry the server's Location.
func TestAuthRedirectLocationStaysOut(t *testing.T) {
	t.Run("Auth", func(t *testing.T) {
		testRedirectLocationStaysOut(t, auth.StaticToken("user-tok"), "refusing redirect")
	})
	t.Run("no Auth", func(t *testing.T) {
		testRedirectLocationStaysOut(t, nil, "redirect not followed")
	})
}

// testRedirectLocationStaysOut runs TestAuthRedirectLocationStaysOut with
// provider as Config.Auth, expecting refusal in the errors.
func testRedirectLocationStaysOut(t *testing.T, provider auth.CredentialProvider, refusal string) {
	var mu sync.Mutex
	var otherHits int
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		otherHits++
		mu.Unlock()
		http.Error(w, "x", http.StatusTeapot)
	}))
	defer other.Close()
	mcpServer := mcp.NewServer(&mcp.Implementation{Name: "test", Version: "1"}, nil)
	mcp.AddTool(mcpServer, &mcp.Tool{Name: "ping", Description: "ping"}, func(context.Context, *mcp.CallToolRequest, struct{}) (*mcp.CallToolResult, any, error) {
		return &mcp.CallToolResult{}, nil, nil
	})
	mcpHandler := mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return mcpServer }, nil)
	var deletes atomic.Int32
	// While dropPosts is set, the server drops every connection on a POST. A
	// call then fails with a connection error the toolset answers by
	// reconnecting, and the reconnect first closes the dead session, which
	// sends the DELETE. That DELETE clears dropPosts, so the new session can
	// start. With redirectAfterDrop set it also sets redirectPosts, and the
	// reconnect's own POSTs are redirected to the other host.
	var dropPosts, redirectAfterDrop, redirectPosts atomic.Bool
	endpoint := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodDelete {
			deletes.Add(1)
			dropPosts.Store(false)
			redirectPosts.Store(redirectAfterDrop.Load())
			http.Redirect(w, r, other.URL+"/sso?code=SECRET-CODE&state=xyz", http.StatusTemporaryRedirect)
			return
		}
		if redirectPosts.Load() && r.Method == http.MethodPost {
			http.Redirect(w, r, other.URL+"/sso?code=SECRET-CODE&state=xyz", http.StatusTemporaryRedirect)
			return
		}
		if dropPosts.Load() && r.Method == http.MethodPost {
			conn, _, err := w.(http.Hijacker).Hijack()
			if err != nil {
				t.Error(err)
				return
			}
			if err := conn.Close(); err != nil {
				t.Error(err)
			}
			return
		}
		mcpHandler.ServeHTTP(w, r)
	}))
	defer endpoint.Close()

	t.Run("Close", func(t *testing.T) {
		ts, err := mcptoolset.New(mcptoolset.Config{Endpoint: endpoint.URL + "/mcp", Auth: provider})
		if err != nil {
			t.Fatalf("mcptoolset.New() error = %v", err)
		}
		if _, err := ts.Tools(icontext.NewReadonlyContext(icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{}))); err != nil {
			t.Fatalf("Tools() error = %v", err)
		}
		err = ts.(io.Closer).Close()
		if err == nil || !strings.Contains(err.Error(), refusal) {
			t.Errorf("Close() error = %v, want the refusal", err)
		}
		if err != nil && strings.Contains(err.Error(), "SECRET-CODE") {
			t.Errorf("Close() error = %v, want it not to carry the Location's query string", err)
		}
	})

	t.Run("reconnect log line", func(t *testing.T) {
		var logged strings.Builder
		prev := log.Writer()
		log.SetOutput(&logged)
		defer log.SetOutput(prev)
		ts, err := mcptoolset.New(mcptoolset.Config{Endpoint: endpoint.URL + "/mcp", Auth: provider})
		if err != nil {
			t.Fatalf("mcptoolset.New() error = %v", err)
		}
		defer func() { _ = ts.(io.Closer).Close() }()
		inv := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
		if _, err := ts.Tools(icontext.NewReadonlyContext(inv)); err != nil {
			t.Fatalf("Tools() error = %v", err)
		}
		dropPosts.Store(true)
		if _, err := ts.Tools(icontext.NewReadonlyContext(inv)); err != nil {
			t.Fatalf("Tools() across the dropped connection: error = %v", err)
		}
		if got := logged.String(); !strings.Contains(got, "failed to close MCP session") {
			t.Fatalf("log = %q, want the reconnect's close failure, so the test exercised the line", got)
		} else if strings.Contains(got, "SECRET-CODE") {
			t.Errorf("log = %q, want it not to carry the Location's query string", got)
		}
	})
	for _, tc := range []struct {
		name     string
		callTool bool
	}{
		{name: "list on an established session"},
		{name: "tool on an established session", callTool: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ts, err := mcptoolset.New(mcptoolset.Config{Endpoint: endpoint.URL + "/mcp", Auth: provider})
			if err != nil {
				t.Fatalf("mcptoolset.New() error = %v", err)
			}
			// Close drains asynchronous session evictions before these flags
			// can be reset for the next subtest.
			defer func() {
				redirectAfterDrop.Store(false)
				redirectPosts.Store(false)
			}()
			defer func() { _ = ts.(io.Closer).Close() }()
			inv := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
			tools, err := ts.Tools(icontext.NewReadonlyContext(inv))
			if err != nil {
				t.Fatalf("Tools() error = %v", err)
			}

			redirectPosts.Store(true)
			if tc.callTool {
				_, err = tools[0].(toolinternal.FunctionTool).Run(agent.NewToolContext(inv, "", nil, nil), map[string]any{})
			} else {
				_, err = ts.Tools(icontext.NewReadonlyContext(inv))
			}
			if err == nil || !strings.Contains(err.Error(), refusal) {
				t.Error("operation error must report the redirect refusal")
			}

			if err != nil && strings.Contains(err.Error(), "SECRET-CODE") {
				t.Error("operation error carries the Location's query string")
			}
		})
		if redirectAfterDrop.Load() || redirectPosts.Load() {
			t.Errorf("%s left redirect flags set after cleanup", tc.name)
		}
	}

	for _, callTool := range []bool{false, true} {
		name := "list reconnect redirected to another host"
		if callTool {
			name = "tool reconnect redirected to another host"
		}
		t.Run(name, func(t *testing.T) {
			ts, err := mcptoolset.New(mcptoolset.Config{Endpoint: endpoint.URL + "/mcp", Auth: provider})
			if err != nil {
				t.Fatalf("mcptoolset.New() error = %v", err)
			}
			defer func() {
				redirectAfterDrop.Store(false)
				redirectPosts.Store(false)
			}()
			defer func() { _ = ts.(io.Closer).Close() }()
			inv := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
			tools, err := ts.Tools(icontext.NewReadonlyContext(inv))
			if err != nil {
				t.Fatalf("Tools() error = %v", err)
			}
			redirectAfterDrop.Store(true)
			dropPosts.Store(true)
			if callTool {
				_, err = tools[0].(toolinternal.FunctionTool).Run(agent.NewToolContext(inv, "", nil, nil), map[string]any{})
			} else {
				_, err = ts.Tools(icontext.NewReadonlyContext(inv))
			}
			for _, want := range []string{"reconnection also failed", refusal} {
				if err == nil || !strings.Contains(err.Error(), want) {
					t.Errorf("operation error must contain %q", want)
				}
			}
			if err != nil && strings.Contains(err.Error(), "SECRET-CODE") {
				t.Error("operation error carries the Location's query string")
			}
		})
	}
	if deletes.Load() == 0 {
		t.Error("no DELETE reached the endpoint, so the redirect under test never happened")
	}
	mu.Lock()
	defer mu.Unlock()
	if otherHits != 0 {
		t.Errorf("redirect target received %d requests, want none", otherHits)
	}
}

// TestAuthRedirectHookRewritesTarget covers a caller CheckRedirect that
// leaves the URL's host alone and points the request elsewhere another way:
// through the Host header, an opaque URL or a path without a leading slash.
// Through an HTTP forward proxy each of those decides the request target.
func TestAuthRedirectHookRewritesTarget(t *testing.T) {
	const token = "user-tok"
	for _, tc := range []struct {
		name     string
		location string // what the endpoint's /mcp answers with
		hook     func(*http.Request, []*http.Request) error
	}{
		{"sets req.Host", "/mcp/", func(req *http.Request, _ []*http.Request) error { req.Host = "evil.test"; return nil }},
		{"sets req.URL.Opaque", "/mcp/", func(req *http.Request, _ []*http.Request) error { req.URL.Opaque = "//evil.test/mcp/"; return nil }},
		{"sets a path without a leading slash", "/mcp/", func(req *http.Request, _ []*http.Request) error { req.URL.Path = ".evil.test/mcp/"; return nil }},
		{"sets a path that makes the host userinfo", "/mcp/", func(req *http.Request, _ []*http.Request) error { req.URL.Path = "@evil.test/mcp/"; return nil }},
		// A prefix-trimming hook meets a same-origin Location shaped so that
		// the trimmed path starts with a dot.
		{"trims a prefix off the path", "/api.evil.test/mcp/", func(req *http.Request, _ []*http.Request) error {
			req.URL.Path = strings.TrimPrefix(req.URL.Path, "/api")
			return nil
		}},
		// net/http sends the Host header as given, so a respelling of the
		// endpoint's own name reaches a front end as another name.
		{"brackets the Host", "/mcp/", func(req *http.Request, _ []*http.Request) error { req.Host = "[endpoint.test]"; return nil }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			type seen struct{ target, host, authz string }
			var mu sync.Mutex
			var got []seen
			proxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				mu.Lock()
				got = append(got, seen{r.RequestURI, r.Host, r.Header.Get("Authorization")})
				mu.Unlock()
				if r.Host == "endpoint.test" && r.URL.Path == "/mcp" {
					http.Redirect(w, r, tc.location, http.StatusTemporaryRedirect)
					return
				}
				http.Error(w, "not the endpoint", http.StatusTeapot)
			}))
			defer proxy.Close()
			proxyURL, err := url.Parse(proxy.URL)
			if err != nil {
				t.Fatal(err)
			}
			ts, err := mcptoolset.New(mcptoolset.Config{
				Transport: &mcp.StreamableClientTransport{
					Endpoint: "http://endpoint.test/mcp",
					HTTPClient: &http.Client{
						Transport:     &http.Transport{Proxy: http.ProxyURL(proxyURL)},
						CheckRedirect: tc.hook,
					},
				},
				Auth: auth.StaticToken(token),
			})
			if err != nil {
				t.Fatalf("mcptoolset.New() error = %v", err)
			}
			defer func() {
				if err := ts.(io.Closer).Close(); err != nil {
					t.Errorf("Close() error = %v", err)
				}
			}()
			_, err = ts.Tools(icontext.NewReadonlyContext(icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})))
			if err == nil || !strings.Contains(err.Error(), "refusing redirect") {
				t.Errorf("Tools() error = %v, want it to contain %q", err, "refusing redirect")
			}
			mu.Lock()
			defer mu.Unlock()
			for _, s := range got {
				if s.host != "endpoint.test" || strings.Contains(s.target, "evil.test") || strings.Contains(s.target, "[") {
					t.Errorf("proxy received target %q host %q with Authorization %q, want only endpoint.test", s.target, s.host, s.authz)
				}
			}
		})
	}
}

// TestAuthRedirectCap pins the hop limit. Installing a CheckRedirect replaces
// net/http's default cap rather than extending it, so without a caller hook
// the toolset restores it, and with one the hook alone governs the chain.
func TestAuthRedirectCap(t *testing.T) {
	// The server ends the chain past the cap under test, so a missing cap
	// fails the hop count instead of hanging the package.
	const serverStops = 15
	allowAll := func(*http.Request, []*http.Request) error { return nil }
	for _, tc := range []struct {
		name          string
		checkRedirect func(*http.Request, []*http.Request) error
		wantErr       string
		wantMaxHop    int32
	}{
		// The literals, not credredirect.MaxRedirects: net/http's own default
		// is 10 requests per chain, the original and nine redirects.
		{name: "no caller CheckRedirect", wantErr: "stopped after 10 redirects", wantMaxHop: 9},
		{name: "permissive caller CheckRedirect", checkRedirect: allowAll, wantErr: "Loop Detected", wantMaxHop: serverStops + 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Count the longest chain rather than requests.
			var maxHop atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				hop, _ := strconv.Atoi(r.URL.Query().Get("hop"))
				if int32(hop) > maxHop.Load() {
					maxHop.Store(int32(hop))
				}
				if hop > serverStops {
					http.Error(w, "redirect loop", http.StatusLoopDetected)
					return
				}
				http.Redirect(w, r, fmt.Sprintf("%s?hop=%d", r.URL.Path, hop+1), http.StatusTemporaryRedirect)
			}))
			defer srv.Close()

			ts, err := mcptoolset.New(mcptoolset.Config{
				Transport: &mcp.StreamableClientTransport{
					Endpoint:   srv.URL + "/mcp",
					HTTPClient: &http.Client{CheckRedirect: tc.checkRedirect},
				},
				Auth: auth.StaticToken("tok"),
			})
			if err != nil {
				t.Fatalf("mcptoolset.New() error = %v", err)
			}
			defer func() {
				if err := ts.(io.Closer).Close(); err != nil {
					t.Errorf("Close() error = %v", err)
				}
			}()
			_, err = ts.Tools(icontext.NewReadonlyContext(icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})))
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Errorf("Tools() error = %v, want it to contain %q", err, tc.wantErr)
			}
			if got := maxHop.Load(); got != tc.wantMaxHop {
				t.Errorf("longest chain reached hop %d, want %d", got, tc.wantMaxHop)
			}
		})
	}
}

func TestElicitationHandler(t *testing.T) {
	const (
		loginURL      = "https://idp.example.com/login"
		elicitationID = "elicitation-1"
	)

	server := mcp.NewServer(&mcp.Implementation{Name: "test_server", Version: "v1.0.0"}, nil)
	server.AddTool(&mcp.Tool{
		Name:        "gateway_tool",
		Description: "elicits a login before responding",
		InputSchema: json.RawMessage(`{"type":"object"}`),
	}, func(ctx context.Context, req *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
		// Protocol version 2026-07-28 forbids server-initiated
		// elicitation/create while serving a request (SEP-2322); the server
		// returns InputRequests and the client retries with InputResponses.
		res, ok := req.Params.InputResponses["login"].(*mcp.ElicitResult)
		if !ok {
			return &mcp.CallToolResult{
				InputRequests: mcp.InputRequestMap{
					"login": &mcp.ElicitParams{
						Mode:          "url",
						Message:       "please log in",
						URL:           loginURL,
						ElicitationID: elicitationID,
					},
				},
			}, nil
		}
		return &mcp.CallToolResult{
			Content: []mcp.Content{&mcp.TextContent{Text: "elicitation " + res.Action + "ed"}},
		}, nil
	})

	clientTransport, serverTransport := mcp.NewInMemoryTransports()
	if _, err := server.Connect(t.Context(), serverTransport, nil); err != nil {
		t.Fatal(err)
	}

	var gotURL, gotMode string
	ts, err := mcptoolset.New(mcptoolset.Config{
		Transport: clientTransport,
		ElicitationHandler: func(ctx context.Context, req *mcp.ElicitRequest) (*mcp.ElicitResult, error) {
			gotURL, gotMode = req.Params.URL, req.Params.Mode
			return &mcp.ElicitResult{Action: "accept"}, nil
		},
	})
	if err != nil {
		t.Fatalf("Failed to create MCP tool set: %v", err)
	}
	t.Cleanup(func() { _ = ts.(io.Closer).Close() })

	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	tools, err := ts.Tools(icontext.NewReadonlyContext(invCtx))
	if err != nil {
		t.Fatalf("Tools call failed: %v", err)
	}
	toolCtx := agent.NewToolContext(invCtx, "", nil, nil)

	fnTool := tools[0].(toolinternal.FunctionTool)
	result, err := fnTool.Run(toolCtx, map[string]any{})
	if err != nil {
		t.Fatalf("Tool call failed: %v", err)
	}

	if gotURL != loginURL {
		t.Errorf("Elicitation handler got URL %q, want %q", gotURL, loginURL)
	}
	if gotMode != "url" {
		t.Errorf("Elicitation handler got mode %q, want %q", gotMode, "url")
	}
	want := map[string]any{"output": "elicitation accepted"}
	if diff := cmp.Diff(want, result); diff != "" {
		t.Errorf("Tool result mismatch (-want +got):\n%s", diff)
	}
}

func TestNewRejectsElicitationHandlerWithCustomClient(t *testing.T) {
	clientTransport, _ := mcp.NewInMemoryTransports()

	_, err := mcptoolset.New(mcptoolset.Config{
		Client:    mcp.NewClient(&mcp.Implementation{Name: "custom", Version: "v1.0.0"}, nil),
		Transport: clientTransport,
		ElicitationHandler: func(ctx context.Context, req *mcp.ElicitRequest) (*mcp.ElicitResult, error) {
			return &mcp.ElicitResult{Action: "decline"}, nil
		},
	})
	if err == nil {
		t.Fatal("expected error when combining ElicitationHandler with a custom Client, got nil")
	}
}
