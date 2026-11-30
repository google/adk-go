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
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/modelcontextprotocol/go-sdk/mcp"

	"google.golang.org/adk/v2/auth"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/mcptoolset"
)

type transportConnectFunc func(context.Context) (mcp.Connection, error)

func (f transportConnectFunc) Connect(ctx context.Context) (mcp.Connection, error) {
	return f(ctx)
}

func connectInMemoryToolset(t *testing.T, server *mcp.Server, cfg mcptoolset.Config) tool.Toolset {
	t.Helper()
	ct, st := mcp.NewInMemoryTransports()
	serverSession, err := server.Connect(t.Context(), st, nil)
	if err != nil {
		t.Fatalf("server.Connect() failed: %v", err)
	}
	t.Cleanup(func() { _ = serverSession.Close() })
	cfg.Transport = ct
	ts, err := mcptoolset.New(cfg)
	if err != nil {
		t.Fatalf("mcptoolset.New() failed: %v", err)
	}
	t.Cleanup(func() { _ = ts.(io.Closer).Close() })
	return ts
}

func TestResourceToolset_DirectMethodsAndErrors(t *testing.T) {
	t.Run("listing_cloning_and_not_found", func(t *testing.T) {
		server := mcp.NewServer(&mcp.Implementation{Name: "res_server", Version: "1"}, &mcp.ServerOptions{HasResources: true})
		server.AddResource(&mcp.Resource{Name: "doc", URI: "file:///doc"}, func(_ context.Context, _ *mcp.ReadResourceRequest) (*mcp.ReadResourceResult, error) {
			return &mcp.ReadResourceResult{
				Cacheable: mcp.Cacheable{TTLMs: 60000},
				Contents: []*mcp.ResourceContents{{
					URI:      "file:///doc",
					MIMEType: "application/octet-stream",
					Text:     "txt",
					Blob:     []byte{0x01, 0x02},
					Meta:     mcp.Meta{"m": "orig", "nested": map[string]any{"k": "v"}},
				}},
			}, nil
		})
		readErrSentinel := errors.New("storage offline")
		server.AddResource(&mcp.Resource{Name: "failing", URI: "file:///failing"}, func(_ context.Context, _ *mcp.ReadResourceRequest) (*mcp.ReadResourceResult, error) {
			return nil, readErrSentinel
		})

		listed := []*mcp.Resource{
			{Name: "doc", URI: "file:///doc"},
			{
				Name:        "dup",
				URI:         "file:///first",
				MIMEType:    "text/plain",
				Description: "d",
				Meta:        mcp.Meta{"k": "v", "nested": map[string]any{"x": "y"}},
				Annotations: &mcp.Annotations{Audience: []mcp.Role{"user"}, Priority: 0.5},
				Icons:       []mcp.Icon{{Source: "https://icon/1", Sizes: []string{"16x16"}}},
			},
			{
				Name:        "dup",
				URI:         "file:///second",
				MIMEType:    "text/markdown",
				Description: "d2",
			},
			{Name: "empty_contents", URI: "file:///empty"},
			{Name: "failing", URI: "file:///failing"},
		}
		server.AddReceivingMiddleware(func(next mcp.MethodHandler) mcp.MethodHandler {
			return func(ctx context.Context, method string, req mcp.Request) (mcp.Result, error) {
				if method == "resources/list" {
					return &mcp.ListResourcesResult{
						Cacheable: mcp.Cacheable{TTLMs: 60000},
						Resources: listed,
					}, nil
				}
				if method == "resources/read" {
					if rr, ok := req.(*mcp.ReadResourceRequest); ok && rr != nil && rr.Params != nil && rr.Params.URI == "file:///empty" {
						return &mcp.ReadResourceResult{}, nil
					}
				}
				return next(ctx, method, req)
			}
		})

		ts := connectInMemoryToolset(t, server, mcptoolset.Config{})
		rts, ok := ts.(mcptoolset.ResourceToolset)
		if !ok {
			t.Fatal("mcptoolset.New() does not implement mcptoolset.ResourceToolset")
		}

		var nilCtx context.Context
		names, err := rts.ListResources(nilCtx)
		if err != nil {
			t.Fatalf("ListResources(nil) error = %v, want nil", err)
		}
		wantNames := []string{"doc", "dup", "dup", "empty_contents", "failing"}
		if diff := cmp.Diff(wantNames, names); diff != "" {
			t.Errorf("ListResources(nil) mismatch (-want +got):\n%s", diff)
		}

		// Verify nil Annotations and Icons stay nil when unset on the resource.
		docInfo, err := rts.GetResourceInfo(nilCtx, "doc")
		if err != nil {
			t.Fatalf("GetResourceInfo(nil, \"doc\") error = %v, want nil", err)
		}
		if docInfo.Annotations != nil || docInfo.Icons != nil {
			t.Errorf("GetResourceInfo(nil, \"doc\") Annotations=%v Icons=%v, want both nil", docInfo.Annotations, docInfo.Icons)
		}

		// GetResourceInfo returns the first match on duplicate names and deep-clones all fields.
		info, err := rts.GetResourceInfo(nilCtx, "dup")
		if err != nil {
			t.Fatalf("GetResourceInfo(nil, \"dup\") error = %v, want nil", err)
		}
		wantDup := &mcp.Resource{
			Name:        "dup",
			URI:         "file:///first",
			MIMEType:    "text/plain",
			Description: "d",
			Meta:        mcp.Meta{"k": "v", "nested": map[string]any{"x": "y"}},
			Annotations: &mcp.Annotations{Audience: []mcp.Role{"user"}, Priority: 0.5},
			Icons:       []mcp.Icon{{Source: "https://icon/1", Sizes: []string{"16x16"}}},
		}
		if diff := cmp.Diff(wantDup, info); diff != "" {
			t.Fatalf("GetResourceInfo(nil, \"dup\") mismatch (-want +got):\n%s", diff)
		}
		// Mutate every reference field and confirm cached subsequent calls are unaffected.
		info.Name = "mutated"
		info.Meta["k"] = "mutated"
		info.Meta["nested"].(map[string]any)["x"] = "mutated"
		info.Annotations.Audience[0] = "assistant"
		info.Icons[0].Source = "https://mutated"
		info.Icons[0].Sizes[0] = "99x99"

		info2, err := rts.GetResourceInfo(nilCtx, "dup")
		if err != nil {
			t.Fatalf("second GetResourceInfo(nil, \"dup\") error = %v, want nil", err)
		}
		if diff := cmp.Diff(wantDup, info2); diff != "" {
			t.Errorf("second GetResourceInfo(nil, \"dup\") corrupted by caller mutation (-want +got):\n%s", diff)
		}

		// ReadResource returns deep-cloned copies.
		items, err := rts.ReadResource(nilCtx, "doc")
		if err != nil {
			t.Fatalf("ReadResource(nil, \"doc\") error = %v, want nil", err)
		}
		wantItems := []*mcp.ResourceContents{{
			URI:      "file:///doc",
			MIMEType: "application/octet-stream",
			Text:     "txt",
			Blob:     []byte{0x01, 0x02},
			Meta:     mcp.Meta{"m": "orig", "nested": map[string]any{"k": "v"}},
		}}
		if diff := cmp.Diff(wantItems, items); diff != "" {
			t.Fatalf("ReadResource(nil, \"doc\") mismatch (-want +got):\n%s", diff)
		}
		items[0].Text = "mutated"
		items[0].Blob[0] = 0xff
		items[0].Meta["m"] = "mutated"
		items[0].Meta["nested"].(map[string]any)["k"] = "mutated"
		items[0] = nil

		items2, err := rts.ReadResource(nilCtx, "doc")
		if err != nil {
			t.Fatalf("second ReadResource(nil, \"doc\") error = %v, want nil", err)
		}
		if diff := cmp.Diff(wantItems, items2); diff != "" {
			t.Errorf("second ReadResource(nil, \"doc\") corrupted by caller mutation (-want +got):\n%s", diff)
		}

		// Empty ReadResource contents returns non-nil empty slice.
		emptyItems, err := rts.ReadResource(t.Context(), "empty_contents")
		if err != nil {
			t.Fatalf("ReadResource(ctx, \"empty_contents\") error = %v, want nil", err)
		}
		if emptyItems == nil || len(emptyItems) != 0 {
			t.Errorf("ReadResource(ctx, \"empty_contents\") = %#v, want non-nil empty slice", emptyItems)
		}

		// Absent resource wraps ErrResourceNotFound.
		if _, err := rts.GetResourceInfo(t.Context(), "absent"); !errors.Is(err, mcptoolset.ErrResourceNotFound) {
			t.Errorf("GetResourceInfo(absent) error = %v, want wrapping ErrResourceNotFound", err)
		}
		if _, err := rts.ReadResource(t.Context(), "absent"); !errors.Is(err, mcptoolset.ErrResourceNotFound) {
			t.Errorf("ReadResource(absent) error = %v, want wrapping ErrResourceNotFound", err)
		}

		// ReadResource RPC failure wraps "failed to get resource".
		if _, err := rts.ReadResource(t.Context(), "failing"); err == nil || !strings.Contains(err.Error(), `failed to get resource "failing" from MCP server:`) || !strings.Contains(err.Error(), "storage offline") {
			t.Errorf("ReadResource(failing) error = %v, want wrapped 'failed to get resource \"failing\" from MCP server:' with cause", err)
		}
	})

	t.Run("transport_error_wrapping", func(t *testing.T) {
		transportSentinel := errors.New("dial refused")
		failTransport := transportConnectFunc(func(context.Context) (mcp.Connection, error) {
			return nil, transportSentinel
		})
		ts, err := mcptoolset.New(mcptoolset.Config{Transport: failTransport})
		if err != nil {
			t.Fatalf("mcptoolset.New() error = %v", err)
		}
		t.Cleanup(func() { _ = ts.(io.Closer).Close() })
		rts := ts.(mcptoolset.ResourceToolset)
		for name, call := range map[string]func() error{
			"ListResources":   func() error { _, err := rts.ListResources(t.Context()); return err },
			"GetResourceInfo": func() error { _, err := rts.GetResourceInfo(t.Context(), "doc"); return err },
			"ReadResource":    func() error { _, err := rts.ReadResource(t.Context(), "doc"); return err },
		} {
			err := call()
			if err == nil || !errors.Is(err, transportSentinel) || !strings.Contains(err.Error(), "failed to list resources from MCP server:") {
				t.Errorf("%s error = %v, want wrapping transportSentinel and 'failed to list resources from MCP server:'", name, err)
			}
		}
	})

	t.Run("empty_list_dynamic_uri_and_list_error", func(t *testing.T) {
		var nilCtx context.Context
		emptyServer := mcp.NewServer(&mcp.Implementation{Name: "empty_res", Version: "1"}, &mcp.ServerOptions{HasResources: true})
		emptyTS := connectInMemoryToolset(t, emptyServer, mcptoolset.Config{}).(mcptoolset.ResourceToolset)
		names, err := emptyTS.ListResources(nilCtx)
		if err != nil {
			t.Fatalf("ListResources(nil) on empty server error = %v, want nil", err)
		}
		if names == nil || len(names) != 0 {
			t.Errorf("ListResources(nil) on empty server = %#v, want non-nil []string{}", names)
		}

		// Dynamic URI update across ReadResource calls and list failure wrapping.
		var currentURI atomic.Value
		currentURI.Store("file:///v1")
		var failList atomic.Bool

		dynServer := mcp.NewServer(&mcp.Implementation{Name: "dyn_res", Version: "1"}, &mcp.ServerOptions{HasResources: true})
		dynServer.AddResource(&mcp.Resource{Name: "v1_target", URI: "file:///v1"}, func(_ context.Context, _ *mcp.ReadResourceRequest) (*mcp.ReadResourceResult, error) {
			return &mcp.ReadResourceResult{Contents: []*mcp.ResourceContents{{URI: "file:///v1", Text: "from-v1"}}}, nil
		})
		dynServer.AddResource(&mcp.Resource{Name: "v2_target", URI: "file:///v2"}, func(_ context.Context, _ *mcp.ReadResourceRequest) (*mcp.ReadResourceResult, error) {
			return &mcp.ReadResourceResult{Contents: []*mcp.ResourceContents{{URI: "file:///v2", Text: "from-v2"}}}, nil
		})
		dynServer.AddReceivingMiddleware(func(next mcp.MethodHandler) mcp.MethodHandler {
			return func(ctx context.Context, method string, req mcp.Request) (mcp.Result, error) {
				if method == "resources/list" {
					if failList.Load() {
						return nil, errors.New("catalog unavailable")
					}
					return &mcp.ListResourcesResult{
						Resources: []*mcp.Resource{{Name: "doc", URI: currentURI.Load().(string)}},
					}, nil
				}
				return next(ctx, method, req)
			}
		})

		dynTS := connectInMemoryToolset(t, dynServer, mcptoolset.Config{}).(mcptoolset.ResourceToolset)
		got1, err := dynTS.ReadResource(t.Context(), "doc")
		if err != nil || len(got1) != 1 || got1[0].Text != "from-v1" {
			t.Fatalf("first ReadResource(doc) = %+v, %v; want 'from-v1'", got1, err)
		}
		currentURI.Store("file:///v2")
		got2, err := dynTS.ReadResource(t.Context(), "doc")
		if err != nil || len(got2) != 1 || got2[0].Text != "from-v2" {
			t.Fatalf("second ReadResource(doc) after URI update = %+v, %v; want 'from-v2'", got2, err)
		}

		failList.Store(true)
		for name, call := range map[string]func() error{
			"ListResources":   func() error { _, err := dynTS.ListResources(t.Context()); return err },
			"GetResourceInfo": func() error { _, err := dynTS.GetResourceInfo(t.Context(), "doc"); return err },
			"ReadResource":    func() error { _, err := dynTS.ReadResource(t.Context(), "doc"); return err },
		} {
			err := call()
			if err == nil || !strings.Contains(err.Error(), "failed to list resources from MCP server:") || !strings.Contains(err.Error(), "catalog unavailable") {
				t.Errorf("%s on list failure error = %v, want 'failed to list resources from MCP server: ... catalog unavailable'", name, err)
			}
		}
	})
}

func TestResourceToolset_ReconnectCloseRedirectAndConcurrency(t *testing.T) {
	server := mcp.NewServer(&mcp.Implementation{Name: "res_server", Version: "1"}, &mcp.ServerOptions{HasResources: true})
	mcp.AddTool(server, &mcp.Tool{Name: "get_weather", Description: "weather"}, weatherFunc)
	server.AddResource(&mcp.Resource{Name: "r1", URI: "file:///r1"}, func(_ context.Context, _ *mcp.ReadResourceRequest) (*mcp.ReadResourceResult, error) {
		return &mcp.ReadResourceResult{Contents: []*mcp.ResourceContents{{URI: "file:///r1", Text: "hello"}}}, nil
	})
	t.Cleanup(func() {
		for session := range server.Sessions() {
			_ = session.Close()
		}
	})

	spy := &spyTransport{Transport: &reconnectableTransport{server: server}}
	ts, err := mcptoolset.New(mcptoolset.Config{Transport: spy})
	if err != nil {
		t.Fatalf("mcptoolset.New() failed: %v", err)
	}
	rts := ts.(mcptoolset.ResourceToolset)

	// Initial call opens connection 1.
	names, err := rts.ListResources(t.Context())
	if err != nil || !cmp.Equal(names, []string{"r1"}) {
		t.Fatalf("initial ListResources() = %v, %v; want [\"r1\"], nil", names, err)
	}

	// Drop connection 1; ListResources reconnects once (connection 2).
	if err := spy.lastConn.Close(); err != nil {
		t.Fatalf("Close(conn 1) failed: %v", err)
	}
	names, err = rts.ListResources(t.Context())
	if err != nil || !cmp.Equal(names, []string{"r1"}) {
		t.Fatalf("ListResources() after drop = %v, %v; want [\"r1\"], nil", names, err)
	}
	if spy.connectCount != 2 {
		t.Errorf("connectCount after ListResources reconnect = %d, want 2", spy.connectCount)
	}

	// Drop connection 2; ReadResource reconnects during its operations.
	if err := spy.lastConn.Close(); err != nil {
		t.Fatalf("Close(conn 2) failed: %v", err)
	}
	items, err := rts.ReadResource(t.Context(), "r1")
	if err != nil || len(items) != 1 || items[0].Text != "hello" {
		t.Fatalf("ReadResource() after drop = %+v, %v; want 'hello', nil", items, err)
	}
	if spy.connectCount != 3 {
		t.Errorf("connectCount after ReadResource reconnect = %d, want 3", spy.connectCount)
	}

	// Concurrent ListResources, GetResourceInfo and ReadResource calls.
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			if got, err := rts.ListResources(t.Context()); err != nil || !cmp.Equal(got, []string{"r1"}) {
				t.Errorf("concurrent ListResources() = %v, %v", got, err)
			}
			if info, err := rts.GetResourceInfo(t.Context(), "r1"); err != nil || info.URI != "file:///r1" {
				t.Errorf("concurrent GetResourceInfo() = %+v, %v", info, err)
			}
			if res, err := rts.ReadResource(t.Context(), "r1"); err != nil || len(res) != 1 || res[0].Text != "hello" {
				t.Errorf("concurrent ReadResource() = %+v, %v", res, err)
			}
		})
	}
	wg.Wait()

	// Canceled context propagates context.Canceled.
	canceledCtx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := rts.ListResources(canceledCtx); !errors.Is(err, context.Canceled) {
		t.Errorf("ListResources(canceledCtx) error = %v, want context.Canceled", err)
	}
	if _, err := rts.ReadResource(canceledCtx, "r1"); !errors.Is(err, context.Canceled) {
		t.Errorf("ReadResource(canceledCtx) error = %v, want context.Canceled", err)
	}

	// Close finality: subsequent resource calls return mcp.ErrConnectionClosed and open 0 new connections.
	prevConnects := spy.connectCount
	if err := ts.(io.Closer).Close(); err != nil {
		t.Fatalf("Close() failed: %v", err)
	}
	for name, call := range map[string]func() error{
		"ListResources":   func() error { _, err := rts.ListResources(t.Context()); return err },
		"GetResourceInfo": func() error { _, err := rts.GetResourceInfo(t.Context(), "r1"); return err },
		"ReadResource":    func() error { _, err := rts.ReadResource(t.Context(), "r1"); return err },
	} {
		if err := call(); !errors.Is(err, mcp.ErrConnectionClosed) {
			t.Errorf("%s after Close() error = %v, want mcp.ErrConnectionClosed", name, err)
		}
	}
	if spy.connectCount != prevConnects {
		t.Errorf("connectCount after Close() = %d, want %d (0 new connections)", spy.connectCount, prevConnects)
	}

	// Redirect Location redaction under Config.Auth on ListResources and ReadResource.
	other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "unexpected", http.StatusTeapot)
	}))
	t.Cleanup(other.Close)

	mcpHandler := mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return server }, nil)
	var redirectReads atomic.Bool
	var redirectAll atomic.Bool
	endpoint := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost {
			bodyBytes, _ := io.ReadAll(r.Body)
			r.Body = io.NopCloser(strings.NewReader(string(bodyBytes)))
			if redirectAll.Load() || (redirectReads.Load() && strings.Contains(string(bodyBytes), `"resources/read"`)) {
				http.Redirect(w, r, other.URL+"/callback?code=SECRET_TOKEN", http.StatusTemporaryRedirect)
				return
			}
		}
		mcpHandler.ServeHTTP(w, r)
	}))
	t.Cleanup(endpoint.Close)

	authTS, err := mcptoolset.New(mcptoolset.Config{
		Endpoint: endpoint.URL + "/mcp",
		Auth:     auth.StaticToken("tok"),
	})
	if err != nil {
		t.Fatalf("mcptoolset.New(Auth) failed: %v", err)
	}
	t.Cleanup(func() { _ = authTS.(io.Closer).Close() })
	authRTS := authTS.(mcptoolset.ResourceToolset)

	// Warm session, then redirect resources/read so readResource itself hits the redirect refusal.
	if _, err := authRTS.ListResources(t.Context()); err != nil {
		t.Fatalf("initial auth ListResources() error = %v", err)
	}
	redirectReads.Store(true)
	if _, err := authRTS.ReadResource(t.Context(), "r1"); err == nil || !strings.Contains(err.Error(), "refusing redirect") || strings.Contains(err.Error(), "SECRET_TOKEN") {
		t.Errorf("auth ReadResource() on redirect error = %v, want 'refusing redirect' without SECRET_TOKEN", err)
	}

	redirectAll.Store(true)
	if _, err := authRTS.ListResources(t.Context()); err == nil || !strings.Contains(err.Error(), "refusing redirect") || strings.Contains(err.Error(), "SECRET_TOKEN") {
		t.Errorf("auth ListResources() on redirect error = %v, want 'refusing redirect' without SECRET_TOKEN", err)
	}
}

func TestResourceToolset_PaginationAndReconnectRestart(t *testing.T) {
	server := mcp.NewServer(&mcp.Implementation{Name: "paged_server", Version: "1"}, &mcp.ServerOptions{
		HasResources: true,
		PageSize:     1,
	})
	for _, name := range []string{"p1", "p2", "p3"} {
		uri := "file:///" + name
		body := "text-of-" + name
		server.AddResource(&mcp.Resource{Name: name, URI: uri}, func(_ context.Context, _ *mcp.ReadResourceRequest) (*mcp.ReadResourceResult, error) {
			return &mcp.ReadResourceResult{Contents: []*mcp.ResourceContents{{URI: uri, Text: body}}}, nil
		})
	}
	t.Cleanup(func() {
		for session := range server.Sessions() {
			_ = session.Close()
		}
	})

	var dropOnSecondPageOnce atomic.Bool
	var dropOnEverySecondPage atomic.Bool
	spy := &spyTransport{Transport: &reconnectableTransport{server: server}}
	server.AddReceivingMiddleware(func(next mcp.MethodHandler) mcp.MethodHandler {
		return func(ctx context.Context, method string, req mcp.Request) (mcp.Result, error) {
			if method == "resources/list" {
				if lr, ok := req.(*mcp.ListResourcesRequest); ok && lr != nil && lr.Params != nil && lr.Params.Cursor != "" {
					if dropOnSecondPageOnce.CompareAndSwap(true, false) || dropOnEverySecondPage.Load() {
						_ = spy.lastConn.Close()
						return nil, mcp.ErrConnectionClosed
					}
				}
			}
			return next(ctx, method, req)
		}
	})

	ts, err := mcptoolset.New(mcptoolset.Config{Transport: spy})
	if err != nil {
		t.Fatalf("mcptoolset.New() failed: %v", err)
	}
	t.Cleanup(func() { _ = ts.(io.Closer).Close() })
	rts := ts.(mcptoolset.ResourceToolset)

	names, err := rts.ListResources(t.Context())
	if err != nil {
		t.Fatalf("ListResources() error = %v", err)
	}
	if diff := cmp.Diff([]string{"p1", "p2", "p3"}, names); diff != "" {
		t.Fatalf("ListResources() mismatch (-want +got):\n%s", diff)
	}

	info, err := rts.GetResourceInfo(t.Context(), "p3")
	if err != nil || info.URI != "file:///p3" {
		t.Fatalf("GetResourceInfo(\"p3\") = %+v, %v; want URI 'file:///p3'", info, err)
	}

	contents, err := rts.ReadResource(t.Context(), "p3")
	if err != nil || len(contents) != 1 || contents[0].Text != "text-of-p3" {
		t.Fatalf("ReadResource(\"p3\") = %+v, %v; want 'text-of-p3'", contents, err)
	}

	// Single mid-pagination disconnect restarts from page 1 without duplicating "p1".
	dropOnSecondPageOnce.Store(true)
	namesAfterDrop, err := rts.ListResources(t.Context())
	if err != nil {
		t.Fatalf("ListResources() across mid-pagination disconnect error = %v", err)
	}
	if diff := cmp.Diff([]string{"p1", "p2", "p3"}, namesAfterDrop); diff != "" {
		t.Errorf("ListResources() after mid-pagination reconnect mismatch (-want +got):\n%s", diff)
	}

	// Second mid-pagination disconnect in the same call fails cleanly instead of looping forever.
	dropOnEverySecondPage.Store(true)
	if _, err := rts.ListResources(t.Context()); err == nil || !strings.Contains(err.Error(), "connection lost again after reconnection") {
		t.Errorf("ListResources() on repeated mid-pagination disconnect error = %v, want 'connection lost again after reconnection'", err)
	}
}

func TestResourceToolset_RepeatedCursorFails(t *testing.T) {
	tests := []struct {
		name       string
		nextCursor func(in string) string
		wantCursor string
		maxCalls   int32
	}{
		{
			name: "self_loop",
			nextCursor: func(string) string {
				return "loop"
			},
			wantCursor: "loop",
			maxCalls:   2,
		},
		{
			name: "two_step_cycle",
			nextCursor: func(in string) string {
				switch in {
				case "":
					return "c1"
				case "c1":
					return "c2"
				default:
					return "c1"
				}
			},
			wantCursor: "c1",
			maxCalls:   3,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			server := mcp.NewServer(&mcp.Implementation{Name: "loop_server", Version: "1"}, &mcp.ServerOptions{HasResources: true})
			server.AddReceivingMiddleware(func(next mcp.MethodHandler) mcp.MethodHandler {
				return func(ctx context.Context, method string, req mcp.Request) (mcp.Result, error) {
					if method == "resources/list" {
						if calls.Add(1) > tc.maxCalls+2 {
							return nil, errors.New("safety cap reached")
						}
						in := ""
						if lr, ok := req.(*mcp.ListResourcesRequest); ok && lr != nil && lr.Params != nil {
							in = lr.Params.Cursor
						}
						return &mcp.ListResourcesResult{
							Resources:  []*mcp.Resource{{Name: "a", URI: "file:///a"}},
							NextCursor: tc.nextCursor(in),
						}, nil
					}
					return next(ctx, method, req)
				}
			})

			rts := connectInMemoryToolset(t, server, mcptoolset.Config{}).(mcptoolset.ResourceToolset)

			var nilCtx context.Context
			_, err := rts.ListResources(nilCtx)
			if err == nil || !strings.Contains(err.Error(), "repeated pagination cursor") || !strings.Contains(err.Error(), tc.wantCursor) {
				t.Fatalf("ListResources(nil) error = %v, want error containing 'repeated pagination cursor' and %q", err, tc.wantCursor)
			}
			if got := calls.Load(); got != tc.maxCalls {
				t.Errorf("resources/list call count = %d, want %d", got, tc.maxCalls)
			}
		})
	}
}

func TestResourceToolset_ReadResourceEmptyURI(t *testing.T) {
	var readCalls atomic.Int32
	server := mcp.NewServer(&mcp.Implementation{Name: "empty_uri_server", Version: "1"}, &mcp.ServerOptions{HasResources: true})
	server.AddReceivingMiddleware(func(next mcp.MethodHandler) mcp.MethodHandler {
		return func(ctx context.Context, method string, req mcp.Request) (mcp.Result, error) {
			switch method {
			case "resources/list":
				return &mcp.ListResourcesResult{
					Resources: []*mcp.Resource{{Name: "no_uri", URI: ""}},
				}, nil
			case "resources/read":
				readCalls.Add(1)
				return &mcp.ReadResourceResult{
					Contents: []*mcp.ResourceContents{{URI: "", Text: "unexpected"}},
				}, nil
			}
			return next(ctx, method, req)
		}
	})

	rts := connectInMemoryToolset(t, server, mcptoolset.Config{}).(mcptoolset.ResourceToolset)

	_, err := rts.ReadResource(t.Context(), "no_uri")
	if err == nil || !strings.Contains(err.Error(), `resource "no_uri" has no URI`) {
		t.Fatalf("ReadResource(\"no_uri\") error = %v, want error containing 'resource \"no_uri\" has no URI'", err)
	}
	if errors.Is(err, mcptoolset.ErrResourceNotFound) {
		t.Errorf("ReadResource(\"no_uri\") error = %v, must not wrap ErrResourceNotFound", err)
	}
	if got := readCalls.Load(); got != 0 {
		t.Errorf("resources/read call count = %d, want 0", got)
	}
}
