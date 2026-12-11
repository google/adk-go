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

package mcptoolset

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"net/url"
	"sync"

	"github.com/modelcontextprotocol/go-sdk/mcp"
	"golang.org/x/sync/semaphore"

	"google.golang.org/adk/internal/version"
)

// MCPClient abstracts MCP session operations for easier connection management.
type MCPClient interface {
	CallTool(context.Context, *mcp.CallToolParams) (*mcp.CallToolResult, error)
	ListTools(context.Context) ([]*mcp.Tool, error)
}

// connectionRefresher wraps an MCP client/transport and handles automatic reconnection.
// It implements MCPClient and transparently retries operations after reconnecting
// when the underlying session fails.
type connectionRefresher struct {
	client    *mcp.Client
	transport mcp.Transport

	// Session initialization and refresh perform network I/O. Waiters must be
	// able to leave when their own context ends without interrupting the owner.
	mu      *semaphore.Weighted
	session *mcp.ClientSession
	closed  bool

	closeOnce sync.Once
	closeErr  error
	dropping  sync.WaitGroup // sessions closing after drop
}

// refreshableErrors is a list of errors that should trigger a connection refresh.
var refreshableErrors = []error{
	mcp.ErrConnectionClosed,
	mcp.ErrSessionMissing,
	io.ErrClosedPipe,
	io.EOF,
}

// newConnectionRefresher creates a new connectionRefresher with the given client and transport.
// If client is nil, a default MCP client will be created.
func newConnectionRefresher(client *mcp.Client, transport mcp.Transport) *connectionRefresher {
	if client == nil {
		client = mcp.NewClient(&mcp.Implementation{Name: "adk-mcp-client", Version: version.Version}, nil)
	}
	return &connectionRefresher{
		client:    client,
		transport: transport,
		mu:        semaphore.NewWeighted(1),
	}
}

func (c *connectionRefresher) Close() error {
	c.closeOnce.Do(func() {
		// Close has no caller context, so it waits for any connection attempt
		// in progress. Acquire cannot fail with a context that is never done.
		_ = c.mu.Acquire(context.Background(), 1)
		// Closing is final so failed in-flight calls cannot reconnect.
		c.closed = true
		session := c.session
		c.session = nil
		c.mu.Release(1)

		if session != nil {
			c.closeErr = session.Close()
		}
		c.dropping.Wait()
	})
	return c.closeErr
}

// CallTool calls a tool on the MCP server, automatically reconnecting if needed.
func (c *connectionRefresher) CallTool(ctx context.Context, params *mcp.CallToolParams) (*mcp.CallToolResult, error) {
	result, _, err := withRetry(ctx, c, func(session *mcp.ClientSession) (*mcp.CallToolResult, error) {
		return session.CallTool(ctx, params)
	})
	return result, err
}

// ListTools lists all available tools from the MCP server, handling pagination
// and automatically reconnecting if needed. Per MCP spec, cursors do not persist
// across sessions, so pagination restarts from scratch after reconnection.
func (c *connectionRefresher) ListTools(ctx context.Context) ([]*mcp.Tool, error) {
	var tools []*mcp.Tool
	cursor := ""
	hasReconnected := false

	for {
		resp, reconnected, err := withRetry(ctx, c, func(session *mcp.ClientSession) (*mcp.ListToolsResult, error) {
			return session.ListTools(ctx, &mcp.ListToolsParams{Cursor: cursor})
		})
		if err != nil {
			return nil, fmt.Errorf("failed to list MCP tools: %w", err)
		}
		if reconnected {
			if hasReconnected {
				return nil, fmt.Errorf("failed to list MCP tools: connection lost again after reconnection")
			}
			// On reconnection, restart pagination from scratch per MCP spec.
			hasReconnected = true
			cursor = ""
			tools = nil
			continue
		}

		tools = append(tools, resp.Tools...)

		if resp.NextCursor == "" {
			break
		}
		cursor = resp.NextCursor
	}

	return tools, nil
}

// withRetry executes fn with the current session, and if it fails, attempts to refresh
// the connection and retry once. Returns the result, whether a reconnection occurred, and any error.
func withRetry[T any](ctx context.Context, c *connectionRefresher, fn func(*mcp.ClientSession) (T, error)) (_ T, _ bool, err error) {
	// Every error of a call leaves through here, so a refused request's URL is
	// stripped once, whichever step failed.
	defer func() { err = stripStatusURL(err) }()
	var zero T

	session, err := c.getSession(ctx)
	if err != nil {
		return zero, false, err
	}

	result, err := fn(session)
	if err != nil {
		if _, ok := errors.AsType[*statusError](err); ok {
			// The SDK keeps the session after a transport error. Drop it so
			// the next call reconnects, as it would after an HTTP error status.
			c.drop(ctx, session)
			return zero, false, err
		}
		if !shouldRefreshConnection(c.transport, err) {
			return zero, false, err
		}
		session, refreshErr := c.refreshConnection(ctx)
		if refreshErr != nil {
			// refreshErr is formatted, not wrapped, so the exit above cannot
			// reach into it.
			return zero, false, fmt.Errorf("%w (reconnection also failed: %v)", err, stripStatusURL(refreshErr))
		}
		result, err = fn(session)
		if _, ok := errors.AsType[*statusError](err); ok {
			c.drop(ctx, session)
		}
		return result, true, err
	}
	return result, false, err
}

// shouldRefreshConnection returns true if the error indicates we should
// attempt to refresh the MCP connection.
func shouldRefreshConnection(transport mcp.Transport, err error) bool {
	// An error that passed through http.Client means the request may have
	// reached the server, so a resend could run a tool twice. Before v1.6.0
	// go-sdk formatted these errors to text on the streamable transport only,
	// so 1.x never retried them there. The SSE transport always returned them
	// as is and keeps retrying.
	if _, ok := transport.(*mcp.StreamableClientTransport); ok {
		if _, ok := errors.AsType[*url.Error](err); ok {
			return false
		}
	}
	for _, target := range refreshableErrors {
		if errors.Is(err, target) {
			return true
		}
	}
	return false
}

func (c *connectionRefresher) getSession(ctx context.Context) (*mcp.ClientSession, error) {
	if err := c.mu.Acquire(ctx, 1); err != nil {
		return nil, err
	}
	defer c.mu.Release(1)

	if c.closed {
		return nil, mcp.ErrConnectionClosed
	}
	if c.session != nil {
		return c.session, nil
	}

	session, err := c.client.Connect(ctx, c.transport, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to init MCP session: %w", err)
	}

	c.session = session
	return c.session, nil
}

// drop forgets session if it is still the current one, and closes it in the
// background: Close waits for other calls on the session and sends a request
// to the server.
func (c *connectionRefresher) drop(ctx context.Context, session *mcp.ClientSession) {
	if c.mu.Acquire(ctx, 1) != nil {
		return
	}
	defer c.mu.Release(1)
	if c.session == session {
		c.session = nil
		c.dropping.Go(func() { _ = session.Close() })
	}
}

func (c *connectionRefresher) refreshConnection(ctx context.Context) (*mcp.ClientSession, error) {
	if err := c.mu.Acquire(ctx, 1); err != nil {
		return nil, err
	}
	defer c.mu.Release(1)

	if c.closed {
		return nil, mcp.ErrConnectionClosed
	}

	// Ping to verify the connection is actually dead before reconnecting.
	// This handles the case where another goroutine already reconnected.
	if c.session != nil {
		if err := c.session.Ping(ctx, &mcp.PingParams{}); err == nil {
			return c.session, nil
		}
		if err := c.session.Close(); err != nil {
			log.Printf("failed to close MCP session: %v", err)
		}
		c.session = nil
	}

	session, err := c.client.Connect(ctx, c.transport, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to refresh MCP session: %w", err)
	}

	c.session = session
	return c.session, nil
}

var _ MCPClient = (*connectionRefresher)(nil)
