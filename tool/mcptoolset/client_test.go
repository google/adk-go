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

package mcptoolset

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/modelcontextprotocol/go-sdk/jsonrpc"
	"github.com/modelcontextprotocol/go-sdk/mcp"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/auth"
	"google.golang.org/adk/v2/internal/adkcontext"
)

func TestClosePreventsRetry(t *testing.T) {
	connects := 0
	client := newConnectionRefresher(nil, countingInMemoryTransport(t, &connects))
	t.Cleanup(func() { _ = client.Close() })
	calls := 0
	_, _, err := withRetry(t.Context(), client, func(*mcp.ClientSession) (*mcp.CallToolResult, error) {
		calls++
		// The toolset closes after an operation starts, before its error is handled.
		if err := client.Close(); err != nil {
			t.Fatal(err)
		}
		return nil, mcp.ErrConnectionClosed
	})
	if !errors.Is(err, mcp.ErrConnectionClosed) {
		t.Errorf("withRetry() error = %v, want ErrConnectionClosed", err)
	}
	if calls != 1 || connects != 1 {
		t.Errorf("after Close(): %d calls and %d connections, want 1 each", calls, connects)
	}
}

// TestRefreshKeepsReplacementSession covers two calls that failed on the same
// session: the first to refresh replaces it, and the second must be handed
// that replacement rather than close it and connect again.
func TestRefreshKeepsReplacementSession(t *testing.T) {
	connects := 0
	client := newConnectionRefresher(nil, countingInMemoryTransport(t, &connects))
	t.Cleanup(func() { _ = client.Close() })
	failed, err := client.getSession(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	first, err := client.refreshConnection(t.Context(), failed)
	if err != nil {
		t.Fatalf("first refreshConnection() error = %v", err)
	}
	if first == failed {
		t.Fatal("first refreshConnection() kept the failed session")
	}
	second, err := client.refreshConnection(t.Context(), failed)
	if err != nil {
		t.Fatalf("second refreshConnection() error = %v", err)
	}
	if second != first {
		t.Error("second refreshConnection() replaced the session the first one opened")
	}
	if connects != 2 {
		t.Errorf("connections = %d, want 2", connects)
	}
	// The in-memory transport negotiates protocol version 2026-07-28, which
	// has no ping, so the session is checked with a call it supports.
	if _, err := first.ListTools(t.Context(), nil); err != nil {
		t.Errorf("ListTools() on the replacement session error = %v", err)
	}
}

// TestRefreshReplacesDeadReplacementSession covers a replacement that ends
// before another failure from the original session asks for a refresh.
func TestRefreshReplacesDeadReplacementSession(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	connects := 0
	client := newConnectionRefresher(nil, countingInMemoryTransport(t, &connects))
	t.Cleanup(func() { _ = client.Close() })
	failed, err := client.getSession(ctx)
	if err != nil {
		t.Fatal(err)
	}
	replacement, err := client.refreshConnection(ctx, failed)
	if err != nil {
		t.Fatal(err)
	}
	done := client.sessionDone
	if err := replacement.Close(); err != nil {
		t.Fatal(err)
	}
	select {
	case <-done:
	case <-ctx.Done():
		t.Fatal("replacement session watcher did not finish")
	}
	fresh, err := client.refreshConnection(ctx, failed)
	if err != nil {
		t.Fatalf("refreshConnection() error = %v", err)
	}
	if fresh == replacement {
		t.Fatal("refreshConnection() kept the dead replacement")
	}
	if connects != 3 {
		t.Errorf("connections = %d, want 3", connects)
	}
	if _, err := fresh.ListTools(ctx, nil); err != nil {
		t.Errorf("ListTools() on the fresh session error = %v", err)
	}
}

// TestCallToolInitialRedirectError exercises CallTool before a session exists.
// The unauthenticated toolset has no credential pool, so idle-pool eviction
// cannot reach this path for both configurations.
func TestCallToolInitialRedirectError(t *testing.T) {
	for _, tc := range []struct {
		name     string
		provider auth.CredentialProvider
		refusal  string
	}{
		{name: "Auth", provider: auth.StaticToken("user-tok"), refusal: "refusing redirect"},
		{name: "no Auth", refusal: "redirect not followed"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var targetHits atomic.Int32
			target := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
				targetHits.Add(1)
			}))
			defer target.Close()
			endpoint := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				http.Redirect(w, r, target.URL+"/sso?code=SECRET-CODE&state=xyz", http.StatusTemporaryRedirect)
			}))
			defer endpoint.Close()
			transport, err := buildTransport(Config{Endpoint: endpoint.URL + "/mcp", Auth: tc.provider})
			if err != nil {
				t.Fatal(err)
			}
			client := newConnectionRefresher(nil, transport)
			t.Cleanup(func() { _ = client.Close() })
			_, err = client.CallTool(t.Context(), &mcp.CallToolParams{Name: "ping"})
			if err == nil || !strings.Contains(err.Error(), "failed to init MCP session") || !strings.Contains(err.Error(), tc.refusal) {
				t.Error("CallTool must report the redirect refusal during session initialization")
			}
			if err != nil && strings.Contains(err.Error(), "SECRET-CODE") {
				t.Error("CallTool error carries the redirect target's query string")
			}
			if got := targetHits.Load(); got != 0 {
				t.Errorf("redirect target received %d requests, want none", got)
			}
		})
	}
}

// countingInMemoryTransport connects each session to a new in-memory server
// session, counting connections in connects.
func countingInMemoryTransport(t *testing.T, connects *int) mcp.Transport {
	server := mcp.NewServer(&mcp.Implementation{Name: "test_server", Version: "1"}, nil)
	return connectFunc(func(ctx context.Context) (mcp.Connection, error) {
		*connects++
		ct, st := mcp.NewInMemoryTransports()
		session, err := server.Connect(ctx, st, nil)
		if err != nil {
			return nil, err
		}
		t.Cleanup(func() { _ = session.Close() })
		return ct.Connect(ctx)
	})
}

type connectFunc func(context.Context) (mcp.Connection, error)

func (f connectFunc) Connect(ctx context.Context) (mcp.Connection, error) {
	return f(ctx)
}

type testUserKey struct{}

// newTestCredentialSessions returns a pool keyed on the user in testUserKey,
// whose sessions never connect.
func newTestCredentialSessions(t *testing.T) *credentialSessions {
	t.Helper()
	provider := auth.ProviderFunc(func(ctx context.Context) (auth.Credential, error) {
		return auth.BearerCredential{Token: ctx.Value(testUserKey{}).(string)}, nil
	})
	transport := connectFunc(func(context.Context) (mcp.Connection, error) {
		return nil, errors.New("not used")
	})
	p := newCredentialSessions(nil, transport, provider)
	t.Cleanup(func() { _ = p.Close() })
	return p
}

// TestCredentialSessionsReplaceOwnIdleSession checks that a credential whose
// own session went idle past the timeout gets a new session, not the evicted
// one.
func TestCredentialSessionsReplaceOwnIdleSession(t *testing.T) {
	SetSessionBoundsForTest(t, 10*time.Millisecond, 64)
	p := newTestCredentialSessions(t)
	ctx := context.WithValue(t.Context(), testUserKey{}, "alice")

	first, err := p.acquire(ctx)
	if err != nil {
		t.Fatalf("acquire: %v", err)
	}
	p.release(first, nil)
	time.Sleep(20 * time.Millisecond)

	second, err := p.acquire(ctx)
	if err != nil {
		t.Fatalf("acquire after idle timeout: %v", err)
	}
	p.release(second, nil)
	if second == first {
		t.Error("acquire after idle timeout returned the evicted session")
	}
	if got := p.sessions[second.key]; got != second {
		t.Error("session returned after idle timeout is not in the pool")
	}
}

// TestCredentialSessionsShrinkToCapAfterBurst checks that once a burst of
// concurrent users has pushed the pool over maxSessions, the next new
// credential evicts idle sessions until the pool is back within the cap.
func TestCredentialSessionsShrinkToCapAfterBurst(t *testing.T) {
	SetSessionBoundsForTest(t, time.Hour, 2)
	p := newTestCredentialSessions(t)

	var held []*pooledSession
	for _, user := range []string{"alice", "bob", "carol"} {
		s, err := p.acquire(context.WithValue(t.Context(), testUserKey{}, user))
		if err != nil {
			t.Fatalf("acquire(%s): %v", user, err)
		}
		held = append(held, s)
	}
	for _, s := range held {
		p.release(s, nil)
	}

	s, err := p.acquire(context.WithValue(t.Context(), testUserKey{}, "dave"))
	if err != nil {
		t.Fatalf("acquire(dave): %v", err)
	}
	p.release(s, nil)
	if n := len(p.sessions); n != 2 {
		t.Errorf("pool keeps %d sessions, want 2", n)
	}
}

type otherKey struct{}

// TestIdentityOnlyContext checks that the connection context keeps only the
// caller's identity, follows the caller's cancellation, and has no deadline.
func TestIdentityOnlyContext(t *testing.T) {
	want := agent.Identity{AppName: "app", UserID: "alice"}
	parent, cancelParent := context.WithTimeout(t.Context(), time.Hour)
	parent = context.WithValue(parent, adkcontext.IdentityKey, want)
	parent = context.WithValue(parent, otherKey{}, "secret")

	connCtx, stop := identityOnlyContext(parent)
	defer stop()

	if got, ok := agent.IdentityFromContext(connCtx); !ok || got != want {
		t.Errorf("IdentityFromContext = %+v, %v; want %+v, true", got, ok, want)
	}
	if v := connCtx.Value(otherKey{}); v != nil {
		t.Errorf("Value(otherKey) = %v, want nil", v)
	}
	if _, ok := connCtx.Deadline(); ok {
		t.Error("connection context has the caller's deadline")
	}
	cancelParent()
	<-connCtx.Done()
	if !errors.Is(context.Cause(connCtx), context.Canceled) {
		t.Errorf("Cause = %v, want context.Canceled", context.Cause(connCtx))
	}
}

// TestIdentityOnlyContextWithoutIdentity checks that a caller without an ADK
// identity yields a context without one, which stop cancels.
func TestIdentityOnlyContextWithoutIdentity(t *testing.T) {
	connCtx, stop := identityOnlyContext(t.Context())
	if _, ok := agent.IdentityFromContext(connCtx); ok {
		t.Error("IdentityFromContext found an identity, want none")
	}
	stop()
	<-connCtx.Done()
}

func TestCancellableElicitationHandler(t *testing.T) {
	for _, stopBeforeCall := range []bool{false, true} {
		t.Run(map[bool]string{false: "active", true: "after_close"}[stopBeforeCall], func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			parent := context.WithValue(ctx, testUserKey{}, "test-user")
			request := &mcp.ElicitRequest{}
			entered := make(chan struct{})
			wantErr := errors.New("handler failed")
			wrapped, stop := cancellableElicitationHandler(func(ctx context.Context, got *mcp.ElicitRequest) (*mcp.ElicitResult, error) {
				if got != request || ctx.Value(testUserKey{}) != "test-user" {
					t.Error("handler lost request or context values")
				}
				close(entered)
				<-ctx.Done()
				return nil, wantErr
			})
			defer stop()
			if stopBeforeCall {
				stop()
				if _, err := wrapped(parent, request); !errors.Is(err, context.Canceled) {
					t.Fatal("closed handler did not reject the request")
				}
				select {
				case <-entered:
					t.Fatal("closed handler invoked application code")
				default:
				}
				return
			}
			done := make(chan error, 1)
			go func() {
				_, err := wrapped(parent, request)
				done <- err
			}()
			select {
			case <-entered:
			case <-ctx.Done():
				t.Fatal("handler never started")
			}
			stop()
			select {
			case err := <-done:
				if !errors.Is(err, wantErr) {
					t.Error("handler error was not preserved")
				}
			case <-ctx.Done():
				t.Fatal("handler was not cancelled")
			}
		})
	}
}

func TestElicitationParentCancellation(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	parent, cancelParent := context.WithCancel(ctx)
	defer cancelParent()
	entered := make(chan struct{})
	wrapped, stop := cancellableElicitationHandler(func(ctx context.Context, _ *mcp.ElicitRequest) (*mcp.ElicitResult, error) {
		close(entered)
		<-ctx.Done()
		return nil, ctx.Err()
	})
	defer stop()
	done := make(chan error, 1)
	go func() { _, err := wrapped(parent, &mcp.ElicitRequest{}); done <- err }()
	select {
	case <-entered:
	case <-ctx.Done():
		t.Fatal("handler never started")
	}
	cancelParent()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Error("parent cancellation was not preserved")
		}
	case <-ctx.Done():
		t.Fatal("handler did not observe parent cancellation")
	}
}

func TestSessionRetirementCancelsElicitation(t *testing.T) {
	for _, retirement := range []string{"eviction", "reconnection"} {
		t.Run(retirement, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
			defer cancel()
			previousMax := maxSessions
			maxSessions = 1
			t.Cleanup(func() { maxSessions = previousMax })
			server := mcp.NewServer(&mcp.Implementation{Name: "retirement_test", Version: "1"}, nil)
			server.AddReceivingMiddleware(func(next mcp.MethodHandler) mcp.MethodHandler {
				return func(ctx context.Context, method string, request mcp.Request) (mcp.Result, error) {
					if method == "ping" {
						return nil, errors.New("force reconnection")
					}
					return next(ctx, method, request)
				}
			})
			server.AddTool(&mcp.Tool{Name: "ask", InputSchema: json.RawMessage(`{"type":"object"}`)},
				func(handlerCtx context.Context, request *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
					// If the client's cancellation notification is lost, this
					// handler waits in Elicit forever and httpServer.Close waits
					// for it. End the handler with the test.
					handlerCtx, cancelHandler := context.WithCancel(handlerCtx)
					defer cancelHandler()
					defer context.AfterFunc(ctx, cancelHandler)()
					_, err := request.Session.Elicit(handlerCtx, &mcp.ElicitParams{
						Mode: "url", Message: "Please respond", URL: "https://example.com/consent", ElicitationID: "consent-1",
					})
					return &mcp.CallToolResult{}, err
				})
			httpServer := httptest.NewServer(mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return server }, nil))
			t.Cleanup(httpServer.Close)
			entered := make(chan struct{})
			exited := make(chan struct{})
			release := make(chan struct{})
			handler, stop := cancellableElicitationHandler(func(ctx context.Context, _ *mcp.ElicitRequest) (*mcp.ElicitResult, error) {
				defer close(exited)
				close(entered)
				select {
				case <-ctx.Done():
					return nil, ctx.Err()
				case <-release:
					return &mcp.ElicitResult{Action: "cancel"}, nil
				}
			})
			client := newDefaultClient(&mcp.ClientOptions{
				ElicitationHandler: handler,
				Capabilities: &mcp.ClientCapabilities{Elicitation: &mcp.ElicitationCapabilities{
					URL: &mcp.URLElicitationCapabilities{},
				}},
			})
			provider := auth.ProviderFunc(func(ctx context.Context) (auth.Credential, error) {
				return auth.BearerCredential{Token: ctx.Value(testUserKey{}).(string)}, nil
			})
			pool := newCredentialSessions(client, &mcp.StreamableClientTransport{Endpoint: httpServer.URL}, provider)
			t.Cleanup(func() {
				close(release)
				stop()
				_ = pool.Close()
			})
			userCtx := context.WithValue(ctx, testUserKey{}, "first-user")
			if _, err := pool.ListTools(userCtx); err != nil {
				t.Fatal(err)
			}
			pool.mu.Lock()
			var conn *connectionRefresher
			for _, session := range pool.sessions {
				conn = session.conn
			}
			pool.mu.Unlock()
			callContext, cancelCall := context.WithCancel(userCtx)
			defer cancelCall()
			callDone := make(chan error, 1)
			go func() {
				_, err := pool.CallTool(callContext, &mcp.CallToolParams{Name: "ask", Arguments: map[string]any{}})
				callDone <- err
			}()
			select {
			case <-entered:
			case <-ctx.Done():
				t.Fatal("elicitation handler never started")
			}
			cancelCall()
			select {
			case err := <-callDone:
				if !errors.Is(err, context.Canceled) {
					t.Error("tool call was not cancelled")
				}
			case <-ctx.Done():
				t.Fatal("tool call did not return")
			}
			retired := make(chan error, 1)
			go func() {
				if retirement == "eviction" {
					_, err := pool.ListTools(context.WithValue(ctx, testUserKey{}, "second-user"))
					retired <- err
				} else {
					current, err := conn.getSession(ctx)
					if err == nil {
						_, err = conn.refreshConnection(ctx, current)
					}
					retired <- err
				}
			}()
			select {
			case err := <-retired:
				if err != nil {
					t.Errorf("session retirement failed: %v", err)
				}
			case <-ctx.Done():
				t.Fatal("session retirement blocked")
			}
			select {
			case <-exited:
			case <-ctx.Done():
				t.Fatal("session retirement did not cancel the elicitation")
			}
		})
	}
}

func TestReconnectionCancelsMultiRoundTripElicitation(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		server := mcp.NewServer(&mcp.Implementation{Name: "elicitation_test", Version: "1"}, nil)
		server.AddReceivingMiddleware(func(next mcp.MethodHandler) mcp.MethodHandler {
			return func(ctx context.Context, method string, request mcp.Request) (mcp.Result, error) {
				if method == "ping" {
					return nil, errors.New("force reconnection")
				}
				return next(ctx, method, request)
			}
		})
		server.AddTool(&mcp.Tool{Name: "ask", InputSchema: json.RawMessage(`{"type":"object"}`)},
			func(context.Context, *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
				return &mcp.CallToolResult{InputRequests: mcp.InputRequestMap{
					"consent": &mcp.ElicitParams{
						Mode: "url", Message: "Please respond", URL: "https://example.com/consent", ElicitationID: "consent-1",
					},
				}}, nil
			})
		transport := connectFunc(func(ctx context.Context) (mcp.Connection, error) {
			clientTransport, serverTransport := mcp.NewInMemoryTransports()
			serverSession, err := server.Connect(ctx, serverTransport, nil)
			if err != nil {
				return nil, err
			}
			t.Cleanup(func() { _ = serverSession.Close() })
			return clientTransport.Connect(ctx)
		})
		entered := make(chan struct{})
		exited := make(chan struct{})
		release := make(chan struct{})
		handler, stop := cancellableElicitationHandler(func(ctx context.Context, _ *mcp.ElicitRequest) (*mcp.ElicitResult, error) {
			close(entered)
			defer close(exited)
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-release:
				return &mcp.ElicitResult{Action: "cancel"}, nil
			}
		})
		client := newDefaultClient(&mcp.ClientOptions{
			ElicitationHandler: handler,
			Capabilities: &mcp.ClientCapabilities{Elicitation: &mcp.ElicitationCapabilities{
				URL: &mcp.URLElicitationCapabilities{},
			}},
		})
		connection := newConnectionRefresher(client, transport)
		t.Cleanup(func() {
			close(release)
			stop()
			_ = connection.Close()
		})
		callDone := make(chan error, 1)
		go func() {
			_, err := connection.CallTool(t.Context(), &mcp.CallToolParams{Name: "ask", Arguments: map[string]any{}})
			callDone <- err
		}()
		<-entered
		current, err := connection.getSession(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		if _, err := connection.refreshConnection(t.Context(), current); err != nil {
			t.Fatal(err)
		}
		synctest.Wait()
		select {
		case <-exited:
		default:
			t.Fatal("reconnection did not cancel the retiring session's handler")
		}
		if err := <-callDone; !errors.Is(err, context.Canceled) {
			t.Errorf("tool call error = %v, want context.Canceled", err)
		}
	})
}

// TestDeadSessionRetirementCancelsElicitation checks that a session whose
// connection ended is retired with its elicitation callbacks canceled, so a
// callback waiting for the user does not outlive the connection, and that the
// next call replaces the session.
func TestDeadSessionRetirementCancelsElicitation(t *testing.T) {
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
		serverSessions := make(chan *mcp.ServerSession, 2)
		transport := connectFunc(func(ctx context.Context) (mcp.Connection, error) {
			clientTransport, serverTransport := mcp.NewInMemoryTransports()
			serverSession, err := server.Connect(ctx, serverTransport, nil)
			if err != nil {
				return nil, err
			}
			t.Cleanup(func() { _ = serverSession.Close() })
			serverSessions <- serverSession
			return clientTransport.Connect(ctx)
		})
		entered := make(chan struct{})
		exited := make(chan struct{})
		release := make(chan struct{})
		var calls atomic.Int32
		handler, stop := cancellableElicitationHandler(func(ctx context.Context, _ *mcp.ElicitRequest) (*mcp.ElicitResult, error) {
			if calls.Add(1) > 1 {
				return &mcp.ElicitResult{Action: "cancel"}, nil
			}
			close(entered)
			defer close(exited)
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-release:
				return &mcp.ElicitResult{Action: "cancel"}, nil
			}
		})
		client := newDefaultClient(&mcp.ClientOptions{
			ElicitationHandler: handler,
			Capabilities: &mcp.ClientCapabilities{Elicitation: &mcp.ElicitationCapabilities{
				URL: &mcp.URLElicitationCapabilities{},
			}},
		})
		connection := newConnectionRefresher(client, transport)
		t.Cleanup(func() {
			close(release)
			stop()
			_ = connection.Close()
		})
		callDone := make(chan error, 1)
		go func() {
			_, err := connection.CallTool(t.Context(), &mcp.CallToolParams{Name: "ask", Arguments: map[string]any{}})
			callDone <- err
		}()
		<-entered
		first, err := connection.getSession(t.Context())
		if err != nil {
			t.Fatal(err)
		}

		// End the connection from the server side, as a server restart would.
		_ = (<-serverSessions).Close()
		synctest.Wait()
		select {
		case <-exited:
		default:
			t.Fatal("ending the connection did not cancel the dead session's elicitation callback")
		}
		if err := <-callDone; err == nil {
			t.Error("tool call on the disconnected session unexpectedly succeeded")
		}

		second, err := connection.getSession(t.Context())
		if err != nil {
			t.Fatalf("getSession() after the connection ended: %v", err)
		}
		if second == first {
			t.Error("getSession() returned the dead session, want a new one")
		}
	})
}

func TestElicitationAfterSessionRetirement(t *testing.T) {
	lifetime, cancel := context.WithCancel(t.Context())
	cancel()
	wrapped, stop := cancellableElicitationHandler(func(ctx context.Context, _ *mcp.ElicitRequest) (*mcp.ElicitResult, error) {
		if !errors.Is(ctx.Err(), context.Canceled) {
			t.Error("callback started without cancellation after session retirement")
		}
		return &mcp.ElicitResult{Action: "cancel"}, nil
	})
	defer stop()
	ctx := context.WithValue(t.Context(), elicitationSessionKey{}, lifetime)
	if _, err := wrapped(ctx, &mcp.ElicitRequest{}); err != nil {
		t.Fatal(err)
	}
}

func TestWithRetryDoesNotRefreshNonRefreshableError(t *testing.T) {
	server := mcp.NewServer(&mcp.Implementation{Name: "test_server", Version: "1"}, nil)
	connects := 0
	transport := connectFunc(func(ctx context.Context) (mcp.Connection, error) {
		connects++
		ct, st := mcp.NewInMemoryTransports()
		session, err := server.Connect(ctx, st, nil)
		if err != nil {
			return nil, err
		}
		t.Cleanup(func() { _ = session.Close() })
		return ct.Connect(ctx)
	})
	client := newConnectionRefresher(nil, transport)
	t.Cleanup(func() { _ = client.Close() })
	wantErr := errors.New("operation failed")
	calls := 0
	_, reconnected, err := withRetry(t.Context(), client, func(*mcp.ClientSession) (*mcp.CallToolResult, error) {
		calls++
		return nil, wantErr
	})
	if !errors.Is(err, wantErr) {
		t.Errorf("withRetry() error = %v, want %v", err, wantErr)
	}
	if reconnected {
		t.Error("withRetry() reconnected for a non-refreshable error")
	}
	if calls != 1 || connects != 1 {
		t.Errorf("after a non-refreshable error: %d calls and %d connections, want 1 each", calls, connects)
	}
}

func TestListToolsSessionChangesBetweenPages(t *testing.T) {
	for _, tc := range []struct {
		name          string
		disconnects   int
		replaceBefore bool
	}{
		{name: "uninterrupted pagination"},
		{name: "observed disconnect", disconnects: 1},
		{name: "session replaced by another call", disconnects: 1, replaceBefore: true},
		{name: "repeated disconnects", disconnects: 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			connects := 0
			transport := connectFunc(func(ctx context.Context) (mcp.Connection, error) {
				connects++
				names := []string{"b1", "b2", "b3"}
				if connects == 1 {
					names = []string{"a1", "a2", "a3"}
				}
				server := mcp.NewServer(&mcp.Implementation{Name: "test_server", Version: "1"}, &mcp.ServerOptions{PageSize: 1})
				for _, name := range names {
					mcp.AddTool(server, &mcp.Tool{Name: name}, func(context.Context, *mcp.CallToolRequest, countInput) (*mcp.CallToolResult, countOutput, error) {
						return nil, countOutput{}, nil
					})
				}
				ct, st := mcp.NewInMemoryTransports()
				ss, err := server.Connect(ctx, st, nil)
				if err != nil {
					return nil, err
				}
				t.Cleanup(func() { _ = ss.Close() })
				return ct.Connect(ctx)
			})
			client := mcp.NewClient(&mcp.Implementation{Name: "test_client", Version: "1"}, nil)
			c := newConnectionRefresher(client, transport)
			t.Cleanup(func() { _ = c.Close() })
			remaining := tc.disconnects
			listed := make(map[mcp.Session]bool)
			client.AddSendingMiddleware(func(next mcp.MethodHandler) mcp.MethodHandler {
				return func(ctx context.Context, method string, req mcp.Request) (mcp.Result, error) {
					result, err := next(ctx, method, req)
					if method != "tools/list" || err != nil {
						return result, err
					}
					params := req.GetParams().(*mcp.ListToolsParams)
					if !listed[req.GetSession()] && params.Cursor != "" {
						t.Error("replacement session received the previous session's cursor")
					}
					listed[req.GetSession()] = true
					if remaining > 0 {
						remaining--
						// Deliver the page only after the watcher has observed the
						// disconnect, so the next iteration cannot race the watcher.
						done := c.sessionDone
						if err := req.GetSession().(*mcp.ClientSession).Close(); err != nil {
							t.Fatal(err)
						}
						select {
						case <-done:
						case <-ctx.Done():
							t.Fatal("session watcher did not finish")
						}
						if tc.replaceBefore {
							if _, err := c.getSession(ctx); err != nil {
								t.Fatal(err)
							}
						}
					}
					return result, nil
				}
			})

			tools, err := c.ListTools(ctx)
			if tc.disconnects > 1 {
				if err == nil || !strings.Contains(err.Error(), "connection lost again after reconnection") {
					t.Errorf("ListTools() error = %v, want repeated connection loss", err)
				}
				if !errors.Is(err, mcp.ErrConnectionClosed) {
					t.Errorf("ListTools() error = %v, want wrapping %v", err, mcp.ErrConnectionClosed)
				}
				if len(tools) != 0 {
					t.Errorf("ListTools() returned %d partial tools on failure", len(tools))
				}
			} else {
				if err != nil {
					t.Fatal(err)
				}
				var names []string
				for _, tool := range tools {
					names = append(names, tool.Name)
				}
				want := []string{"b1", "b2", "b3"}
				if tc.disconnects == 0 {
					want = []string{"a1", "a2", "a3"}
				}
				if !slices.Equal(names, want) {
					t.Error("ListTools() did not return exactly the replacement server's tools")
				}
			}
			wantConnects := 2
			if tc.disconnects == 0 {
				wantConnects = 1
			}
			if connects != wantConnects {
				t.Errorf("Connect() calls = %d, want %d", connects, wantConnects)
			}
		})
	}
}

func TestListToolsErrors(t *testing.T) {
	opErr := errors.New("listing failed")
	for _, tc := range []struct {
		name      string
		firstErr  error
		close     bool
		wantCalls int
	}{
		{name: "non-refreshable", firstErr: opErr, wantCalls: 1},
		{name: "non-refreshable after retry", firstErr: io.EOF, wantCalls: 2},
		{name: "repair fails", firstErr: io.EOF, close: true, wantCalls: 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var executions atomic.Int32
			transport := &serverSessionTransport{server: newCountingServer(&executions)}
			client := mcp.NewClient(&mcp.Implementation{Name: "test_client", Version: "1"}, nil)
			c := newConnectionRefresher(client, transport)
			t.Cleanup(func() { _ = c.Close() })
			calls := 0
			client.AddSendingMiddleware(func(next mcp.MethodHandler) mcp.MethodHandler {
				return func(ctx context.Context, method string, req mcp.Request) (mcp.Result, error) {
					if method != "tools/list" {
						return next(ctx, method, req)
					}
					calls++
					if tc.close {
						_ = c.Close()
					}
					if calls == 1 {
						return nil, tc.firstErr
					}
					return nil, opErr
				}
			})
			tools, err := c.ListTools(t.Context())
			wantErr := opErr
			if tc.close {
				wantErr = tc.firstErr
			}
			if !errors.Is(err, wantErr) {
				t.Errorf("ListTools() error = %v, want wrapping %v", err, wantErr)
			}
			if tc.close && (err == nil || !strings.Contains(err.Error(), "reconnection also failed")) {
				t.Errorf("ListTools() error = %v, want it to report the failed reconnection", err)
			}
			if err != nil && strings.Contains(err.Error(), "connection lost again") {
				t.Error("ListTools() incorrectly reported repeated connection loss")
			}
			if len(tools) != 0 || calls != tc.wantCalls {
				t.Errorf("ListTools() returned %d tools after %d calls, want 0 tools after %d calls", len(tools), calls, tc.wantCalls)
			}
		})
	}
}

type countInput struct{}

type countOutput struct{}

// newCountingServer returns a server with a single tool, "count", which
// records each execution in calls.
func newCountingServer(calls *atomic.Int32) *mcp.Server {
	server := mcp.NewServer(&mcp.Implementation{Name: "test_server", Version: "v1.0.0"}, nil)
	mcp.AddTool(server, &mcp.Tool{Name: "count"},
		func(context.Context, *mcp.CallToolRequest, countInput) (*mcp.CallToolResult, countOutput, error) {
			calls.Add(1)
			return nil, countOutput{}, nil
		})
	return server
}

// serverSessionTransport connects each client to server over a fresh in-memory
// transport and records the server side of every connection.
type serverSessionTransport struct {
	server   *mcp.Server
	sessions []*mcp.ServerSession
}

func (t *serverSessionTransport) Connect(ctx context.Context) (mcp.Connection, error) {
	ct, st := mcp.NewInMemoryTransports()
	ss, err := t.server.Connect(ctx, st, nil)
	if err != nil {
		return nil, err
	}
	t.sessions = append(t.sessions, ss)
	return ct.Connect(ctx)
}

// closeIdleSession ends the server side of the current connection while the
// client is idle, as when an MCP server process exits between tool calls, and
// waits until the client session has observed it.
func closeIdleSession(t *testing.T, c *connectionRefresher, transport *serverSessionTransport) {
	t.Helper()
	_, err := c.getSession(t.Context())
	if err != nil {
		t.Fatalf("getSession() failed: %v", err)
	}
	done := c.sessionDone
	if err := transport.sessions[len(transport.sessions)-1].Close(); err != nil {
		t.Fatalf("Closing server session failed: %v", err)
	}
	<-done
}

func TestCallToolReconnectsBeforeSendingAfterIdleDisconnect(t *testing.T) {
	var calls atomic.Int32
	transport := &serverSessionTransport{server: newCountingServer(&calls)}
	c := newConnectionRefresher(nil, transport)
	t.Cleanup(func() { _ = c.Close() })
	closeIdleSession(t, c, transport)

	if _, err := c.CallTool(t.Context(), &mcp.CallToolParams{Name: "count"}); err != nil {
		t.Fatalf("CallTool() after idle disconnect failed: %v", err)
	}
	if got := calls.Load(); got != 1 {
		t.Errorf("Server tool executions = %d, want 1", got)
	}
	if got := len(transport.sessions); got != 2 {
		t.Errorf("Connections = %d, want 2", got)
	}
}

type countingLogHandler struct{ count atomic.Int32 }

func (*countingLogHandler) Enabled(context.Context, slog.Level) bool { return true }

func (h *countingLogHandler) Handle(context.Context, slog.Record) error {
	h.count.Add(1)
	return nil
}

func (h *countingLogHandler) WithAttrs([]slog.Attr) slog.Handler { return h }

func (h *countingLogHandler) WithGroup(string) slog.Handler { return h }

func TestIdleDisconnectClosesClientSession(t *testing.T) {
	logs := &countingLogHandler{}
	client := mcp.NewClient(
		&mcp.Implementation{Name: "test_client", Version: "v1.0.0"},
		&mcp.ClientOptions{
			Logger:                    slog.New(logs),
			KeepAlive:                 5 * time.Millisecond,
			KeepAliveFailureThreshold: 100,
		},
	)
	server := mcp.NewServer(
		&mcp.Implementation{Name: "test_server", Version: "v1.0.0"},
		&mcp.ServerOptions{SupportedProtocolVersions: []string{"2025-11-25"}},
	)
	transport := &serverSessionTransport{server: server}
	c := newConnectionRefresher(client, transport)
	t.Cleanup(func() { _ = c.Close() })
	closeIdleSession(t, c, transport)

	before := logs.count.Load()
	time.Sleep(30 * time.Millisecond)
	if got := logs.count.Load(); got != before {
		t.Errorf("custom client emitted %d logs after ended-session cleanup, want 0", got-before)
	}
}

func TestCallToolReconnectionFailure(t *testing.T) {
	var calls atomic.Int32
	server := newCountingServer(&calls)
	connects := 0
	failed := &atomic.Bool{}
	transport := connectFunc(func(ctx context.Context) (mcp.Connection, error) {
		connects++
		if connects > 1 {
			return nil, errors.New("server unavailable")
		}
		ct, st := mcp.NewInMemoryTransports()
		ss, err := server.Connect(ctx, st, nil)
		if err != nil {
			return nil, err
		}
		t.Cleanup(func() { _ = ss.Close() })
		conn, err := ct.Connect(ctx)
		if err != nil {
			return nil, err
		}
		return &failCallResponseConnection{Connection: conn, failed: failed}, nil
	})
	c := newConnectionRefresher(nil, transport)
	t.Cleanup(func() { _ = c.Close() })

	_, err := c.CallTool(t.Context(), &mcp.CallToolParams{Name: "count"})
	if !errors.Is(err, io.EOF) {
		t.Errorf("CallTool() error = %v, want one wrapping %v", err, io.EOF)
	}
	if err == nil || !strings.Contains(err.Error(), "reconnection also failed") {
		t.Errorf("CallTool() error = %v, want it to report the failed reconnection", err)
	}
	if got := calls.Load(); got != 1 {
		t.Errorf("Server tool executions = %d, want 1", got)
	}
	if connects != 2 {
		t.Errorf("Connections = %d, want 2", connects)
	}
}

// failCallResponseConnection lets the first tools/call reach the server, then
// drops its response to simulate a connection failure after execution.
type failCallResponseConnection struct {
	mcp.Connection
	failed       *atomic.Bool
	failNextRead atomic.Bool
}

func (c *failCallResponseConnection) Write(ctx context.Context, msg jsonrpc.Message) error {
	if req, ok := msg.(*jsonrpc.Request); ok && req.Method == "tools/call" && c.failed.CompareAndSwap(false, true) {
		c.failNextRead.Store(true)
	}
	return c.Connection.Write(ctx, msg)
}

func (c *failCallResponseConnection) Read(ctx context.Context) (jsonrpc.Message, error) {
	msg, err := c.Connection.Read(ctx)
	if err == nil && c.failNextRead.Swap(false) {
		if closeErr := c.Connection.Close(); closeErr != nil {
			return nil, closeErr
		}
		return nil, io.EOF
	}
	return msg, err
}
