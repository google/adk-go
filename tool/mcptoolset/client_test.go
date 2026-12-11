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
	"net/http"
	"net/http/httptest"
	"testing"
	"testing/synctest"
	"time"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/auth"
	"google.golang.org/adk/v2/internal/adkcontext"
)

func TestClosePreventsRetry(t *testing.T) {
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
				func(ctx context.Context, request *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
					_, err := request.Session.Elicit(ctx, &mcp.ElicitParams{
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
					_, err := conn.refreshConnection(ctx)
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
		if _, err := connection.refreshConnection(t.Context()); err != nil {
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
