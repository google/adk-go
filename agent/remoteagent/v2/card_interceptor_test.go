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

package remoteagent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2aclient/agentcard"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/auth"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

// TestExecutorCleanup_CancelsChildTaskWithoutCardRequestInterceptors pins that
// an adka2a executor canceling the input-required child task of a remote
// agent with card request interceptors resolves the agent's card outside any
// invocation, without calling the interceptors, and still sends CancelTask.
// It fails when the cleanup calls the interceptors, or when an agent's
// interceptors keep the cleanup's card resolution from succeeding.
func TestExecutorCleanup_CancelsChildTaskWithoutCardRequestInterceptors(t *testing.T) {
	const (
		appName    = "app"
		contextID  = "ctx-1"
		peerTaskID = "peer-task-1"
		callID     = "call-1"
	)
	var mu sync.Mutex
	var cancels []string
	rpc := a2asrv.NewJSONRPCHandler(a2asrv.NewHandler(&mockA2AExecutor{}))
	peer := httptest.NewUnstartedServer(nil)
	mux := http.NewServeMux()
	mux.HandleFunc("/invoke", func(w http.ResponseWriter, r *http.Request) {
		if id, ok := peekCancelTaskID(r); ok {
			mu.Lock()
			cancels = append(cancels, id)
			mu.Unlock()
		}
		rpc.ServeHTTP(w, r)
	})
	mux.HandleFunc("/.well-known/agent-card.json", func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewEncoder(w).Encode(jsonRPCCard("peer", peer.URL+"/invoke")); err != nil {
			t.Errorf("json.Encode(agentCard) error = %v", err)
		}
	})
	peer.Config.Handler = mux
	peer.Start()
	t.Cleanup(peer.Close)
	var interceptorCalls atomic.Int32
	hook := func(agent.Context) (http.Header, error) {
		interceptorCalls.Add(1)
		return http.Header{"X-Api-Key": {"k"}}, nil
	}
	remote, err := NewA2A(A2AConfig{Name: "remote", AgentCardProvider: NewAgentCardProvider(peer.URL), CardRequestInterceptors: []CardRequestInterceptor{hook}})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}

	ctx := t.Context()
	svc := session.InMemoryService()
	created, err := svc.Create(ctx, &session.CreateRequest{AppName: appName, UserID: "A2A_USER_" + contextID, SessionID: contextID})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	call := &genai.Part{FunctionCall: &genai.FunctionCall{ID: callID, Name: "ask"}}
	event := session.NewEvent(ctx, "invocation")
	event.Author = "remote"
	event.Content = &genai.Content{Role: string(genai.RoleModel), Parts: []*genai.Part{call}}
	event.CustomMetadata = map[string]any{adka2a.ToADKMetaKey("task_id"): peerTaskID, adka2a.ToADKMetaKey("context_id"): contextID}
	if err := svc.AppendEvent(ctx, created.Session, event); err != nil {
		t.Fatalf("AppendEvent() error = %v", err)
	}
	statusParts, err := adka2a.ToA2AParts([]*genai.Part{call}, []string{callID})
	if err != nil {
		t.Fatalf("ToA2AParts() error = %v", err)
	}
	executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
		RunnerProvider: func(context.Context, *a2asrv.ExecutorContext, *plugin.Plugin) (adka2a.RunnerConfig, adka2a.Runner, error) {
			return adka2a.RunnerConfig{AppName: appName, Agent: remote, SessionService: svc}, nil, nil
		},
	})
	task := &a2a.Task{ID: "task-1", ContextID: contextID}
	stored := &a2a.Task{
		ID:        task.ID,
		ContextID: contextID,
		Status:    a2a.TaskStatus{State: a2a.TaskStateInputRequired, Message: a2a.NewMessageForTask(a2a.MessageRoleAgent, task, statusParts...)},
	}
	result := &a2a.Task{ID: task.ID, ContextID: contextID, Status: a2a.TaskStatus{State: a2a.TaskStateCanceled}}

	executor.Cleanup(ctx, &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: contextID, StoredTask: stored}, result, nil)

	mu.Lock()
	defer mu.Unlock()
	if diff := cmp.Diff([]string{peerTaskID}, cancels); diff != "" {
		t.Errorf("CancelTask requests the peer received (-want +got):\n%s", diff)
	}
	if got := interceptorCalls.Load(); got != 0 {
		t.Errorf("interceptor calls = %d, want 0", got)
	}
}

// TestRemoteAgent_CardRequestInterceptorsWithoutHeadersPassNilHeader pins
// that an interceptor returning no header adds nothing, and that "no headers"
// reaches a fetcher as a nil header. It fails when the merge returns an empty
// non-nil header, or a nil-returning interceptor stops the chain.
func TestRemoteAgent_CardRequestInterceptorsWithoutHeadersPassNilHeader(t *testing.T) {
	none := func(agent.Context) (http.Header, error) { return nil, nil }
	empty := func(agent.Context) (http.Header, error) { return http.Header{}, nil }
	xa := func(agent.Context) (http.Header, error) { return http.Header{"X-A": {"1"}}, nil }
	tests := []struct {
		name string
		ics  []CardRequestInterceptor
		want http.Header
	}{
		{name: "nil result", ics: []CardRequestInterceptor{none}, want: nil},
		{name: "empty then nil result", ics: []CardRequestInterceptor{empty, none}, want: nil},
		{name: "nil result then header", ics: []CardRequestInterceptor{none, xa}, want: http.Header{"X-A": {"1"}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var calls int
			var got http.Header
			fetch := func(_ context.Context, _ string, header http.Header) (*a2a.AgentCard, error) {
				calls++
				got = header
				return jsonRPCCard("c", "https://example.com/rpc"), nil
			}
			remote, err := NewA2A(A2AConfig{
				Name:                    "remote",
				AgentCardProvider:       NewAgentCardProviderWithFetcher("https://example.com/agent.json", fetch),
				CardRequestInterceptors: tt.ics,
				ClientProvider:          (&spyClientProvider{}).provide,
			})
			if err != nil {
				t.Fatalf("NewA2A() error = %v", err)
			}

			_, _ = runHello(t, remote)

			if calls != 1 {
				t.Fatalf("fetcher calls = %d, want 1", calls)
			}
			if tt.want == nil && got != nil {
				t.Errorf("fetcher header = %#v, want nil", got)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("fetcher header mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestRemoteAgent_CardFetchTimeoutSetsFetchDeadline pins that CardFetchTimeout
// is the deadline of the context the fetcher receives, and that a negative
// value adds none. It fails when the field is ignored, a negative value is
// treated as zero, or the deadline is put on the run instead of the fetch.
func TestRemoteAgent_CardFetchTimeoutSetsFetchDeadline(t *testing.T) {
	t.Run("positive", func(t *testing.T) {
		var remaining time.Duration
		var hasDeadline bool
		fetch := func(ctx context.Context, _ string, _ http.Header) (*a2a.AgentCard, error) {
			var deadline time.Time
			deadline, hasDeadline = ctx.Deadline()
			remaining = time.Until(deadline)
			return jsonRPCCard("c", "https://example.com/rpc"), nil
		}
		remote := newFetcherAgent(t, fetch, 15*time.Second)

		_, _ = runHello(t, remote)

		if !hasDeadline {
			t.Fatal("fetch context has no deadline, want one 15s away")
		}
		if remaining <= 14*time.Second || remaining > 15*time.Second {
			t.Errorf("fetch deadline remaining = %v, want in (14s, 15s]", remaining)
		}
	})
	t.Run("negative", func(t *testing.T) {
		hasDeadline := true
		fetch := func(ctx context.Context, _ string, _ http.Header) (*a2a.AgentCard, error) {
			_, hasDeadline = ctx.Deadline()
			return jsonRPCCard("c", "https://example.com/rpc"), nil
		}
		remote := newFetcherAgent(t, fetch, -1)

		_, _ = runHello(t, remote)

		if hasDeadline {
			t.Error("fetch context has a deadline, want none for a negative CardFetchTimeout")
		}
	})
}

// TestRemoteAgent_CardFetchTimeoutEndsSlowFetch pins that the built-in fetcher
// honors the fetch deadline: a card service slower than CardFetchTimeout fails
// the run. It fails when DefaultAgentCardFetcher drops the fetch context, so
// only an HTTP client timeout could end the GET.
func TestRemoteAgent_CardFetchTimeoutEndsSlowFetch(t *testing.T) {
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-r.Context().Done():
		case <-release:
		}
	}))
	t.Cleanup(srv.Close)
	t.Cleanup(func() { close(release) })
	remote, err := NewA2A(A2AConfig{
		Name:              "remote",
		AgentCardProvider: NewAgentCardProvider(srv.URL),
		CardFetchTimeout:  100 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}
	type result struct {
		events []*session.Event
		err    error
	}
	done := make(chan result, 1)
	ic := newInvocationContext(t, []*session.Event{newUserHello()})

	go func() {
		events, err := runAndCollect(ic, remote)
		done <- result{events, err}
	}()

	var got result
	select {
	case got = <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("Run() did not end within 10s of a 100ms card fetch timeout")
	}
	if !errors.Is(got.err, context.DeadlineExceeded) {
		t.Errorf("Run() error = %v, want one wrapping context.DeadlineExceeded", got.err)
	}
	if got.err == nil || !strings.Contains(got.err.Error(), "Failed to resolve AgentCard from URL http://127.0.0.1:") {
		t.Errorf("Run() error = %v, want it to contain %q", got.err, "Failed to resolve AgentCard from URL http://127.0.0.1:")
	}
	if len(got.events) != 0 {
		t.Errorf("Run() events = %d, want 0", len(got.events))
	}
}

// TestRemoteAgent_CardFetchDeadlineExcludesHookTime pins that the fetch
// deadline starts after the interceptors ran. It fails when the deadline is
// applied before the interceptors.
func TestRemoteAgent_CardFetchDeadlineExcludesHookTime(t *testing.T) {
	var remaining time.Duration
	fetch := func(ctx context.Context, _ string, _ http.Header) (*a2a.AgentCard, error) {
		if deadline, ok := ctx.Deadline(); ok {
			remaining = time.Until(deadline)
		}
		return jsonRPCCard("c", "https://example.com/rpc"), nil
	}
	slow := func(agent.Context) (http.Header, error) {
		time.Sleep(300 * time.Millisecond)
		return nil, nil
	}
	remote, err := NewA2A(A2AConfig{
		Name:                    "remote",
		AgentCardProvider:       NewAgentCardProviderWithFetcher("https://example.com/agent.json", fetch),
		CardRequestInterceptors: []CardRequestInterceptor{slow},
		CardFetchTimeout:        time.Second,
		ClientProvider:          (&spyClientProvider{}).provide,
	})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}

	_, _ = runHello(t, remote)

	if remaining <= 900*time.Millisecond {
		t.Errorf("fetch deadline remaining = %v, want > 900ms", remaining)
	}
}

// TestRemoteAgent_CardRequestInterceptorNotCalledForInsecureSource pins that a
// plain-http source on a non-loopback host is refused before any interceptor
// runs or any request goes out. It fails when the interceptors run before the
// source check.
func TestRemoteAgent_CardRequestInterceptorNotCalledForInsecureSource(t *testing.T) {
	var hookCalls, fetchCalls atomic.Int32
	hook := func(agent.Context) (http.Header, error) {
		hookCalls.Add(1)
		return nil, nil
	}
	fetch := func(context.Context, string, http.Header) (*a2a.AgentCard, error) {
		fetchCalls.Add(1)
		return jsonRPCCard("c", "http://example.com/rpc"), nil
	}
	remote, err := NewA2A(A2AConfig{
		Name:                    "remote",
		AgentCardProvider:       NewAgentCardProviderWithFetcher("http://example.com/agent.json", fetch),
		CardRequestInterceptors: []CardRequestInterceptor{hook},
		ClientProvider:          (&spyClientProvider{}).provide,
	})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}

	_, err = runHello(t, remote)

	if !errors.Is(err, ErrUntrustedCardInterface) {
		t.Errorf("Run() error = %v, want %v", err, ErrUntrustedCardInterface)
	}
	if got := hookCalls.Load(); got != 0 {
		t.Errorf("interceptor calls = %d, want 0", got)
	}
	if got := fetchCalls.Load(); got != 0 {
		t.Errorf("fetcher calls = %d, want 0", got)
	}
}

// TestRemoteAgent_CardRequestInterceptorErrorAbortsFetch pins that an
// interceptor error aborts the fetch before any request, skips the later
// interceptors, and is wrapped in the text
// "Failed to resolve AgentCard from URL <url>: <cause>". It fails when the
// error is swallowed, wrapped with %v, or the chain goes on after it.
func TestRemoteAgent_CardRequestInterceptorErrorAbortsFetch(t *testing.T) {
	peer := newCardPeer(t, "Network description")
	errHook := errors.New("token lookup failed")
	var laterCalls atomic.Int32
	failing := func(agent.Context) (http.Header, error) { return nil, errHook }
	later := func(agent.Context) (http.Header, error) {
		laterCalls.Add(1)
		return nil, nil
	}
	source := peer.URL + "/.well-known/agent-card.json"
	remote, err := NewA2A(A2AConfig{
		Name:                    "remote",
		AgentCardProvider:       NewAgentCardProvider(source),
		CardRequestInterceptors: []CardRequestInterceptor{failing, later},
	})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}

	events, err := runHello(t, remote)

	for _, want := range []string{"agent card resolution failed: ", "Failed to resolve AgentCard from URL " + source + ": token lookup failed"} {
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("Run() error = %v, want it to contain %q", err, want)
		}
	}
	if !errors.Is(err, errHook) {
		t.Errorf("Run() error = %v, want one wrapping the interceptor's error", err)
	}
	if got := laterCalls.Load(); got != 0 {
		t.Errorf("later interceptor calls = %d, want 0", got)
	}
	if got := len(peer.cardGets()); got != 0 {
		t.Errorf("card GETs = %d, want 0", got)
	}
	if len(events) != 0 {
		t.Errorf("Run() events = %d, want 0", len(events))
	}
}

// TestRemoteAgent_CardRequestInterceptorsSkipNonURLCards pins that the
// interceptors run only for a URL source of a built-in provider: a static card,
// a file source and a provider of the caller's own never call them. It fails
// when the agent calls them before resolving, or for every source kind.
func TestRemoteAgent_CardRequestInterceptorsSkipNonURLCards(t *testing.T) {
	peer := newCardPeer(t, "Network description")
	card := jsonRPCCard("peer", peer.invokeURL())
	path := filepath.Join(t.TempDir(), "card.json")
	writeCardFile(t, path, card)
	tests := []struct {
		name string
		cfg  A2AConfig
	}{
		{name: "static card", cfg: A2AConfig{AgentCard: card}},
		{name: "file source", cfg: A2AConfig{AgentCardProvider: NewAgentCardProvider(path)}},
		{name: "custom provider", cfg: A2AConfig{AgentCardProvider: func(context.Context) (*a2a.AgentCard, error) { return card, nil }}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var hookCalls atomic.Int32
			cfg := tt.cfg
			cfg.Name = "remote"
			cfg.CardRequestInterceptors = []CardRequestInterceptor{func(agent.Context) (http.Header, error) {
				hookCalls.Add(1)
				return http.Header{"X-A": {"1"}}, nil
			}}
			remote, err := NewA2A(cfg)
			if err != nil {
				t.Fatalf("NewA2A() error = %v", err)
			}

			_, err = runHello(t, remote)
			if err != nil {
				t.Errorf("Run() error = %v, want nil", err)
			}
			if got := hookCalls.Load(); got != 0 {
				t.Errorf("interceptor calls = %d, want 0", got)
			}
		})
	}
}

// TestRemoteAgent_CardRequestInterceptorHeaderOverridesStaticHeader pins that
// an interceptor's header replaces a static agentcard.WithRequestHeader of the
// same name whatever the spelling, so the name carries one value on the wire.
// It fails when the header is appended to the static one, or passed to the
// resolver under the interceptor's own spelling.
func TestRemoteAgent_CardRequestInterceptorHeaderOverridesStaticHeader(t *testing.T) {
	peer := newCardPeer(t, "Network description")
	remote, err := NewA2A(A2AConfig{
		Name:              "remote",
		AgentCardProvider: NewAgentCardProvider(peer.URL, agentcard.WithRequestHeader("x-api-key", "static")),
		CardRequestInterceptors: []CardRequestInterceptor{func(agent.Context) (http.Header, error) {
			return http.Header{"X-Api-Key": {"hook"}}, nil
		}},
	})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}

	_, _ = runHello(t, remote)

	gets := peer.cardGets()
	if len(gets) != 1 {
		t.Fatalf("card GETs = %d, want 1", len(gets))
	}
	if diff := cmp.Diff([]string{"hook"}, gets[0]["X-Api-Key"]); diff != "" {
		t.Errorf("card GET X-Api-Key mismatch (-want +got):\n%s", diff)
	}
}

// TestRemoteAgent_CardRequestInterceptorsCopiedAtConstruction pins that the
// agent keeps the interceptors it was built with. It fails when NewA2A keeps
// the caller's slice.
func TestRemoteAgent_CardRequestInterceptorsCopiedAtConstruction(t *testing.T) {
	peer := newCardPeer(t, "Network description")
	hookA := func(agent.Context) (http.Header, error) { return http.Header{"X-Hook": {"a"}}, nil }
	hookB := func(agent.Context) (http.Header, error) { return http.Header{"X-Hook": {"b"}}, nil }
	ics := []CardRequestInterceptor{hookA}
	remote, err := NewA2A(A2AConfig{Name: "remote", AgentCardProvider: NewAgentCardProvider(peer.URL), CardRequestInterceptors: ics})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}
	ics[0] = hookB

	_, _ = runHello(t, remote)

	gets := peer.cardGets()
	if len(gets) != 1 {
		t.Fatalf("card GETs = %d, want 1", len(gets))
	}
	if diff := cmp.Diff([]string{"a"}, gets[0]["X-Hook"]); diff != "" {
		t.Errorf("card GET X-Hook mismatch (-want +got):\n%s", diff)
	}
}

// TestRemoteAgent_CardRequestInterceptorsMakeCardPerInvocation pins that any
// interceptor, a nil one included, makes a URL card per invocation and never
// adopted, while an empty list keeps it shared and adopted, capped and fenced.
// It fails when the per-invocation rule ignores the interceptors, tests the
// slice against nil instead of its length, adopts a per-invocation card, or
// refuses to adopt a network card.
func TestRemoteAgent_CardRequestInterceptorsMakeCardPerInvocation(t *testing.T) {
	hook := func(agent.Context) (http.Header, error) { return http.Header{"X-A": {"1"}}, nil }
	tests := []struct {
		name     string
		ics      []CardRequestInterceptor
		wantGets int
		wantDesc string
	}{
		{name: "nil list", ics: nil, wantGets: 1, wantDesc: ""},
		{name: "empty list", ics: []CardRequestInterceptor{}, wantGets: 1, wantDesc: ""},
		{name: "nil interceptor", ics: []CardRequestInterceptor{nil}, wantGets: 2, wantDesc: ""},
		{name: "interceptor", ics: []CardRequestInterceptor{hook}, wantGets: 2, wantDesc: ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			peer := newCardPeer(t, "Network description")
			remote, err := NewA2A(A2AConfig{Name: "remote", AgentCardProvider: NewAgentCardProvider(peer.URL), CardRequestInterceptors: tt.ics})
			if err != nil {
				t.Fatalf("NewA2A() error = %v", err)
			}
			tr := newTestRunner(t, remote)

			for _, id := range []string{"s1", "s2"} {
				if _, err := tr.run(t.Context(), id, nil); err != nil {
					t.Fatalf("run(%s) error = %v", id, err)
				}
			}

			if got := len(peer.cardGets()); got != tt.wantGets {
				t.Errorf("card GETs = %d, want %d", got, tt.wantGets)
			}
			if got := remote.Description(); got != tt.wantDesc {
				t.Errorf("Description() = %q, want %q", got, tt.wantDesc)
			}
		})
	}
}

// TestRemoteAgent_CardRequestInterceptorConcurrentInvocations pins that
// concurrent invocations of one agent each fetch the card with their own
// headers. It fails when the headers or the per-invocation card live on the
// agent or the provider, or the invocation store is unsynchronized (the suite
// runs under -race).
func TestRemoteAgent_CardRequestInterceptorConcurrentInvocations(t *testing.T) {
	peer := newCardPeer(t, "Network description")
	hook := func(ctx agent.Context) (http.Header, error) {
		return http.Header{"X-Session": {ctx.Session().ID()}}, nil
	}
	remote, err := NewA2A(A2AConfig{Name: "remote", AgentCardProvider: NewAgentCardProvider(peer.URL), CardRequestInterceptors: []CardRequestInterceptor{hook}})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}
	tr := newTestRunner(t, remote)
	ids := []string{"s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9"}
	errs := make([]error, len(ids))
	var wg sync.WaitGroup

	for i, id := range ids {
		wg.Go(func() { _, errs[i] = tr.run(t.Context(), id, nil) })
	}
	wg.Wait()

	for i, err := range errs {
		if err != nil {
			t.Errorf("run(%s) error = %v", ids[i], err)
		}
	}
	var got []string
	for _, h := range peer.cardGets() {
		got = append(got, h["X-Session"]...)
	}
	slices.Sort(got)
	if diff := cmp.Diff(ids, got); diff != "" {
		t.Errorf("X-Session values of the card GETs mismatch (-want +got):\n%s", diff)
	}
}

// TestRemoteAgent_CardRequestInterceptorHeadersFollowOnlyAcceptedRedirects
// pins that the interceptors' headers go on the first request of a card GET
// and on a redirected hop only when credredirect.Check accepts the hop. It
// fails when the header is assigned on every hop without the check, only on
// the first request, or when the earlier hops are not passed to the check.
func TestRemoteAgent_CardRequestInterceptorHeadersFollowOnlyAcceptedRedirects(t *testing.T) {
	hook := func(agent.Context) (http.Header, error) { return http.Header{"X-Api-Key": {"secret"}}, nil }
	newRemote := func(t *testing.T, source string) agent.Agent {
		t.Helper()
		remote, err := NewA2A(A2AConfig{Name: "remote", AgentCardProvider: NewAgentCardProvider(source), CardRequestInterceptors: []CardRequestInterceptor{hook}})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}
		return remote
	}

	t.Run("another port", func(t *testing.T) {
		var mu sync.Mutex
		var atA, atB [][]string
		b := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			atB = append(atB, r.Header["X-Api-Key"])
			mu.Unlock()
			http.NotFound(w, r)
		}))
		t.Cleanup(b.Close)
		a := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			atA = append(atA, r.Header["X-Api-Key"])
			mu.Unlock()
			http.Redirect(w, r, b.URL+"/.well-known/agent-card.json", http.StatusFound)
		}))
		t.Cleanup(a.Close)

		_, _ = runHello(t, newRemote(t, a.URL))

		mu.Lock()
		defer mu.Unlock()
		if diff := cmp.Diff([][]string{{"secret"}}, atA); diff != "" {
			t.Errorf("X-Api-Key at the card URL mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([][]string{nil}, atB); diff != "" {
			t.Errorf("X-Api-Key at the other port mismatch (-want +got):\n%s", diff)
		}
	})
	t.Run("same server", func(t *testing.T) {
		var mu sync.Mutex
		var atMoved [][]string
		a := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/moved" {
				mu.Lock()
				atMoved = append(atMoved, r.Header["X-Api-Key"])
				mu.Unlock()
				http.NotFound(w, r)
				return
			}
			http.Redirect(w, r, "/moved", http.StatusFound)
		}))
		t.Cleanup(a.Close)

		_, _ = runHello(t, newRemote(t, a.URL))

		mu.Lock()
		defer mu.Unlock()
		if diff := cmp.Diff([][]string{{"secret"}}, atMoved); diff != "" {
			t.Errorf("X-Api-Key at /moved mismatch (-want +got):\n%s", diff)
		}
	})
}

// TestRemoteAgent_CardRequestInterceptorMergeOrdersSpellingsWithinOneHeader
// pins that one interceptor returning one name in two spellings sends the
// value of the raw key that sorts last ("x-a" after "X-A"), on every fetch.
// It fails when the merge ranges over the interceptor's map directly: each GET
// then carries "upper" with probability one half, so 32 GETs miss that with
// probability 2^-32.
func TestRemoteAgent_CardRequestInterceptorMergeOrdersSpellingsWithinOneHeader(t *testing.T) {
	peer := newCardPeer(t, "Network description")
	hook := func(agent.Context) (http.Header, error) {
		return http.Header{"x-a": {"lower"}, "X-A": {"upper"}}, nil
	}
	remote, err := NewA2A(A2AConfig{Name: "remote", AgentCardProvider: NewAgentCardProvider(peer.URL), CardRequestInterceptors: []CardRequestInterceptor{hook}})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}

	for range 32 {
		_, _ = runHello(t, remote)
	}

	gets := peer.cardGets()
	if len(gets) != 32 {
		t.Fatalf("card GETs = %d, want 32", len(gets))
	}
	for i, h := range gets {
		if diff := cmp.Diff([]string{"lower"}, h["X-A"]); diff != "" {
			t.Fatalf("card GET %d X-A mismatch (-want +got):\n%s", i, diff)
		}
	}
}

// TestRemoteAgent_RunWithoutRunConfigResolvesCardAndCredential pins that a run
// on a context the runner did not build, which carries no run configuration,
// resolves the card and the credential for that run without a panic and caches
// neither. It fails when a nil run configuration is dereferenced, a store miss
// skips the interceptors or the credential, or the card or credential falls
// back to a cache on the agent or provider.
func TestRemoteAgent_RunWithoutRunConfigResolvesCardAndCredential(t *testing.T) {
	peer := newCardPeer(t, "Network description")
	creds := &countingAuth{inner: auth.StaticToken("tok")}
	remote, err := NewA2A(A2AConfig{
		Name:                    "remote",
		AgentCardProvider:       NewAgentCardProvider(peer.URL),
		CardRequestInterceptors: []CardRequestInterceptor{func(agent.Context) (http.Header, error) { return http.Header{"X-A": {"1"}}, nil }},
		Auth:                    creds,
	})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}

	for i := range 2 {
		if _, err := runHello(t, remote); err != nil {
			t.Errorf("run %d error = %v, want nil", i, err)
		}
	}

	gets := peer.cardGets()
	if len(gets) != 2 {
		t.Fatalf("card GETs = %d, want 2", len(gets))
	}
	for i, h := range gets {
		if diff := cmp.Diff([]string{"1"}, h["X-A"]); diff != "" {
			t.Errorf("card GET %d X-A mismatch (-want +got):\n%s", i, diff)
		}
		if diff := cmp.Diff([]string{"Bearer tok"}, h["Authorization"]); diff != "" {
			t.Errorf("card GET %d Authorization mismatch (-want +got):\n%s", i, diff)
		}
	}
	if got := creds.calls.Load(); got != 2 {
		t.Errorf("credential provider calls = %d, want 2", got)
	}
	if diff := cmp.Diff([]string{"Bearer tok", "Bearer tok"}, peer.sendAuth()); diff != "" {
		t.Errorf("Authorization of the messages the peer received mismatch (-want +got):\n%s", diff)
	}
}

// TestRemoteAgent_CardRequestInterceptorMergeIgnoresHeaderNameCase pins that
// card headers are merged on the canonical name, so "x-common" and "X-Common"
// from two interceptors are one name and only the later value reaches the
// wire. It fails when the merge keys on the raw name.
func TestRemoteAgent_CardRequestInterceptorMergeIgnoresHeaderNameCase(t *testing.T) {
	peer := newCardPeer(t, "Network description")
	h1 := func(agent.Context) (http.Header, error) {
		return http.Header{"x-common": {"a"}, "X-A": {"1"}}, nil
	}
	h2 := func(agent.Context) (http.Header, error) { return http.Header{"X-Common": {"b"}}, nil }
	remote, err := NewA2A(A2AConfig{Name: "remote", AgentCardProvider: NewAgentCardProvider(peer.URL), CardRequestInterceptors: []CardRequestInterceptor{h1, h2}})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}

	_, _ = runHello(t, remote)

	gets := peer.cardGets()
	if len(gets) != 1 {
		t.Fatalf("card GETs = %d, want 1", len(gets))
	}
	if diff := cmp.Diff([]string{"b"}, gets[0]["X-Common"]); diff != "" {
		t.Errorf("card GET X-Common mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{"1"}, gets[0]["X-A"]); diff != "" {
		t.Errorf("card GET X-A mismatch (-want +got):\n%s", diff)
	}
}

// TestRemoteAgent_AuthCredentialOverridesInterceptorHeader pins that adk-go
// applies the credential last, under the canonical name, so an interceptor
// header of the same name in another spelling does not survive next to it. It
// fails when the interceptors' headers are applied below the auth transport,
// or added under their raw spelling.
func TestRemoteAgent_AuthCredentialOverridesInterceptorHeader(t *testing.T) {
	peer := newCardPeer(t, "Network description")
	remote, err := NewA2A(A2AConfig{
		Name:              "remote",
		AgentCardProvider: NewAgentCardProvider(peer.URL),
		Auth:              auth.StaticToken("tok"),
		CardRequestInterceptors: []CardRequestInterceptor{func(agent.Context) (http.Header, error) {
			return http.Header{"authorization": {"Bearer caller"}}, nil
		}},
	})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}

	_, _ = runHello(t, remote)

	gets := peer.cardGets()
	if len(gets) != 1 {
		t.Fatalf("card GETs = %d, want 1", len(gets))
	}
	if diff := cmp.Diff([]string{"Bearer tok"}, gets[0]["Authorization"]); diff != "" {
		t.Errorf("card GET Authorization mismatch (-want +got):\n%s", diff)
	}
}

// TestRemoteAgent_PerInvocationCardKeyHoldsProvider pins that the
// per-invocation card is kept per built-in provider: a custom provider that
// calls two built-in providers in one invocation gets each one's card. It
// fails when the key of the per-invocation card drops the provider, so the
// second provider is served the first one's card.
func TestRemoteAgent_PerInvocationCardKeyHoldsProvider(t *testing.T) {
	a := newCardPeer(t, "A", withCardName("card-a"))
	b := newCardPeer(t, "B", withCardName("card-b"))
	providerA, providerB := NewAgentCardProvider(a.URL), NewAgentCardProvider(b.URL)
	var names []string
	custom := func(ctx context.Context) (*a2a.AgentCard, error) {
		first, err := providerA(ctx)
		if err != nil {
			return nil, err
		}
		second, err := providerB(ctx)
		if err != nil {
			return nil, err
		}
		names = append(names, first.Name, second.Name)
		return second, nil
	}
	remote, err := NewA2A(A2AConfig{Name: "remote", AgentCardProvider: custom, CardRequestInterceptors: []CardRequestInterceptor{nil}})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}

	_, err = newTestRunner(t, remote).run(t.Context(), "s", nil)
	if err != nil {
		t.Fatalf("run() error = %v", err)
	}
	if diff := cmp.Diff([]string{"card-a", "card-b"}, names); diff != "" {
		t.Errorf("card names the custom provider received mismatch (-want +got):\n%s", diff)
	}
	if got := len(a.cardGets()); got != 1 {
		t.Errorf("card GETs at a = %d, want 1", got)
	}
	if got := len(b.cardGets()); got != 1 {
		t.Errorf("card GETs at b = %d, want 1", got)
	}
}

// TestRemoteAgent_PerInvocationCardKeyHoldsAgentName pins that the
// per-invocation card is kept per agent: two agents with interceptors sharing
// one built-in provider, run one after the other in one invocation, each fetch
// with their own headers. It fails when the key of the per-invocation card
// drops the agent's name, so the second agent is served the first one's card.
func TestRemoteAgent_PerInvocationCardKeyHoldsAgentName(t *testing.T) {
	peer := newCardPeer(t, "Network description")
	p := NewAgentCardProvider(peer.URL)
	newRemote := func(name string) agent.Agent {
		remote, err := NewA2A(A2AConfig{Name: name, AgentCardProvider: p, CardRequestInterceptors: []CardRequestInterceptor{
			func(agent.Context) (http.Header, error) { return http.Header{"X-Agent": {name}}, nil },
		}})
		if err != nil {
			t.Fatalf("NewA2A(%s) error = %v", name, err)
		}
		return remote
	}
	root, err := sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{
		Name:      "root",
		SubAgents: []agent.Agent{newRemote("alpha"), newRemote("beta")},
	}})
	if err != nil {
		t.Fatalf("sequentialagent.New() error = %v", err)
	}

	_, err = newTestRunner(t, root).run(t.Context(), "s", nil)
	if err != nil {
		t.Fatalf("run() error = %v", err)
	}

	var got []string
	for _, h := range peer.cardGets() {
		got = append(got, h["X-Agent"]...)
	}
	if diff := cmp.Diff([]string{"alpha", "beta"}, got); diff != "" {
		t.Errorf("X-Agent values of the card GETs mismatch (-want +got):\n%s", diff)
	}
}

// newFetcherAgent returns a remote agent whose card comes from fetch for an
// https source, with the given CardFetchTimeout and a client that sends
// nothing over the network.
func newFetcherAgent(t *testing.T, fetch AgentCardFetcher, timeout time.Duration) agent.Agent {
	t.Helper()
	remote, err := NewA2A(A2AConfig{
		Name:              "remote",
		AgentCardProvider: NewAgentCardProviderWithFetcher("https://example.com/agent.json", fetch),
		CardFetchTimeout:  timeout,
		ClientProvider:    (&spyClientProvider{}).provide,
	})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}
	return remote
}

// cardPeer is an A2A peer on a loopback address that serves a card naming its
// own /invoke endpoint at the well-known path, answers message sends with
// "ok", and records the headers of every card GET and message send.
type cardPeer struct {
	*httptest.Server
	cardName    string
	description string

	mu    sync.Mutex
	gets  []http.Header
	posts []http.Header
}

type cardPeerOption func(*cardPeer)

func withCardName(name string) cardPeerOption { return func(p *cardPeer) { p.cardName = name } }

func newCardPeer(t *testing.T, description string, opts ...cardPeerOption) *cardPeer {
	t.Helper()
	p := &cardPeer{Server: httptest.NewUnstartedServer(nil), cardName: "peer", description: description}
	for _, opt := range opts {
		opt(p)
	}
	executor := &mockA2AExecutor{
		executeFn: func(ctx context.Context, execCtx *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
			return func(yield func(a2a.Event, error) bool) {
				msg := a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("ok"))
				msg.TaskID = execCtx.TaskID
				msg.ContextID = execCtx.ContextID
				yield(msg, nil)
			}
		},
	}
	rpc := a2asrv.NewJSONRPCHandler(a2asrv.NewHandler(executor))
	mux := http.NewServeMux()
	mux.HandleFunc("/invoke", func(w http.ResponseWriter, r *http.Request) {
		p.mu.Lock()
		p.posts = append(p.posts, r.Header.Clone())
		p.mu.Unlock()
		rpc.ServeHTTP(w, r)
	})
	mux.HandleFunc("/.well-known/agent-card.json", func(w http.ResponseWriter, r *http.Request) {
		p.mu.Lock()
		p.gets = append(p.gets, r.Header.Clone())
		p.mu.Unlock()
		card := jsonRPCCard(p.cardName, p.invokeURL())
		card.Description = p.description
		card.Capabilities = a2a.AgentCapabilities{Streaming: true}
		if err := json.NewEncoder(w).Encode(card); err != nil {
			t.Errorf("json.Encode(agentCard) error = %v", err)
		}
	})
	p.Config.Handler = mux
	p.Start()
	t.Cleanup(p.Close)
	return p
}

func (p *cardPeer) invokeURL() string { return p.URL + "/invoke" }

// cardGets returns the headers of each card GET so far.
func (p *cardPeer) cardGets() []http.Header {
	p.mu.Lock()
	defer p.mu.Unlock()
	return slices.Clone(p.gets)
}

// sends returns the headers of each message send so far.
func (p *cardPeer) sends() []http.Header {
	p.mu.Lock()
	defer p.mu.Unlock()
	return slices.Clone(p.posts)
}

// sendAuth returns the Authorization header of each message send so far.
func (p *cardPeer) sendAuth() []string {
	var out []string
	for _, h := range p.sends() {
		out = append(out, h.Get("Authorization"))
	}
	return out
}

// countingAuth counts the credentials it resolves through inner.
type countingAuth struct {
	inner auth.CredentialProvider
	calls atomic.Int32
}

func (c *countingAuth) Credential(ctx context.Context) (auth.Credential, error) {
	c.calls.Add(1)
	return c.inner.Credential(ctx)
}

// testRunner runs invocations of one root agent, each on a session of its own.
type testRunner struct {
	r   *runner.Runner
	svc session.Service
}

func newTestRunner(t *testing.T, root agent.Agent) *testRunner {
	t.Helper()
	svc := session.InMemoryService()
	r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: svc})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}
	return &testRunner{r: r, svc: svc}
}

// run creates session id with state and runs one invocation on it with the
// user message "hello", returning its events and the first error.
func (tr *testRunner) run(ctx context.Context, id string, state map[string]any) ([]*session.Event, error) {
	if _, err := tr.svc.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "user", SessionID: id, State: state}); err != nil {
		return nil, fmt.Errorf("create session %s: %w", id, err)
	}
	var events []*session.Event
	for ev, err := range tr.r.Run(ctx, "user", id, genai.NewContentFromText("hello", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			return events, err
		}
		events = append(events, ev)
	}
	return events, nil
}
