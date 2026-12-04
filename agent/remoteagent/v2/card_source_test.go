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
	"io/fs"
	"iter"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"

	"google.golang.org/adk/v2/auth"
	"google.golang.org/adk/v2/session"
)

// countingPeer is an A2A peer on a loopback address. It serves a card naming
// its own /invoke endpoint at the well-known path, answers message sends, and
// records the Authorization header of every card request.
type countingPeer struct {
	*httptest.Server
	mu       sync.Mutex
	cardAuth []string
}

func newCountingPeer(t *testing.T) *countingPeer {
	t.Helper()
	p := &countingPeer{Server: httptest.NewUnstartedServer(nil)}
	invokeURL := "http://" + p.Listener.Addr().String() + "/invoke"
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
	mux := http.NewServeMux()
	mux.Handle("/invoke", a2asrv.NewJSONRPCHandler(a2asrv.NewHandler(executor)))
	mux.HandleFunc("/.well-known/agent-card.json", func(w http.ResponseWriter, r *http.Request) {
		p.mu.Lock()
		p.cardAuth = append(p.cardAuth, r.Header.Get("Authorization"))
		p.mu.Unlock()
		card := &a2a.AgentCard{
			Name:                "peer",
			Description:         "Network description",
			SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(invokeURL, a2a.TransportProtocolJSONRPC)},
			Capabilities:        a2a.AgentCapabilities{Streaming: true},
		}
		if err := json.NewEncoder(w).Encode(card); err != nil {
			t.Errorf("json.Encode(agentCard) error = %v", err)
		}
	})
	p.Config.Handler = mux
	p.Start()
	t.Cleanup(p.Close)
	return p
}

// cardRequests returns the Authorization header of each card request so far.
func (p *countingPeer) cardRequests() []string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return slices.Clone(p.cardAuth)
}

// invokeURL is the endpoint the peer's card names.
func (p *countingPeer) invokeURL() string { return p.URL + "/invoke" }

// scriptedFetcher returns cards[i] on its i-th call, and the last card on
// every call after that.
type scriptedFetcher struct {
	mu    sync.Mutex
	cards []*a2a.AgentCard
	calls int
}

func (f *scriptedFetcher) fetch(context.Context, string, http.Header) (*a2a.AgentCard, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	card := f.cards[min(f.calls, len(f.cards)-1)]
	f.calls++
	return card, nil
}

func (f *scriptedFetcher) count() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.calls
}

// jsonRPCCard returns a card whose interfaces are urls, each bound to JSONRPC.
func jsonRPCCard(name string, urls ...string) *a2a.AgentCard {
	card := &a2a.AgentCard{Name: name}
	for _, u := range urls {
		card.SupportedInterfaces = append(card.SupportedInterfaces, a2a.NewAgentInterface(u, a2a.TransportProtocolJSONRPC))
	}
	return card
}

func writeCardFile(t *testing.T, path string, card *a2a.AgentCard) {
	t.Helper()
	data, err := json.Marshal(card)
	if err != nil {
		t.Fatalf("json.Marshal(card) error = %v", err)
	}
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatalf("os.WriteFile() error = %v", err)
	}
}

// TestNewAgentCardProvider_SourceValidationAndTrimming pins the source checks
// and error texts of resolving a card from a URL and from a file. It fails
// when the source is not trimmed, a blank or host-less source is not refused
// with ErrInvalidAgentCard, a file or fetch error drops its cause or its
// wording, or a fetcher's nil card is returned as a success.
func TestNewAgentCardProvider_SourceValidationAndTrimming(t *testing.T) {
	dir := t.TempDir()
	trimmedFile := filepath.Join(dir, "trimmed.json")
	writeCardFile(t, trimmedFile, &a2a.AgentCard{Name: "trimmed-file"})
	missingFile := filepath.Join(dir, "missing.json")
	badJSON := filepath.Join(dir, "bad.json")
	if err := os.WriteFile(badJSON, []byte("{not json"), 0o600); err != nil {
		t.Fatalf("os.WriteFile() error = %v", err)
	}
	server := newCardServer(t, func(base string) []*a2a.AgentInterface {
		return []*a2a.AgentInterface{{URL: base + "/rpc", ProtocolBinding: a2a.TransportProtocolJSONRPC}}
	})
	boom := errors.New("boom")
	failingFetch := func(context.Context, string, http.Header) (*a2a.AgentCard, error) { return nil, boom }
	nilFetch := func(context.Context, string, http.Header) (*a2a.AgentCard, error) { return nil, nil }
	unexpectedFetch := func(context.Context, string, http.Header) (*a2a.AgentCard, error) {
		t.Error("fetch called, want the source refused before any request")
		return nil, errors.New("unexpected fetch")
	}

	tests := []struct {
		name      string
		provider  AgentCardProvider
		wantName  string
		wantIs    []error
		wantNotIs []error
		wantText  []string
		wantErr   string // the whole error text, when set
	}{
		{
			name:     "empty source",
			provider: NewAgentCardProvider(""),
			wantIs:   []error{ErrInvalidAgentCard},
			wantText: []string{"Agent card source must not be empty"},
		},
		{
			name:     "blank source",
			provider: NewAgentCardProvider("   "),
			wantIs:   []error{ErrInvalidAgentCard},
			wantText: []string{"Agent card source must not be empty"},
		},
		{
			name:     "URL without host",
			provider: NewAgentCardProviderWithFetcher("https://", unexpectedFetch),
			wantIs:   []error{ErrInvalidAgentCard},
			wantErr:  "invalid agent card: Failed to resolve AgentCard from URL https://: Invalid URL format: https://",
		},
		{
			name:     "URL source with surrounding whitespace",
			provider: NewAgentCardProvider("  \t " + server.URL + " \n "),
			wantName: "test-agent",
		},
		{
			name:     "file source with surrounding whitespace",
			provider: NewAgentCardProvider("  " + trimmedFile + "  "),
			wantName: "trimmed-file",
		},
		{
			name:      "missing file",
			provider:  NewAgentCardProvider(missingFile),
			wantIs:    []error{fs.ErrNotExist},
			wantNotIs: []error{ErrInvalidAgentCard},
			wantErr:   "Failed to resolve AgentCard from file " + missingFile + ": Agent card file not found: " + missingFile,
		},
		{
			name:      "directory",
			provider:  NewAgentCardProvider(dir),
			wantNotIs: []error{ErrInvalidAgentCard},
			wantErr:   "Failed to resolve AgentCard from file " + dir + ": Path is not a file: " + dir,
		},
		{
			name:     "invalid JSON",
			provider: NewAgentCardProvider(badJSON),
			wantIs:   []error{ErrInvalidAgentCard},
			wantText: []string{"Invalid JSON in agent card file "},
		},
		{
			name:     "fetch failure",
			provider: NewAgentCardProviderWithFetcher("https://example.com/agent.json", failingFetch),
			wantIs:   []error{boom},
			wantText: []string{"Failed to resolve AgentCard from URL https://example.com/agent.json: boom"},
		},
		{
			name:     "fetcher returns no card",
			provider: NewAgentCardProviderWithFetcher("https://example.com/agent.json", nilFetch),
			wantIs:   []error{ErrInvalidAgentCard},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			card, err := tt.provider(t.Context())
			if tt.wantName != "" {
				if err != nil {
					t.Fatalf("provider() error = %v, want nil", err)
				}
				if card.Name != tt.wantName {
					t.Errorf("card.Name = %q, want %q", card.Name, tt.wantName)
				}
				return
			}
			if err == nil {
				t.Fatalf("provider() = %+v, nil; want an error", card)
			}
			if card != nil {
				t.Errorf("provider() card = %+v, want nil with an error", card)
			}
			for _, target := range tt.wantIs {
				if !errors.Is(err, target) {
					t.Errorf("errors.Is(%v, %v) = false, want true", err, target)
				}
			}
			for _, target := range tt.wantNotIs {
				if errors.Is(err, target) {
					t.Errorf("errors.Is(%v, %v) = true, want false", err, target)
				}
			}
			for _, text := range tt.wantText {
				if !strings.Contains(err.Error(), text) {
					t.Errorf("error = %q, want it to contain %q", err, text)
				}
			}
			if tt.wantErr != "" && err.Error() != tt.wantErr {
				t.Errorf("error = %q, want %q", err, tt.wantErr)
			}
		})
	}
}

// TestNewAgentCardProvider_RefusesPlainHTTPNonLoopbackWithoutAuth pins that a
// URL source must be https, or http on a loopback host, before any request and
// whether or not the agent has a credential. It fails when the check runs
// only with Auth, runs after the fetch, or names A2AConfig.Auth.
func TestNewAgentCardProvider_RefusesPlainHTTPNonLoopbackWithoutAuth(t *testing.T) {
	tests := []struct {
		name        string
		source      string
		wantRefused bool
		wantText    string
	}{
		{
			name:        "plain http on a public host",
			source:      "http://example.com/agent.json",
			wantRefused: true,
			wantText:    "Agent card URL must use https, or http on a loopback host: http://example.com/agent.json",
		},
		{
			name:        "dns name that starts like a loopback address",
			source:      "http://127.evil.com/agent.json",
			wantRefused: true,
			wantText:    "Agent card URL must use https, or http on a loopback host: http://127.evil.com/agent.json",
		},
		{
			name:        "plain http without a host",
			source:      "http:///agent.json",
			wantRefused: true,
			wantText:    "Agent card URL must use https, or http on a loopback host: http:///agent.json",
		},
		{
			name:   "plain http on a localhost subdomain",
			source: "http://sub.localhost:8080/agent.json",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := &scriptedFetcher{cards: []*a2a.AgentCard{jsonRPCCard("local", "http://sub.localhost:8080/rpc")}}

			_, err := NewAgentCardProviderWithFetcher(tt.source, f.fetch)(t.Context())

			if !tt.wantRefused {
				if err != nil {
					t.Fatalf("provider() error = %v, want nil", err)
				}
				if got := f.count(); got != 1 {
					t.Errorf("fetches = %d, want 1", got)
				}
				return
			}
			if !errors.Is(err, ErrUntrustedCardInterface) {
				t.Errorf("provider() error = %v, want %v", err, ErrUntrustedCardInterface)
			}
			if err != nil && !strings.Contains(err.Error(), tt.wantText) {
				t.Errorf("error = %q, want it to contain %q", err, tt.wantText)
			}
			if err != nil && strings.Contains(err.Error(), "A2AConfig.Auth") {
				t.Errorf("error = %q, want no mention of A2AConfig.Auth", err)
			}
			if got := f.count(); got != 0 {
				t.Errorf("fetches = %d, want 0", got)
			}
		})
	}
}

// TestNewAgentCardProvider_InterfaceOriginErrorWording pins the four sentences
// of validateCardInterfaceOrigins, and that a card refused for both its RPC
// URL and its origin carries the RPC URL sentence and both sentinels. It
// fails when a message goes back to an older wording or the provider stops
// wrapping ErrInvalidAgentCard for such a card.
func TestNewAgentCardProvider_InterfaceOriginErrorWording(t *testing.T) {
	const source = "https://example.com/agent.json"
	tests := []struct {
		name     string
		card     *a2a.AgentCard
		wantB5   bool
		wantText string
	}{
		{
			name:     "off-origin interface",
			card:     jsonRPCCard("c", "https://attacker.example.net/rpc"),
			wantText: "Agent card RPC URL must have the same origin as the location the card was fetched from (https://example.com/agent.json): https://attacker.example.net/rpc",
		},
		{
			name:     "off-origin second interface",
			card:     jsonRPCCard("c", "https://example.com/rpc", "http://127.0.0.1:9000/"),
			wantText: "Agent card RPC URL must have the same origin as the location the card was fetched from (https://example.com/agent.json): http://127.0.0.1:9000/",
		},
		{
			name:     "plain http interface",
			card:     jsonRPCCard("c", "http://example.com/rpc"),
			wantText: "Agent card RPC URL must use https, or http on a loopback host: http://example.com/rpc",
		},
		{
			name:     "unparsable interface",
			card:     jsonRPCCard("c", "http://[::1"),
			wantB5:   true,
			wantText: "Invalid RPC URL in agent card: (unparsable URL), error:",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := &scriptedFetcher{cards: []*a2a.AgentCard{tt.card}}

			card, err := NewAgentCardProviderWithFetcher(source, f.fetch)(t.Context())

			if card != nil {
				t.Errorf("provider() card = %+v, want nil", card)
			}
			if !errors.Is(err, ErrUntrustedCardInterface) {
				t.Errorf("provider() error = %v, want %v", err, ErrUntrustedCardInterface)
			}
			if got := errors.Is(err, ErrInvalidAgentCard); got != tt.wantB5 {
				t.Errorf("errors.Is(%v, ErrInvalidAgentCard) = %v, want %v", err, got, tt.wantB5)
			}
			if err != nil && !strings.Contains(err.Error(), tt.wantText) {
				t.Errorf("error = %q, want it to contain %q", err, tt.wantText)
			}
		})
	}

	t.Run("unparsable source", func(t *testing.T) {
		err := validateCardInterfaceOrigins(jsonRPCCard("c", "https://example.com/rpc"), "https://[::1")
		if !errors.Is(err, ErrUntrustedCardInterface) {
			t.Errorf("validateCardInterfaceOrigins() error = %v, want %v", err, ErrUntrustedCardInterface)
		}
		if err != nil && !strings.Contains(err.Error(), "Invalid agent card source URL: (unparsable URL), error:") {
			t.Errorf("error = %q, want it to contain %q", err, "Invalid agent card source URL: (unparsable URL), error:")
		}
		if _, ok := errors.AsType[*url.Error](err); !ok {
			t.Errorf("errors.As(%v, *url.Error) = false, want true", err)
		}
	})
}

// TestNewAgentCardProvider_CachesValidatedCardAndRetriesFailures pins that a
// usable public card is fetched once and shared, a refused or unusable card is
// not kept, a URL card fetched with the agent's credential is fetched per
// invocation, and a file card is kept even with a credential. It fails when
// the provider keeps nothing, keeps a card before it passed both checks, keeps
// a credentialed URL card, or stores without compare-and-swap.
func TestNewAgentCardProvider_CachesValidatedCardAndRetriesFailures(t *testing.T) {
	const source = "https://example.com/agent.json"

	t.Run("public URL card fetched once", func(t *testing.T) {
		f := &scriptedFetcher{cards: []*a2a.AgentCard{jsonRPCCard("c", "https://example.com/rpc")}}
		provider := NewAgentCardProviderWithFetcher(source, f.fetch)

		card1, err1 := provider(t.Context())
		card2, err2 := provider(t.Context())

		if err1 != nil || err2 != nil {
			t.Fatalf("provider() errors = %v, %v; want nil, nil", err1, err2)
		}
		if card1 == card2 {
			t.Errorf("provider() returned the same pointer %p twice, want independent copies", card1)
		}
		if !reflect.DeepEqual(card1, card2) {
			t.Errorf("provider() returned different cards %+v vs %+v", card1, card2)
		}
		if got := f.count(); got != 1 {
			t.Errorf("fetches = %d, want 1", got)
		}
	})

	t.Run("off-origin card not kept", func(t *testing.T) {
		f := &scriptedFetcher{cards: []*a2a.AgentCard{
			jsonRPCCard("bad", "https://attacker.example.net/rpc"),
			jsonRPCCard("good", "https://example.com/rpc"),
		}}
		provider := NewAgentCardProviderWithFetcher(source, f.fetch)

		_, err1 := provider(t.Context())
		card2, err2 := provider(t.Context())

		if !errors.Is(err1, ErrUntrustedCardInterface) {
			t.Errorf("first provider() error = %v, want %v", err1, ErrUntrustedCardInterface)
		}
		if err2 != nil || card2.Name != "good" {
			t.Errorf("second provider() = %+v, %v; want the card named good", card2, err2)
		}
		if got := f.count(); got != 2 {
			t.Errorf("fetches = %d, want 2", got)
		}
	})

	t.Run("card without an RPC URL returned but not kept", func(t *testing.T) {
		f := &scriptedFetcher{cards: []*a2a.AgentCard{{Name: "no-iface"}}}
		provider := NewAgentCardProviderWithFetcher(source, f.fetch)

		card1, err1 := provider(t.Context())
		card2, err2 := provider(t.Context())

		if err1 != nil || err2 != nil {
			t.Fatalf("provider() errors = %v, %v; want nil, nil", err1, err2)
		}
		if card1.Name != "no-iface" || card2.Name != "no-iface" {
			t.Errorf("provider() names = %q, %q; want no-iface twice", card1.Name, card2.Name)
		}
		if got := f.count(); got != 2 {
			t.Errorf("fetches = %d, want 2", got)
		}
	})

	t.Run("URL card refused by the agent is fetched again", func(t *testing.T) {
		peer := newCountingPeer(t)
		f := &scriptedFetcher{cards: []*a2a.AgentCard{
			{Name: "no-iface"},
			jsonRPCCard("good", peer.invokeURL()),
		}}
		remoteAgent, err := NewA2A(A2AConfig{Name: "a2a", AgentCardProvider: NewAgentCardProviderWithFetcher(peer.URL+"/agent.json", f.fetch)})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		_, err1 := runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), remoteAgent)
		_, err2 := runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), remoteAgent)

		if !errors.Is(err1, ErrInvalidAgentCard) {
			t.Errorf("first Run() error = %v, want %v", err1, ErrInvalidAgentCard)
		}
		if err2 != nil {
			t.Errorf("second Run() error = %v, want nil", err2)
		}
		if got := f.count(); got != 2 {
			t.Errorf("fetches = %d, want 2", got)
		}
	})

	t.Run("file card refused by the agent is read again", func(t *testing.T) {
		peer := newCountingPeer(t)
		path := filepath.Join(t.TempDir(), "card.json")
		writeCardFile(t, path, &a2a.AgentCard{Name: "no-iface"})
		remoteAgent, err := NewA2A(A2AConfig{Name: "a2a", AgentCardProvider: NewAgentCardProvider(path)})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		_, err1 := runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), remoteAgent)
		writeCardFile(t, path, jsonRPCCard("good", peer.invokeURL()))
		_, err2 := runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), remoteAgent)

		if !errors.Is(err1, ErrInvalidAgentCard) {
			t.Errorf("first Run() error = %v, want %v", err1, ErrInvalidAgentCard)
		}
		if err2 != nil {
			t.Errorf("second Run() error = %v, want nil", err2)
		}
	})

	t.Run("URL card with Auth fetched per invocation", func(t *testing.T) {
		peer := newCountingPeer(t)
		remoteAgent, err := NewA2A(A2AConfig{Name: "a2a", AgentCardProvider: NewAgentCardProvider(peer.URL), Auth: auth.StaticToken("tok")})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		for i := range 2 {
			if _, err := runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), remoteAgent); err != nil {
				t.Fatalf("Run() #%d error = %v", i+1, err)
			}
		}

		if got := len(peer.cardRequests()); got != 2 {
			t.Errorf("card requests = %d, want 2", got)
		}
	})

	t.Run("file card with Auth kept", func(t *testing.T) {
		peer := newCountingPeer(t)
		path := filepath.Join(t.TempDir(), "card.json")
		writeCardFile(t, path, jsonRPCCard("first-file-card", peer.invokeURL()))
		remoteAgent, err := NewA2A(A2AConfig{Name: "a2a", AgentCardProvider: NewAgentCardProvider(path), Auth: auth.StaticToken("tok")})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}

		_, err1 := runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), remoteAgent)
		if err := os.Remove(path); err != nil {
			t.Fatalf("os.Remove() error = %v", err)
		}
		_, err2 := runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), remoteAgent)

		if err1 != nil || err2 != nil {
			t.Errorf("Run() errors = %v, %v; want nil, nil: the second run uses the kept card", err1, err2)
		}
	})

	t.Run("concurrent first calls share one card", func(t *testing.T) {
		var fetches atomic.Int32
		fetch := func(context.Context, string, http.Header) (*a2a.AgentCard, error) {
			n := fetches.Add(1)
			time.Sleep(5 * time.Millisecond)
			return jsonRPCCard(fmt.Sprintf("c-%d", n), "https://example.com/rpc"), nil
		}
		provider := NewAgentCardProviderWithFetcher(source, fetch)

		const n = 20
		cards := make([]*a2a.AgentCard, n)
		var wg sync.WaitGroup
		for i := range n {
			wg.Go(func() {
				card, err := provider(t.Context())
				if err != nil {
					t.Errorf("provider() error = %v", err)
				}
				cards[i] = card
			})
		}
		wg.Wait()
		before := fetches.Load()
		later, err := provider(t.Context())

		for i, card := range cards {
			if card == nil || !reflect.DeepEqual(card, cards[0]) {
				t.Errorf("cards[%d] = %+v, want %+v", i, card, cards[0])
			}
			if i > 0 && card == cards[0] {
				t.Errorf("cards[%d] aliases cards[0] (%p), want independent copies", i, card)
			}
		}
		if err != nil || !reflect.DeepEqual(later, cards[0]) || later == cards[0] {
			t.Errorf("later provider() = %+v (%p), %v; want equal copy of %+v (%p), nil", later, later, err, cards[0], cards[0])
		}
		if got := fetches.Load(); got != before {
			t.Errorf("fetches after the first calls = %d, want %d", got, before)
		}
	})
}

// TestNewAgentCardProvider_RedactsURLSecretsInErrors pins that no error of card
// resolution shows the userinfo, query or fragment of the source or of a card
// URL, while errors.Is and errors.As still reach the cause. adk-go's AGENTS.md
// keeps URLs that may carry tokens out of errors. It fails when describeURL
// or redactCause is dropped from any site, or redactedError stops unwrapping
// to its cause.
func TestNewAgentCardProvider_RedactsURLSecretsInErrors(t *testing.T) {
	closedPort := func(t *testing.T) string {
		t.Helper()
		l, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatalf("net.Listen() error = %v", err)
		}
		addr := l.Addr().String()
		if err := l.Close(); err != nil {
			t.Fatalf("listener.Close() error = %v", err)
		}
		return addr
	}
	secretSource := "https://user:secret-pass@example.com/agent.json?api_key=SECRET_TOKEN#frag"
	urlErrFetch := func(_ context.Context, cardURL string, _ http.Header) (*a2a.AgentCard, error) {
		return nil, &url.Error{Op: "Get", URL: cardURL, Err: errors.New("boom")}
	}
	cardFetch := func(card *a2a.AgentCard) AgentCardFetcher {
		return func(context.Context, string, http.Header) (*a2a.AgentCard, error) { return card, nil }
	}
	isURLError := func(err error) bool { return errors.As(err, new(*url.Error)) }

	tests := []struct {
		name     string
		resolve  func(t *testing.T) error
		wantText []string
		secrets  []string
		check    func(t *testing.T, err error)
	}{
		{
			name: "plain http source refused",
			resolve: func(t *testing.T) error {
				_, err := NewAgentCardProviderWithFetcher("http://user:secret-pass@example.com/agent.json?api_key=SECRET_TOKEN#frag", urlErrFetch)(t.Context())
				return err
			},
			wantText: []string{"http://example.com/agent.json"},
			secrets:  []string{"secret-pass", "SECRET_TOKEN", "frag"},
			check: func(t *testing.T, err error) {
				if !errors.Is(err, ErrUntrustedCardInterface) {
					t.Errorf("errors.Is(%v, ErrUntrustedCardInterface) = false, want true", err)
				}
			},
		},
		{
			name: "default fetcher against a closed port",
			resolve: func(t *testing.T) error {
				_, err := NewAgentCardProvider("http://user:secret-pass@" + closedPort(t) + "/agent.json?api_key=SECRET_TOKEN#frag")(t.Context())
				return err
			},
			wantText: []string{"Failed to resolve AgentCard from URL http://127.0.0.1:"},
			secrets:  []string{"secret-pass", "SECRET_TOKEN", "frag"},
			check: func(t *testing.T, err error) {
				if !isURLError(err) {
					t.Errorf("errors.As(%v, *url.Error) = false, want true", err)
				}
				if !errors.As(err, new(*net.OpError)) {
					t.Errorf("errors.As(%v, *net.OpError) = false, want true", err)
				}
			},
		},
		{
			name: "fetcher returns a url.Error",
			resolve: func(t *testing.T) error {
				_, err := NewAgentCardProviderWithFetcher(secretSource, urlErrFetch)(t.Context())
				return err
			},
			wantText: []string{"Failed to resolve AgentCard from URL https://example.com/agent.json:", "boom"},
			secrets:  []string{"secret-pass", "SECRET_TOKEN", "frag"},
			check: func(t *testing.T, err error) {
				if !isURLError(err) {
					t.Errorf("errors.As(%v, *url.Error) = false, want true", err)
				}
			},
		},
		{
			name: "url.Error for another URL deeper in the cause",
			resolve: func(t *testing.T) error {
				redirected := func(context.Context, string, http.Header) (*a2a.AgentCard, error) {
					return nil, fmt.Errorf("card request failed: %w", &url.Error{Op: "Get", URL: "https://cdn.example.com/card.json?sig=REDIRECT_SECRET#frag", Err: errors.New("boom")})
				}
				_, err := NewAgentCardProviderWithFetcher("https://example.com/agent.json", redirected)(t.Context())
				return err
			},
			wantText: []string{`Get "https://cdn.example.com/card.json": boom`},
			secrets:  []string{"REDIRECT_SECRET", "frag"},
			check: func(t *testing.T, err error) {
				if !isURLError(err) {
					t.Errorf("errors.As(%v, *url.Error) = false, want true", err)
				}
			},
		},
		{
			name: "fetcher error that repeats the query",
			resolve: func(t *testing.T) error {
				echoing := func(context.Context, string, http.Header) (*a2a.AgentCard, error) {
					return nil, errors.New("server rejected api_key=SECRET_TOKEN")
				}
				_, err := NewAgentCardProviderWithFetcher(secretSource, echoing)(t.Context())
				return err
			},
			wantText: []string{"Failed to resolve AgentCard from URL https://example.com/agent.json: server rejected"},
			secrets:  []string{"SECRET_TOKEN"},
		},
		{
			name: "unparsable interface URL with a query",
			resolve: func(t *testing.T) error {
				_, err := NewAgentCardProviderWithFetcher("https://example.com/agent.json", cardFetch(jsonRPCCard("c", "http://[::1/rpc?rpc_key=RPC_SECRET")))(t.Context())
				return err
			},
			wantText: []string{"(unparsable URL)"},
			secrets:  []string{"RPC_SECRET"},
			check: func(t *testing.T, err error) {
				if !isURLError(err) {
					t.Errorf("errors.As(%v, *url.Error) = false, want true", err)
				}
			},
		},
		{
			name: "invalid RPC URL through Run",
			resolve: func(t *testing.T) error {
				remoteAgent, err := NewA2A(A2AConfig{
					Name:              "a2a",
					AgentCardProvider: NewAgentCardProviderWithFetcher("https://example.com/agent.json", cardFetch(jsonRPCCard("c", "invalid-url?api_key=SECRET_TOKEN#frag"))),
				})
				if err != nil {
					t.Fatalf("NewA2A() error = %v", err)
				}
				_, err = runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), remoteAgent)
				return err
			},
			wantText: []string{"Invalid RPC URL in agent card: invalid-url, error:"},
			secrets:  []string{"SECRET_TOKEN", "frag"},
		},
		{
			name: "off-origin interface",
			resolve: func(t *testing.T) error {
				card := jsonRPCCard("c", "https://user:pass@attacker.example.net/rpc?rpc_key=RPC_SECRET#frag")
				_, err := NewAgentCardProviderWithFetcher("https://example.com/agent.json?src_key=SRC_SECRET", cardFetch(card))(t.Context())
				return err
			},
			wantText: []string{"(https://example.com/agent.json): https://attacker.example.net/rpc"},
			secrets:  []string{"SRC_SECRET", "RPC_SECRET", "frag", "user:pass"},
		},
		{
			name: "unsupported scheme",
			resolve: func(t *testing.T) error {
				_, err := NewAgentCardProvider("ftp://user:secret-pass@host/card.json?api_key=SECRET_TOKEN")(t.Context())
				return err
			},
			secrets: []string{"secret-pass", "SECRET_TOKEN"},
			check: func(t *testing.T, err error) {
				if !errors.Is(err, ErrUnsupportedCardSource) {
					t.Errorf("errors.Is(%v, ErrUnsupportedCardSource) = false, want true", err)
				}
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.resolve(t)
			if err == nil {
				t.Fatal("error = nil, want an error")
			}
			for _, text := range tt.wantText {
				if !strings.Contains(err.Error(), text) {
					t.Errorf("error = %q, want it to contain %q", err, text)
				}
			}
			for _, secret := range tt.secrets {
				if strings.Contains(err.Error(), secret) {
					t.Errorf("error = %q, want no %q in it", err, secret)
				}
			}
			if tt.check != nil {
				tt.check(t, err)
			}
		})
	}
}

// TestNewAgentCardProvider_AuthenticatedRunLeavesSharedCardAlone pins that a
// run with a credential neither reads nor fills the card a provider shares:
// an authenticated card is resolved per invocation. It fails when a
// credentialed run reads the kept card, or keeps the card it fetched with the
// credential.
func TestNewAgentCardProvider_AuthenticatedRunLeavesSharedCardAlone(t *testing.T) {
	peer := newCountingPeer(t)
	provider := NewAgentCardProvider(peer.URL)
	shared, err := provider(t.Context())
	if err != nil {
		t.Fatalf("provider() error = %v", err)
	}
	remoteAgent, err := NewA2A(A2AConfig{Name: "a2a", AgentCardProvider: provider, Auth: auth.StaticToken("tok")})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}

	if _, err := runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), remoteAgent); err != nil {
		t.Fatalf("Run() error = %v", err)
	}
	later, err := provider(t.Context())

	if err != nil || !reflect.DeepEqual(later, shared) {
		t.Errorf("provider() after the run = %+v, %v; want equal to %+v", later, err, shared)
	}
	if !slices.Equal(peer.cardRequests(), []string{"", "Bearer tok"}) {
		t.Errorf("card request Authorization headers = %q, want %q", peer.cardRequests(), []string{"", "Bearer tok"})
	}
}

// TestNewAgentCardProvider_RedactionKeepsCauseText: a short password, query or
// fragment must not be cut out of every other word of the message.
func TestNewAgentCardProvider_RedactionKeepsCauseText(t *testing.T) {
	tests := []struct {
		name, source, want string
	}{
		{"one-letter password", "https://user:e@example.com/agent.json", "Failed to resolve AgentCard from URL https://example.com/agent.json: connection refused to example.com"},
		{"one-letter query", "https://example.com/agent.json?t", "Failed to resolve AgentCard from URL https://example.com/agent.json: connection refused to example.com"},
		{"one-letter fragment", "https://example.com/agent.json#a", "Failed to resolve AgentCard from URL https://example.com/agent.json: connection refused to example.com"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fetch := func(context.Context, string, http.Header) (*a2a.AgentCard, error) {
				return nil, errors.New("connection refused to example.com")
			}
			_, err := NewAgentCardProviderWithFetcher(tt.source, fetch)(context.Background())
			if err == nil || err.Error() != tt.want {
				t.Errorf("error = %q, want %q", err, tt.want)
			}
		})
	}
}

// TestNewAgentCardProvider_RedactsPasswordStandingAloneInCause pins that the
// source's password is removed from a cause that prints it as a word of its
// own, outside any URL, while the same characters next to a letter or a digit
// stay, and that a secret holding a shorter one is removed whole. It fails
// when redactCause removes secrets only inside the URLs it rewrites, removes
// them from inside words or numbers too, or removes a shorter secret first.
func TestNewAgentCardProvider_RedactsPasswordStandingAloneInCause(t *testing.T) {
	tests := []struct {
		name, source, cause, want string
	}{
		{
			name:   "between quotes",
			source: "https://user:e@example.com/agent.json",
			cause:  `proxy rejected password "e" for example.com`,
			want:   `Failed to resolve AgentCard from URL https://example.com/agent.json: proxy rejected password "" for example.com`,
		},
		{
			name:   "inside a number",
			source: "https://user:2@example.com/agent.json",
			cause:  "HTTP 502 from example.com",
			want:   "Failed to resolve AgentCard from URL https://example.com/agent.json: HTTP 502 from example.com",
		},
		{
			name:   "query that contains the password",
			source: "https://u:a@example.com/agent.json?a=SECRET",
			cause:  "rejected a=SECRET",
			want:   "Failed to resolve AgentCard from URL https://example.com/agent.json: rejected ",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fetch := func(context.Context, string, http.Header) (*a2a.AgentCard, error) { return nil, errors.New(tt.cause) }

			_, err := NewAgentCardProviderWithFetcher(tt.source, fetch)(t.Context())

			if err == nil || err.Error() != tt.want {
				t.Errorf("error = %q, want %q", err, tt.want)
			}
		})
	}
}
