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
	"errors"
	"net/http"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/auth"
	"google.golang.org/adk/v2/session"
)

// spyClientProvider counts the clients it builds. Each client answers every
// message with one reply, so a run that reaches it succeeds without a peer.
type spyClientProvider struct{ calls atomic.Int32 }

func (s *spyClientProvider) provide(context.Context, *a2a.AgentCard) (A2AClient, error) {
	s.calls.Add(1)
	return &beforeRunClient{}, nil
}

// runHello runs a once on a fresh session holding one user message.
func runHello(t *testing.T, a agent.Agent) ([]*session.Event, error) {
	t.Helper()
	return runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), a)
}

// TestNewA2A_AdoptsStaticCardDescription pins that a static card's description
// becomes the agent's description when none is configured, and a configured
// one wins.
func TestNewA2A_AdoptsStaticCardDescription(t *testing.T) {
	tests := []struct {
		name string
		cfg  A2AConfig
		want string
	}{
		{
			name: "card description adopted",
			cfg:  A2AConfig{Name: "a", AgentCard: &a2a.AgentCard{Name: "a", Description: "Converts currencies"}},
			want: "Converts currencies",
		},
		{
			name: "configured description wins",
			cfg:  A2AConfig{Name: "a", Description: "Explicit description", AgentCard: &a2a.AgentCard{Name: "a", Description: "Converts currencies"}},
			want: "Explicit description",
		},
		{
			name: "no description anywhere",
			cfg:  A2AConfig{Name: "a", AgentCard: &a2a.AgentCard{Name: "a"}},
			want: "",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			a, err := NewA2A(tt.cfg)
			if err != nil {
				t.Fatalf("NewA2A() error = %v", err)
			}
			if got := a.Description(); got != tt.want {
				t.Errorf("Description() = %q, want %q", got, tt.want)
			}
		})
	}
}

// TestRemoteAgent_ValidatesResolvedCardRPCURL pins that the remote agent
// refuses a card a built-in provider supplied when the card names no usable
// RPC URL (the URL of the first JSONRPC interface, else of the first
// interface, with a scheme and a host), before it builds a client. The
// provider itself returns such a card, and a static card or a custom
// provider's card is used as given. It fails when the RPC URL check moves
// into the provider, run skips it or applies it to a static or custom
// card, the RPC URL is not the first JSONRPC interface, the provider reports
// the origin refusal ahead of the RPC URL refusal, or run ignores the report
// a delegated built-in provider made.
func TestRemoteAgent_ValidatesResolvedCardRPCURL(t *testing.T) {
	const source = "https://example.com/agent.json"
	dir := t.TempDir()
	cardFile := func(name string, card *a2a.AgentCard) string {
		path := filepath.Join(dir, name)
		writeCardFile(t, path, card)
		return path
	}
	noIface := cardFile("no-iface.json", &a2a.AgentCard{Name: "no-iface"})
	fetched := func(ifaces ...*a2a.AgentInterface) AgentCardProvider {
		f := &scriptedFetcher{cards: []*a2a.AgentCard{{Name: "fetched", SupportedInterfaces: ifaces}}}
		return NewAgentCardProviderWithFetcher(source, f.fetch)
	}
	iface := func(u string, binding a2a.TransportProtocol) *a2a.AgentInterface {
		return &a2a.AgentInterface{URL: u, ProtocolBinding: binding}
	}

	t.Run("provider returns a card without an RPC URL", func(t *testing.T) {
		card, err := NewAgentCardProvider(noIface)(t.Context())
		if err != nil {
			t.Fatalf("provider() error = %v, want nil", err)
		}
		if card.Name != "no-iface" {
			t.Errorf("card.Name = %q, want %q", card.Name, "no-iface")
		}
	})

	tests := []struct {
		name      string
		card      *a2a.AgentCard
		provider  AgentCardProvider
		wantIs    []error
		wantNotIs []error
		wantText  []string
		notText   string
		wantCalls int32
	}{
		{
			name:     "file card without interfaces",
			provider: NewAgentCardProvider(noIface),
			wantIs:   []error{ErrInvalidAgentCard},
			wantText: []string{"agent card resolution failed:", "Agent card must have a valid URL for RPC communication"},
		},
		{
			name:     "file card with an empty RPC URL",
			provider: NewAgentCardProvider(cardFile("empty-url.json", &a2a.AgentCard{Name: "c", SupportedInterfaces: []*a2a.AgentInterface{iface("", a2a.TransportProtocolJSONRPC)}})),
			wantIs:   []error{ErrInvalidAgentCard},
			wantText: []string{"Agent card must have a valid URL for RPC communication"},
		},
		{
			name:     "fetched card with a relative RPC URL",
			provider: fetched(iface("invalid-url", a2a.TransportProtocolJSONRPC)),
			wantIs:   []error{ErrInvalidAgentCard, ErrUntrustedCardInterface},
			wantText: []string{"Invalid RPC URL in agent card: invalid-url, error: Invalid RPC URL format"},
			notText:  "must have the same origin",
		},
		{
			name:     "fetched card with a host-less RPC URL",
			provider: fetched(iface("https:///path", a2a.TransportProtocolJSONRPC)),
			wantIs:   []error{ErrInvalidAgentCard, ErrUntrustedCardInterface},
			wantText: []string{"Invalid RPC URL in agent card: https:///path, error: Invalid RPC URL format"},
			notText:  "must have the same origin",
		},
		{
			name:     "file card with a scheme-less RPC URL",
			provider: NewAgentCardProvider(cardFile("no-scheme.json", &a2a.AgentCard{Name: "c", SupportedInterfaces: []*a2a.AgentInterface{iface("//example.com/rpc", a2a.TransportProtocolJSONRPC)}})),
			wantIs:   []error{ErrInvalidAgentCard},
			wantText: []string{"Invalid RPC URL in agent card: //example.com/rpc, error: Invalid RPC URL format"},
		},
		{
			name:      "JSONRPC interface chosen over an earlier one: good RPC URL, bad other interface",
			provider:  fetched(iface("invalid-url", a2a.TransportProtocolGRPC), iface("https://example.com/rpc", a2a.TransportProtocolJSONRPC)),
			wantIs:    []error{ErrUntrustedCardInterface},
			wantNotIs: []error{ErrInvalidAgentCard},
		},
		{
			name:     "JSONRPC interface chosen over an earlier one: bad RPC URL",
			provider: fetched(iface("https://example.com/grpc", a2a.TransportProtocolGRPC), iface("invalid-url", a2a.TransportProtocolJSONRPC)),
			wantIs:   []error{ErrInvalidAgentCard, ErrUntrustedCardInterface},
			wantText: []string{"Invalid RPC URL in agent card: invalid-url, error: Invalid RPC URL format"},
		},
		{
			name: "first interface used when none is JSONRPC",
			provider: NewAgentCardProvider(cardFile("no-jsonrpc.json", &a2a.AgentCard{Name: "c", SupportedInterfaces: []*a2a.AgentInterface{
				iface("invalid-url", a2a.TransportProtocolGRPC), iface("https://example.com/rest", a2a.TransportProtocolHTTPJSON),
			}})),
			wantIs:    []error{ErrInvalidAgentCard},
			wantNotIs: []error{ErrUntrustedCardInterface},
			wantText:  []string{"Invalid RPC URL in agent card: invalid-url, error: Invalid RPC URL format"},
		},
		{
			name:      "static card used as given",
			card:      &a2a.AgentCard{Name: "static"},
			wantCalls: 1,
		},
		{
			name:      "custom provider's card used as given",
			provider:  func(context.Context) (*a2a.AgentCard, error) { return &a2a.AgentCard{Name: "custom"}, nil },
			wantCalls: 1,
		},
		{
			name: "custom provider delegating to a built-in one",
			provider: func(ctx context.Context) (*a2a.AgentCard, error) {
				return NewAgentCardProvider(noIface)(ctx)
			},
			wantIs: []error{ErrInvalidAgentCard},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			spy := &spyClientProvider{}
			remoteAgent, err := NewA2A(A2AConfig{Name: "a2a", AgentCard: tt.card, AgentCardProvider: tt.provider, ClientProvider: spy.provide})
			if err != nil {
				t.Fatalf("NewA2A() error = %v", err)
			}

			events, err := runHello(t, remoteAgent)

			if got := spy.calls.Load(); got != tt.wantCalls {
				t.Errorf("ClientProvider calls = %d, want %d", got, tt.wantCalls)
			}
			if tt.wantCalls > 0 {
				if err != nil {
					t.Errorf("Run() error = %v, want nil", err)
				}
				return
			}
			if err == nil {
				t.Fatal("Run() error = nil, want an error")
			}
			if len(events) != 0 {
				t.Errorf("len(events) = %d, want 0", len(events))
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
			if tt.notText != "" && strings.Contains(err.Error(), tt.notText) {
				t.Errorf("error = %q, want no %q in it", err, tt.notText)
			}
		})
	}
}

// TestRemoteAgent_AdoptsFileCardDescriptionAtFirstRun pins that an agent
// without a description takes the description of the first usable card its
// source resolves to, a URL card's capped and fenced, never from a card that
// failed the RPC URL check or a custom provider's card, and Description() may
// be read while runs adopt. It fails when Description() ignores the adopted
// text, adoption runs before the RPC URL check, a URL card is adopted
// unfenced, the built-in provider stops reporting, or the adopted text is a
// plain field.
func TestRemoteAgent_AdoptsFileCardDescriptionAtFirstRun(t *testing.T) {
	newFile := func(t *testing.T, card *a2a.AgentCard) string {
		t.Helper()
		path := filepath.Join(t.TempDir(), "card.json")
		writeCardFile(t, path, card)
		return path
	}
	goodCard := &a2a.AgentCard{Name: "c", Description: "File card description", SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface("https://example.com/rpc", a2a.TransportProtocolJSONRPC)}}
	build := func(t *testing.T, cfg A2AConfig) agent.Agent {
		t.Helper()
		spy := &spyClientProvider{}
		cfg.Name = "a2a"
		cfg.ClientProvider = spy.provide
		a, err := NewA2A(cfg)
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}
		return a
	}

	t.Run("file card adopted at the first run", func(t *testing.T) {
		a := build(t, A2AConfig{AgentCardProvider: NewAgentCardProvider(newFile(t, goodCard))})
		if got := a.Description(); got != "" {
			t.Errorf("Description() before Run = %q, want empty", got)
		}
		if _, err := runHello(t, a); err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if got := a.Description(); got != "File card description" {
			t.Errorf("Description() after Run = %q, want %q", got, "File card description")
		}
	})

	t.Run("configured description kept", func(t *testing.T) {
		a := build(t, A2AConfig{Description: "Configured", AgentCardProvider: NewAgentCardProvider(newFile(t, goodCard))})
		if _, err := runHello(t, a); err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if got := a.Description(); got != "Configured" {
			t.Errorf("Description() = %q, want %q", got, "Configured")
		}
	})

	t.Run("card without usable RPC URL not adopted", func(t *testing.T) {
		path := newFile(t, &a2a.AgentCard{Name: "c", Description: "Bad card"})
		a := build(t, A2AConfig{AgentCardProvider: NewAgentCardProvider(path)})

		_, err := runHello(t, a)
		if !errors.Is(err, ErrInvalidAgentCard) {
			t.Errorf("first Run() error = %v, want %v", err, ErrInvalidAgentCard)
		}
		if got := a.Description(); got != "" {
			t.Errorf("Description() after the refused run = %q, want empty", got)
		}
		writeCardFile(t, path, goodCard)
		if _, err := runHello(t, a); err != nil {
			t.Fatalf("second Run() error = %v", err)
		}
		if got := a.Description(); got != "File card description" {
			t.Errorf("Description() after the second run = %q, want %q", got, "File card description")
		}
	})

	t.Run("URL card not adopted", func(t *testing.T) {
		peer := newCountingPeer(t)
		provider := NewAgentCardProvider(peer.URL)
		a := build(t, A2AConfig{AgentCardProvider: provider})
		for i := range 2 {
			if _, err := runHello(t, a); err != nil {
				t.Fatalf("Run() #%d error = %v", i+1, err)
			}
			if got := a.Description(); got != "" {
				t.Errorf("Description() after run #%d = %q, want empty", i+1, got)
			}
		}

		// The second agent's first run is served from the card the provider
		// keeps, not from the network.
		second := build(t, A2AConfig{AgentCardProvider: provider})
		if _, err := runHello(t, second); err != nil {
			t.Fatalf("second agent Run() error = %v", err)
		}
		if got := second.Description(); got != "" {
			t.Errorf("second agent Description() = %q, want empty", got)
		}
	})

	t.Run("custom provider's card not adopted", func(t *testing.T) {
		a := build(t, A2AConfig{AgentCardProvider: func(context.Context) (*a2a.AgentCard, error) {
			return &a2a.AgentCard{Name: "c", Description: "Custom provider desc"}, nil
		}})
		if _, err := runHello(t, a); err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		if got := a.Description(); got != "" {
			t.Errorf("Description() = %q, want empty", got)
		}
	})

	t.Run("concurrent runs and reads", func(t *testing.T) {
		a := build(t, A2AConfig{AgentCardProvider: NewAgentCardProvider(newFile(t, goodCard))})
		ics := make([]agent.InvocationContext, 10)
		for i := range ics {
			ics[i] = newInvocationContext(t, []*session.Event{newUserHello()})
		}

		var wg sync.WaitGroup
		for _, ic := range ics {
			wg.Go(func() {
				if _, err := runAndCollect(ic, a); err != nil {
					t.Errorf("Run() error = %v", err)
				}
			})
			wg.Go(func() {
				for range 100 {
					if got := a.Description(); got != "" && got != "File card description" {
						t.Errorf("Description() = %q, want empty or %q", got, "File card description")
						return
					}
				}
			})
		}
		wg.Wait()

		if got := a.Description(); got != "File card description" {
			t.Errorf("Description() after the runs = %q, want %q", got, "File card description")
		}
	})
}

// TestRemoteAgent_CustomProviderReceivesInvocationContext pins that a custom
// AgentCardProvider still receives the agent.InvocationContext, which the
// A2AConfig.Auth doc lets a provider type-assert, with and without Auth. It
// fails when run hands the provider a context that carries the card
// resolution report but is no longer an agent.InvocationContext.
func TestRemoteAgent_CustomProviderReceivesInvocationContext(t *testing.T) {
	for _, tt := range []struct {
		name string
		auth auth.CredentialProvider
	}{
		{name: "without Auth"},
		{name: "with Auth", auth: auth.StaticToken("tok")},
	} {
		t.Run(tt.name, func(t *testing.T) {
			peer := newCountingPeer(t)
			var gotOK bool
			var gotSessionID string
			provider := func(ctx context.Context) (*a2a.AgentCard, error) {
				ic, ok := ctx.(agent.InvocationContext)
				gotOK = ok
				if ok {
					gotSessionID = ic.Session().ID()
				}
				return jsonRPCCard("peer", peer.invokeURL()), nil
			}
			remoteAgent, err := NewA2A(A2AConfig{Name: "a2a", AgentCardProvider: provider, Auth: tt.auth})
			if err != nil {
				t.Fatalf("NewA2A() error = %v", err)
			}

			if _, err := runAndCollect(newInvocationContextFor(t, t.Name(), "user", "sess-1"), remoteAgent); err != nil {
				t.Fatalf("Run() error = %v", err)
			}

			if !gotOK {
				t.Error("provider context is not an agent.InvocationContext")
			}
			if gotSessionID != "sess-1" {
				t.Errorf("provider context session id = %q, want %q", gotSessionID, "sess-1")
			}
		})
	}
}

// TestRemoteAgent_CardFetcherReceivesInvocationContext pins that a custom
// AgentCardFetcher still receives the agent.InvocationContext of the run,
// under the card fetch deadline, so it can read the session as a custom
// AgentCardProvider can. It fails when the card fetch deadline is added
// without re-attaching the invocation to the fetcher's context.
func TestRemoteAgent_CardFetcherReceivesInvocationContext(t *testing.T) {
	var gotOK bool
	var gotSessionID string
	fetch := func(ctx context.Context, _ string, _ http.Header) (*a2a.AgentCard, error) {
		ic, ok := ctx.(agent.InvocationContext)
		gotOK = ok
		if ok {
			gotSessionID = ic.Session().ID()
		}
		return jsonRPCCard("peer", "https://example.com/rpc"), nil
	}
	remoteAgent := newFetcherAgent(t, fetch, 0)

	if _, err := runAndCollect(newInvocationContextFor(t, t.Name(), "user", "sess-1"), remoteAgent); err != nil {
		t.Fatalf("Run() error = %v", err)
	}

	if !gotOK {
		t.Error("fetcher context is not an agent.InvocationContext")
	}
	if gotSessionID != "sess-1" {
		t.Errorf("fetcher context session id = %q, want %q", gotSessionID, "sess-1")
	}
}

// TestRemoteAgent_AllowsGRPCFileCards pins that local file cards whose first
// interface is a scheme-less host:port gRPC target are accepted by the RPC URL
// check (both standalone and alongside an HTTP+JSON interface), while malformed
// gRPC targets remain rejected with ErrInvalidAgentCard.
func TestRemoteAgent_AllowsGRPCFileCards(t *testing.T) {
	dir := t.TempDir()
	cardFile := func(name string, ifaces ...*a2a.AgentInterface) string {
		path := filepath.Join(dir, name)
		writeCardFile(t, path, &a2a.AgentCard{Name: name, SupportedInterfaces: ifaces})
		return path
	}
	tests := []struct {
		name    string
		ifaces  []*a2a.AgentInterface
		wantErr bool
	}{
		{
			name: "GRPC host:port followed by HTTP+JSON",
			ifaces: []*a2a.AgentInterface{
				a2a.NewAgentInterface("127.0.0.1:9000", a2a.TransportProtocolGRPC),
				a2a.NewAgentInterface("http://127.0.0.1:9001", a2a.TransportProtocolHTTPJSON),
			},
		},
		{
			name:   "GRPC IPv4 host:port only",
			ifaces: []*a2a.AgentInterface{a2a.NewAgentInterface("127.0.0.1:9000", a2a.TransportProtocolGRPC)},
		},
		{
			name:   "GRPC IPv6 host:port only",
			ifaces: []*a2a.AgentInterface{a2a.NewAgentInterface("[::1]:9000", a2a.TransportProtocolGRPC)},
		},
		{
			name:   "GRPC hostname:port only",
			ifaces: []*a2a.AgentInterface{a2a.NewAgentInterface("agent.internal:443", a2a.TransportProtocolGRPC)},
		},
		{
			name:    "GRPC missing host",
			ifaces:  []*a2a.AgentInterface{a2a.NewAgentInterface(":9000", a2a.TransportProtocolGRPC)},
			wantErr: true,
		},
		{
			name:    "GRPC zero port",
			ifaces:  []*a2a.AgentInterface{a2a.NewAgentInterface("127.0.0.1:0", a2a.TransportProtocolGRPC)},
			wantErr: true,
		},
		{
			name:    "GRPC non-numeric port",
			ifaces:  []*a2a.AgentInterface{a2a.NewAgentInterface("127.0.0.1:grpc", a2a.TransportProtocolGRPC)},
			wantErr: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			spy := &spyClientProvider{}
			remoteAgent, err := NewA2A(A2AConfig{
				Name:              "a2a",
				AgentCardProvider: NewAgentCardProvider(cardFile(strings.ReplaceAll(tt.name, " ", "_")+".json", tt.ifaces...)),
				ClientProvider:    spy.provide,
			})
			if err != nil {
				t.Fatalf("NewA2A() error = %v", err)
			}
			_, err = runHello(t, remoteAgent)
			if tt.wantErr {
				if !errors.Is(err, ErrInvalidAgentCard) {
					t.Errorf("Run() error = %v, want %v", err, ErrInvalidAgentCard)
				}
				if got := spy.calls.Load(); got != 0 {
					t.Errorf("ClientProvider calls = %d, want 0", got)
				}
				return
			}
			if err != nil {
				t.Errorf("Run() error = %v, want nil", err)
			}
			if got := spy.calls.Load(); got != 1 {
				t.Errorf("ClientProvider calls = %d, want 1", got)
			}
		})
	}
}
