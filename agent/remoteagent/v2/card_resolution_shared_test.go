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
	"net/url"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"

	"google.golang.org/adk/v2/agent"
)

// TestRemoteAgent_SharedProviderAdoptsDescriptionForEveryAgent pins that two
// agents built over one built-in provider each adopt the card's description,
// including the agent whose first run gets the card the provider already
// keeps. It fails when the provider does not report the kept-card path to the
// agent that receives it.
func TestRemoteAgent_SharedProviderAdoptsDescriptionForEveryAgent(t *testing.T) {
	path := filepath.Join(t.TempDir(), "card.json")
	writeCardFile(t, path, &a2a.AgentCard{
		Name:                "c",
		Description:         "File card description",
		SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface("https://example.com/rpc", a2a.TransportProtocolJSONRPC)},
	})
	provider := NewAgentCardProvider(path)
	build := func(name string) agent.Agent {
		a, err := NewA2A(A2AConfig{Name: name, AgentCardProvider: provider, ClientProvider: (&spyClientProvider{}).provide})
		if err != nil {
			t.Fatalf("NewA2A(%s) error = %v", name, err)
		}
		return a
	}
	first, second := build("first"), build("second")

	if _, err := runHello(t, first); err != nil {
		t.Fatalf("first agent Run() error = %v", err)
	}
	if _, err := runHello(t, second); err != nil {
		t.Fatalf("second agent Run() error = %v", err)
	}

	if got := first.Description(); got != "File card description" {
		t.Errorf("first agent Description() = %q, want %q", got, "File card description")
	}
	if got := second.Description(); got != "File card description" {
		t.Errorf("second agent Description() = %q, want %q", got, "File card description")
	}
}

// TestRemoteAgent_CustomProviderFanningOutToBuiltInProviders pins that a
// custom provider may call a built-in provider from several goroutines with
// the context it received: the reports are serialized, so the run completes
// without a data race (the test runs under -race in the suite) and the card is
// still checked. It fails when the report collector is written without its
// lock.
func TestRemoteAgent_CustomProviderFanningOutToBuiltInProviders(t *testing.T) {
	path := filepath.Join(t.TempDir(), "card.json")
	writeCardFile(t, path, &a2a.AgentCard{Name: "no-iface"})
	builtIn := NewAgentCardProvider(path)
	fanOut := func(ctx context.Context) (*a2a.AgentCard, error) {
		var wg sync.WaitGroup
		cards := make([]*a2a.AgentCard, 16)
		for i := range cards {
			wg.Go(func() { cards[i], _ = builtIn(ctx) })
		}
		wg.Wait()
		return cards[0], nil
	}
	spy := &spyClientProvider{}
	remoteAgent, err := NewA2A(A2AConfig{Name: "a2a", AgentCardProvider: fanOut, ClientProvider: spy.provide})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}

	_, err = runHello(t, remoteAgent)

	if !errors.Is(err, ErrInvalidAgentCard) {
		t.Errorf("Run() error = %v, want %v", err, ErrInvalidAgentCard)
	}
	if got := spy.calls.Load(); got != 0 {
		t.Errorf("ClientProvider calls = %d, want 0", got)
	}
}

// TestNewAgentCardProvider_RedactsUserinfoAndFragmentEchoedByTheFetcher pins
// that a password or fragment a fetcher echoes in its own error text is not
// shown, next to the query case in
// TestNewAgentCardProvider_RedactsURLSecretsInErrors. It fails when the
// password or the fragment is dropped from the secrets redactCause removes.
func TestNewAgentCardProvider_RedactsUserinfoAndFragmentEchoedByTheFetcher(t *testing.T) {
	const source = "https://user:PW_SECRET_VALUE@example.com/agent.json#FRAG_SECRET_VALUE"
	tests := []struct {
		name   string
		cause  string
		secret string
	}{
		{name: "password", cause: "proxy rejected PW_SECRET_VALUE", secret: "PW_SECRET_VALUE"},
		{name: "fragment", cause: "server ignored FRAG_SECRET_VALUE", secret: "FRAG_SECRET_VALUE"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fetch := func(context.Context, string) (*a2a.AgentCard, error) { return nil, errors.New(tt.cause) }

			_, err := NewAgentCardProviderWithFetcher(source, fetch)(t.Context())

			if err == nil {
				t.Fatal("provider() error = nil, want an error")
			}
			if strings.Contains(err.Error(), tt.secret) {
				t.Errorf("error = %q, want no %q in it", err, tt.secret)
			}
		})
	}
}

// TestNewAgentCardProvider_RedactsURLErrorInsideJoinedError pins that the URL
// of a *url.Error is redacted when the fetcher's error joins several errors.
// It fails when the walk for URLs in the cause does not enter joined errors.
func TestNewAgentCardProvider_RedactsURLErrorInsideJoinedError(t *testing.T) {
	fetch := func(context.Context, string) (*a2a.AgentCard, error) {
		return nil, errors.Join(
			errors.New("card request failed"),
			&url.Error{Op: "Get", URL: "https://cdn.example.com/card.json?sig=JOIN_SECRET_VALUE", Err: errors.New("boom")},
		)
	}

	_, err := NewAgentCardProviderWithFetcher("https://example.com/agent.json", fetch)(t.Context())

	if err == nil {
		t.Fatal("provider() error = nil, want an error")
	}
	if strings.Contains(err.Error(), "JOIN_SECRET_VALUE") {
		t.Errorf("error = %q, want no JOIN_SECRET_VALUE in it", err)
	}
	if want := `Get "https://cdn.example.com/card.json": boom`; !strings.Contains(err.Error(), want) {
		t.Errorf("error = %q, want it to contain %q", err, want)
	}
}

// TestRemoteAgent_FirstAdoptedDescriptionWins pins that an agent keeps the
// description it adopted first: a card's description is adopted only while the
// agent has none. A custom provider
// that delegates to two file-source providers on successive runs shows it. It
// fails when a later card replaces the adopted description.
func TestRemoteAgent_FirstAdoptedDescriptionWins(t *testing.T) {
	dir := t.TempDir()
	cardAt := func(name, description string) AgentCardProvider {
		path := filepath.Join(dir, name+".json")
		writeCardFile(t, path, &a2a.AgentCard{
			Name:                name,
			Description:         description,
			SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface("https://example.com/rpc", a2a.TransportProtocolJSONRPC)},
		})
		return NewAgentCardProvider(path)
	}
	providers := []AgentCardProvider{cardAt("one", "First description"), cardAt("two", "Second description")}
	var runs int
	custom := func(ctx context.Context) (*a2a.AgentCard, error) {
		defer func() { runs++ }()
		return providers[runs](ctx)
	}
	remoteAgent, err := NewA2A(A2AConfig{Name: "a2a", AgentCardProvider: custom, ClientProvider: (&spyClientProvider{}).provide})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}

	for i := range providers {
		if _, err := runHello(t, remoteAgent); err != nil {
			t.Fatalf("Run() #%d error = %v", i+1, err)
		}
	}

	if got := remoteAgent.Description(); got != "First description" {
		t.Errorf("Description() = %q, want %q", got, "First description")
	}
}
