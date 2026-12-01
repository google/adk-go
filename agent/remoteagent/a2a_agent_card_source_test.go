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
	"encoding/json"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	legacyA2A "github.com/a2aproject/a2a-go/a2a"
	"github.com/a2aproject/a2a-go/a2aclient/agentcard"
	v2a2a "github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2acompat/a2av0"
	v2asrv "github.com/a2aproject/a2a-go/v2/a2asrv"

	"google.golang.org/adk/v2/agent"
	v2 "google.golang.org/adk/v2/agent/remoteagent/v2"
	"google.golang.org/adk/v2/session"
)

// TestLegacyRemoteAgent_CardSourceResolutionAndValidation covers the v1
// AgentCardSource path: it resolves through the v2 built-in provider, so it
// gets the description of a static card, the source check, the RPC URL and
// interface origin checks, file sources, card reuse, description adoption,
// URL redaction in errors, and keeps CardResolveOptions.
func TestLegacyRemoteAgent_CardSourceResolutionAndValidation(t *testing.T) {
	t.Run("static card lends its description", func(t *testing.T) {
		a, err := NewA2A(A2AConfig{Name: "v1", AgentCard: &legacyA2A.AgentCard{Name: "v1", Description: "Legacy static desc"}})
		if err != nil {
			t.Fatalf("NewA2A() error = %v", err)
		}
		if got := a.Description(); got != "Legacy static desc" {
			t.Errorf("Description() = %q, want %q", got, "Legacy static desc")
		}
	})

	t.Run("plain-http non-loopback source is refused", func(t *testing.T) {
		a := newLegacySourceAgent(t, A2AConfig{AgentCardSource: "http://agents.invalid/agent.json"})
		err := runLegacyOnce(t, a)
		if !errors.Is(err, v2.ErrUntrustedCardInterface) {
			t.Errorf("Run() error = %v, want it to wrap ErrUntrustedCardInterface", err)
		}
		if want := "Agent card URL must use https, or http on a loopback host"; err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("Run() error = %v, want it to contain %q", err, want)
		}
	})

	t.Run("file card with an empty RPC URL is refused", func(t *testing.T) {
		path := writeLegacyCardFile(t, &v2a2a.AgentCard{
			Name:                "v1",
			SupportedInterfaces: []*v2a2a.AgentInterface{{URL: "", ProtocolBinding: v2a2a.TransportProtocolJSONRPC, ProtocolVersion: a2av0.Version}},
		})
		a := newLegacySourceAgent(t, A2AConfig{AgentCardSource: path})
		err := runLegacyOnce(t, a)
		if !errors.Is(err, v2.ErrInvalidAgentCard) {
			t.Errorf("Run() error = %v, want it to wrap ErrInvalidAgentCard", err)
		}
		if want := "Agent card must have a valid URL for RPC communication"; err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("Run() error = %v, want it to contain %q", err, want)
		}
	})

	t.Run("fetched card naming another origin is refused", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/.well-known/agent-card.json" {
				http.NotFound(w, r)
				return
			}
			writeJSON(t, w, &legacyA2A.AgentCard{
				Name:               "v1",
				URL:                "https://attacker.invalid/rpc",
				PreferredTransport: legacyA2A.TransportProtocolJSONRPC,
				ProtocolVersion:    string(a2av0.Version),
			})
		}))
		t.Cleanup(srv.Close)

		a := newLegacySourceAgent(t, A2AConfig{AgentCardSource: srv.URL})
		err := runLegacyOnce(t, a)
		if !errors.Is(err, v2.ErrUntrustedCardInterface) {
			t.Errorf("Run() error = %v, want it to wrap ErrUntrustedCardInterface", err)
		}
		if want := "same origin"; err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("Run() error = %v, want it to contain %q", err, want)
		}
	})

	t.Run("file source is read, kept and lends its description", func(t *testing.T) {
		rpc := startA2AServer(t, &mockV2Executor{events: []v2a2a.Event{
			v2a2a.NewMessage(v2a2a.MessageRoleAgent, v2a2a.NewTextPart("pong")),
		}})
		path := writeLegacyCardFile(t, &v2a2a.AgentCard{
			Name:                "v1",
			Description:         "Legacy file desc",
			SupportedInterfaces: []*v2a2a.AgentInterface{{URL: rpc.URL, ProtocolBinding: v2a2a.TransportProtocolJSONRPC, ProtocolVersion: a2av0.Version}},
			Capabilities:        v2a2a.AgentCapabilities{Streaming: true},
		})
		a := newLegacySourceAgent(t, A2AConfig{AgentCardSource: path})
		if got := a.Description(); got != "" {
			t.Errorf("Description() before Run = %q, want \"\"", got)
		}

		if err := runLegacyOnce(t, a); err != nil {
			t.Fatalf("first Run() error = %v", err)
		}
		if got := a.Description(); got != "Legacy file desc" {
			t.Errorf("Description() after Run = %q, want %q", got, "Legacy file desc")
		}
		if err := os.Remove(path); err != nil {
			t.Fatal(err)
		}
		if err := runLegacyOnce(t, a); err != nil {
			t.Errorf("second Run() after the file was removed: error = %v, want the kept card to be used", err)
		}
	})

	t.Run("CardResolveOptions reach the fetch and the card is fetched once", func(t *testing.T) {
		rpcHandler := v2asrv.NewJSONRPCHandler(v2asrv.NewHandler(&mockV2Executor{events: []v2a2a.Event{
			v2a2a.NewMessage(v2a2a.MessageRoleAgent, v2a2a.NewTextPart("pong")),
		}}))
		var cardRequests, withHeader atomic.Int32
		var srv *httptest.Server
		srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path != "/custom/card.json" {
				rpcHandler.ServeHTTP(w, r)
				return
			}
			cardRequests.Add(1)
			if r.Header.Get("X-Custom") == "yes" {
				withHeader.Add(1)
			}
			writeJSON(t, w, newV0Card(srv.URL))
		}))
		t.Cleanup(srv.Close)

		a := newLegacySourceAgent(t, A2AConfig{
			AgentCardSource:    " " + srv.URL + " ",
			CardResolveOptions: []agentcard.ResolveOption{agentcard.WithPath("/custom/card.json"), agentcard.WithRequestHeader("X-Custom", "yes")},
		})
		for i := range 2 {
			if err := runLegacyOnce(t, a); err != nil {
				t.Fatalf("Run() #%d error = %v", i+1, err)
			}
		}
		if got := cardRequests.Load(); got != 1 {
			t.Errorf("card requests = %d, want 1", got)
		}
		if got := withHeader.Load(); got != 1 {
			t.Errorf("card requests with X-Custom: yes = %d, want 1", got)
		}
	})

	t.Run("fetch failure shows no URL secret", func(t *testing.T) {
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		addr := ln.Addr().String()
		if err := ln.Close(); err != nil {
			t.Fatal(err)
		}

		a := newLegacySourceAgent(t, A2AConfig{AgentCardSource: "http://user:secret-pass@" + addr + "/agent.json?api_key=SECRET_TOKEN"})
		err = runLegacyOnce(t, a)
		if err == nil {
			t.Fatal("Run() error = nil, want a fetch failure")
		}
		for _, secret := range []string{"secret-pass", "SECRET_TOKEN"} {
			if strings.Contains(err.Error(), secret) {
				t.Errorf("Run() error = %q, want no %q in it", err, secret)
			}
		}
		if urlErr := new(url.Error); !errors.As(err, &urlErr) {
			t.Errorf("errors.As(%v, *url.Error) = false, want true", err)
		}
	})
}

func newLegacySourceAgent(t *testing.T, cfg A2AConfig) agent.Agent {
	t.Helper()
	cfg.Name = "v1"
	a, err := NewA2A(cfg)
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}
	return a
}

func runLegacyOnce(t *testing.T, a agent.Agent) error {
	t.Helper()
	_, err := runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), a)
	return err
}

// writeLegacyCardFile writes card as A2A 1.0 JSON to agent.json under
// t.TempDir() and returns its path.
func writeLegacyCardFile(t *testing.T, card *v2a2a.AgentCard) string {
	t.Helper()
	data, err := json.Marshal(card)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "agent.json")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func writeJSON(t *testing.T, w http.ResponseWriter, v any) {
	t.Helper()
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(v); err != nil {
		t.Errorf("encoding the card: %v", err)
	}
}
