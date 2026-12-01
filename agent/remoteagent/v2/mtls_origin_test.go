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
	"fmt"
	"iter"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2aclient"
	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
)

// TestNewAgentCardProvider_GoogleAPIsMTLSOriginValidation verifies that a
// fetched agent card accepts matching *.googleapis.com and
// *.mtls.googleapis.com target origins (and caches accepted cards), while
// refusing mismatched services, bare mtls.googleapis.com, double suffixes,
// lookalike hostnames, port mismatches, and non-https schemes.
func TestNewAgentCardProvider_GoogleAPIsMTLSOriginValidation(t *testing.T) {
	tests := []struct {
		name        string
		source      string
		ifaceURLs   []string
		wantOK      bool
		wantFetches int32
		wantErrText string
	}{
		{
			name:        "plain_googleapis_card_accepts_matching_mtls_rpc_url",
			source:      "https://us-aiplatform.googleapis.com/v1/agent.json",
			ifaceURLs:   []string{"https://us-aiplatform.mtls.googleapis.com/v1/rpc"},
			wantOK:      true,
			wantFetches: 1,
		},
		{
			name:        "mtls_googleapis_card_accepts_matching_plain_rpc_url",
			source:      "https://us-aiplatform.mtls.googleapis.com/v1/agent.json",
			ifaceURLs:   []string{"https://us-aiplatform.googleapis.com/v1/rpc"},
			wantOK:      true,
			wantFetches: 1,
		},
		{
			name:        "mtls_googleapis_card_accepts_matching_mtls_rpc_url",
			source:      "https://us-aiplatform.mtls.googleapis.com/v1/agent.json",
			ifaceURLs:   []string{"https://us-aiplatform.mtls.googleapis.com/v1/rpc"},
			wantOK:      true,
			wantFetches: 1,
		},
		{
			name:        "mixed_case_googleapis_and_mtls_hosts_accepted",
			source:      "https://US-AIPlatform.GoogleAPIs.com/v1/agent.json",
			ifaceURLs:   []string{"https://us-aiplatform.MTLS.GoogleAPIs.com/v1/rpc"},
			wantOK:      true,
			wantFetches: 1,
		},
		{
			name:        "explicit_default_port_443_matches_omitted_port",
			source:      "https://us-aiplatform.googleapis.com:443/v1/agent.json",
			ifaceURLs:   []string{"https://us-aiplatform.mtls.googleapis.com/v1/rpc"},
			wantOK:      true,
			wantFetches: 1,
		},
		{
			name:        "matching_explicit_non_default_port_8443_accepted",
			source:      "https://us-aiplatform.googleapis.com:8443/v1/agent.json",
			ifaceURLs:   []string{"https://us-aiplatform.mtls.googleapis.com:8443/v1/rpc"},
			wantOK:      true,
			wantFetches: 1,
		},
		{
			name:   "multi_interface_mixing_matching_mtls_and_plain_hosts_accepted",
			source: "https://us-aiplatform.googleapis.com/v1/agent.json",
			ifaceURLs: []string{
				"https://us-aiplatform.mtls.googleapis.com/v1/rpc",
				"https://us-aiplatform.googleapis.com/v1/rest",
			},
			wantOK:      true,
			wantFetches: 1,
		},
		{
			name:        "plain_googleapis_card_refuses_other_mtls_service_host",
			source:      "https://us-aiplatform.googleapis.com/v1/agent.json",
			ifaceURLs:   []string{"https://other.mtls.googleapis.com/rpc"},
			wantFetches: 1,
			wantErrText: "Agent card RPC URL must have the same origin as the location the card was fetched from (https://us-aiplatform.googleapis.com/v1/agent.json): https://other.mtls.googleapis.com/rpc",
		},
		{
			name:        "mtls_googleapis_card_refuses_other_plain_service_host",
			source:      "https://us-aiplatform.mtls.googleapis.com/v1/agent.json",
			ifaceURLs:   []string{"https://other.googleapis.com/rpc"},
			wantFetches: 1,
			wantErrText: "Agent card RPC URL must have the same origin as the location the card was fetched from (https://us-aiplatform.mtls.googleapis.com/v1/agent.json): https://other.googleapis.com/rpc",
		},
		{
			name:        "bare_mtls.googleapis.com_does_not_match_googleapis.com",
			source:      "https://googleapis.com/v1/agent.json",
			ifaceURLs:   []string{"https://mtls.googleapis.com/v1/rpc"},
			wantFetches: 1,
			wantErrText: "Agent card RPC URL must have the same origin as the location the card was fetched from (https://googleapis.com/v1/agent.json): https://mtls.googleapis.com/v1/rpc",
		},
		{
			name:        "bare_googleapis.com_does_not_match_mtls.googleapis.com",
			source:      "https://mtls.googleapis.com/v1/agent.json",
			ifaceURLs:   []string{"https://googleapis.com/v1/rpc"},
			wantFetches: 1,
			wantErrText: "Agent card RPC URL must have the same origin as the location the card was fetched from (https://mtls.googleapis.com/v1/agent.json): https://googleapis.com/v1/rpc",
		},
		{
			name:        "double_mtls_suffix_does_not_match_plain_host",
			source:      "https://us-aiplatform.googleapis.com/v1/agent.json",
			ifaceURLs:   []string{"https://us-aiplatform.mtls.mtls.googleapis.com/v1/rpc"},
			wantFetches: 1,
			wantErrText: "Agent card RPC URL must have the same origin as the location the card was fetched from (https://us-aiplatform.googleapis.com/v1/agent.json): https://us-aiplatform.mtls.mtls.googleapis.com/v1/rpc",
		},
		{
			name:        "double_mtls_suffix_does_not_match_single_mtls_host",
			source:      "https://us-aiplatform.mtls.googleapis.com/v1/agent.json",
			ifaceURLs:   []string{"https://us-aiplatform.mtls.mtls.googleapis.com/v1/rpc"},
			wantFetches: 1,
			wantErrText: "Agent card RPC URL must have the same origin as the location the card was fetched from (https://us-aiplatform.mtls.googleapis.com/v1/agent.json): https://us-aiplatform.mtls.mtls.googleapis.com/v1/rpc",
		},
		{
			name:        "hyphen_lookalike_suffix_without_dot_is_refused",
			source:      "https://foo.googleapis.com/v1/agent.json",
			ifaceURLs:   []string{"https://foo-mtls.googleapis.com/v1/rpc"},
			wantFetches: 1,
			wantErrText: "Agent card RPC URL must have the same origin as the location the card was fetched from (https://foo.googleapis.com/v1/agent.json): https://foo-mtls.googleapis.com/v1/rpc",
		},
		{
			name:        "different_port_on_matching_mtls_pair_is_refused",
			source:      "https://us-aiplatform.googleapis.com/v1/agent.json",
			ifaceURLs:   []string{"https://us-aiplatform.mtls.googleapis.com:8443/v1/rpc"},
			wantFetches: 1,
			wantErrText: "Agent card RPC URL must have the same origin as the location the card was fetched from (https://us-aiplatform.googleapis.com/v1/agent.json): https://us-aiplatform.mtls.googleapis.com:8443/v1/rpc",
		},
		{
			name:        "plain_http_mtls_interface_is_refused_before_origin_check",
			source:      "https://us-aiplatform.googleapis.com/v1/agent.json",
			ifaceURLs:   []string{"http://us-aiplatform.mtls.googleapis.com/v1/rpc"},
			wantFetches: 1,
			wantErrText: "Agent card RPC URL must use https, or http on a loopback host: http://us-aiplatform.mtls.googleapis.com/v1/rpc",
		},
		{
			name:        "plain_http_mtls_source_is_refused_before_fetch",
			source:      "http://us-aiplatform.mtls.googleapis.com/v1/agent.json",
			ifaceURLs:   []string{"https://us-aiplatform.googleapis.com/v1/rpc"},
			wantFetches: 0,
			wantErrText: "Agent card URL must use https, or http on a loopback host: http://us-aiplatform.mtls.googleapis.com/v1/agent.json",
		},
		{
			name:   "second_interface_off_origin_is_refused",
			source: "https://us-aiplatform.googleapis.com/v1/agent.json",
			ifaceURLs: []string{
				"https://us-aiplatform.mtls.googleapis.com/v1/rpc",
				"https://other.mtls.googleapis.com/v1/rest",
			},
			wantFetches: 1,
			wantErrText: "Agent card RPC URL must have the same origin as the location the card was fetched from (https://us-aiplatform.googleapis.com/v1/agent.json): https://other.mtls.googleapis.com/v1/rest",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var fetches atomic.Int32
			ifaces := make([]*a2a.AgentInterface, len(tt.ifaceURLs))
			for i, u := range tt.ifaceURLs {
				binding := a2a.TransportProtocolJSONRPC
				if i > 0 {
					binding = a2a.TransportProtocolHTTPJSON
				}
				ifaces[i] = a2a.NewAgentInterface(u, binding)
			}
			provider := NewAgentCardProviderWithFetcher(tt.source, func(context.Context, string, http.Header) (*a2a.AgentCard, error) {
				fetches.Add(1)
				return &a2a.AgentCard{
					Name:                "remote",
					SupportedInterfaces: ifaces,
				}, nil
			})

			card, err := provider(t.Context())
			if got := fetches.Load(); got != tt.wantFetches {
				t.Errorf("fetch count = %d, want %d", got, tt.wantFetches)
			}

			if tt.wantOK {
				if err != nil {
					t.Fatalf("provider() error = %v, want nil", err)
				}
				if card == nil || card.Name != "remote" {
					t.Fatalf("provider() card = %#v, want card named %q", card, "remote")
				}
				card2, err2 := provider(t.Context())
				if err2 != nil {
					t.Fatalf("second provider() error = %v, want nil", err2)
				}
				if card2 == card {
					t.Errorf("second provider() aliased cached card pointer; want deep copy")
				}
				if diff := cmp.Diff(card, card2); diff != "" {
					t.Errorf("second provider() card mismatch (-want +got):\n%s", diff)
				}
				if got := fetches.Load(); got != 1 {
					t.Errorf("fetch count after second call = %d, want 1", got)
				}
				return
			}

			if card != nil {
				t.Errorf("provider() card = %#v, want nil", card)
			}
			if !errors.Is(err, ErrUntrustedCardInterface) {
				t.Fatalf("provider() error = %v, want ErrUntrustedCardInterface", err)
			}
			if errors.Is(err, ErrInvalidAgentCard) {
				t.Errorf("provider() error = %v, must not wrap ErrInvalidAgentCard", err)
			}
			if !strings.Contains(err.Error(), tt.wantErrText) {
				t.Errorf("provider() error = %q, want substring %q", err.Error(), tt.wantErrText)
			}
		})
	}
}

// TestNewA2A_RefusesOtherMTLSGoogleAPIsHostWithoutCallingClientProvider verifies
// that NewA2A refuses a card pointing to another *.mtls.googleapis.com service
// host without emitting events or invoking ClientProvider.
func TestNewA2A_RefusesOtherMTLSGoogleAPIsHostWithoutCallingClientProvider(t *testing.T) {
	const (
		sourceURL = "https://us-aiplatform.googleapis.com/v1/agent.json"
		ifaceURL  = "https://other.mtls.googleapis.com/rpc"
		wantText  = "Agent card RPC URL must have the same origin as the location the card was fetched from (https://us-aiplatform.googleapis.com/v1/agent.json): https://other.mtls.googleapis.com/rpc"
	)

	provider := NewAgentCardProviderWithFetcher(sourceURL, func(context.Context, string, http.Header) (*a2a.AgentCard, error) {
		return &a2a.AgentCard{
			Name: "other-mtls",
			SupportedInterfaces: []*a2a.AgentInterface{
				a2a.NewAgentInterface(ifaceURL, a2a.TransportProtocolJSONRPC),
			},
		}, nil
	})

	spy := &spyClientProvider{}
	remoteAgent, err := NewA2A(A2AConfig{
		Name:              "remote_agent",
		AgentCardProvider: provider,
		ClientProvider:    spy.provide,
	})
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}

	events, err := runHello(t, remoteAgent)
	if len(events) != 0 {
		t.Errorf("len(events) = %d, want 0", len(events))
	}
	if got := spy.calls.Load(); got != 0 {
		t.Errorf("ClientProvider calls = %d, want 0", got)
	}
	if !errors.Is(err, ErrUntrustedCardInterface) {
		t.Fatalf("Run() error = %v, want ErrUntrustedCardInterface", err)
	}
	if !strings.Contains(err.Error(), wantText) {
		t.Errorf("Run() error = %q, want substring %q", err.Error(), wantText)
	}
}

// trackingV2Transport is a test a2aclient.Transport that returns a constant reply
// or error, records Destroy calls, and detects any send after Destroy.
type trackingV2Transport struct {
	reply              string
	failErr            error
	closed             atomic.Bool
	destroyed          *atomic.Int32
	reusedAfterDestroy *atomic.Int32
}

func (tr *trackingV2Transport) GetTask(context.Context, a2aclient.ServiceParams, *a2a.GetTaskRequest) (*a2a.Task, error) {
	return nil, errors.New("unexpected GetTask")
}

func (tr *trackingV2Transport) ListTasks(context.Context, a2aclient.ServiceParams, *a2a.ListTasksRequest) (*a2a.ListTasksResponse, error) {
	return nil, errors.New("unexpected ListTasks")
}

func (tr *trackingV2Transport) CancelTask(context.Context, a2aclient.ServiceParams, *a2a.CancelTaskRequest) (*a2a.Task, error) {
	return nil, errors.New("unexpected CancelTask")
}

func (tr *trackingV2Transport) SendMessage(context.Context, a2aclient.ServiceParams, *a2a.SendMessageRequest) (a2a.SendMessageResult, error) {
	if tr.closed.Load() {
		tr.reusedAfterDestroy.Add(1)
	}
	if tr.failErr != nil {
		return nil, tr.failErr
	}
	return a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart(tr.reply)), nil
}

func (tr *trackingV2Transport) SubscribeToTask(context.Context, a2aclient.ServiceParams, *a2a.SubscribeToTaskRequest) iter.Seq2[a2a.Event, error] {
	return func(yield func(a2a.Event, error) bool) {
		yield(nil, errors.New("unexpected SubscribeToTask"))
	}
}

func (tr *trackingV2Transport) SendStreamingMessage(context.Context, a2aclient.ServiceParams, *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error] {
	return func(yield func(a2a.Event, error) bool) {
		if tr.closed.Load() {
			tr.reusedAfterDestroy.Add(1)
		}
		if tr.failErr != nil {
			yield(nil, tr.failErr)
			return
		}
		yield(a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart(tr.reply)), nil)
	}
}

func (tr *trackingV2Transport) GetTaskPushConfig(context.Context, a2aclient.ServiceParams, *a2a.GetTaskPushConfigRequest) (*a2a.PushConfig, error) {
	return nil, errors.New("unexpected GetTaskPushConfig")
}

func (tr *trackingV2Transport) ListTaskPushConfigs(context.Context, a2aclient.ServiceParams, *a2a.ListTaskPushConfigRequest) ([]*a2a.PushConfig, error) {
	return nil, errors.New("unexpected ListTaskPushConfigs")
}

func (tr *trackingV2Transport) CreateTaskPushConfig(context.Context, a2aclient.ServiceParams, *a2a.PushConfig) (*a2a.PushConfig, error) {
	return nil, errors.New("unexpected CreateTaskPushConfig")
}

func (tr *trackingV2Transport) DeleteTaskPushConfig(context.Context, a2aclient.ServiceParams, *a2a.DeleteTaskPushConfigRequest) error {
	return errors.New("unexpected DeleteTaskPushConfig")
}

func (tr *trackingV2Transport) GetExtendedAgentCard(context.Context, a2aclient.ServiceParams, *a2a.GetExtendedAgentCardRequest) (*a2a.AgentCard, error) {
	return nil, errors.New("unexpected GetExtendedAgentCard")
}

func (tr *trackingV2Transport) Destroy() error {
	if tr.closed.CompareAndSwap(false, true) {
		tr.destroyed.Add(1)
	}
	return nil
}

// TestNewA2A_SharedClientFactoryIsolation verifies that multiple remote agents
// sharing one *a2aclient.Factory remain isolated across sequential runs
// (including a failing sibling) and concurrent runs, creating and destroying
// a fresh client transport per invocation without reusing destroyed transports.
func TestNewA2A_SharedClientFactoryIsolation(t *testing.T) {
	const (
		url1 = "https://agent1.example.com/rpc"
		url2 = "https://agent2.example.com/rpc"
		url3 = "https://agent3.example.com/rpc"
	)

	var (
		created            atomic.Int32
		destroyed          atomic.Int32
		reusedAfterDestroy atomic.Int32
	)

	sharedFactory := a2aclient.NewFactory(
		a2aclient.WithTransport(a2a.TransportProtocolJSONRPC, a2aclient.TransportFactoryFn(
			func(_ context.Context, _ *a2a.AgentCard, iface *a2a.AgentInterface) (a2aclient.Transport, error) {
				created.Add(1)
				switch iface.URL {
				case url1:
					return &trackingV2Transport{
						reply:              "reply-from-agent-1",
						destroyed:          &destroyed,
						reusedAfterDestroy: &reusedAfterDestroy,
					}, nil
				case url2:
					return &trackingV2Transport{
						reply:              "reply-from-agent-2",
						destroyed:          &destroyed,
						reusedAfterDestroy: &reusedAfterDestroy,
					}, nil
				case url3:
					return &trackingV2Transport{
						failErr:            errors.New("agent-3 boom"),
						destroyed:          &destroyed,
						reusedAfterDestroy: &reusedAfterDestroy,
					}, nil
				default:
					return nil, fmt.Errorf("unexpected interface URL %q", iface.URL)
				}
			},
		)),
	)

	newAgent := func(name, endpoint string) agent.Agent {
		t.Helper()
		a, err := NewA2A(A2AConfig{
			Name: name,
			AgentCard: &a2a.AgentCard{
				Name: name,
				SupportedInterfaces: []*a2a.AgentInterface{
					a2a.NewAgentInterface(endpoint, a2a.TransportProtocolJSONRPC),
				},
			},
			ClientProvider: NewA2AClientProvider(sharedFactory),
		})
		if err != nil {
			t.Fatalf("NewA2A(%s) error = %v", name, err)
		}
		return a
	}

	agent1 := newAgent("agent_1", url1)
	agent2 := newAgent("agent_2", url2)
	agent3 := newAgent("agent_3", url3)

	assertSingleReply := func(t *testing.T, events []*session.Event, err error, wantAuthor, wantText string) {
		t.Helper()
		if err != nil {
			t.Fatalf("Run() error = %v, want nil", err)
		}
		if len(events) != 1 {
			t.Fatalf("len(events) = %d, want 1", len(events))
		}
		if events[0].Author != wantAuthor {
			t.Errorf("events[0].Author = %q, want %q", events[0].Author, wantAuthor)
		}
		if events[0].Content == nil || len(events[0].Content.Parts) != 1 || events[0].Content.Parts[0].Text != wantText {
			t.Errorf("events[0].Content = %#v, want single text part %q", events[0].Content, wantText)
		}
	}

	// Sequential: agent_1 -> agent_2 -> failing agent_3 -> rerun agent_1.
	evs, err := runHello(t, agent1)
	assertSingleReply(t, evs, err, "agent_1", "reply-from-agent-1")
	if gotC, gotD := created.Load(), destroyed.Load(); gotC != 1 || gotD != 1 {
		t.Fatalf("after agent_1: created=%d destroyed=%d, want 1, 1", gotC, gotD)
	}

	evs, err = runHello(t, agent2)
	assertSingleReply(t, evs, err, "agent_2", "reply-from-agent-2")
	if gotC, gotD := created.Load(), destroyed.Load(); gotC != 2 || gotD != 2 {
		t.Fatalf("after agent_2: created=%d destroyed=%d, want 2, 2", gotC, gotD)
	}

	_, err = runHello(t, agent3)
	if err == nil {
		t.Fatalf("agent_3 Run() error = nil, want non-nil")
	}
	if gotC, gotD := created.Load(), destroyed.Load(); gotC != 3 || gotD != 3 {
		t.Fatalf("after agent_3: created=%d destroyed=%d, want 3, 3", gotC, gotD)
	}

	evs, err = runHello(t, agent1)
	assertSingleReply(t, evs, err, "agent_1", "reply-from-agent-1")
	if gotC, gotD := created.Load(), destroyed.Load(); gotC != 4 || gotD != 4 {
		t.Fatalf("after agent_1 rerun: created=%d destroyed=%d, want 4, 4", gotC, gotD)
	}

	// Concurrent: 16 goroutines (8 per agent) racing over the shared factory.
	const workers = 16
	type runResult struct {
		wantAuthor string
		wantText   string
		events     []*session.Event
		err        error
	}
	ics := make([]agent.InvocationContext, workers)
	for i := range workers {
		ics[i] = newInvocationContext(t, []*session.Event{newUserHello()})
	}
	results := make([]runResult, workers)
	start := make(chan struct{})
	var wg sync.WaitGroup
	for i := range workers {
		wg.Add(1)
		target := agent1
		wantAuthor := "agent_1"
		wantText := "reply-from-agent-1"
		if i%2 == 1 {
			target = agent2
			wantAuthor = "agent_2"
			wantText = "reply-from-agent-2"
		}
		go func(idx int, a agent.Agent, author, text string) {
			defer wg.Done()
			<-start
			evs, err := runAndCollect(ics[idx], a)
			results[idx] = runResult{
				wantAuthor: author,
				wantText:   text,
				events:     evs,
				err:        err,
			}
		}(i, target, wantAuthor, wantText)
	}
	close(start)
	wg.Wait()

	for i, res := range results {
		if res.err != nil {
			t.Errorf("worker %d (%s) error = %v", i, res.wantAuthor, res.err)
			continue
		}
		if len(res.events) != 1 || res.events[0].Author != res.wantAuthor ||
			res.events[0].Content == nil || len(res.events[0].Content.Parts) != 1 ||
			res.events[0].Content.Parts[0].Text != res.wantText {
			t.Errorf("worker %d (%s) got events %#v, want author %q text %q", i, res.wantAuthor, res.events, res.wantAuthor, res.wantText)
		}
	}

	if got := created.Load(); got != 20 {
		t.Errorf("final created = %d, want 20", got)
	}
	if got := destroyed.Load(); got != 20 {
		t.Errorf("final destroyed = %d, want 20", got)
	}
	if got := reusedAfterDestroy.Load(); got != 0 {
		t.Errorf("final reusedAfterDestroy = %d, want 0", got)
	}
}
