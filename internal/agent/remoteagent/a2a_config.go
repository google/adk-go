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
	"fmt"
	"iter"
	"net/http"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2aclient"
)

// A2AClient abstracts a2a-go client so that we can use different SDK versions.
type A2AClient interface {
	// SendMessage sends a message to the remote agent and returns the result.
	SendMessage(ctx context.Context, req *a2a.SendMessageRequest) (a2a.SendMessageResult, error)
	// SendStreamingMessage sends a message to the remote agent and returns a stream of events.
	SendStreamingMessage(ctx context.Context, req *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error]
	// CancelTask cancels a task on the remote agent.
	CancelTask(ctx context.Context, req *a2a.CancelTaskRequest) (*a2a.Task, error)
	// Destroy is called in the end of agent invocation.
	Destroy() error
}

// A2AClientProvider creates an [A2AClient].
type A2AClientProvider interface {
	// CreateClient creates an [A2AClient].
	CreateClient(context.Context, *a2a.AgentCard) (A2AClient, error)
}

// RemoteAgentState holds the internal state of a remote agent.
type RemoteAgentState struct {
	// A2A holds the A2A configuration if remote agent is an A2A agent.
	A2A *A2AServerConfig
}

// A2AServerConfig is used to describe and configure a remote agent.
type A2AServerConfig struct {
	// AgentCard is a static agent card.
	AgentCard *a2a.AgentCard
	// AgentCardProvider resolves an agent card lazily.
	AgentCardProvider func(ctx context.Context) (*a2a.AgentCard, error)
	// ClientProvider is used to create an [A2AClient] implementation.
	ClientProvider A2AClientProvider
	// OwnsAuthScope reports that this SDK installed the auth transport on
	// ClientProvider, so it also owns the credential scope on every outgoing
	// call. When false — no Auth at all, or the caller wired their own — their scope
	// is left alone. See [AttachAuthScope].
	OwnsAuthScope bool
	// CardFetchClient, when set, is the client that applies the remote agent's
	// credential, so a card fetched on this agent's behalf is authenticated
	// too. Set together with OwnsAuthScope.
	CardFetchClient *http.Client

	// SerializeRequest, when non-nil, converts req to the value marshaled into
	// CustomMetadata["a2a:request"] (used by the A2A 0.3 wrapper package).
	SerializeRequest func(req *a2a.SendMessageRequest) any
	// SerializeResponse, when non-nil, converts rawResponse and responseTask
	// (when non-nil, the streamTaskNormalizer snapshot) to the value marshaled
	// into CustomMetadata["a2a:response"] (used by the A2A 0.3 wrapper package).
	SerializeResponse func(rawResponse a2a.Event, responseTask *a2a.Task) (any, error)
}

func CreateA2AClient(ctx context.Context, cfg *A2AServerConfig) (*a2a.AgentCard, A2AClient, error) {
	card, err := ResolveAgentCard(ctx, cfg)
	if err != nil {
		return nil, nil, fmt.Errorf("agent card resolution failed: %w", err)
	}

	var client A2AClient
	if cfg.ClientProvider != nil {
		client, err = cfg.ClientProvider.CreateClient(ctx, card)
	} else {
		client, err = a2aclient.NewFromCard(ctx, card)
	}
	if err != nil {
		return nil, nil, fmt.Errorf("client creation failed: %w", err)
	}
	return card, client, nil
}

func ResolveAgentCard(ctx context.Context, cfg *A2AServerConfig) (*a2a.AgentCard, error) {
	if cfg.AgentCard != nil {
		return cfg.AgentCard, nil
	}
	if cfg.AgentCardProvider != nil {
		return cfg.AgentCardProvider(ctx)
	}
	return nil, fmt.Errorf("either AgentCard or AgentCardProvider must be set")
}
