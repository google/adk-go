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

package adka2a

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"log/slog"
	"maps"
	"slices"
	"strings"
	"sync"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
)

const (
	defaultRPCURL       = "http://localhost:80/a2a"
	defaultAgentVersion = "0.0.1"
	defaultCardDesc     = "An ADK Agent"
)

// AgentCardBuilderConfig holds the settings of an AgentCardBuilder. Only Agent
// is required, so the zero value is invalid.
//
// NewAgentCardBuilder copies the config, including its maps and slices, so
// later changes to the caller's values do not reach the builder. The values
// held in an extension's Params map are not copied.
//
// EXPERIMENTAL: AgentCardBuilderConfig is experimental; its API and behavior may change or be removed in a later version.
type AgentCardBuilderConfig struct {
	// Agent is the root agent the card describes: any agent.Agent, including
	// an LLM agent, the loop, parallel and sequential agents and a
	// workflowagent agent. The builder never modifies it and reads it again
	// on every Build.
	Agent agent.Agent
	// RPCURL is the URL a client calls. Empty means
	// "http://localhost:80/a2a". The card carries it with every trailing
	// "/" removed.
	RPCURL string
	// Capabilities are the capabilities the card publishes, copied as given.
	// Nil means {Streaming: true}; a pointer to the zero value publishes no
	// optional capability.
	Capabilities *a2a.AgentCapabilities
	// DocumentationURL is copied to the card when non-empty.
	DocumentationURL string
	// Provider is copied to the card when non-nil.
	Provider *a2a.AgentProvider
	// AgentVersion is the card's version. Empty means "0.0.1".
	AgentVersion string
	// SecuritySchemes are declared on the card when non-empty. The builder
	// enforces nothing; it only logs a skill requirement that names a scheme
	// missing from SecuritySchemes.
	SecuritySchemes a2a.NamedSecuritySchemes
	// DefaultSkillSecurity is copied onto every skill the builder generates,
	// except a tool skill whose tool overrides it through the "security" key
	// of its custom metadata (see tool.CustomMetadata). Nil means no default.
	// A non-nil empty value is a default: every skill then carries an empty
	// requirement list rather than none. The card's JSON omits an empty list,
	// so the difference shows only in the card value Build returns. The
	// card's own SecurityRequirements is never set.
	DefaultSkillSecurity a2a.SecurityRequirementsOptions
	// Logger receives, at slog.LevelWarn, a tool security metadata value of
	// an unknown shape and a skill requirement that names an undeclared
	// scheme, and at slog.LevelDebug, an example tool skipped because its
	// examples come from a Provider. Nil discards them.
	Logger *slog.Logger
}

// AgentCardBuilder builds an a2a.AgentCard from an agent tree: the root
// agent's name, description and skills, plus the card-level settings of its
// AgentCardBuilderConfig.
//
// The skills are those of BuildAgentSkills, with two differences: the tools
// of an LLM agent include the tools its toolsets list, and
// DefaultSkillSecurity is applied. A builder is immutable and safe for
// concurrent use, provided the agents' toolsets are.
//
// EXPERIMENTAL: AgentCardBuilder is experimental; its API and behavior may change or be removed in a later version.
type AgentCardBuilder struct {
	cfg AgentCardBuilderConfig
	log *slog.Logger
}

// NewAgentCardBuilder creates a new AgentCardBuilder from cfg. It returns an
// error when cfg.Agent is nil. It reads nothing from the agent and calls no
// toolset.
//
// EXPERIMENTAL: NewAgentCardBuilder is experimental; its API and behavior may change or be removed in a later version.
func NewAgentCardBuilder(cfg AgentCardBuilderConfig) (*AgentCardBuilder, error) {
	if cfg.Agent == nil {
		return nil, errors.New("adka2a: agent card builder: Agent must not be nil")
	}
	cfg.Capabilities = copyCapabilities(cfg.Capabilities)
	if cfg.Provider != nil {
		p := *cfg.Provider
		cfg.Provider = &p
	}
	cfg.SecuritySchemes = copySecuritySchemes(cfg.SecuritySchemes)
	cfg.DefaultSkillSecurity = copySecurity(cfg.DefaultSkillSecurity)
	log := cfg.Logger
	if log == nil {
		log = slog.New(slog.DiscardHandler)
	}
	return &AgentCardBuilder{cfg: cfg, log: log}, nil
}

// Build builds an a2a.AgentCard from the agent tree, as it is at the time of
// the call. Each call returns a new card; no two cards share a slice or map,
// apart from the values held in an extension's Params map.
//
// The card's Name is the agent's name and its Description the agent's own
// description, or "An ADK Agent" when it has none. It has one
// SupportedInterfaces entry (RPCURL, JSON-RPC, a2a.Version), default input and
// output modes "text/plain", and as Skills the root agent's skills followed
// by a copy of each child's skills, one level deep. The children of a
// workflowagent agent are the nodes of its graph, in the order they first
// appear in its edges.
//
// Build lists the tools and toolsets of every LLM agent whose skills the card
// holds, handing the toolsets a context derived from ctx
// that has no session, user or invocation: AppName, UserID, SessionID,
// InvocationID and Branch return "", AgentName returns the agent's name, and
// ReadonlyState is empty. A toolset whose listing fails contributes no tools
// and the build goes on. Build returns an error only when ctx is canceled or
// past its deadline after a listing has failed; the error names the root
// agent and wraps ctx.Err() and the toolset's error. A panic in a toolset
// reaches the caller.
//
// EXPERIMENTAL: Build is experimental; its API and behavior may change or be removed in a later version.
func (b *AgentCardBuilder) Build(ctx context.Context) (*a2a.AgentCard, error) {
	sb := &skillBuilder{
		listTools: func(ctx context.Context, a agent.Agent) ([]tool.Tool, error) {
			return resolveAgentTools(buildContext(ctx, a), a)
		},
		security: b.cfg.DefaultSkillSecurity,
		log:      b.log,
	}
	skills, err := sb.skills(ctx, b.cfg.Agent)
	if err != nil {
		return nil, fmt.Errorf("failed to build agent card for %s: %w", b.cfg.Agent.Name(), err)
	}
	b.checkSecurityReferences(ctx, skills)
	return b.card(skills), nil
}

// resolveAgentTools returns the configured Tools of a followed by the tools
// each of its Toolsets lists concurrently for ctx. A toolset listing failure
// is ignored unless ctx.Err() is non-nil, in which case the first failure is
// returned joined with ctx.Err().
func resolveAgentTools(ctx agent.ReadonlyContext, a agent.Agent) ([]tool.Tool, error) {
	la, ok := a.(llminternal.Agent)
	if !ok {
		return nil, nil
	}
	state := llminternal.Reveal(la)
	toolsets := state.Toolsets
	groups := make([][]tool.Tool, len(toolsets))
	errs := make([]error, len(toolsets))
	panics := make([]any, len(toolsets))
	var wg sync.WaitGroup
	for i, ts := range toolsets {
		wg.Go(func() {
			defer func() { panics[i] = recover() }()
			groups[i], errs[i] = ts.Tools(ctx)
		})
	}
	wg.Wait()
	for _, p := range panics {
		if p != nil {
			panic(p)
		}
	}
	var ctxErr error
	if ctx != nil {
		ctxErr = ctx.Err()
	}
	for i, listErr := range errs {
		if listErr == nil {
			continue
		}
		if ctxErr != nil {
			err := fmt.Errorf("failed to extract tools from the tool set %q: %w", toolsets[i].Name(), listErr)
			if !errors.Is(err, ctxErr) {
				err = errors.Join(err, ctxErr)
			}
			return nil, err
		}
		groups[i] = nil
	}
	n := len(state.Tools)
	for _, g := range groups {
		n += len(g)
	}
	out := make([]tool.Tool, 0, n)
	out = append(out, state.Tools...)
	for _, g := range groups {
		out = append(out, g...)
	}
	return out, nil
}

// card assembles the card around skills.
func (b *AgentCardBuilder) card(skills []a2a.AgentSkill) *a2a.AgentCard {
	cfg := b.cfg
	description := cfg.Agent.Description()
	if description == "" {
		description = defaultCardDesc
	}
	version := cfg.AgentVersion
	if version == "" {
		version = defaultAgentVersion
	}
	card := &a2a.AgentCard{
		Name:        cfg.Agent.Name(),
		Description: description,
		Version:     version,
		SupportedInterfaces: []*a2a.AgentInterface{{
			URL:             rpcURL(cfg.RPCURL),
			ProtocolBinding: a2a.TransportProtocolJSONRPC,
			ProtocolVersion: a2a.Version,
		}},
		Capabilities:       capabilities(cfg.Capabilities),
		DocumentationURL:   cfg.DocumentationURL,
		DefaultInputModes:  []string{"text/plain"},
		DefaultOutputModes: []string{"text/plain"},
		Skills:             skills,
	}
	if cfg.Provider != nil {
		p := *cfg.Provider
		card.Provider = &p
	}
	if len(cfg.SecuritySchemes) > 0 {
		card.SecuritySchemes = copySecuritySchemes(cfg.SecuritySchemes)
	}
	return card
}

// rpcURL returns the URL the card publishes for configured.
func rpcURL(configured string) string {
	u := configured
	if u == "" {
		u = defaultRPCURL
	}
	return strings.TrimRight(u, "/")
}

// capabilities returns the capabilities the card publishes for c.
func capabilities(c *a2a.AgentCapabilities) a2a.AgentCapabilities {
	if c == nil {
		return a2a.AgentCapabilities{Streaming: true}
	}
	return *copyCapabilities(c)
}

// copyCapabilities returns a copy of c that shares no slice or map with it,
// or nil when c is nil. Each extension's Params map is copied one level deep.
func copyCapabilities(c *a2a.AgentCapabilities) *a2a.AgentCapabilities {
	if c == nil {
		return nil
	}
	cp := *c
	cp.Extensions = slices.Clone(c.Extensions)
	for i := range cp.Extensions {
		cp.Extensions[i].Params = maps.Clone(cp.Extensions[i].Params)
	}
	return &cp
}

// copySecuritySchemes returns a copy of s that shares no map with it,
// including the Scopes map of an OAuth2 flow, or nil when s is nil.
func copySecuritySchemes(s a2a.NamedSecuritySchemes) a2a.NamedSecuritySchemes {
	cp := maps.Clone(s)
	for name, scheme := range cp {
		if oauth, ok := scheme.(a2a.OAuth2SecurityScheme); ok {
			oauth.Flows = copyOAuthFlow(oauth.Flows)
			cp[name] = oauth
		}
	}
	return cp
}

// copyOAuthFlow returns a copy of f with its own Scopes map.
func copyOAuthFlow(f a2a.OAuthFlows) a2a.OAuthFlows {
	switch f := f.(type) {
	case a2a.AuthorizationCodeOAuthFlow:
		f.Scopes = maps.Clone(f.Scopes)
		return f
	case a2a.ClientCredentialsOAuthFlow:
		f.Scopes = maps.Clone(f.Scopes)
		return f
	case a2a.ImplicitOAuthFlow:
		f.Scopes = maps.Clone(f.Scopes)
		return f
	case a2a.PasswordOAuthFlow:
		f.Scopes = maps.Clone(f.Scopes)
		return f
	case a2a.DeviceCodeOAuthFlow:
		f.Scopes = maps.Clone(f.Scopes)
		return f
	}
	return f
}

// checkSecurityReferences logs a warning for each skill requirement that names
// a scheme the card does not declare. The card is not changed: the schemes
// and requirements are metadata, not enforced, so a missing scheme is only
// logged.
func (b *AgentCardBuilder) checkSecurityReferences(ctx context.Context, skills []a2a.AgentSkill) {
	declared := slices.Sorted(maps.Keys(b.cfg.SecuritySchemes))
	for _, s := range skills {
		for _, req := range s.SecurityRequirements {
			for _, scheme := range slices.Sorted(maps.Keys(req)) {
				if _, ok := b.cfg.SecuritySchemes[scheme]; ok {
					continue
				}
				b.log.WarnContext(ctx, "skill security names an undeclared scheme",
					"skill", s.ID, "scheme", string(scheme), "declared", declared)
			}
		}
	}
}

// buildContext returns the agent.ReadonlyContext that toolsets of a receive
// while a card is built: ctx for cancellation and values, a's name, and no
// session, user, invocation or user content.
func buildContext(ctx context.Context, a agent.Agent) agent.ReadonlyContext {
	return cardBuildContext{Context: ctx, agentName: a.Name()}
}

// cardBuildContext is the value buildContext returns. Building a card runs no
// agent, so there is no app, user content, session or invocation to expose.
// It is immutable, so the toolsets CanonicalTools lists concurrently may
// share it.
type cardBuildContext struct {
	context.Context

	agentName string
}

func (c cardBuildContext) AgentName() string { return c.agentName }

func (cardBuildContext) AppName() string             { return "" }
func (cardBuildContext) UserContent() *genai.Content { return nil }
func (cardBuildContext) InvocationID() string        { return "" }
func (cardBuildContext) UserID() string              { return "" }
func (cardBuildContext) SessionID() string           { return "" }
func (cardBuildContext) Branch() string              { return "" }

func (cardBuildContext) ReadonlyState() session.ReadonlyState { return emptyState{} }

// emptyState is a session.ReadonlyState that holds nothing.
type emptyState struct{}

func (emptyState) Get(string) (any, error) { return nil, session.ErrStateKeyNotExist }

func (emptyState) All() iter.Seq2[string, any] {
	return func(func(string, any) bool) {}
}
