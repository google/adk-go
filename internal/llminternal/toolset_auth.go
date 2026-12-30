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

package llminternal

import (
	"errors"
	"fmt"
	"iter"
	"maps"
	"slices"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/authhandler"
	icredentialservice "google.golang.org/adk/v2/internal/credentialservice"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/authtool"
	"google.golang.org/adk/v2/tool/toolauth"
)

// toolsetAuthIDPrefix starts the functionCallId of a toolset's credential
// request. No tool call has such an ID, so authPreprocessor reruns nothing
// for the answer.
const toolsetAuthIDPrefix = "_adk_toolset_auth_"

// toolsetAuthProcessor resolves the credential of every toolset of the agent
// that is a tool.AuthenticatedToolset with a config, before the toolsets list
// their tools. A resolved credential goes to the run's resolved credentials
// (agent.ResolvedCredential). When any toolset has none, it yields one
// request event for those toolsets and ends the invocation. It uses the
// step's resolution when listToolsForRerun has already made it, so that each
// step resolves once and yields its request or error here, after the rerun's
// events.
func toolsetAuthProcessor(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		step := f.resolveToolsetCredentials(ctx)
		if step.err != nil {
			yield(nil, step.err)
			return
		}
		if len(step.pending) == 0 {
			return
		}
		f.yieldPendingToolsetAuth(ctx, step, yield)
	}
}

// yieldPendingToolsetAuth emits one adk_request_credential event for all
// pending toolset credential requests in step, clears step.pending so it is
// emitted at most once per step, and ends the invocation.
func (f *Flow) yieldPendingToolsetAuth(ctx agent.InvocationContext, step *toolsetAuthStep, yield func(*session.Event, error) bool) bool {
	if step == nil || len(step.pending) == 0 {
		return true
	}
	pending := make([]authRequest, len(step.pending))
	for i, p := range step.pending {
		r, err := authhandler.GenerateAuthRequest(&p.cfg)
		if err != nil {
			yield(nil, err)
			return false
		}
		pending[i] = authRequest{functionCallID: p.functionCallID, cfg: *r}
	}
	ev, err := authRequestEvent(ctx, pending, "")
	if err != nil {
		yield(nil, err)
		return false
	}
	step.pending = nil
	f.mergeToolsetAuthStateDelta(&ev.Actions)
	ctx.EndInvocation()
	return yield(ev, nil)
}

// toolsetAuthStep holds the outcome of resolving toolset credentials in one
// step: a request for each toolset with no credential, the indices of toolsets
// whose credential is pending, durable session-state writes made by a
// session-state credential service, or the stopping error.
type toolsetAuthStep struct {
	pending         []authRequest
	pendingToolsets map[int]bool
	unlistedNames   []string
	stateDelta      map[string]any
	err             error
}

func (s *toolsetAuthStep) markUnlisted(tsIdx int, name string) {
	if s.pendingToolsets == nil {
		s.pendingToolsets = map[int]bool{}
	}
	s.pendingToolsets[tsIdx] = true
	if !slices.Contains(s.unlistedNames, name) {
		s.unlistedNames = append(s.unlistedNames, name)
	}
}

// pendingNames returns the names of authenticated toolsets skipped on rerun
// because they have no resolved credential.
func (s *toolsetAuthStep) pendingNames() []string {
	if s == nil {
		return nil
	}
	return s.unlistedNames
}

// missingRerunToolError returns an error naming the first resumed call in
// parts whose tool is absent from tools while at least one authenticated
// toolset was skipped for lacking a credential, or nil when there is none.
// The error wraps s.err when a toolset's credential failed to resolve.
func (s *toolsetAuthStep) missingRerunToolError(parts []*genai.Part, tools map[string]tool.Tool) error {
	pendingNames := s.pendingNames()
	if len(pendingNames) == 0 {
		return nil
	}
	for _, p := range parts {
		if p == nil || p.FunctionCall == nil {
			continue
		}
		if _, ok := tools[p.FunctionCall.Name]; ok {
			continue
		}
		if s.err != nil {
			return fmt.Errorf("tool %q is not registered; toolsets with no credential whose tools may be missing: %s: %w", p.FunctionCall.Name, strings.Join(pendingNames, ", "), s.err)
		}
		return fmt.Errorf("tool %q is not registered; toolsets with no credential whose tools may be missing: %s", p.FunctionCall.Name, strings.Join(pendingNames, ", "))
	}
	return nil
}

// takeToolsetAuthStateDelta returns and clears durable session-state writes
// recorded while resolving toolset credentials in the step.
func (f *Flow) takeToolsetAuthStateDelta() map[string]any {
	if f.toolsetAuth == nil || len(f.toolsetAuth.stateDelta) == 0 {
		return nil
	}
	delta := f.toolsetAuth.stateDelta
	f.toolsetAuth.stateDelta = nil
	return delta
}

// mergeToolsetAuthStateDelta copies durable session-state writes from toolset
// credential resolution into actions without overwriting keys already set in
// actions.
func (f *Flow) mergeToolsetAuthStateDelta(actions *session.EventActions) {
	delta := f.takeToolsetAuthStateDelta()
	if len(delta) == 0 {
		return
	}
	if actions.StateDelta == nil {
		actions.StateDelta = delta
		return
	}
	for k, v := range delta {
		if _, exists := actions.StateDelta[k]; !exists {
			actions.StateDelta[k] = v
		}
	}
}

// resolveToolsetCredentials resolves the credential of every authenticated
// toolset of the agent into the run's resolved credentials, once per step:
// the first call of a step resolves and keeps the result in f.toolsetAuth,
// and later calls of that step return it.
func (f *Flow) resolveToolsetCredentials(ctx agent.InvocationContext) *toolsetAuthStep {
	if f.toolsetAuth == nil {
		f.toolsetAuth = resolveToolsetAuth(ctx)
	}
	return f.toolsetAuth
}

// listToolsForRerun lists the agent's tools for a call the user's answer
// reruns, once this step's toolset credentials are resolved, skipping any
// authenticated toolset whose credential is still pending so it is not listed
// before toolsetAuthProcessor emits its credential request.
func (f *Flow) listToolsForRerun(ctx agent.InvocationContext) error {
	step := f.resolveToolsetCredentials(ctx)
	return f.listTools(ctx, step.pendingToolsets)
}

// resolveToolsetAuth resolves the credential of each authenticated toolset of
// ctx's agent. Two toolsets with one name make one request: the first one's
// place and the last one's config.
func resolveToolsetAuth(ctx agent.InvocationContext) *toolsetAuthStep {
	step := &toolsetAuthStep{}
	llmAgent := asLLMAgent(ctx.Agent())
	if llmAgent == nil {
		return step
	}
	actions := &session.EventActions{StateDelta: map[string]any{}}
	cctx := agent.NewCallbackContext(ctx, actions)
	defer func() {
		for k, v := range actions.StateDelta {
			if strings.HasPrefix(k, session.KeyPrefixTemp) {
				continue
			}
			if step.stateDelta == nil {
				step.stateDelta = map[string]any{}
			}
			step.stateDelta[k] = v
		}
	}()
	resolved := icredentialservice.ResolvedFrom(ctx)
	index := map[string]int{}
	for tsIdx, ts := range Reveal(llmAgent).Toolsets {
		a, ok := ts.(tool.AuthenticatedToolset)
		if !ok {
			continue
		}
		cfg := a.AuthConfig()
		if cfg == nil {
			continue
		}
		if step.err != nil {
			step.markUnlisted(tsIdx, ts.Name())
			continue
		}
		cred, resolvedCfg, err := ResolveCredential(cctx, cfg)
		if err != nil {
			step.markUnlisted(tsIdx, ts.Name())
			step.err = fmt.Errorf("toolset %q: %w", ts.Name(), err)
			continue
		}
		if cred != nil {
			key, err := cfg.Key()
			if err != nil {
				step.markUnlisted(tsIdx, ts.Name())
				step.err = fmt.Errorf("toolset %q: credential key: %w", ts.Name(), err)
				continue
			}
			resolved.Set(key, cred)
			continue
		}
		step.markUnlisted(tsIdx, ts.Name())
		id := toolsetAuthIDPrefix + ts.Name()
		if i, ok := index[id]; ok {
			step.pending[i].cfg = *resolvedCfg
			continue
		}
		index[id] = len(step.pending)
		step.pending = append(step.pending, authRequest{functionCallID: id, cfg: *resolvedCfg})
	}
	return step
}

// ResolveCredential returns the credential cfg describes together with the
// credential manager's effective auth config (carrying any OAuth2 flow URLs
// populated by metadata discovery and the pinned pre-discovery credential key),
// or (nil, effectiveCfg, nil) when the user has to provide a credential. A
// config the manager reports as invalid or unsupported with
// [authtool.ErrInvalidConfig] also returns (nil, effectiveCfg, nil), so that
// the user is asked for the credential. A credential that comes with an error
// of a failed exchange or refresh is returned without the error. Every other
// error is returned as (nil, nil, err), including the manager's refusal of a
// config with no scheme type and parent context cancellation during discovery,
// exchange, or refresh.
func ResolveCredential(ctx agent.Context, cfg *toolauth.Config) (*toolauth.Credential, *toolauth.Config, error) {
	m, err := authtool.NewCredentialManager(cfg)
	if err != nil {
		return nil, nil, err
	}
	cred, err := m.GetAuthCredential(ctx)
	if cred != nil {
		return cred, m.AuthConfig(), nil
	}
	if errors.Is(err, authtool.ErrInvalidConfig) {
		return nil, m.AuthConfig(), nil
	}
	if err != nil {
		return nil, nil, err
	}
	return nil, m.AuthConfig(), nil
}

// CredentialRequestEvent returns the event that asks the client for the
// credential cfg describes. The event sets Author to ctx.Agent().Name() on
// ctx.Branch(), holds one long-running adk_request_credential call whose
// functionCallId argument is toolsetAuthIDPrefix + name and whose authConfig
// is cfg without its secrets (authhandler.GenerateAuthRequest), and has an
// empty content role, as toolsetAuthProcessor's event has. It returns an
// error when the request cannot be built, such as for an OAuth2 scheme with no
// raw credential. It does not end the invocation.
func CredentialRequestEvent(ctx agent.InvocationContext, name string, cfg *toolauth.Config) (*session.Event, error) {
	stripped, err := authhandler.GenerateAuthRequest(cfg)
	if err != nil {
		return nil, err
	}
	ev, err := authRequestEvent(ctx, []authRequest{{functionCallID: toolsetAuthIDPrefix + name, cfg: *stripped}}, "")
	if err != nil || ev == nil {
		return ev, err
	}
	if len(ev.Actions.StateDelta) > 0 {
		ev.Actions.StateDelta = maps.Clone(ev.Actions.StateDelta)
	}
	return ev, nil
}
