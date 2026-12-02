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

package authtool

import (
	"context"
	"fmt"
	"reflect"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/adkcontext"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolauth"
)

// defaultAuthRequired is the tool's answer while the user has not
// authorized.
const defaultAuthRequired = "Pending User Authorization."

// innerTool is the tool an authTool wraps: one built by functiontool.New, or
// a baseTool. It has every method the LLM flow calls on a function tool.
type innerTool interface {
	Name() string
	Description() string
	IsLongRunning() bool
	Declaration() *genai.FunctionDeclaration
	ProcessRequest(ctx agent.Context, req *model.LLMRequest) error
	Run(ctx agent.Context, args any) (map[string]any, error)
}

// authTool gets the call's credential, then runs the inner tool with a
// context that carries it (see callContext). It holds no per-call state, so
// one authTool serves concurrent calls of many users.
type authTool struct {
	inner innerTool
	// manager is nil when the tool has no auth scheme; the inner tool then
	// runs with a nil credential.
	manager      *CredentialManager
	authRequired map[string]any
}

// newAuthTool wraps inner. It fails when cfg names a scheme the manager
// cannot be built for, or an auth-required response that is neither a string
// nor a map[string]any.
func newAuthTool(inner innerTool, cfg Config) (tool.Tool, error) {
	authRequired, err := authRequiredResult(cfg.ResponseForAuthRequired)
	if err != nil {
		return nil, err
	}
	t := &authTool{inner: inner, authRequired: authRequired}
	if cfg.AuthConfig == nil || reflect.ValueOf(cfg.AuthConfig.AuthScheme).IsZero() {
		return t, nil
	}
	m, err := NewCredentialManager(cfg.AuthConfig, nil)
	if err != nil {
		return nil, fmt.Errorf("authtool: tool %q: %w", inner.Name(), err)
	}
	t.manager = m
	return t, nil
}

// authRequiredResult is the result for response: a deep copy of a non-empty
// map, a non-empty string wrapped in {"result": ...}, and for nil, an empty
// string or an empty map, defaultAuthRequired wrapped the same way.
func authRequiredResult(response any) (map[string]any, error) {
	switch r := response.(type) {
	case nil:
	case string:
		if r != "" {
			return map[string]any{"result": r}, nil
		}
	case map[string]any:
		if len(r) > 0 {
			return cloneMap(r), nil
		}
	default:
		return nil, fmt.Errorf("authtool: ResponseForAuthRequired must be a string or a map[string]any, got %T", response)
	}
	return map[string]any{"result": defaultAuthRequired}, nil
}

func cloneMap(m map[string]any) map[string]any {
	if m == nil {
		return nil
	}
	out := make(map[string]any, len(m))
	for k, v := range m {
		out[k] = cloneValue(v)
	}
	return out
}

func cloneValue(v any) any {
	switch v := v.(type) {
	case map[string]any:
		return cloneMap(v)
	case []any:
		if v == nil {
			return []any(nil)
		}
		out := make([]any, len(v))
		for i, elem := range v {
			out[i] = cloneValue(elem)
		}
		return out
	default:
		return v
	}
}

func (t *authTool) Name() string { return t.inner.Name() }

func (t *authTool) Description() string { return t.inner.Description() }

func (t *authTool) IsLongRunning() bool { return t.inner.IsLongRunning() }

func (t *authTool) Declaration() *genai.FunctionDeclaration { return t.inner.Declaration() }

// ProcessRequest declares the inner tool to the model. The inner tool also
// registers itself in req.Tools, the table the flow calls tools from, so t
// takes its place there, as tool.WithConfirmation's wrapper does; otherwise
// the flow would run the inner tool without a credential.
func (t *authTool) ProcessRequest(ctx agent.Context, req *model.LLMRequest) error {
	if err := t.inner.ProcessRequest(ctx, req); err != nil {
		return err
	}
	req.Tools[t.Name()] = t
	return nil
}

// Run gets the credential and runs the inner tool's Run with it.
func (t *authTool) Run(ctx agent.Context, args any) (map[string]any, error) {
	callCtx, early, err := t.authorize(ctx)
	if err != nil || early != nil {
		return early, err
	}
	return t.inner.Run(callCtx, args)
}

// authorize returns the context the inner tool runs with. When no credential
// is ready it asks the user for one and returns early, the auth-required
// result, instead. err is a failure of the manager or of the request.
func (t *authTool) authorize(ctx agent.Context) (callCtx agent.Context, early map[string]any, err error) {
	if t.manager == nil {
		return withCallAuth(ctx, &callAuth{}), nil, nil
	}
	cred, authErr := t.manager.GetAuthCredential(ctx)
	if cred == nil {
		if authErr != nil {
			return nil, nil, authErr
		}
		if err := t.manager.RequestCredential(ctx); err != nil {
			return nil, nil, err
		}
		return nil, cloneMap(t.authRequired), nil
	}
	return withCallAuth(ctx, &callAuth{cred: cred, err: authErr}), nil, nil
}

// callAuthKey is the context key of a call's callAuth.
type callAuthKey struct{}

// callAuth is what one call's function receives besides its arguments.
type callAuth struct {
	cred *toolauth.Credential
	err  error
}

// withCallAuth returns ctx carrying auth under callAuthKey without unwrapping
// ctx's tool-context surface or invoking context-producing methods during
// authorization.
func withCallAuth(ctx agent.Context, auth *callAuth) agent.Context {
	return &callContext{Context: ctx, auth: auth}
}

// callContext wraps ctx to carry the call's callAuth under callAuthKey while
// preserving ctx's method surface and identity forwarding.
type callContext struct {
	agent.Context
	adkcontext.Marker
	auth *callAuth
}

func (c *callContext) Value(key any) any {
	// Fails closed rather than dereferencing, as the identity procedure can
	// ask from inside http.RoundTripper, where net/http does not recover.
	if c == nil || c.Context == nil {
		return nil
	}
	if key == (callAuthKey{}) {
		return c.auth
	}
	if key == adkcontext.IdentityKey {
		if _, ours := c.Context.(adkcontext.Source); ours {
			return c.Context.Value(key)
		}
		id, ok := adkcontext.Recovered(func() agent.Identity {
			s := c.Context.Session()
			return agent.Identity{UserID: s.UserID(), AppName: s.AppName(), SessionID: s.ID()}
		})
		if !ok {
			return nil
		}
		return id
	}
	return c.Context.Value(key)
}

func (c *callContext) wrapInvocation(ic agent.InvocationContext) agent.InvocationContext {
	if ic == nil {
		return nil
	}
	if next, ok := ic.(agent.Context); ok {
		return &callContext{Context: next, auth: c.auth}
	}
	return &callContext{Context: agent.Promote(ic), auth: c.auth}
}

func (c *callContext) wrapContext(next agent.Context) agent.Context {
	if next == nil {
		return nil
	}
	return &callContext{Context: next, auth: c.auth}
}

func (c *callContext) WithContext(ctx context.Context) agent.InvocationContext {
	return c.wrapInvocation(c.Context.WithContext(ctx))
}

func (c *callContext) WithICDelta(d *agent.InvocationContextDelta) agent.InvocationContext {
	return c.wrapInvocation(c.Context.WithICDelta(d))
}

func (c *callContext) WithAgentContext(ctx context.Context) agent.Context {
	return c.wrapContext(c.Context.WithAgentContext(ctx))
}

func (c *callContext) WithAgentCancel() (agent.Context, context.CancelFunc) {
	next, cancel := c.Context.WithAgentCancel()
	return c.wrapContext(next), cancel
}

func (c *callContext) WithAgentTimeout(timeout time.Duration) (agent.Context, context.CancelFunc) {
	next, cancel := c.Context.WithAgentTimeout(timeout)
	return c.wrapContext(next), cancel
}

func (c *callContext) WithDelta(d *agent.CommonContextDelta) agent.Context {
	return c.wrapContext(c.Context.WithDelta(d))
}

var _ adkcontext.Source = (*callContext)(nil)

// callAuthFrom returns the credential and error authorize gave the call of
// ctx, or nils when ctx carries none.
func callAuthFrom(ctx agent.Context) (*toolauth.Credential, error) {
	a, ok := ctx.Value(callAuthKey{}).(*callAuth)
	if !ok {
		return nil, nil
	}
	return a.cred, a.err
}
