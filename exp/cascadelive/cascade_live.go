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

package cascadelive

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"sync"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/model"
)

// ErrInvalidConfig is returned by [New] (and by methods on an uninitialized
// zero-value [CascadeLive]) when required configuration is missing or invalid.
//
// EXPERIMENTAL: ErrInvalidConfig is experimental; its API and behavior may
// change or be removed in a later version.
var ErrInvalidConfig = errors.New("cascadelive: invalid config")

// Config configures a [CascadeLive] model.
//
// Exactly one of Model or ModelName must be set, and both Ingress and Egress
// must be non-nil. The zero value is invalid and rejected by [New].
//
// EXPERIMENTAL: Config is experimental; its API and behavior may change or be
// removed in a later version.
type Config struct {
	Model     model.LLM
	ModelName string
	Ingress   LiveIngress
	Egress    LiveEgress
}

// CascadeLive composes a text-reasoning [model.LLM] with [LiveIngress] (STT)
// and [LiveEgress] (TTS) transforms to serve live runs while delegating
// non-live calls, capabilities, and backend variant queries directly to the
// underlying text model.
//
// A zero-value CascadeLive is invalid; construct instances with [New]. Safe for
// concurrent use.
//
// EXPERIMENTAL: CascadeLive is experimental; its API and behavior may change or
// be removed in a later version.
type CascadeLive struct {
	cfg  Config
	name string

	resolveMu sync.Mutex
	llm       model.LLM
}

var (
	_ model.LLM                  = (*CascadeLive)(nil)
	_ model.LiveConnector        = (*CascadeLive)(nil)
	_ model.RunHTTPOptionsFilter = (*CascadeLive)(nil)
	_ model.RunLabelsFilter      = (*CascadeLive)(nil)
	_ googlellm.GoogleLLM        = (*CascadeLive)(nil)
)

// New validates cfg and returns a configured [CascadeLive].
//
// Exactly one of cfg.Model or cfg.ModelName must be set (and if cfg.Model is
// set, its Name() must be non-empty), and both cfg.Ingress and cfg.Egress must
// be non-nil. When configured with ModelName, New preserves the undecorated
// name without resolving it eagerly via [model.NewLLM]. Returns an error
// wrapping [ErrInvalidConfig] when any precondition fails.
//
// EXPERIMENTAL: New is experimental; its API and behavior may change or be
// removed in a later version.
func New(cfg Config) (*CascadeLive, error) {
	hasModel := cfg.Model != nil
	hasName := cfg.ModelName != ""
	if hasModel == hasName {
		return nil, fmt.Errorf("%w: exactly one of Model or ModelName must be set", ErrInvalidConfig)
	}
	if cfg.Ingress == nil {
		return nil, fmt.Errorf("%w: Ingress is required", ErrInvalidConfig)
	}
	if cfg.Egress == nil {
		return nil, fmt.Errorf("%w: Egress is required", ErrInvalidConfig)
	}

	name := cfg.ModelName
	if hasModel {
		name = cfg.Model.Name()
		if name == "" {
			return nil, fmt.Errorf("%w: Model.Name() must be non-empty", ErrInvalidConfig)
		}
	}

	return &CascadeLive{
		cfg:  cfg,
		name: name,
		llm:  cfg.Model,
	}, nil
}

// Config returns a copy of the [Config] used to create c (or the zero Config if
// c is nil). Safe for concurrent use.
//
// EXPERIMENTAL: CascadeLive.Config is experimental; its API and behavior may
// change or be removed in a later version.
func (c *CascadeLive) Config() Config {
	if c == nil {
		return Config{}
	}
	return c.cfg
}

// Name returns the undecorated name of the underlying text model (or "" if c is
// nil or zero-valued). Safe for concurrent use.
//
// EXPERIMENTAL: CascadeLive.Name is experimental; its API and behavior may
// change or be removed in a later version.
func (c *CascadeLive) Name() string {
	if !c.isValid() {
		return ""
	}
	return c.name
}

// Capabilities returns the [model.Capabilities] of the resolved underlying
// model, or zero Capabilities if resolution fails or c is nil/zero-valued.
// Safe for concurrent use.
//
// EXPERIMENTAL: CascadeLive.Capabilities is experimental; its API and behavior
// may change or be removed in a later version.
func (c *CascadeLive) Capabilities() model.Capabilities {
	inner, err := c.resolveLLM(context.Background())
	if err != nil {
		return model.Capabilities{}
	}
	return inner.Capabilities()
}

// GetGoogleLLMVariant reports which Google backend the underlying text model
// targets ([genai.BackendGeminiAPI] or [genai.BackendVertexAI]), or
// [genai.BackendUnspecified] when c is nil, uninitialized, cannot resolve its
// model name via [model.NewLLM], or wraps a model that does not report a Google
// backend. Safe for concurrent use.
//
// EXPERIMENTAL: CascadeLive.GetGoogleLLMVariant is experimental; its API and
// behavior may change or be removed in a later version.
func (c *CascadeLive) GetGoogleLLMVariant() genai.Backend {
	inner, err := c.resolveLLM(context.Background())
	if err != nil {
		return genai.BackendUnspecified
	}
	return googlellm.GetGoogleLLMVariant(inner)
}

// RunHTTPOptions forwards opts to the resolved underlying model when it
// implements [model.RunHTTPOptionsFilter], else returns opts unchanged (including
// when c is nil, uninitialized, or cannot resolve its model name). Safe for
// concurrent use.
//
// EXPERIMENTAL: CascadeLive.RunHTTPOptions is experimental; its API and
// behavior may change or be removed in a later version.
func (c *CascadeLive) RunHTTPOptions(opts *genai.HTTPOptions) *genai.HTTPOptions {
	inner, err := c.resolveLLM(context.Background())
	if err != nil {
		return opts
	}
	if f, ok := inner.(model.RunHTTPOptionsFilter); ok {
		return f.RunHTTPOptions(opts)
	}
	return opts
}

// RunLabels forwards labels to the resolved underlying model when it implements
// [model.RunLabelsFilter], else returns labels unchanged (including when c is
// nil, uninitialized, or cannot resolve its model name). Safe for concurrent
// use.
//
// EXPERIMENTAL: CascadeLive.RunLabels is experimental; its API and behavior may
// change or be removed in a later version.
func (c *CascadeLive) RunLabels(labels map[string]string) map[string]string {
	inner, err := c.resolveLLM(context.Background())
	if err != nil {
		return labels
	}
	if f, ok := inner.(model.RunLabelsFilter); ok {
		return f.RunLabels(labels)
	}
	return labels
}

// GenerateContent resolves the underlying text model (if configured by name)
// and delegates non-live generation directly to it, bypassing Ingress and
// Egress. Returns an error wrapping [ErrInvalidConfig] if c is nil or
// uninitialized, or the registry resolution error if ModelName fails to
// resolve. Safe for concurrent use.
//
// EXPERIMENTAL: CascadeLive.GenerateContent is experimental; its API and
// behavior may change or be removed in a later version.
func (c *CascadeLive) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		inner, err := c.resolveLLM(ctx)
		if err != nil {
			yield(nil, err)
			return
		}
		for resp, err := range inner.GenerateContent(ctx, req, stream) {
			if !yield(resp, err) {
				return
			}
		}
	}
}

// Connect resolves the underlying text model (if configured by name) and opens
// a new cascaded [model.LiveConnection] bridged through Ingress and Egress. It
// never calls Connect on the underlying text model.
//
// Connect respects ctx cancellation while validating and resolving the
// underlying model, then derives the connection's worker lifetime from
// context.WithoutCancel(ctx) so canceling ctx after Connect returns does not
// terminate the open connection. Call Close on the returned connection when
// finished. A nil req is treated as an empty [model.LLMRequest]. Safe for
// concurrent use.
//
// EXPERIMENTAL: CascadeLive.Connect is experimental; its API and behavior may
// change or be removed in a later version.
func (c *CascadeLive) Connect(ctx context.Context, req *model.LLMRequest) (model.LiveConnection, error) {
	if !c.isValid() {
		return nil, ErrInvalidConfig
	}
	if ctx == nil {
		return nil, errors.New("cascadelive: nil context")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	inner, err := c.resolveLLM(ctx)
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return newCascadeLiveConnection(ctx, req, inner, c.cfg.Ingress, c.cfg.Egress), nil
}

func (c *CascadeLive) isValid() bool {
	if c == nil {
		return false
	}
	hasModel := c.cfg.Model != nil
	hasName := c.cfg.ModelName != ""
	return hasModel != hasName && c.cfg.Ingress != nil && c.cfg.Egress != nil && c.name != ""
}

func (c *CascadeLive) resolveLLM(ctx context.Context) (model.LLM, error) {
	if !c.isValid() {
		return nil, ErrInvalidConfig
	}
	if ctx == nil {
		ctx = context.Background()
	}
	c.resolveMu.Lock()
	defer c.resolveMu.Unlock()
	if c.llm != nil {
		return c.llm, nil
	}
	resolved, err := model.NewLLM(ctx, c.cfg.ModelName)
	if err != nil {
		return nil, err
	}
	if resolved == nil {
		return nil, fmt.Errorf("%w: model %q resolved to nil", ErrInvalidConfig, c.cfg.ModelName)
	}
	c.llm = resolved
	return c.llm, nil
}
