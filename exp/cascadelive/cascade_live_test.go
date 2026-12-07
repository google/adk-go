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

package cascadelive_test

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"maps"
	"regexp"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/exp/cascadelive"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

type stubIngress struct {
	sessions atomic.Int32
}

func (s *stubIngress) Transcribe(_ context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[cascadelive.IngressEvent, error] {
	s.sessions.Add(1)
	return func(yield func(cascadelive.IngressEvent, error) bool) {
		for blob := range audio {
			if !yield(cascadelive.UserTurnFinished{Text: string(blob.Data)}, nil) {
				return
			}
		}
	}
}

type stubEgress struct {
	calls atomic.Int32
}

func (s *stubEgress) Synthesize(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[cascadelive.EgressEvent, error] {
	s.calls.Add(1)
	return func(yield func(cascadelive.EgressEvent, error) bool) {
		for chunk, err := range text {
			if err != nil {
				yield(nil, err)
				return
			}
			if !yield(cascadelive.AudioChunk{
				Blob: &genai.Blob{
					MIMEType: "audio/pcm",
					Data:     []byte("<tts>" + chunk),
				},
			}, nil) {
				return
			}
			if !yield(cascadelive.AgentSpokenOutput{Text: chunk}, nil) {
				return
			}
		}
	}
}

type stubLLM struct {
	name         string
	reply        string
	connectCalls atomic.Int32
}

func (*stubLLM) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *stubLLM) Name() string { return m.name }

func (m *stubLLM) GenerateContent(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(&model.LLMResponse{
			Content: genai.NewContentFromText(m.reply, genai.RoleModel),
		}, nil)
	}
}

func (m *stubLLM) Connect(_ context.Context, _ *model.LLMRequest) (model.LiveConnection, error) {
	m.connectCalls.Add(1)
	return nil, errors.New("inner Connect must not be called")
}

type capableStubLLM struct {
	*stubLLM
	caps model.Capabilities
}

func (m *capableStubLLM) Capabilities() model.Capabilities { return m.caps }

type variantStubLLM struct {
	name    string
	backend genai.Backend
	caps    model.Capabilities

	mu       sync.Mutex
	requests []*model.LLMRequest
}

func (m *variantStubLLM) Capabilities() model.Capabilities { return m.caps }

func (m *variantStubLLM) Name() string { return m.name }

func (m *variantStubLLM) GetGoogleLLMVariant() genai.Backend { return m.backend }

func (m *variantStubLLM) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	m.mu.Lock()
	m.requests = append(m.requests, req)
	m.mu.Unlock()
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(&model.LLMResponse{
			Content:      genai.NewContentFromText("ok", genai.RoleModel),
			TurnComplete: true,
		}, nil)
	}
}

type filteringStubLLM struct {
	name string

	mu       sync.Mutex
	requests []*model.LLMRequest
}

func (*filteringStubLLM) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *filteringStubLLM) Name() string { return m.name }

func (*filteringStubLLM) RunHTTPOptions(opts *genai.HTTPOptions) *genai.HTTPOptions {
	if opts == nil {
		return nil
	}
	copied := *opts
	copied.RetryOptions = nil
	return &copied
}

func (*filteringStubLLM) RunLabels(labels map[string]string) map[string]string {
	if v, ok := labels[model.AgentNameLabel]; ok {
		return map[string]string{model.AgentNameLabel: v}
	}
	return nil
}

func (m *filteringStubLLM) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		if req.Config != nil {
			if req.Config.HTTPOptions != nil && req.Config.HTTPOptions.RetryOptions != nil {
				yield(nil, errors.New("RetryOptions is not supported"))
				return
			}
			for k := range req.Config.Labels {
				if k != model.AgentNameLabel {
					yield(nil, fmt.Errorf("unsupported label %q", k))
					return
				}
			}
		}
		m.mu.Lock()
		m.requests = append(m.requests, req)
		m.mu.Unlock()
		yield(&model.LLMResponse{
			Content:      genai.NewContentFromText("filtered-ok", genai.RoleModel),
			TurnComplete: true,
		}, nil)
	}
}

var lazyModelSeq atomic.Int32

func TestCascadeLive_NewValidationNameCapabilitiesAndUnaryDelegation(t *testing.T) {
	t.Run("New rejects invalid configs", func(t *testing.T) {
		validLLM := &stubLLM{name: "gemini-2.5-flash", reply: "ok"}
		emptyNameLLM := &stubLLM{name: "", reply: "ok"}
		ingress := &stubIngress{}
		egress := &stubEgress{}

		cases := []struct {
			name string
			cfg  cascadelive.Config
		}{
			{
				name: "zero config",
				cfg:  cascadelive.Config{},
			},
			{
				name: "neither model nor model name",
				cfg: cascadelive.Config{
					Ingress: ingress,
					Egress:  egress,
				},
			},
			{
				name: "both model and model name",
				cfg: cascadelive.Config{
					Model:     validLLM,
					ModelName: "gemini-2.5-flash",
					Ingress:   ingress,
					Egress:    egress,
				},
			},
			{
				name: "model with empty name",
				cfg: cascadelive.Config{
					Model:   emptyNameLLM,
					Ingress: ingress,
					Egress:  egress,
				},
			},
			{
				name: "nil ingress",
				cfg: cascadelive.Config{
					Model:  validLLM,
					Egress: egress,
				},
			},
			{
				name: "nil egress",
				cfg: cascadelive.Config{
					Model:   validLLM,
					Ingress: ingress,
				},
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				got, err := cascadelive.New(tc.cfg)
				if !errors.Is(err, cascadelive.ErrInvalidConfig) {
					t.Fatalf("New() err = %v, want errors.Is(_, ErrInvalidConfig)", err)
				}
				if got != nil {
					t.Fatalf("New() = %v, want nil", got)
				}
			})
		}
	})

	t.Run("nil and zero-value CascadeLive fail safely", func(t *testing.T) {
		ctx := t.Context()
		for _, tc := range []struct {
			name string
			c    *cascadelive.CascadeLive
		}{
			{name: "nil receiver", c: nil},
			{name: "zero value", c: &cascadelive.CascadeLive{}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				if got := tc.c.Name(); got != "" {
					t.Errorf("Name() = %q, want empty", got)
				}
				if got := tc.c.Config(); got != (cascadelive.Config{}) {
					t.Errorf("Config() = %+v, want zero Config", got)
				}
				if got := tc.c.Capabilities(); got != (model.Capabilities{}) {
					t.Errorf("Capabilities() = %+v, want zero Capabilities", got)
				}
				if got := tc.c.GetGoogleLLMVariant(); got != genai.BackendUnspecified {
					t.Errorf("GetGoogleLLMVariant() = %v, want BackendUnspecified", got)
				}
				if conn, err := tc.c.Connect(ctx, nil); !errors.Is(err, cascadelive.ErrInvalidConfig) || conn != nil {
					t.Errorf("Connect() = (%v, %v), want (nil, ErrInvalidConfig)", conn, err)
				}
				var gotErr error
				for _, err := range tc.c.GenerateContent(ctx, &model.LLMRequest{}, false) {
					gotErr = err
				}
				if !errors.Is(gotErr, cascadelive.ErrInvalidConfig) {
					t.Errorf("GenerateContent() err = %v, want ErrInvalidConfig", gotErr)
				}
			})
		}
	})

	t.Run("undecorated Name, Config, unary delegation, and Connect never calls inner Connect", func(t *testing.T) {
		inner := &capableStubLLM{
			stubLLM: &stubLLM{name: "gemini-2.5-flash", reply: "direct-text"},
			caps: model.Capabilities{
				AcceptsOutputSchemaAndTools: true,
			},
		}
		ingress := &stubIngress{}
		egress := &stubEgress{}
		cfg := cascadelive.Config{
			Model:   inner,
			Ingress: ingress,
			Egress:  egress,
		}
		c, err := cascadelive.New(cfg)
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		if got := c.Name(); got != "gemini-2.5-flash" {
			t.Errorf("Name() = %q, want %q", got, "gemini-2.5-flash")
		}
		if got := c.Config(); got != cfg {
			t.Errorf("Config() = %+v, want %+v", got, cfg)
		}
		wantCaps := model.Capabilities{
			AcceptsOutputSchemaAndTools: true,
		}
		if got := c.Capabilities(); got != wantCaps {
			t.Errorf("Capabilities() = %+v, want %+v", got, wantCaps)
		}

		ctx := t.Context()
		var texts []string
		for resp, err := range c.GenerateContent(ctx, &model.LLMRequest{}, false) {
			if err != nil {
				t.Fatalf("GenerateContent() error = %v", err)
			}
			texts = append(texts, resp.Content.Parts[0].Text)
		}
		if len(texts) != 1 || texts[0] != "direct-text" {
			t.Fatalf("GenerateContent() texts = %v, want [direct-text]", texts)
		}
		if got := ingress.sessions.Load(); got != 0 {
			t.Errorf("sttSessions = %d, want 0", got)
		}
		if got := egress.calls.Load(); got != 0 {
			t.Errorf("ttsCalls = %d, want 0", got)
		}

		// Connect rejects nil and canceled contexts.
		if _, err := c.Connect(nil, nil); err == nil { //nolint:staticcheck // intentionally verifying nil ctx rejection
			t.Error("Connect(nil, nil) error = nil, want non-nil")
		}
		canceledCtx, cancel := context.WithCancel(ctx)
		cancel()
		if _, err := c.Connect(canceledCtx, nil); !errors.Is(err, context.Canceled) {
			t.Errorf("Connect(canceled) error = %v, want context.Canceled", err)
		}

		conn, err := c.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		if err := conn.Close(); err != nil {
			t.Fatalf("Close() error = %v", err)
		}
		if got := inner.connectCalls.Load(); got != 0 {
			t.Errorf("inner Connect calls = %d, want 0", got)
		}
	})

	t.Run("lazy ModelName resolution caches success and retries after failure", func(t *testing.T) {
		lazyModelName := fmt.Sprintf("gemini-2.5-flash-cascadelive-lazy-test-%d", lazyModelSeq.Add(1))
		var (
			factoryCalls atomic.Int32
			failFactory  atomic.Bool
		)
		failFactory.Store(true)
		factoryErr := errors.New("temporary registry failure")
		inner := &capableStubLLM{
			stubLLM: &stubLLM{name: lazyModelName, reply: "direct-text"},
			caps: model.Capabilities{
				AcceptsOutputSchemaAndTools: true,
			},
		}

		model.Register("^"+regexp.QuoteMeta(lazyModelName)+"$", func(_ context.Context, _ string) (model.LLM, error) {
			factoryCalls.Add(1)
			if failFactory.Load() {
				return nil, factoryErr
			}
			return inner, nil
		})

		ingress := &stubIngress{}
		egress := &stubEgress{}
		c, err := cascadelive.New(cascadelive.Config{
			ModelName: lazyModelName,
			Ingress:   ingress,
			Egress:    egress,
		})
		if err != nil {
			t.Fatalf("New() error = %v", err)
		}
		if got := c.Name(); got != lazyModelName {
			t.Errorf("Name() = %q, want %q", got, lazyModelName)
		}
		if got := factoryCalls.Load(); got != 0 {
			t.Fatalf("factoryCalls after New = %d, want 0", got)
		}

		// Initial resolution failure is not cached.
		ctx := t.Context()
		if _, err := c.Connect(ctx, nil); !errors.Is(err, factoryErr) {
			t.Fatalf("Connect() err = %v, want %v", err, factoryErr)
		}
		if got := factoryCalls.Load(); got != 1 {
			t.Fatalf("factoryCalls after failed Connect = %d, want 1", got)
		}

		// Subsequent resolution succeeds and is cached across GenerateContent and Connect.
		failFactory.Store(false)
		var gotText string
		for resp, err := range c.GenerateContent(ctx, &model.LLMRequest{}, false) {
			if err != nil {
				t.Fatalf("GenerateContent() error = %v", err)
			}
			gotText = resp.Content.Parts[0].Text
		}
		if gotText != "direct-text" {
			t.Fatalf("GenerateContent() text = %q, want %q", gotText, "direct-text")
		}
		if got := factoryCalls.Load(); got != 2 {
			t.Fatalf("factoryCalls after GenerateContent = %d, want 2", got)
		}

		conn, err := c.Connect(ctx, nil)
		if err != nil {
			t.Fatalf("Connect() error = %v", err)
		}
		if err := conn.Close(); err != nil {
			t.Fatalf("Close() error = %v", err)
		}
		if got := factoryCalls.Load(); got != 2 {
			t.Fatalf("factoryCalls after cached Connect = %d, want 2", got)
		}
		if got := ingress.sessions.Load(); got != 0 {
			t.Errorf("sttSessions = %d, want 0", got)
		}
		if got := egress.calls.Load(); got != 0 {
			t.Errorf("ttsCalls = %d, want 0", got)
		}

		// Unregistered ModelName returns zero capabilities and unspecified variant.
		unreg, err := cascadelive.New(cascadelive.Config{
			ModelName: "unregistered-cascadelive-model-name",
			Ingress:   ingress,
			Egress:    egress,
		})
		if err != nil {
			t.Fatalf("New(unregistered) error = %v", err)
		}
		if got := unreg.Capabilities(); got != (model.Capabilities{}) {
			t.Errorf("unregistered Capabilities() = %+v, want zero", got)
		}
		if got := unreg.GetGoogleLLMVariant(); got != genai.BackendUnspecified {
			t.Errorf("unregistered GetGoogleLLMVariant() = %v, want BackendUnspecified", got)
		}
	})

	t.Run("GetGoogleLLMVariant and Capabilities delegate to inner model", func(t *testing.T) {
		ingress := &stubIngress{}
		egress := &stubEgress{}

		vertexInner := &variantStubLLM{
			name:    "gemini-2.5-flash",
			backend: genai.BackendVertexAI,
			caps:    model.Capabilities{AcceptsOutputSchemaAndTools: true},
		}
		vertexCascade, err := cascadelive.New(cascadelive.Config{
			Model:   vertexInner,
			Ingress: ingress,
			Egress:  egress,
		})
		if err != nil {
			t.Fatalf("New(vertex) error = %v", err)
		}
		if got := vertexCascade.GetGoogleLLMVariant(); got != genai.BackendVertexAI {
			t.Fatalf("GetGoogleLLMVariant() = %v, want BackendVertexAI", got)
		}
		wantVertexFallback := model.Capabilities{AcceptsOutputSchemaAndTools: true}
		if got := vertexCascade.Capabilities(); got != wantVertexFallback {
			t.Errorf("Capabilities() = %+v, want %+v", got, wantVertexFallback)
		}

		geminiAPIInner := &variantStubLLM{
			name:    "gemini-2.5-flash",
			backend: genai.BackendGeminiAPI,
		}
		geminiAPICascade, err := cascadelive.New(cascadelive.Config{
			Model:   geminiAPIInner,
			Ingress: ingress,
			Egress:  egress,
		})
		if err != nil {
			t.Fatalf("New(geminiAPI) error = %v", err)
		}
		if got := geminiAPICascade.GetGoogleLLMVariant(); got != genai.BackendGeminiAPI {
			t.Errorf("GetGoogleLLMVariant() = %v, want BackendGeminiAPI", got)
		}
		if got := geminiAPICascade.Capabilities(); got != (model.Capabilities{}) {
			t.Errorf("GeminiAPI Capabilities() = %+v, want zero", got)
		}

		// Verify llmagent sends ResponseSchema natively with tools when Capabilities().AcceptsOutputSchemaAndTools is true.
		type lookupArgs struct {
			City string `json:"city"`
		}
		fnTool, err := functiontool.New(functiontool.Config{
			Name:        "lookup_weather",
			Description: "Look up weather by city.",
		}, func(_ agent.Context, _ lookupArgs) (map[string]any, error) {
			return map[string]any{"temp": 70}, nil
		})
		if err != nil {
			t.Fatalf("functiontool.New() error = %v", err)
		}
		outSchema := &genai.Schema{Type: genai.TypeObject, Properties: map[string]*genai.Schema{"answer": {Type: genai.TypeString}}}
		a, err := llmagent.New(llmagent.Config{
			Name:         "weather_agent",
			Model:        vertexCascade,
			Tools:        []tool.Tool{fnTool},
			OutputSchema: outSchema,
		})
		if err != nil {
			t.Fatalf("llmagent.New() error = %v", err)
		}
		r, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             a,
			SessionService:    session.InMemoryService(),
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}
		for _, err := range r.Run(t.Context(), "u1", "s1", genai.NewContentFromText("weather?", genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("r.Run() error = %v", err)
			}
		}

		vertexInner.mu.Lock()
		reqs := vertexInner.requests
		vertexInner.mu.Unlock()
		if len(reqs) != 1 {
			t.Fatalf("captured requests = %d, want 1", len(reqs))
		}
		if reqs[0].Config == nil || reqs[0].Config.ResponseSchema == nil {
			t.Fatalf("request missing native ResponseSchema on Vertex AI CascadeLive: %+v", reqs[0].Config)
		}
	})

	t.Run("RunHTTPOptions and RunLabels forward to inner model when implemented", func(t *testing.T) {
		ingress := &stubIngress{}
		egress := &stubEgress{}

		filteringInner := &filteringStubLLM{name: "claude-sonnet-4-5"}
		filteredCascade, err := cascadelive.New(cascadelive.Config{
			Model:   filteringInner,
			Ingress: ingress,
			Egress:  egress,
		})
		if err != nil {
			t.Fatalf("New(filtering) error = %v", err)
		}

		// Runner.Run with RunConfig.Labels and RunConfig.HTTPOptions.RetryOptions
		// succeeds because CascadeLive forwards both filter interfaces to inner.
		a, err := llmagent.New(llmagent.Config{
			Name:  "voice_claude",
			Model: filteredCascade,
		})
		if err != nil {
			t.Fatalf("llmagent.New() error = %v", err)
		}
		r, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             a,
			SessionService:    session.InMemoryService(),
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New() error = %v", err)
		}
		attempts := int32(3)
		timeout := 5 * time.Second
		runLabels := map[string]string{"team": "voice"}
		var gotTexts []string
		for ev, err := range r.Run(t.Context(), "u1", "s1", genai.NewContentFromText("hello", genai.RoleUser), agent.RunConfig{
			Labels: &runLabels,
			HTTPOptions: &genai.HTTPOptions{
				Timeout:      &timeout,
				RetryOptions: &genai.HTTPRetryOptions{Attempts: &attempts},
			},
		}) {
			if err != nil {
				t.Fatalf("r.Run() error = %v", err)
			}
			if ev != nil && ev.Content != nil && len(ev.Content.Parts) > 0 {
				gotTexts = append(gotTexts, ev.Content.Parts[0].Text)
			}
		}
		if len(gotTexts) != 1 || gotTexts[0] != "filtered-ok" {
			t.Fatalf("r.Run() texts = %v, want [filtered-ok]", gotTexts)
		}
		filteringInner.mu.Lock()
		captured := filteringInner.requests
		filteringInner.mu.Unlock()
		if len(captured) != 1 {
			t.Fatalf("captured requests = %d, want 1", len(captured))
		}
		if captured[0].Config.HTTPOptions == nil || captured[0].Config.HTTPOptions.Timeout == nil || *captured[0].Config.HTTPOptions.Timeout != timeout {
			t.Errorf("HTTPOptions.Timeout = %+v, want %v", captured[0].Config.HTTPOptions, timeout)
		}

		// Non-filtering inner model and nil/unresolvable CascadeLive pass inputs through unchanged.
		plainCascade, err := cascadelive.New(cascadelive.Config{
			Model:   &stubLLM{name: "gemini-2.5-flash", reply: "ok"},
			Ingress: ingress,
			Egress:  egress,
		})
		if err != nil {
			t.Fatalf("New(plain) error = %v", err)
		}
		var httpFilter model.RunHTTPOptionsFilter
		var labelsFilter model.RunLabelsFilter
		for _, candidate := range []*cascadelive.CascadeLive{plainCascade, nil, {}} {
			httpFilter = candidate
			labelsFilter = candidate
			inOpts := &genai.HTTPOptions{RetryOptions: &genai.HTTPRetryOptions{Attempts: &attempts}}
			if got := httpFilter.RunHTTPOptions(inOpts); got != inOpts {
				t.Errorf("RunHTTPOptions() = %+v, want %+v", got, inOpts)
			}
			inLabels := map[string]string{"env": "prod"}
			if got := labelsFilter.RunLabels(inLabels); !maps.Equal(got, inLabels) {
				t.Errorf("RunLabels() = %v, want %v", got, inLabels)
			}
		}
	})
}
