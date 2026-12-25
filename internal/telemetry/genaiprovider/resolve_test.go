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

package genaiprovider_test

import (
	"context"
	"fmt"
	"iter"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/telemetry/genaiprovider"
	"google.golang.org/adk/v2/model"
)

// fakeModel is a model.LLM known only by its name.
type fakeModel struct{ name string }

func (m fakeModel) Name() string                   { return m.name }
func (fakeModel) Capabilities() model.Capabilities { return model.Capabilities{} }
func (fakeModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(func(*model.LLMResponse, error) bool) {}
}

// reportingModel is a model that reports its own provider.
type reportingModel struct {
	fakeModel
	provider genaiprovider.Name
}

func (m reportingModel) GenAIProvider() genaiprovider.Name { return m.provider }

func TestResolve(t *testing.T) {
	for _, tc := range []struct {
		model   string
		backend genai.Backend
		want    string
	}{
		{"claude-sonnet-4-5", genai.BackendVertexAI, "anthropic"},
		{"claude-3-5-haiku-latest", genai.BackendUnspecified, "anthropic"},
		{"Claude-3-Opus", genai.BackendUnspecified, "anthropic"},
		{"anthropic/claude-sonnet-4-5", genai.BackendUnspecified, "anthropic"},
		{"projects/p/locations/l/publishers/anthropic/models/claude-sonnet-4-5", genai.BackendVertexAI, "anthropic"},
		{"openai/gpt-4o", genai.BackendUnspecified, "openai"},
		{"vertex_ai/llama-3", genai.BackendUnspecified, "gcp.vertex_ai"},
		{"gemini/gemma-3-27b-it", genai.BackendUnspecified, "gcp.gemini"},
		{"OpenAI/gpt-4o", genai.BackendUnspecified, "openai"},
		{"projects/p/locations/l/publishers/meta/models/llama-3", genai.BackendVertexAI, "gcp.vertex_ai"},
		{"projects/p/locations/l/endpoints/123456", genai.BackendVertexAI, "gcp.vertex_ai"},
		{"tunedModels/my-tuned-model", genai.BackendGeminiAPI, "gcp.gemini"},
		{"gemini-2.0-flash", genai.BackendVertexAI, "gcp.vertex_ai"},
		{"gemini/gemini-2.0-flash", genai.BackendGeminiAPI, "gcp.gemini"},
		{"models/gemini-2.0-flash", genai.BackendGeminiAPI, "gcp.gemini"},
		{"gemini-2.0-flash/001", genai.BackendVertexAI, "gcp.vertex_ai"},
		{"models/claude-3-haiku", genai.BackendGeminiAPI, "anthropic"},
		{"apigee/openai/gpt-4o", genai.BackendUnspecified, "openai"},
		{"apigee/vertex_ai/gemini-2.5-flash", genai.BackendUnspecified, "gcp.vertex_ai"},
		{"apigee/vertex_ai/gemini-2.5-flash", genai.BackendGeminiAPI, "gcp.vertex_ai"},
		{"apigee/gemini/gemini-2.5-flash", genai.BackendUnspecified, "gcp.gemini"},
		{"apigee/vertex_ai/v1beta/gemini-2.5-flash", genai.BackendUnspecified, "gcp.vertex_ai"},
		{"apigee/vertex_ai/claude-sonnet-4-5", genai.BackendUnspecified, "anthropic"},
		{"apigee/v1/gemini-2.5-flash", genai.BackendVertexAI, "gcp.vertex_ai"},
		{"gemini-2.0-flash", genai.BackendEnterprise, "gcp.vertex_ai"},
		{"gemini-2.0-flash", genai.Backend(99), "unknown"},
		{"some-model", genai.BackendVertexAI, "gcp.vertex_ai"},
		{"/foo", genai.BackendVertexAI, "gcp.vertex_ai"},
		{"gemini-2.0-flash", genai.BackendUnspecified, "unknown"},
		{"some-model", genai.BackendUnspecified, "unknown"},
		{"", genai.BackendUnspecified, "unknown"},
		{"apigee/gemini-2.5-flash", genai.BackendUnspecified, "unknown"},
		{"apigee/v1/gemini-2.5-flash", genai.BackendUnspecified, "unknown"},
		{"apigee/openai", genai.BackendUnspecified, "unknown"},
	} {
		t.Run(fmt.Sprintf("%s/%d", tc.model, tc.backend), func(t *testing.T) {
			if got := genaiprovider.Resolve(fakeModel{tc.model}, tc.backend); got != tc.want {
				t.Errorf("Resolve(%q, %v) = %q, want %q", tc.model, tc.backend, got, tc.want)
			}
		})
	}
}

// A model that reports its provider wins over its name and the backend.
func TestResolve_Reporter(t *testing.T) {
	for _, tc := range []struct {
		model   string
		backend genai.Backend
	}{
		{"claude-sonnet-4-5", genai.BackendUnspecified},
		{"gemini-2.0-flash", genai.BackendGeminiAPI},
		{"apigee/openai/gpt-4o", genai.BackendUnspecified},
	} {
		m := reportingModel{fakeModel: fakeModel{tc.model}, provider: "gcp.vertex_ai"}
		if got := genaiprovider.Resolve(m, tc.backend); got != "gcp.vertex_ai" {
			t.Errorf("Resolve(%q reporting gcp.vertex_ai, %v) = %q, want gcp.vertex_ai", tc.model, tc.backend, got)
		}
	}
}

// fnWrapper is a non-comparable value-receiver model.LLM wrapper: comparing
// two values panics, so cycle protection cannot use == or a map.
type fnWrapper struct {
	fakeModel
	unwrap func() model.LLM
}

func (w fnWrapper) Unwrap() model.LLM { return w.unwrap() }

func wrapChain(leaf model.LLM, depth int) model.LLM {
	m := leaf
	for i := range depth {
		inner := m
		m = fnWrapper{
			fakeModel: fakeModel{fmt.Sprintf("w%d", depth-i)},
			unwrap:    func() model.LLM { return inner },
		}
	}
	return m
}

func TestInnermost(t *testing.T) {
	if got := genaiprovider.Innermost(nil); got != nil {
		t.Fatalf("Innermost(nil) = %v, want nil", got)
	}

	var self fnWrapper
	self = fnWrapper{fakeModel: fakeModel{"self"}, unwrap: func() model.LLM { return self }}

	var cycleA, cycleB fnWrapper
	cycleA = fnWrapper{fakeModel: fakeModel{"a"}, unwrap: func() model.LLM { return cycleB }}
	cycleB = fnWrapper{fakeModel: fakeModel{"b"}, unwrap: func() model.LLM { return cycleA }}

	for _, tc := range []struct {
		name string
		m    model.LLM
		want string
	}{
		{"plain", fakeModel{"leaf"}, "leaf"},
		{"nil inner", fnWrapper{fakeModel: fakeModel{"outer"}, unwrap: func() model.LLM { return nil }}, "outer"},
		{"at depth cap", wrapChain(fakeModel{"leaf"}, 64), "leaf"},
		{"past depth cap", wrapChain(fakeModel{"leaf"}, 65), "w65"},
		{"self cycle", self, "self"},
		{"two-hop cycle", cycleA, "a"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := genaiprovider.Innermost(tc.m)
			if got == nil || got.Name() != tc.want {
				t.Errorf("Innermost(%s) = %v, want %q", tc.name, got, tc.want)
			}
		})
	}
}
