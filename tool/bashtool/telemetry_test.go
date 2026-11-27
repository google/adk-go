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

package bashtool_test

import (
	"sync"
	"testing"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/codes"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/bashtool"
)

var (
	telemetryTracerOnce sync.Once
	telemetryExporter   *tracetest.InMemoryExporter
)

// setupTelemetryTracer installs an in-memory span exporter as the global
// tracer provider, as internal/llminternal's setupTestTracer does.
func setupTelemetryTracer(t *testing.T) *tracetest.InMemoryExporter {
	t.Helper()
	telemetryTracerOnce.Do(func() {
		// internal/telemetry reads the global tracer provider once, and only
		// the first otel.SetTracerProvider call reaches tracers obtained
		// before it, so the provider is installed once per test binary.
		telemetryExporter = tracetest.NewInMemoryExporter()
		otel.SetTracerProvider(sdktrace.NewTracerProvider(sdktrace.WithSyncer(telemetryExporter)))
	})
	telemetryExporter.Reset()
	t.Cleanup(telemetryExporter.Reset)
	return telemetryExporter
}

func TestTelemetrySpanMarksError(t *testing.T) {
	exporter := setupTelemetryTracer(t)
	bash := mustNew(t, bashtool.Config{AllowedCommandPrefixes: []string{"ls"}})
	llm := &testutil.MockModel{Responses: []*genai.Content{
		{Role: genai.RoleModel, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
			ID: "call-blocked", Name: "execute_bash", Args: map[string]any{"command": "rm -rf /"},
		}}}},
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	a, err := llmagent.New(llmagent.Config{Name: "agent", Model: llm, Tools: []tool.Tool{bash}})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: a, SessionService: session.InMemoryService(), AutoCreateSession: true})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	for _, err := range r.Run(t.Context(), "user", "s", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
	}

	var found bool
	for _, span := range exporter.GetSpans() {
		if span.Name != "execute_tool execute_bash" {
			continue
		}
		found = true
		if span.Status.Code != codes.Error {
			t.Errorf("span %q status = %v, want %v", span.Name, span.Status.Code, codes.Error)
		}
	}
	if !found {
		t.Errorf("no span named %q among %d spans", "execute_tool execute_bash", len(exporter.GetSpans()))
	}
}
