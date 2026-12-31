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

package functionaltest_test

import (
	"context"
	"errors"
	"io"
	"strings"
	"testing"

	"go.opentelemetry.io/otel/attribute"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/metric/metricdata"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/internal/telemetry/telemetryenv"
	"google.golang.org/adk/v2/internal/telemetry/toolscope"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/tool/skilltoolset"
	"google.golang.org/adk/v2/tool/skilltoolset/skill"
)

type spySkillSource struct {
	skill.Source
	loadFMErr         error
	loadInstrErr      error
	loadResErr        error
	loadFrontmatterCt int
}

func (s *spySkillSource) ListFrontmatters(ctx context.Context) ([]*skill.Frontmatter, error) {
	if s.Source == nil {
		return nil, nil
	}
	return s.Source.ListFrontmatters(ctx)
}

func (s *spySkillSource) LoadFrontmatter(ctx context.Context, name string) (*skill.Frontmatter, error) {
	s.loadFrontmatterCt++
	if s.loadFMErr != nil {
		return nil, s.loadFMErr
	}
	return s.Source.LoadFrontmatter(ctx, name)
}

func (s *spySkillSource) LoadInstructions(ctx context.Context, name string) (string, error) {
	if s.loadInstrErr != nil {
		return "", s.loadInstrErr
	}
	return s.Source.LoadInstructions(ctx, name)
}

func (s *spySkillSource) LoadResource(ctx context.Context, name, resourcePath string) (io.ReadCloser, error) {
	if s.loadResErr != nil {
		return nil, s.loadResErr
	}
	return s.Source.LoadResource(ctx, name, resourcePath)
}

func newWeatherSkillSource(t *testing.T) skill.Source {
	t.Helper()
	src, err := skill.NewInMemorySource(skill.InMemorySkill{
		Frontmatter:  &skill.Frontmatter{Name: "weather-report", Description: "Formats weather."},
		Instructions: "Do the thing.",
		Resources:    map[string][]byte{"references/units.md": []byte("Celsius")},
	})
	if err != nil {
		t.Fatal(err)
	}
	return src
}

func skillToolByName(t *testing.T, src skill.Source, name string) toolinternal.FunctionTool {
	t.Helper()
	ts, err := skilltoolset.New(t.Context(), skilltoolset.Config{Source: src})
	if err != nil {
		t.Fatalf("skilltoolset.New: %v", err)
	}
	tools, err := ts.Tools(nil)
	if err != nil {
		t.Fatalf("ts.Tools: %v", err)
	}
	for _, tl := range tools {
		if tl.Name() == name {
			return tl.(toolinternal.FunctionTool)
		}
	}
	t.Fatalf("tool %q not found in skilltoolset", name)
	return nil
}

func runSkillToolWithSpan(t *testing.T, ctx context.Context, fn toolinternal.FunctionTool, args map[string]any) (map[string]any, toolscope.Skill, error) {
	t.Helper()
	sctx, span := telemetry.StartExecuteToolSpan(ctx, telemetry.StartExecuteToolSpanParams{
		ToolName:  fn.Name(),
		Args:      args,
		AgentName: "specialist",
		Tool:      fn,
	})
	defer span.End()
	invCtx := icontext.NewInvocationContext(sctx, icontext.InvocationContextParams{})
	toolCtx := agent.NewToolContext(invCtx, "call-1", nil, nil)
	res, err := fn.Run(toolCtx, args)
	telemetry.TraceToolResult(span, telemetry.TraceToolResultParams{
		Description: fn.Description(),
		Error:       err,
	})
	return res, toolscope.FromContext(sctx).Skill(), err
}

func spanAttrsMap(sp tracetest.SpanStub) map[attribute.Key]string {
	m := make(map[attribute.Key]string, len(sp.Attributes))
	for _, kv := range sp.Attributes {
		m[kv.Key] = kv.Value.Emit()
	}
	return m
}

func executeToolDurationErrorType(t *testing.T, reader *sdkmetric.ManualReader) string {
	t.Helper()
	var rm metricdata.ResourceMetrics
	if err := reader.Collect(t.Context(), &rm); err != nil {
		t.Fatal(err)
	}
	for _, sm := range rm.ScopeMetrics {
		for _, m := range sm.Metrics {
			if m.Name == "gen_ai.execute_tool.duration" {
				dps := m.Data.(metricdata.Histogram[float64]).DataPoints
				if len(dps) != 1 {
					t.Fatalf("got %d execute_tool.duration points, want 1", len(dps))
				}
				v, ok := dps[0].Attributes.Value("error.type")
				if !ok {
					return ""
				}
				return v.AsString()
			}
		}
	}
	t.Fatal("gen_ai.execute_tool.duration not recorded")
	return ""
}

func TestSkillTools_TelemetryAndErrorTypes(t *testing.T) {
	t.Run("load_skill confirmed stamps span name and attributes", func(t *testing.T) {
		t.Setenv(telemetryenv.SchemaVersionOptIn, "otel_semconv_1_44")
		exporter := tracetest.NewInMemoryExporter()
		telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter)))

		tl := skillToolByName(t, newWeatherSkillSource(t), "load_skill")
		_, sk, err := runSkillToolWithSpan(t, t.Context(), tl, map[string]any{"name": "weather-report"})
		if err != nil {
			t.Fatalf("runSkillToolWithSpan failed: %v", err)
		}
		if !sk.Name.Confirmed() || sk.Name.Bounded() != "weather-report" {
			t.Errorf("load_skill scope not confirmed: %+v", sk)
		}

		spans := exporter.GetSpans()
		if len(spans) != 1 {
			t.Fatalf("got %d spans, want 1", len(spans))
		}
		if spans[0].Name != "execute_tool load_skill" {
			t.Errorf("span name = %q, want 'execute_tool load_skill'", spans[0].Name)
		}
		attrs := spanAttrsMap(spans[0])
		if attrs["gen_ai.skill.name"] != "weather-report" ||
			attrs["gen_ai.skill.description"] != "Formats weather." {
			t.Errorf("unexpected span attrs: %v", attrs)
		}
	})

	t.Run("load_skill failure in LoadInstructions leaves skill unconfirmed and maps error.type", func(t *testing.T) {
		t.Setenv(telemetryenv.SchemaVersionOptIn, "otel_semconv_1_44")
		exporter := tracetest.NewInMemoryExporter()
		telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter)))
		reader := sdkmetric.NewManualReader()
		telemetry.OverrideMeterForTesting(t, sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader)))

		src := &spySkillSource{Source: newWeatherSkillSource(t), loadInstrErr: skill.ErrResourceNotFound}
		tl := skillToolByName(t, src, "load_skill")
		_, sk, runErr := runSkillToolWithSpan(t, t.Context(), tl, map[string]any{"name": "weather-report"})
		if !errors.Is(runErr, skill.ErrResourceNotFound) {
			t.Fatalf("errors.Is(%v, ErrResourceNotFound) = false", runErr)
		}
		if sk.Name.Confirmed() {
			t.Errorf("failed LoadInstructions must leave skill unconfirmed")
		}

		attrs := spanAttrsMap(exporter.GetSpans()[0])
		if attrs["error.type"] != "RESOURCE_NOT_FOUND" {
			t.Errorf("error.type = %q, want RESOURCE_NOT_FOUND", attrs["error.type"])
		}
		if _, hasDesc := attrs["gen_ai.skill.description"]; hasDesc {
			t.Errorf("failed LoadInstructions must not confirm skill description")
		}
		if got := executeToolDurationErrorType(t, reader); got != "RESOURCE_NOT_FOUND" {
			t.Errorf("duration metric error.type = %q, want RESOURCE_NOT_FOUND", got)
		}
	})

	t.Run("load_skill sentinel and backend errors map to low-cardinality error.type and preserve errors.Is", func(t *testing.T) {
		tests := []struct {
			name     string
			err      error
			wantCode string
		}{
			{"not found", skill.ErrSkillNotFound, "SKILL_NOT_FOUND"},
			{"invalid name", skill.ErrInvalidSkillName, "INVALID_SKILL_NAME"},
			{"invalid frontmatter", skill.ErrInvalidFrontmatter, "INVALID_FRONTMATTER"},
			{"backend deadline exceeded", context.DeadlineExceeded, "REGISTRY_ERROR"},
			{"unmapped backend error", errors.New("backend unavailable"), "REGISTRY_ERROR"},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				t.Setenv(telemetryenv.SchemaVersionOptIn, "otel_semconv_1_44")
				exporter := tracetest.NewInMemoryExporter()
				telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter)))
				reader := sdkmetric.NewManualReader()
				telemetry.OverrideMeterForTesting(t, sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader)))

				src := &spySkillSource{loadFMErr: tc.err}
				tl := skillToolByName(t, src, "load_skill")
				_, _, runErr := runSkillToolWithSpan(t, t.Context(), tl, map[string]any{"name": "ghost"})
				if !errors.Is(runErr, tc.err) {
					t.Fatalf("errors.Is(%v, %v) = false, want true", runErr, tc.err)
				}

				sp := exporter.GetSpans()[0]
				if sp.Name != "execute_tool load_skill" {
					t.Errorf("span name = %q, want 'execute_tool load_skill'", sp.Name)
				}
				attrs := spanAttrsMap(sp)
				if attrs["error.type"] != tc.wantCode {
					t.Errorf("span error.type = %q, want %q", attrs["error.type"], tc.wantCode)
				}
				if attrs["gen_ai.skill.name"] != "ghost" {
					t.Errorf("span gen_ai.skill.name = %q, want ghost", attrs["gen_ai.skill.name"])
				}
				if got := executeToolDurationErrorType(t, reader); got != tc.wantCode {
					t.Errorf("duration metric error.type = %q, want %q", got, tc.wantCode)
				}
			})
		}
	})

	t.Run("empty arguments emit INVALID_ARGUMENTS without attaching skill telemetry", func(t *testing.T) {
		t.Setenv(telemetryenv.SchemaVersionOptIn, "otel_semconv_1_44")
		exporter := tracetest.NewInMemoryExporter()
		telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter)))

		src := &spySkillSource{}
		loadTl := skillToolByName(t, src, "load_skill")
		if _, _, err := runSkillToolWithSpan(t, t.Context(), loadTl, map[string]any{"name": ""}); err == nil {
			t.Fatal("expected error for empty skill name")
		}

		resTl := skillToolByName(t, src, "load_skill_resource")
		if _, _, err := runSkillToolWithSpan(t, t.Context(), resTl, map[string]any{"skill_name": "", "resource_path": "references/a.md"}); err == nil {
			t.Fatal("expected error for empty skill_name")
		}
		if _, _, err := runSkillToolWithSpan(t, t.Context(), resTl, map[string]any{"skill_name": "s", "resource_path": ""}); err == nil {
			t.Fatal("expected error for empty resource path")
		}

		spans := exporter.GetSpans()
		if spans[0].Name != "execute_tool load_skill" || spanAttrsMap(spans[0])["error.type"] != "INVALID_ARGUMENTS" {
			t.Errorf("unexpected load_skill empty-arg span: name=%q attrs=%v", spans[0].Name, spanAttrsMap(spans[0]))
		}
		if _, hasSkill := spanAttrsMap(spans[0])["gen_ai.skill.name"]; hasSkill {
			t.Errorf("empty-arg load_skill must not set gen_ai.skill.name")
		}
		if spans[1].Name != "execute_tool load_skill_resource" || spanAttrsMap(spans[1])["error.type"] != "INVALID_ARGUMENTS" {
			t.Errorf("unexpected load_skill_resource empty skill_name span: name=%q attrs=%v", spans[1].Name, spanAttrsMap(spans[1]))
		}
		if spans[2].Name != "execute_tool load_skill_resource" || spanAttrsMap(spans[2])["error.type"] != "INVALID_ARGUMENTS" {
			t.Errorf("unexpected load_skill_resource empty resource_path span: name=%q attrs=%v", spans[2].Name, spanAttrsMap(spans[2]))
		}
	})

	t.Run("load_skill_resource confirms on success and maps sentinel and backend errors without extra source reads", func(t *testing.T) {
		t.Setenv(telemetryenv.SchemaVersionOptIn, "otel_semconv_1_44")
		exporter := tracetest.NewInMemoryExporter()
		telemetry.OverrideTracerForTesting(t, sdktrace.NewTracerProvider(sdktrace.WithSyncer(exporter)))

		src := &spySkillSource{Source: newWeatherSkillSource(t)}
		resTl := skillToolByName(t, src, "load_skill_resource")

		res, sk, err := runSkillToolWithSpan(t, t.Context(), resTl, map[string]any{
			"skill_name":    "weather-report",
			"resource_path": "references/units.md",
		})
		if err != nil {
			t.Fatalf("LoadResource failed: %v", err)
		}
		if got, _ := res["content"].(string); !strings.Contains(got, "Celsius") {
			t.Errorf("content = %v, want Celsius", res["content"])
		}
		if !sk.Name.Confirmed() || !sk.ResourcePath.Confirmed() ||
			sk.Name.Bounded() != "weather-report" || sk.ResourcePath.Bounded() != "references/units.md" {
			t.Errorf("successful load_skill_resource should confirm skill and resource path, got %+v", sk)
		}
		sp := exporter.GetSpans()[0]
		if sp.Name != "execute_tool load_skill_resource" {
			t.Errorf("span name = %q, want 'execute_tool load_skill_resource'", sp.Name)
		}
		attrs := spanAttrsMap(sp)
		if attrs["gen_ai.skill.name"] != "weather-report" || attrs["gen_ai.skill.resource.name"] != "references/units.md" {
			t.Errorf("unexpected span attrs: %v", attrs)
		}
		if src.loadFrontmatterCt != 0 {
			t.Errorf("LoadFrontmatter calls = %d, want 0", src.loadFrontmatterCt)
		}

		for _, tc := range []struct {
			name     string
			path     string
			err      error
			wantCode string
		}{
			{"invalid resource path", "unknown/units.md", skill.ErrInvalidResourcePath, "INVALID_RESOURCE_PATH"},
			{"resource not found", "references/missing.md", skill.ErrResourceNotFound, "RESOURCE_NOT_FOUND"},
			{"skill not found", "references/units.md", skill.ErrSkillNotFound, "SKILL_NOT_FOUND"},
			{"backend error", "references/units.md", context.DeadlineExceeded, "REGISTRY_ERROR"},
		} {
			exporter.Reset()
			src.loadResErr = tc.err
			_, failSk, runErr := runSkillToolWithSpan(t, t.Context(), resTl, map[string]any{
				"skill_name":    "weather-report",
				"resource_path": tc.path,
			})
			if !errors.Is(runErr, tc.err) {
				t.Fatalf("%s: errors.Is(%v, %v) = false", tc.name, runErr, tc.err)
			}
			if failSk.Name.Confirmed() || failSk.ResourcePath.Confirmed() {
				t.Errorf("%s: failed load_skill_resource must stay unconfirmed, got %+v", tc.name, failSk)
			}
			sp := exporter.GetSpans()[0]
			if sp.Name != "execute_tool load_skill_resource" {
				t.Errorf("%s: span name = %q, want 'execute_tool load_skill_resource'", tc.name, sp.Name)
			}
			if got := spanAttrsMap(sp)["error.type"]; got != tc.wantCode {
				t.Errorf("%s: error.type = %q, want %q", tc.name, got, tc.wantCode)
			}
		}
		if src.loadFrontmatterCt != 0 {
			t.Errorf("LoadFrontmatter calls after error paths = %d, want 0", src.loadFrontmatterCt)
		}
	})
}
