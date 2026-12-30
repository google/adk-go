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

// Package main shows how skill loads and resource reads appear in local telemetry.
package main

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"log"
	"os"
	"slices"
	"strings"

	"go.opentelemetry.io/otel/attribute"
	sdklog "go.opentelemetry.io/otel/sdk/log"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/metric/metricdata"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/cmd/launcher/full"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/telemetry"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/skilltoolset"
	"google.golang.org/adk/v2/tool/skilltoolset/skill"
)

func main() {
	log.SetFlags(0)
	ctx := context.Background()
	if err := os.Unsetenv("OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"); err != nil {
		log.Fatal("Could not disable message capture")
	}
	skills, err := skilltoolset.New(ctx, skilltoolset.Config{
		Source: skill.NewFileSystemSource(os.DirFS("../../skills/skills")),
	})
	if err != nil {
		log.Fatal("Could not create the skill toolset")
	}
	root, err := llmagent.New(llmagent.Config{
		Name:     "weather_agent",
		Model:    scriptedModel{},
		Toolsets: []tool.Toolset{skills},
	})
	if err != nil {
		log.Fatal("Could not create the weather agent")
	}

	// Supply all three providers so inherited OTLP endpoints cannot enable export.
	spans := tracetest.NewSpanRecorder()
	reader := &consoleReader{ManualReader: sdkmetric.NewManualReader(), spans: spans}
	config := &launcher.Config{
		AgentLoader: agent.NewSingleLoader(root),
		TelemetryOptions: []telemetry.Option{
			telemetry.WithTracerProvider(sdktrace.NewTracerProvider(
				sdktrace.WithSampler(sdktrace.AlwaysSample()), sdktrace.WithSpanProcessor(spans))),
			telemetry.WithMeterProvider(sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))),
			telemetry.WithLoggerProvider(sdklog.NewLoggerProvider()),
		},
	}
	// Keep this console local even if the caller passes cloud export flags.
	if err := full.NewLauncher().Execute(ctx, config, []string{"console"}); err != nil {
		log.Fatalf("Console failed (%T)", err)
	}
}

// Only the model is scripted. ADK dispatches each call and returns the tool result.
type scriptedModel struct{}

func (scriptedModel) Name() string { return "scripted" }

func (scriptedModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (scriptedModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		// ADK filters empty parts, so a blank first line leaves no history.
		part := &genai.Part{}
		if n := len(req.Contents); n > 0 {
			part = req.Contents[n-1].Parts[0]
		}
		var reply *genai.Content
		switch part.Text {
		case "load":
			reply = genai.NewContentFromFunctionCall("load_skill", map[string]any{"name": "weather"}, genai.RoleModel)
		case "missing-skill":
			reply = genai.NewContentFromFunctionCall("load_skill", map[string]any{"name": "weathr"}, genai.RoleModel)
		case "reference", "missing-reference":
			path := "references/weather_us.json"
			if part.Text == "missing-reference" {
				path = "references/missing.json"
			}
			reply = genai.NewContentFromFunctionCall("load_skill_resource", map[string]any{
				"skill_name": "weather", "resource_path": path,
			}, genai.RoleModel)
		default:
			text := "Try load, missing-skill, reference or missing-reference."
			if part.FunctionResponse != nil {
				text = "Turn complete."
			}
			reply = genai.NewContentFromText(text, genai.RoleModel)
		}
		yield(&model.LLMResponse{Content: reply}, nil)
	}
}

type consoleReader struct {
	*sdkmetric.ManualReader
	spans *tracetest.SpanRecorder
}

// The launcher shuts down the reader before Execute returns. Collect here so
// the last turn's agent and workflow measurements are both available.
func (r *consoleReader) Shutdown(ctx context.Context) error {
	var rm metricdata.ResourceMetrics
	err := r.Collect(ctx, &rm)
	for _, span := range r.spans.Ended() {
		if strings.HasPrefix(span.Name(), "execute_tool ") {
			attrs := attribute.NewSet(span.Attributes()...)
			fmt.Printf("%s status=%s%s\n", span.Name(), span.Status().Code,
				labels(attrs, "gen_ai.skill.name", "gen_ai.skill.description", "gen_ai.skill.resource.name", "error.type"))
		}
	}
	var lines []string
	for _, scope := range rm.ScopeMetrics {
		for _, m := range scope.Metrics {
			switch m.Name {
			case "gen_ai.execute_tool.duration":
				for _, p := range m.Data.(metricdata.Histogram[float64]).DataPoints {
					lines = append(lines, fmt.Sprintf("%s count=%d%s", m.Name, p.Count, labels(p.Attributes, "gen_ai.tool.name", "error.type")))
				}
			case "adk.experimental.skill.loads":
				for _, p := range m.Data.(metricdata.Sum[int64]).DataPoints {
					lines = append(lines, fmt.Sprintf("%s total=%d%s", m.Name, p.Value, labels(p.Attributes, "gen_ai.skill.name", "error.type")))
				}
			case "gen_ai.invoke_agent.tool_calls", "adk.experimental.invoke_agent.skill.loads", "adk.experimental.invoke_workflow.skill.loads":
				for _, p := range m.Data.(metricdata.Histogram[int64]).DataPoints {
					lines = append(lines, fmt.Sprintf("%s sum=%d", m.Name, p.Sum))
				}
			}
		}
	}
	slices.Sort(lines)
	for _, line := range lines {
		fmt.Println(line)
	}
	return errors.Join(err, r.ManualReader.Shutdown(ctx))
}

// Show only the fields needed to diagnose these fixed, synthetic calls.
func labels(attrs attribute.Set, keys ...attribute.Key) string {
	var s strings.Builder
	for _, key := range keys {
		if v, ok := attrs.Value(key); ok {
			fmt.Fprintf(&s, " %s=%q", key, v.AsString())
		}
	}
	return s.String()
}
