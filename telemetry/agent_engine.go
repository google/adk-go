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

package telemetry

import (
	"context"
	"os"
	"strings"

	sdkmetric "go.opentelemetry.io/otel/sdk/metric"

	"google.golang.org/adk/v2/telemetry/internal/requestdriven"
)

const envAgentEngineID = "GOOGLE_CLOUD_AGENT_ENGINE_ID"

func isAgentEngine() bool {
	return strings.TrimSpace(os.Getenv(envAgentEngineID)) != ""
}

// setupAgentEngineMetrics installs a request-driven metric reader on cfg and
// attaches its generate_content span processor when ADK builds the TracerProvider.
func setupAgentEngineMetrics(ctx context.Context, cfg *config, exporter sdkmetric.Exporter) {
	reader := requestdriven.NewMetricReader(ctx, exporter, gcpMetricExportInterval)
	cfg.requestMetrics = reader
	cfg.metricReaders = append(cfg.metricReaders, reader)
	// A span processor cannot be attached to a caller-supplied TracerProvider.
	if cfg.tracerProvider == nil {
		cfg.spanProcessors = append(cfg.spanProcessors, reader.SpanProcessor())
	}
}
