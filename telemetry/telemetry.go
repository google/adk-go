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

// Package telemetry contains OpenTelemetry related functionality for ADK.
//
// # Telemetry format
//
// ADK follows the experimental OpenTelemetry GenAI semantic conventions, as of
// semantic conventions v1.44.0. Message content is recorded only when
// OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT is SPAN_ONLY, EVENT_ONLY or
// SPAN_AND_EVENT ("true" or "1" mean EVENT_ONLY).
//
// ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN=otel_semconv_1_36 (or 1) restores the
// format of earlier releases, until at least March 31, 2027.
// otel_semconv_1_44 (or 2) names the default. Values are case-insensitive.
//
// Experimental per-agent, per-workflow, and skill metrics (adk.experimental.*)
// are off by default. Set ADK_EXPERIMENTAL_TELEMETRY=true (or 1) to enable
// all of them, or ADK_EXPERIMENTAL_TELEMETRY_FEATURES to a comma-separated
// list of feature names (token_usage, workflow, compaction, skills).
// Per-workflow token rollups require workflow and token_usage, skill rollups
// require workflow and skills, and compaction rollups require workflow and
// compaction (and are only emitted under otel_semconv_1_44).
package telemetry

import (
	"context"
	"errors"
	"net/http"

	"go.opentelemetry.io/otel"
	sdklog "go.opentelemetry.io/otel/sdk/log"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"

	"google.golang.org/adk/v2/telemetry/internal/requestdriven"
)

// Providers wraps all telemetry providers and provides [Shutdown] function.
type Providers struct {
	// TracerProvider is the configured TracerProvider or nil.
	TracerProvider *sdktrace.TracerProvider
	// LoggerProvider is the configured LoggerProvider or nil.
	LoggerProvider *sdklog.LoggerProvider
	// MeterProvider is the configured MeterProvider or nil.
	MeterProvider *sdkmetric.MeterProvider

	requestMetrics *requestdriven.MetricReader
}

// Shutdown shuts down underlying OTel providers.
func (t *Providers) Shutdown(ctx context.Context) error {
	var err error
	if t.TracerProvider != nil {
		if tpErr := t.TracerProvider.Shutdown(ctx); tpErr != nil {
			err = errors.Join(err, tpErr)
		}
	}
	if t.LoggerProvider != nil {
		if lpErr := t.LoggerProvider.Shutdown(ctx); lpErr != nil {
			err = errors.Join(err, lpErr)
		}
	}
	if t.MeterProvider != nil {
		// The tracer and logger providers return nil on a repeated Shutdown;
		// the meter provider returns the bare ErrReaderShutdown. Not errors.Is:
		// on the first Shutdown a reader's own error can come joined with it.
		if mpErr := t.MeterProvider.Shutdown(ctx); mpErr != nil && mpErr != sdkmetric.ErrReaderShutdown {
			err = errors.Join(err, mpErr)
		}
	}
	return err
}

// SetGlobalOtelProviders registers the configured providers as the global OTel providers.
func (t *Providers) SetGlobalOtelProviders() {
	if t.TracerProvider != nil {
		otel.SetTracerProvider(t.TracerProvider)
	}
	if t.LoggerProvider != nil {
		otel.SetLoggerProvider(t.LoggerProvider)
	}
	if t.MeterProvider != nil {
		otel.SetMeterProvider(t.MeterProvider)
	}
}

// HTTPMiddleware returns HTTP middleware that drives request-scoped metric
// collection on Vertex AI Agent Engine (when [WithOtelToCloud] is enabled,
// GOOGLE_CLOUD_AGENT_ENGINE_ID is set, and [WithMeterProvider] is not set).
// Otherwise it returns next unchanged.
//
// ADK's web launcher installs this middleware automatically; callers running
// their own http.Server should wrap their handler with it (install it outermost
// or ensure outer ResponseWriter wrappers implement Unwrap so write deadlines
// and flushing reach the underlying response). When the request-driven reader
// is active, processes that never invoke HTTPMiddleware export GCP metrics
// only on explicit [sdkmetric.MeterProvider.ForceFlush].
func (t *Providers) HTTPMiddleware(next http.Handler) http.Handler {
	if t == nil || t.requestMetrics == nil {
		return next
	}
	return t.requestMetrics.HTTPMiddleware(next)
}

// New initializes telemetry providers: TraceProvider, LogProvider, and MeterProvider.
// Options can be used to customize the defaults, e.g. use custom credentials, add SpanProcessors, or use preconfigured TraceProvider.
// Telemetry providers have to be registered in the global OTel providers either manually or via [Providers.SetGlobalOtelProviders].
// If your library doesn't use the global providers, you can use the providers directly and pass them to the instrumented libraries.
//
// # Usage
//
//	 import (
//		"context"
//		"log"
//		"time"
//
//		"go.opentelemetry.io/otel/sdk/resource"
//		semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
//		"google.golang.org/adk/v2/telemetry"
//	 )
//
//	 func main() {
//			ctx := context.Background()
//			res, err := resource.New(ctx,
//				resource.WithAttributes(
//					semconv.ServiceNameKey.String("my-service"),
//					semconv.ServiceVersionKey.String("1.0.0"),
//				),
//			)
//			if err != nil {
//				log.Fatalf("failed to create resource: %v", err)
//			}
//
//			telemetryProviders, err := telemetry.New(ctx,
//				telemetry.WithOtelToCloud(true),
//				telemetry.WithResource(res),
//			)
//			if err != nil {
//				log.Fatal(err)
//			}
//			defer func() {
//				shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
//				defer cancel()
//				if err := telemetryProviders.Shutdown(shutdownCtx); err != nil {
//					log.Printf("telemetry shutdown failed: %v", err)
//				}
//			}()
//			telemetryProviders.SetGlobalOtelProviders()
//
//			tp := telemetryProviders.TracerProvider
//			instrumentedlib.SetTracerProvider(tp) // Set TracerProvider manually if your lib doesn't use the global provider.
//
//			// app code
//		}
//
// The caller must call [Providers.Shutdown] method to gracefully shut down the underlying telemetry and release resources.
func New(ctx context.Context, opts ...Option) (*Providers, error) {
	cfg, err := configure(ctx, opts...)
	if err != nil {
		return nil, err
	}
	return newInternal(cfg)
}
