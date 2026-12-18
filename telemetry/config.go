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
	sdklog "go.opentelemetry.io/otel/sdk/log"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/resource"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"golang.org/x/oauth2/google"

	"google.golang.org/adk/v2/telemetry/internal/requestdriven"
)

type config struct {
	// Enables/disables telemetry export to GCP.
	oTelToCloud bool

	// gcpResourceProject is used as the gcp.project.id resource attribute.
	// If it's empty, the project will be read from ADC or GOOGLE_CLOUD_PROJECT env variable.
	gcpResourceProject string

	// gcpQuotaProject is used as the quota project for the telemetry export.
	// If it's empty, the project will be read from ADC or GOOGLE_CLOUD_PROJECT env variable.
	gcpQuotaProject string

	// googleCredentials override the application default credentials.
	googleCredentials *google.Credentials

	// resource customizes the OTel resource. It will be merged with default detectors.
	resource *resource.Resource

	// spanProcessors registers additional span processors, e.g. for custom span exporters.
	spanProcessors []sdktrace.SpanProcessor

	// logProcessors registers additional log processors, e.g. for custom log exporters.
	logProcessors []sdklog.Processor

	// metricReaders registers additional metric readers, e.g. for custom metric exporters.
	metricReaders []sdkmetric.Reader

	// tracerProvider overrides the default TracerProvider.
	tracerProvider *sdktrace.TracerProvider

	// loggerProvider overrides the default LoggerProvider.
	loggerProvider *sdklog.LoggerProvider

	// meterProvider overrides the default MeterProvider.
	meterProvider *sdkmetric.MeterProvider

	// requestMetrics is set when export runs through the request-driven reader.
	requestMetrics *requestdriven.MetricReader
}

// Option configures adk telemetry.
type Option interface {
	apply(*config) error
}

type optionFunc func(*config) error

func (fn optionFunc) apply(cfg *config) error {
	return fn(cfg)
}

// WithOtelToCloud enables/disables exporting telemetry to GCP.
// On Vertex AI Agent Engine (when GOOGLE_CLOUD_AGENT_ENGINE_ID is set and
// [WithMeterProvider] is not set), GCP metrics export on the HTTP request
// lifecycle; callers serving with their own http.Server instead of ADK's web
// launcher should wrap their handler with [Providers.HTTPMiddleware]. Processes
// that never serve through [Providers.HTTPMiddleware] (such as the console
// launcher) do not export GCP metrics in this configuration unless
// [sdkmetric.MeterProvider.ForceFlush] is called explicitly.
func WithOtelToCloud(value bool) Option {
	return optionFunc(func(cfg *config) error {
		cfg.oTelToCloud = value
		return nil
	})
}

// WithGcpResourceProject sets the gcp.project.id resource attribute.
func WithGcpResourceProject(project string) Option {
	return optionFunc(func(cfg *config) error {
		cfg.gcpResourceProject = project
		return nil
	})
}

// WithGcpQuotaProject sets the quota project for the telemetry export.
func WithGcpQuotaProject(projectID string) Option {
	return optionFunc(func(cfg *config) error {
		cfg.gcpQuotaProject = projectID
		return nil
	})
}

// WithResource configures the OTel resource.
func WithResource(r *resource.Resource) Option {
	return optionFunc(func(cfg *config) error {
		cfg.resource = r
		return nil
	})
}

// WithGoogleCredentials overrides the application default credentials.
func WithGoogleCredentials(c *google.Credentials) Option {
	return optionFunc(func(cfg *config) error {
		cfg.googleCredentials = c
		return nil
	})
}

// WithSpanProcessors registers additional span processors.
func WithSpanProcessors(p ...sdktrace.SpanProcessor) Option {
	return optionFunc(func(cfg *config) error {
		cfg.spanProcessors = append(cfg.spanProcessors, p...)
		return nil
	})
}

// WithLogRecordProcessors registers additional log processors.
func WithLogRecordProcessors(p ...sdklog.Processor) Option {
	return optionFunc(func(cfg *config) error {
		cfg.logProcessors = append(cfg.logProcessors, p...)
		return nil
	})
}

// WithMetricReaders registers additional metric readers.
func WithMetricReaders(r ...sdkmetric.Reader) Option {
	return optionFunc(func(cfg *config) error {
		cfg.metricReaders = append(cfg.metricReaders, r...)
		return nil
	})
}

// WithTracerProvider overrides the default TracerProvider with preconfigured instance.
func WithTracerProvider(tp *sdktrace.TracerProvider) Option {
	return optionFunc(func(cfg *config) error {
		cfg.tracerProvider = tp
		return nil
	})
}

// WithLoggerProvider overrides the default LoggerProvider with preconfigured instance.
func WithLoggerProvider(lp *sdklog.LoggerProvider) Option {
	return optionFunc(func(cfg *config) error {
		cfg.loggerProvider = lp
		return nil
	})
}

// WithMeterProvider overrides the default MeterProvider with preconfigured instance.
func WithMeterProvider(mp *sdkmetric.MeterProvider) Option {
	return optionFunc(func(cfg *config) error {
		cfg.meterProvider = mp
		return nil
	})
}
