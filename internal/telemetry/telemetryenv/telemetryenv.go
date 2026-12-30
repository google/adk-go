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

// Package telemetryenv defines environment variable names that configure ADK
// telemetry.
package telemetryenv

const (
	// CaptureMessageContent controls whether message content is recorded on
	// telemetry spans and log events.
	CaptureMessageContent = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"
	// SchemaVersionOptIn selects the OpenTelemetry GenAI semantic conventions
	// schema version.
	SchemaVersionOptIn = "ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN"
	// ExperimentalTelemetry enables all experimental telemetry features when set
	// to "true" or "1".
	ExperimentalTelemetry = "ADK_EXPERIMENTAL_TELEMETRY"
	// ExperimentalTelemetryFeatures is a comma-separated list of named
	// experimental telemetry features to enable.
	ExperimentalTelemetryFeatures = "ADK_EXPERIMENTAL_TELEMETRY_FEATURES"
	// TracingDisabled accepts true or 1.
	TracingDisabled = "ADK_TRACING_DISABLED"
)
