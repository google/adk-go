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

// Package errortype defines ADK-owned telemetry error classifications.
package errortype

// Code has only internal reporters so error.type stays low cardinality.
type Code string

// ToolError denotes an error due to a tool operation.
const ToolError Code = "TOOL_ERROR"

// Reporter supplies a stable classification for a tool or agent error.
type Reporter interface {
	error
	TelemetryErrorType() Code
}
