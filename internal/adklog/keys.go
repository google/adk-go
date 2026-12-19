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

package adklog

import (
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
)

// Attribute keys for facts that ADK's spans also record. They come from the
// semconv package the span code in internal/telemetry imports, so a query can
// match logs and spans on the same key, and a semconv bump moves both. Both
// telemetry schemas ADK can emit (semconv 1.36 and 1.44) define these keys.
//
// Keys with no span counterpart, such as "author" and "event_id", and "error"
// itself stay plain snake_case literals at the call site. On spans, error.type
// is a category, not the error, so it does not replace "error".
const (
	// AgentNameKey is the name of the agent the record is about.
	AgentNameKey = string(semconv.GenAIAgentNameKey)
	// RequestModelKey is the model name ADK requested.
	RequestModelKey = string(semconv.GenAIRequestModelKey)
	// ToolNameKey is the name of the tool the record is about.
	ToolNameKey = string(semconv.GenAIToolNameKey)
	// ToolCallIDKey is the ID of the function call the record is about.
	ToolCallIDKey = string(semconv.GenAIToolCallIDKey)
)
