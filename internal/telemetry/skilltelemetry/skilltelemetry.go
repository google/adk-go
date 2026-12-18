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

// Package skilltelemetry builds OpenTelemetry span attributes for SkillToolset
// operations.
package skilltelemetry

import (
	"go.opentelemetry.io/otel/attribute"

	"google.golang.org/adk/v2/internal/telemetry/toolscope"
)

var (
	genAISkillName         = attribute.Key("gen_ai.skill.name")
	genAISkillDescription  = attribute.Key("gen_ai.skill.description")
	genAISkillResourceName = attribute.Key("gen_ai.skill.resource.name")
)

// SpanAttributes returns the OpenTelemetry skill attributes for sk, or nil
// when sk carries no skill operation. Span names are left unchanged (execute_tool
// <tool>) to avoid a breaking telemetry change ahead of a batched schema bump.
func SpanAttributes(sk toolscope.Skill) []attribute.KeyValue {
	if sk.Kind == toolscope.SkillKindNone {
		return nil
	}
	attrs := make([]attribute.KeyValue, 0, 3)
	attrs = append(attrs, genAISkillName.String(sk.Name.Raw()))
	if sk.Kind == toolscope.SkillKindResourceLoad {
		attrs = append(attrs, genAISkillResourceName.String(sk.ResourcePath.Raw()))
	}
	if sk.Description != "" {
		attrs = append(attrs, genAISkillDescription.String(sk.Description))
	}
	return attrs
}
