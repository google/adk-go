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
	"fmt"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"

	"google.golang.org/adk/v2/internal/telemetry/toolscope"
)

var (
	genAISkillName         = attribute.Key("gen_ai.skill.name")
	genAISkillDescription  = attribute.Key("gen_ai.skill.description")
	genAISkillResourceName = attribute.Key("gen_ai.skill.resource.name")
)

func applySkillSpanTelemetry(span trace.Span, toolName string, sk toolscope.Skill) {
	if sk.Kind == toolscope.SkillKindNone || !span.IsRecording() {
		return
	}
	isResource := sk.Kind == toolscope.SkillKindResourceLoad
	if !useLegacySchema() {
		if isResource {
			span.SetName(fmt.Sprintf("%s %s %s %s", executeToolName, toolName, sk.Name, sk.ResourcePath))
		} else {
			span.SetName(fmt.Sprintf("%s %s %s", executeToolName, toolName, sk.Name))
		}
	}
	attrs := make([]attribute.KeyValue, 0, 3)
	attrs = append(attrs, genAISkillName.String(sk.Name))
	if isResource {
		attrs = append(attrs, genAISkillResourceName.String(sk.ResourcePath))
	}
	if sk.Description != "" {
		attrs = append(attrs, genAISkillDescription.String(sk.Description))
	}
	span.SetAttributes(attrs...)
}
