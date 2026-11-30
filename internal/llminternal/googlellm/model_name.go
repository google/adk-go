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

package googlellm

import (
	"regexp"
	"strings"
)

// modelPathPatterns are the path forms that IsGeminiModelExact reduces to a
// model name, tried in order. Each pattern also accepts one trailing newline
// after the name.
var modelPathPatterns = []*regexp.Regexp{
	regexp.MustCompile(`^projects/[^/]+/locations/[^/]+/publishers/[^/]+/models/(.+)\n?$`),
	regexp.MustCompile(`^apigee/(?:[^/]+/)?(?:[^/]+/)?(.+)\n?$`),
}

// IsGeminiModelExact reports whether model names a Gemini model: the name
// extracted from model starts with "gemini-". Unlike IsGeminiModel it is
// case-sensitive and does not reduce a malformed "projects/" path, so
// "Gemini-2.5-flash", "projects/123/locations/us-central1/models/gemini-2.5-flash"
// and "apigee/a/b/c/gemini-2.5-flash" are not Gemini names, while "gemini-1.5-pro",
// "models/gemini-2.5-pro", a full Vertex path, "apigee/v1/gemini-2.5-flash",
// "gemini/gemini-2.5-flash" and "openrouter/google/gemini-2.5-pro:online" are.
// The empty string is not. It has no side effects and is safe for concurrent use.
func IsGeminiModelExact(model string) bool {
	return strings.HasPrefix(extractModelNameExact(model), "gemini-")
}

// extractModelNameExact returns the model name in model step by step: the
// first step that applies decides the result.
func extractModelNameExact(model string) string {
	for _, p := range modelPathPatterns {
		if m := p.FindStringSubmatch(model); m != nil {
			return m[1]
		}
	}
	if name, ok := strings.CutPrefix(model, "models/"); ok {
		return name
	}
	// A "projects/" path that is not a full Vertex AI path stays as it is, so
	// the provider-prefix step cannot read its last segment as a Gemini name.
	if strings.HasPrefix(model, "projects/") {
		return model
	}
	// A provider prefix ("gemini/gemini-2.5-flash") is dropped only when the
	// last segment is a Gemini name.
	if i := strings.LastIndex(model, "/"); i >= 0 && strings.HasPrefix(model[i+1:], "gemini-") {
		return model[i+1:]
	}
	return model
}
