// Copyright 2025 Google LLC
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
	"strconv"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
)

var (
	geminiModelVersionRegex = regexp.MustCompile(`^gemini-(\d+(\.\d+)?)`)

	// adk-python parses the component before the first hyphen as a PEP 440
	// version. Only the release's major number determines mixed-tool support.
	mixedToolVersionRegex = regexp.MustCompile(`^gemini-v?(?:\d+!)?(\d+)(?:\.\d+)*` +
		`(?:[._]?(?:alpha|beta|preview|pre|rc|a|b|c)[._]?\d*)?` +
		`(?:[._]?(?:post|rev|r)[._]?\d*)?(?:[._]?dev[._]?\d*)?` +
		`(?:\+[a-z0-9]+(?:[._][a-z0-9]+)*)?(?:-|$)`)

	// unnumberedGeminiRegex matches a Gemini model name with a word rather than
	// a version number after "gemini-", such as gemini-flash-latest.
	unnumberedGeminiRegex = regexp.MustCompile(`^gemini-[a-z]`)

	// preGemini3UnnumberedRegex matches the Gemini model names with no version
	// number whose models predate Gemini 3.
	preGemini3UnnumberedRegex = regexp.MustCompile(`^gemini-(?:(?:pro|ultra)(?:-vision)?|exp-\d+|live-2\.5-.+|robotics-er-1\.5-.+)$`)
)

// GetGoogleLLMVariant returns the Google LLM variant used (GeminiAPI or VertexAI).
func GetGoogleLLMVariant(llm model.LLM) genai.Backend {
	i, ok := llm.(GoogleLLM)
	if !ok {
		return genai.BackendUnspecified
	}
	return i.GetGoogleLLMVariant()
}

// GoogleLLM is an interface which allows to distinguish between Vertex AI and Gemini API models.
type GoogleLLM interface {
	GetGoogleLLMVariant() genai.Backend
}

// IsGeminiModel returns true if the model is a Gemini model.
func IsGeminiModel(model string) bool {
	return strings.HasPrefix(extractModelName(model), "gemini-")
}

// IsGemini1Model reports whether the model string names a Gemini 1.x model.
func IsGemini1Model(model string) bool {
	version, ok := extractGeminiVersion(model)
	return ok && version < 2
}

func extractGeminiVersion(model string) (float64, bool) {
	model = extractModelName(model)
	// extract the model version from model name - e.g. turn gemini-2.5-flash or gemini-2.5-flash-lite into 2.5
	matches := geminiModelVersionRegex.FindStringSubmatch(model)
	if len(matches) < 2 {
		return 0, false
	}
	version, err := strconv.ParseFloat(matches[1], 64)
	if err != nil {
		return 0, false
	}
	return version, true
}

// isCurrentUnnumberedGemini reports whether name, a model name as
// extractModelName returns it, is a Gemini name with no version number, such
// as gemini-flash-latest, that names a current model. Such a name counts as
// newer than every numbered version, except for the names that predate
// Gemini 3, such as gemini-pro. Follows adk-python's is_gemini_major_or_newer.
func isCurrentUnnumberedGemini(name string) bool {
	return unnumberedGeminiRegex.MatchString(name) && !preGemini3UnnumberedRegex.MatchString(name)
}

// IsGemini25OrLower returns true if the model is a Gemini 2.5 or less, which
// includes the names with no version number that predate Gemini 3.
func IsGemini25OrLower(model string) bool {
	if version, ok := extractGeminiVersion(model); ok {
		return version <= 2.5
	}
	return preGemini3UnnumberedRegex.MatchString(extractModelName(model))
}

// IsGemini2OrAbove returns true for Gemini 2.0+ models, which includes the
// current models whose names have no version number.
func IsGemini2OrAbove(model string) bool {
	if version, ok := extractGeminiVersion(model); ok {
		return version >= 2.0
	}
	return isCurrentUnnumberedGemini(extractModelName(model))
}

// SupportsMixedTools reports whether ADK should enable mixed built-in and
// function tools for model on the Gemini Developer API.
func SupportsMixedTools(model string) bool {
	name := extractModelName(model)
	if match := mixedToolVersionRegex.FindStringSubmatch(name); match != nil {
		// An overflowing digit string saturates above the minimum version.
		major, _ := strconv.ParseUint(match[1], 10, 64)
		return major >= 3
	}
	return !strings.HasPrefix(name, "gemini-") || isCurrentUnnumberedGemini(name)
}

// IsGeminiAPIVariant returns true if the model is a Gemini API model (not Vertex AI).
func IsGeminiAPIVariant(llm model.LLM) bool {
	return GetGoogleLLMVariant(llm) == genai.BackendGeminiAPI
}

// IsGemini3OrNewerLive returns true for Gemini 3 and later Live models,
// including current Live models whose names have no version number, other than
// Live Translate. Follows adk-python's _is_gemini_3_or_newer_live.
func IsGemini3OrNewerLive(model string) bool {
	name := extractModelName(model)
	version, _ := extractGeminiVersion(model)
	return (version >= 3 || isCurrentUnnumberedGemini(name)) &&
		strings.Contains(name, "-live") && !isGeminiLiveTranslate(model)
}

// IsGemini4OrNewerLive returns true for the models IsGemini3OrNewerLive matches
// that are Gemini 4 or later, or whose names have no version number.
func IsGemini4OrNewerLive(model string) bool {
	version, numbered := extractGeminiVersion(model)
	return (!numbered || version >= 4) && IsGemini3OrNewerLive(model)
}

// isGeminiLiveTranslate reports whether model is a Gemini Live Translate model
// of any version.
func isGeminiLiveTranslate(model string) bool {
	return IsGeminiModel(model) && strings.Contains(extractModelName(model), "-live-translate")
}

func extractModelName(model string) string {
	modelstring := model[strings.LastIndex(model, "/")+1:]
	return strings.ToLower(modelstring)
}
