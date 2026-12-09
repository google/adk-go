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

package shared

import (
	"fmt"
	"reflect"
	"slices"
	"time"

	oaishared "github.com/openai/openai-go/v3/shared"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
)

// RequestTimeout reports the bound the caller asked for, or zero for none; the
// caller applies it to the context, which bounds retries as openai-go's own
// per-request option would not, and on a streamed turn spans the consumer's
// time in the range body.
//
// Non-positive is treated as unset here rather than trusted to the endpoint
// packages' applyGenerationConfig having rejected it, since openai-go reads zero
// as no deadline at all.
func RequestTimeout(cfg *genai.GenerateContentConfig) time.Duration {
	if cfg == nil || cfg.HTTPOptions == nil || cfg.HTTPOptions.Timeout == nil {
		return 0
	}
	if *cfg.HTTPOptions.Timeout <= 0 {
		return 0
	}
	return *cfg.HTTPOptions.Timeout
}

// IgnoredHTTPOptionFields names the HTTPOptions fields neither endpoint
// translates nor rejects: forwarding a header would let a caller's
// Authorization displace the configured API key and carry a Gemini credential
// to OpenAI, while refusing one would break the configs model/gemini fills in
// itself.
//
// Headers meant for OpenAI belong on ClientConfig.Options, which is scoped to
// the one backend that sees them.
var IgnoredHTTPOptionFields = []string{"Headers"}

// SupportedHTTPOptionFields names the HTTPOptions fields both endpoints
// support: Timeout, which RequestTimeout extracts. Any other field outside
// IgnoredHTTPOptionFields is refused, including fields genai adds after this
// list; those it has today belong to ClientConfig (BaseURL, APIVersion), shape a
// Gemini body (ExtraBody), or set a retry schedule openai-go already owns
// (RetryOptions; option.WithMaxRetries in ClientConfig.Options sets its retry
// count).
var SupportedHTTPOptionFields = []string{"Timeout"}

// RunHTTPOptions returns the fields of a run's HTTP options both endpoints
// accept, a positive Timeout and Headers (SupportedHTTPOptionFields and
// IgnoredHTTPOptionFields), or nil when opts sets neither. A zero Timeout,
// which genai reads as no timeout, is left out because both endpoints refuse
// a non-positive one. The agent flow merges only these into a request (see
// agent.RunConfig.HTTPOptions), so an option set for every agent of a run,
// such as RetryOptions, does not make these endpoints refuse the request.
func RunHTTPOptions(opts *genai.HTTPOptions) *genai.HTTPOptions {
	if opts == nil {
		return nil
	}
	timeout := opts.Timeout
	if timeout != nil && *timeout <= 0 {
		timeout = nil
	}
	if timeout == nil && opts.Headers == nil {
		return nil
	}
	return &genai.HTTPOptions{Timeout: timeout, Headers: opts.Headers}
}

// ReasoningEfforts maps every genai thinking level onto an OpenAI reasoning
// effort. An explicit THINKING_LEVEL_UNSPECIFIED is distinct from unset and
// still asks the model to think, so it resolves to medium as adk-python does —
// unlike a dynamic budget, which has no such precedent and defers to the model.
var ReasoningEfforts = map[genai.ThinkingLevel]oaishared.ReasoningEffort{
	genai.ThinkingLevelUnspecified: oaishared.ReasoningEffortMedium,
	genai.ThinkingLevelMinimal:     oaishared.ReasoningEffortMinimal,
	genai.ThinkingLevelLow:         oaishared.ReasoningEffortLow,
	genai.ThinkingLevelMedium:      oaishared.ReasoningEffortMedium,
	genai.ThinkingLevelHigh:        oaishared.ReasoningEffortHigh,
	genai.ThinkingLevelXhigh:       oaishared.ReasoningEffortXhigh,
}

// DynamicThinkingBudget is genai's "let the model size its own thinking".
const DynamicThinkingBudget = -1

// ReasoningEffortFor resolves a thinking config to the reasoning effort both
// endpoints accept, a budget surviving only as the distinction between none,
// some, and the model's own choice, since neither endpoint has a token-budget
// knob. An empty effort means send none and let the model choose.
//
// Callers assign the result themselves because the endpoints carry it
// differently: Responses nests it in reasoning, Chat Completions takes a bare
// reasoning_effort. IncludeThoughts is not read here — it maps onto
// reasoning.summary, which only Responses has.
func ReasoningEffortFor(cfg *genai.ThinkingConfig) (oaishared.ReasoningEffort, error) {
	if cfg == nil {
		return "", nil
	}
	if cfg.ThinkingBudget != nil && *cfg.ThinkingBudget < DynamicThinkingBudget {
		// Rejected up here rather than in the branch that reads the budget,
		// because a level set alongside it wins and would otherwise carry the
		// request through with the nonsense value unmentioned.
		return "", fmt.Errorf("%w: ThinkingConfig.ThinkingBudget %d", ErrUnsupportedConfigField, *cfg.ThinkingBudget)
	}
	// A level outranks a budget, but only when it names one: UNSPECIFIED is the
	// caller declining to choose, so a budget they did set is the more specific
	// instruction and takes over.
	level := cfg.ThinkingLevel
	if level == genai.ThinkingLevelUnspecified && cfg.ThinkingBudget != nil {
		level = ""
	}
	switch {
	case level != "":
		effort, ok := ReasoningEfforts[level]
		if !ok {
			// A level genai grew after this map was written: better an error
			// naming it than an effort string the API will reject obscurely.
			return "", fmt.Errorf("%w: ThinkingConfig.ThinkingLevel %q", ErrUnsupportedConfigField, level)
		}
		return effort, nil
	case cfg.ThinkingBudget != nil:
		// Anything below DynamicThinkingBudget was rejected above, so what is
		// left is none of it, the model's choice, or some positive amount.
		switch *cfg.ThinkingBudget {
		case 0:
			// "Do not think" is what the none effort says. Not minimal: minimal
			// is the least thinking rather than none of it, and models are
			// dropping it — gpt-5.4-nano rejects minimal while accepting none.
			return oaishared.ReasoningEffortNone, nil
		case DynamicThinkingBudget:
			// The caller asked the model to decide, so no effort is sent and it
			// does. Pinning a number here would be us deciding instead.
			return "", nil
		default:
			return oaishared.ReasoningEffortMedium, nil
		}
	}
	return "", nil
}

// RejectUntranslatableValues catches the settings whose field is translated but
// whose particular value would vanish, which the presence check below cannot
// see; a value that instead reaches the wire and draws a named 400, as an
// out-of-range Logprobs does, is already diagnosable and is left to the API.
//
// It runs after every named error so that a caller who set one of those too
// gets the error they have always got, rather than this sentinel jumping the
// queue and breaking their errors.Is.
func RejectUntranslatableValues(cfg *genai.GenerateContentConfig) error {
	switch {
	case cfg.Logprobs != nil && !cfg.ResponseLogprobs:
		// Logprobs only sizes the list ResponseLogprobs asks for, so alone it
		// reaches neither params nor the wire.
		return fmt.Errorf("%w: Logprobs without ResponseLogprobs", ErrUnsupportedConfigField)
	case cfg.MaxOutputTokens < 0:
		// Only a positive cap is translated. A negative one is neither a cap
		// nor the absence of one, so it would otherwise vanish.
		return fmt.Errorf("%w: negative MaxOutputTokens", ErrUnsupportedConfigField)
	case cfg.CandidateCount < 0:
		// Above one is ErrMultipleCandidatesNotSupported; zero and one both mean
		// the single candidate either endpoint asks for. Below zero means nothing.
		return fmt.Errorf("%w: negative CandidateCount", ErrUnsupportedConfigField)
	}
	// HTTPOptions is taken field by field rather than whole. Timeout is
	// extracted by RequestTimeout, Headers is deliberately ignored for the
	// compatibility reason in IgnoredHTTPOptionFields, and anything else is
	// refused by name here.
	if cfg.HTTPOptions != nil {
		if err := rejectUnsupportedFields("HTTPOptions.", cfg.HTTPOptions, slices.Concat(SupportedHTTPOptionFields, IgnoredHTTPOptionFields)); err != nil {
			return err
		}
		// openai-go treats a zero timeout as "no deadline", so forwarding a
		// non-positive one would lift the caller's bound rather than apply it —
		// the inverse of what they asked for, and worse than not asking.
		if cfg.HTTPOptions.Timeout != nil && *cfg.HTTPOptions.Timeout <= 0 {
			return fmt.Errorf("%w: non-positive HTTPOptions.Timeout %v", ErrUnsupportedConfigField, *cfg.HTTPOptions.Timeout)
		}
	}
	return nil
}

// SupportedConfigFields names the GenerateContentConfig fields both endpoints
// support. Each endpoint adds the ones only it supports, and any other field the
// caller sets is refused, including ones genai adds after this list. A field
// refused with its own error, such as TopK, needs no entry: that error fires
// first for every value this check would catch.
var SupportedConfigFields = []string{
	"HTTPOptions", "SystemInstruction", "Temperature", "TopP", "MaxOutputTokens",
	"ResponseLogprobs", "Logprobs", "ResponseMIMEType", "ResponseSchema",
	"ResponseJsonSchema", "Tools", "ToolConfig", "ThinkingConfig", "ServiceTier",
	// One candidate is what both endpoints return; more is refused by name.
	"CandidateCount",
	// Accepted with no effect: neither API pauses a generation with CONTINUATION.
	"AutomaticContinuation",
	// Only the label the agent flow adds; HasUnsupportedLabels refuses the rest
	// first. Neither API has a field to send it in.
	"Labels",
}

// HasUnsupportedLabels reports whether labels holds a label the OpenAI
// endpoints would have to send. Neither API has request labels, so any label
// does, except model.AgentNameLabel, which the agent flow adds to every
// request and which is dropped. A non-nil empty map counts as unsupported: the
// caller asked for labels. labels is not modified.
func HasUnsupportedLabels(labels map[string]string) bool {
	if labels == nil {
		return false
	}
	_, hasAgentName := labels[model.AgentNameLabel]
	return !hasAgentName || len(labels) > 1
}

// SupportedThinkingConfigFields names the ThinkingConfig fields both endpoints
// accept; any other field the caller sets is refused.
var SupportedThinkingConfigFields = []string{"IncludeThoughts", "ThinkingBudget", "ThinkingLevel"}

// RejectUnsupportedConfigFields reports the first field the caller set that is
// not in supported, then the first unsupported ThinkingConfig field, each in
// genai's declaration order. Presence, not value: setting a knob at all means
// the caller expected an effect.
func RejectUnsupportedConfigFields(cfg *genai.GenerateContentConfig, supported []string) error {
	if err := rejectUnsupportedFields("", cfg, supported); err != nil {
		return err
	}
	return rejectUnsupportedFields("ThinkingConfig.", cfg.ThinkingConfig, SupportedThinkingConfigFields)
}

// rejectUnsupportedFields reports the first exported field of the struct that s
// points to that is set and not named in supported; a nil pointer has none.
func rejectUnsupportedFields(prefix string, s any, supported []string) error {
	v := reflect.Indirect(reflect.ValueOf(s))
	if !v.IsValid() {
		return nil
	}
	for i := range v.NumField() {
		field := v.Type().Field(i)
		if field.IsExported() && !slices.Contains(supported, field.Name) && !v.Field(i).IsZero() {
			name := prefix + field.Name
			if name == "HTTPOptions.RetryOptions" {
				return fmt.Errorf("%w: %s; set the retry count with option.WithMaxRetries in ClientConfig.Options", ErrUnsupportedConfigField, name)
			}
			return fmt.Errorf("%w: %s", ErrUnsupportedConfigField, name)
		}
	}
	return nil
}
