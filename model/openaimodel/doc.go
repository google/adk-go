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

// Package openaimodel provides a client for interacting with OpenAI's API.
//
// EXPERIMENTAL: This package is experimental and its behavior may change or be
// removed in the future.
//
// It implements the model.LLM interface against either of OpenAI's two HTTP
// APIs, selected by [ClientConfig.API]:
//
//	[APIResponses]        POST /v1/responses, the default
//	[APIChatCompletions]  POST /v1/chat/completions, the surface most
//	                      OpenAI-compatible third-party providers implement
//
// Every top-level field of genai.GenerateContentConfig is translated, rejected
// with an error naming it, or ignored because it has no effect on these APIs,
// the pre-existing errors being checked first
// so existing errors.Is call sites are unaffected. A field this package does
// not know, including one genai adds later, is rejected, as is an unknown field
// of HTTPOptions or ThinkingConfig. Rejection keys on presence,
// which is only observable where the zero value cannot itself be a setting, so
// a plain bool or string carrying its zero — AudioTimestamp false, CachedContent
// or MediaResolution empty — passes unremarked, as does HTTPOptions.Headers,
// ignored by design because headers addressed to another backend must not reach
// OpenAI.
//
// The two APIs do not translate the same set, because they do not accept the
// same fields:
//
//	Both        Temperature, TopP, MaxOutputTokens, SystemInstruction,
//	            ResponseMIMEType, ResponseSchema, ResponseJsonSchema,
//	            ResponseLogprobs with Logprobs, Tools, ToolConfig,
//	            ThinkingConfig, ServiceTier, HTTPOptions.Timeout
//	Chat only   StopSequences, FrequencyPenalty, PresencePenalty, Seed
//	Rejected    TopK, CandidateCount above one, any label in Labels other
//	            than adk_agent_name, an empty non-nil Labels map,
//	            SafetySettings, an unsupported ResponseMIMEType,
//	            CachedContent, CacheControl, ResponseModalities,
//	            MediaResolution, SpeechConfig, AudioTimestamp, ImageConfig,
//	            RoutingConfig, ModelSelectionConfig, ModelArmorConfig,
//	            EnableEnhancedCivicAnswers, AudioTranscriptionConfig,
//	            ContinuationToken, GenerationOutputConfig, Store,
//	            HTTPOptions apart from Timeout and Headers,
//	            and on Responses also a non-empty StopSequences, the
//	            penalties and Seed
//	Ignored     HTTPOptions.Headers; the adk_agent_name label, which the
//	            agent flow adds to every request; AutomaticContinuation,
//	            which has no effect because these APIs never pause a
//	            generation with CONTINUATION; and on Chat Completions
//	            ThinkingConfig.IncludeThoughts, which has no equivalent there
//
// The rejection of HTTPOptions fields and labels applies to values set on the
// agent's GenerateContentConfig. From agent.RunConfig.HTTPOptions, which
// applies to every agent of a run, the agent flow passes only a positive
// Timeout and Headers to these models and drops the other fields; it drops
// agent.RunConfig.Labels whole.
//
// Function tools are sent with strict parameter validation disabled, and that
// is not configurable, so tool call arguments are best effort rather than
// guaranteed to match the declared parameter schema.
//
// A successful fallback from a response.completed conversion failure records
// "openai.terminal_response_conversion_failed" on the active OpenTelemetry span
// for unsupported output items, unsupported message content, or invalid
// function-call arguments. The event contains only an "error.type" category.
//
// A reported token count (input, output, total, cached or reasoning) outside
// [0, math.MaxInt32] cannot describe a real request, so a response carrying
// one reports no UsageMetadata at all, and "openai.usage_invalid" is recorded
// on the active span with the provider's field name ("openai.usage.field") and
// "negative" or "exceeds_int32" ("openai.usage.reason"). The count itself is
// not recorded.
//
// On the Responses API, model reasoning is reported to the caller as thought
// parts; Chat Completions responses are read for text, refusals and tool calls
// only. Reasoning is not sent back on a later turn to either API: the
// Responses API accepts it only as an input item referencing the id of the
// item that produced it, which ADK does not carry, and Chat Completions has no
// field for it. Reasoning therefore informs the turn that produced it and no
// other; a caller that needs a conclusion to survive should have the model
// state it in the answer. What this package cannot police is reasoning that
// something upstream has already rendered as ordinary text: a peer agent's
// reply folded into context, a compacted transcript, or a memory recall all
// arrive with the thought marker gone, and reach every model package alike.
//
// # Token Usage Metadata
//
// Both APIs report token usage on [model.LLMResponse.UsageMetadata] for
// blocking responses and on the final streaming response, when available.
// Prompt, cached prompt, and total token counts come from the provider.
// CandidatesTokenCount and its text modality detail count non-reasoning
// output; ThoughtsTokenCount counts reasoning. Their sum is the full output
// count used in GenAI telemetry.
//
// OpenAI and compatible endpoints are assumed to include reasoning in their
// reported output count. Chat Completions recognizes endpoints such as xAI
// that report reasoning separately when total_tokens equals the sum of
// prompt_tokens, completion_tokens, and positive reasoning_tokens. Without
// a matching total, reasoning is subtracted from completion_tokens and is
// capped at that count. Responses always treats output_tokens as inclusive.
//
// # Usage
//
// Clients construct a ClientConfig and pass it to NewModel:
//
//	ctx := context.Background()
//	cfg := &openaimodel.ClientConfig{APIKey: os.Getenv("OPENAI_API_KEY")}
//	llm, err := openaimodel.NewModel(ctx, openai.ChatModelGPT4oMini, cfg)
//	if err != nil {
//		log.Fatal(err)
//	}
//
// Selecting the Chat Completions API is one more field:
//
//	cfg := &openaimodel.ClientConfig{
//		APIKey: os.Getenv("OPENAI_API_KEY"),
//		API:    openaimodel.APIChatCompletions,
//	}
//
// Setting BaseURL points either API at another OpenAI-compatible provider that
// serves it. Make sure APIKey is non-empty when BaseURL points at another
// provider. The OpenAI client falls back to the OPENAI_API_KEY environment
// variable when it is empty, and would send that key to BaseURL.
package openaimodel
