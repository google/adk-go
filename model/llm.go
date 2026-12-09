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

// Package model defines the interfaces and data structures for interacting with LLMs.
package model

import (
	"context"
	"iter"

	"google.golang.org/genai"
)

// LLM provides access to an underlying language model.
type LLM interface {
	Name() string
	// Capabilities reports the resolved capabilities of this model instance.
	// Implementations must be safe for concurrent use and must not mutate the
	// model or have observable side effects.
	Capabilities() Capabilities
	GenerateContent(ctx context.Context, req *LLMRequest, stream bool) iter.Seq2[*LLMResponse, error]
}

// Capabilities holds the resolved capabilities of an [LLM] instance.
//
// Each field reports whether the model supports a specific optional feature.
// The zero value (Capabilities{}) indicates that none of the optional
// capabilities are supported. Capabilities is a value type and is safe for
// concurrent use.
type Capabilities struct {
	// AcceptsOutputSchemaAndTools reports whether the model accepts a native
	// output schema (GenerateContentConfig.ResponseSchema) together with tools
	// in the same request.
	//
	// When false and an agent configures both an output schema and tools (or
	// toolsets), ADK omits ResponseSchema and ResponseMIMEType from the
	// request config and instead instructs the model to return its structured
	// answer through a synthetic function tool. When an agent has no tools,
	// ADK still sends the output schema natively.
	AcceptsOutputSchemaAndTools bool
}

// RunHTTPOptionsFilter is implemented by an LLM that cannot send every field
// of genai.HTTPOptions. Before the agent flow merges agent.RunConfig.HTTPOptions
// into a request for such a model, it replaces them with what RunHTTPOptions
// returns, so that options set for every agent of a run do not make the model
// refuse the request. HTTP options from the agent's own GenerateContentConfig
// are not filtered, and the model still validates them.
//
// The agent flow looks for RunHTTPOptionsFilter on the agent's model only. A
// model that wraps another LLM implements it by forwarding to the wrapped model
// when that model implements it; otherwise the wrapped model receives the
// run's HTTP options unfiltered.
//
// RunHTTPOptions must not modify opts, and returns nil when nothing of opts is
// left. It may return values that share maps and pointers with opts.
type RunHTTPOptionsFilter interface {
	RunHTTPOptions(opts *genai.HTTPOptions) *genai.HTTPOptions
}

// RunLabelsFilter is implemented by an LLM that cannot send every request
// label. Before the agent flow merges agent.RunConfig.Labels into a request for
// such a model, it replaces them with what RunLabels returns, so that labels
// set for every agent of a run do not make the model refuse the request. Labels
// from the agent's own GenerateContentConfig are not filtered, and the model
// still validates them.
//
// The agent flow looks for RunLabelsFilter on the agent's model only. A model
// that wraps another LLM implements it by forwarding to the wrapped model when
// that model implements it; otherwise the wrapped model receives the run's
// labels unfiltered.
//
// RunLabels must not modify labels. It may return labels itself, or nil when
// none is left.
type RunLabelsFilter interface {
	RunLabels(labels map[string]string) map[string]string
}

// LLMRequest is the raw LLM request.
type LLMRequest struct {
	Model    string
	Contents []*genai.Content
	Config   *genai.GenerateContentConfig

	// LiveConnectConfig holds the live session settings of a request of a
	// live run (RunLive): the response modalities, speech, transcription and
	// other live settings of the run, and the sampling values of Config
	// (temperature, top-p, top-k, maximum output tokens, seed, media
	// resolution). The flow sets it while it prepares the request, so request
	// processors that run after that and the tools' ProcessRequest see it and
	// may edit it. The live connection opens with this config after the flow
	// adds Config's system instruction and tools, Config's safety settings
	// when none are set, and each sampling value that is still unset. It is nil
	// on requests of non-live runs, and on requests no LLM agent's flow
	// prepared.
	LiveConnectConfig *genai.LiveConnectConfig

	Tools map[string]any `json:"-"`

	// CacheConfig turns on context caching for this request when non-nil. The
	// flow sets it from the runner's ContextCache config, and a model that
	// does not support caching ignores it. See [ContextCacheConfig].
	CacheConfig *ContextCacheConfig
	// CacheMetadata is the cache state recorded on the agent's latest model
	// response, which the model checks before reusing or replacing that
	// cache. Nil on the agent's first request, or when caching is off.
	CacheMetadata *CacheMetadata
	// PreviousPromptTokenCount is the prompt token count the provider
	// reported for the agent's previous request, which sizes a new cache. Zero
	// when no earlier count is known, and no cache is created then.
	PreviousPromptTokenCount int32
}

// BEGIN_GENERATED_CODE: LLMResponse

// LLMResponse is the raw LLM response.
// It provides the first candidate response from the model if available.
type LLMResponse struct {
	Content          *genai.Content          `json:"content,omitempty"`
	CitationMetadata *genai.CitationMetadata `json:"citationMetadata,omitempty"`
	// GroundingMetadata is the grounding metadata of the model's first
	// candidate. The Gemini model leaves it nil on a candidate that has no
	// content parts and a finish reason other than STOP, including no finish
	// reason. When streaming, the final non-partial response carries the last
	// grounding metadata kept from the stream's chunks.
	GroundingMetadata   *genai.GroundingMetadata                    `json:"groundingMetadata,omitempty"`
	UsageMetadata       *genai.GenerateContentResponseUsageMetadata `json:"usageMetadata,omitempty"`
	CustomMetadata      map[string]any                              `json:"customMetadata,omitempty"`
	LogprobsResult      *genai.LogprobsResult                       `json:"logprobsResult,omitempty"`
	InputTranscription  *genai.Transcription                        `json:"inputTranscription,omitempty"`
	OutputTranscription *genai.Transcription                        `json:"outputTranscription,omitempty"`
	ModelVersion        string                                      `json:"modelVersion,omitempty"`
	// Partial indicates whether the content is part of a unfinished content stream.
	// Only used for streaming mode and when the content is plain text.
	// The Runner fully processes only the final non-partial event, partial
	// events are simply forwarded downstream (eg. to UI for display).
	Partial bool `json:"partial,omitempty"`
	// Indicates whether the response from the model is complete.
	// Only used for streaming mode.
	TurnComplete bool `json:"turnComplete,omitempty"`
	// Flag indicating that LLM was interrupted when generating the content.
	// Usually it is due to user interruption during a bidi streaming.
	Interrupted             bool   `json:"interrupted,omitempty"`
	SessionResumptionHandle string `json:"sessionResumptionHandle,omitempty"`
	// LiveSessionID is the identifier the Live API gave the connection that
	// produced this response. It is opaque: compare it for equality, never
	// parse it. The empty string means the response came from no live
	// connection, or from a connection the server gave no identifier.
	//
	// In a live run, every response a live connection returns carries the
	// connection's identifier, and so does the model event built from it,
	// except an event for an input or output transcription, a session
	// resumption update, or a voice activity signal that has no content and
	// neither a turn-complete nor an interrupted signal, which carries none.
	// After a reconnection, responses carry the identifier of the new
	// connection.
	//
	// The function response event built for the function calls of a live
	// model event carries that model event's identifier, whether it answers
	// one call or merges the responses of several, and carries "" when the
	// model event has none. A run without a live connection builds its
	// function response events without one, whatever the model returned.
	//
	// The in-memory and database session services and the REST event keep
	// the field. The Vertex AI session service keeps it in the event's
	// raw_event, since its SessionEvent has no column for it.
	LiveSessionID string `json:"liveSessionId,omitempty"`
	// GoAway is the server signal warning that the current live connection will
	// soon be terminated. Live flows intercept it to reconnect proactively and
	// do not yield it as a session event.
	//
	// A nil value means the response carried no GoAway signal. It is safe for
	// concurrent readers once the response is constructed; callers and plugins
	// must treat the pointed-to struct as immutable.
	GoAway *genai.LiveServerGoAway `json:"goAway,omitempty"`
	// VoiceActivity is the server-detected user voice activity signal (such as
	// speech start or end) emitted on a live connection.
	//
	// A nil value means the response carried no voice activity signal. Callers,
	// plugins, and response processors must treat the pointed-to struct as
	// immutable once constructed. Safe for concurrent readers once constructed.
	VoiceActivity *genai.VoiceActivity `json:"voiceActivity,omitempty"`
	ErrorCode     string               `json:"errorCode,omitempty"`
	ErrorMessage  string               `json:"errorMessage,omitempty"`
	FinishReason  genai.FinishReason   `json:"finishReason,omitempty"`
	AvgLogprobs   float64              `json:"avgLogprobs,omitempty"`
	// CacheMetadata is the context cache state of the request that produced
	// this response, set when the request had a CacheConfig. Only complete
	// responses carry it, not partial streaming chunks.
	CacheMetadata *CacheMetadata `json:"cacheMetadata,omitempty"`
}

// END_GENERATED_CODE: LLMResponse

// FunctionCalls returns an iterator over the FunctionCall of each part of
// r.Content that has one, in part order. Nil entries in r.Content.Parts are
// skipped, and the iterator yields nothing when r or r.Content is nil. It
// yields the pointers stored in r.Content, not copies.
func (r *LLMResponse) FunctionCalls() iter.Seq[*genai.FunctionCall] {
	return func(yield func(*genai.FunctionCall) bool) {
		if r == nil || r.Content == nil {
			return
		}
		for _, p := range r.Content.Parts {
			if p != nil && p.FunctionCall != nil && !yield(p.FunctionCall) {
				return
			}
		}
	}
}

// FunctionResponses returns an iterator over the FunctionResponse of each part
// of r.Content that has one, in part order, under the same rules as
// FunctionCalls.
func (r *LLMResponse) FunctionResponses() iter.Seq[*genai.FunctionResponse] {
	return func(yield func(*genai.FunctionResponse) bool) {
		if r == nil || r.Content == nil {
			return
		}
		for _, p := range r.Content.Parts {
			if p != nil && p.FunctionResponse != nil && !yield(p.FunctionResponse) {
				return
			}
		}
	}
}
