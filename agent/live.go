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

package agent

import (
	"google.golang.org/genai"
)

// LiveSession manages the bidirectional stream for a live session.
type LiveSession interface {
	Send(req LiveRequest) error
	Close() error
}

// LiveRequest represents an incoming client event for a live session.
type LiveRequest struct {
	// RealtimeInput can be *genai.Blob, *genai.ActivityStart, or *genai.ActivityEnd.
	RealtimeInput any

	// Content represents standard text or multimodal content from the user.
	// Can also represent a reply to a tool call if it contains a FunctionResponse part.
	Content *genai.Content
}

// LiveRunConfig contains options for configuring a live session.
//
// The zero value leaves all optional live-connection fields unset. ADK
// deep-copies LiveRunConfig and its slices and pointed-to sub-configs
// synchronously before RunLive returns, so callers may reuse and mutate a
// LiveRunConfig afterward without data races or aliasing server-issued updates
// such as session resumption handles. Callers must not mutate slices or
// pointed-to fields concurrently with the RunLive call itself.
type LiveRunConfig struct {
	ResponseModalities       []genai.Modality
	SpeechConfig             *genai.SpeechConfig
	InputAudioTranscription  *genai.AudioTranscriptionConfig
	OutputAudioTranscription *genai.AudioTranscriptionConfig
	RealtimeInputConfig      *genai.RealtimeInputConfig

	// EnableAffectiveDialog enables emotion detection and affective response
	// adaptation on models that support it. Nil leaves the option unset in the
	// live setup request; set to new(true) or new(false) to send an explicit
	// value. Ignored (left unset) for Gemini 3 and later Live models, including
	// current Live models whose names have no version number, other than Live
	// Translate.
	EnableAffectiveDialog *bool

	Proactivity       *genai.ProactivityConfig
	SessionResumption *genai.SessionResumptionConfig

	// ContextWindowCompression configures server-side context window
	// compression (such as trigger tokens and sliding-window target tokens)
	// for long-running live sessions. Nil leaves compression unset.
	ContextWindowCompression *genai.ContextWindowCompressionConfig

	// AvatarConfig configures prebuilt or customized avatar output. Pair with
	// [genai.ModalityVideo] in ResponseModalities for video avatar output.
	AvatarConfig *genai.AvatarConfig

	// TranslationConfig configures real-time speech-to-speech translation on
	// translation-capable live models such as gemini-3.5-live-translate-preview.
	TranslationConfig *genai.TranslationConfig

	SaveLiveBlob bool
	MaxLLMCalls  int
}
