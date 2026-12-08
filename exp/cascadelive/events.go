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

package cascadelive

import "google.golang.org/genai"

// IngressEvent is a sealed event yielded by a [LiveIngress] transform:
// [PartialTranscript], [UserTurnFinished], or [UserSpeechStarted].
//
// EXPERIMENTAL: IngressEvent is experimental; its API and behavior may change
// or be removed in a later version.
type IngressEvent interface {
	isIngressEvent()
}

// PartialTranscript is an interim recognition hypothesis emitted by
// [LiveIngress]. Text holds the full hypothesis so far for the current
// utterance, replacing any previous partial transcript.
//
// EXPERIMENTAL: PartialTranscript is experimental; its API and behavior may
// change or be removed in a later version.
type PartialTranscript struct {
	Text string
}

func (PartialTranscript) isIngressEvent() {}

// UserTurnFinished marks endpointing of a complete user utterance emitted by
// [LiveIngress]. Text holds the final transcript appended as a user turn and
// sent to the underlying text model.
//
// EXPERIMENTAL: UserTurnFinished is experimental; its API and behavior may
// change or be removed in a later version.
type UserTurnFinished struct {
	Text string
}

func (UserTurnFinished) isIngressEvent() {}

// UserSpeechStarted signals speech onset detected by [LiveIngress].
// When emitted while the agent is thinking or speaking, it interrupts the
// active turn, records only the prefix whose audio had played, and emits an
// interrupted response. Speech onset while idle is ignored.
//
// EXPERIMENTAL: UserSpeechStarted is experimental; its API and behavior may
// change or be removed in a later version.
type UserSpeechStarted struct{}

func (UserSpeechStarted) isIngressEvent() {}

// EgressEvent is a sealed event yielded by a [LiveEgress] transform:
// [AudioChunk] or [AgentSpokenOutput].
//
// EXPERIMENTAL: EgressEvent is experimental; its API and behavior may change or
// be removed in a later version.
type EgressEvent interface {
	isEgressEvent()
}

// AudioChunk carries synthesized audio produced by [LiveEgress] for delivery
// to the client. A nil Blob is ignored.
//
// EXPERIMENTAL: AudioChunk is experimental; its API and behavior may change or
// be removed in a later version.
type AudioChunk struct {
	Blob *genai.Blob
}

func (AudioChunk) isEgressEvent() {}

// AgentSpokenOutput carries assistant text just synthesized and delivered to
// the user. The live connection emits it as a partial output transcription and
// concatenates all chunks of a turn verbatim into conversation history.
//
// EXPERIMENTAL: AgentSpokenOutput is experimental; its API and behavior may
// change or be removed in a later version.
type AgentSpokenOutput struct {
	Text string
}

func (AgentSpokenOutput) isEgressEvent() {}
