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

// Package cascadelive implements [CascadeLive], a live-composing model that
// adapts any text-reasoning [google.golang.org/adk/v2/model.LLM] for
// bidirectional live sessions by chaining speech-to-text ingress
// ([LiveIngress]) and text-to-speech egress ([LiveEgress]) transforms.
//
// A [CascadeLive] constructed with [New] implements both
// [google.golang.org/adk/v2/model.LLM] and
// [google.golang.org/adk/v2/model.LiveConnector], opening cascaded audio-in,
// audio-out connections via [CascadeLive.Connect] while delegating non-live
// generation directly to the underlying text model (bypassing speech
// transforms).
//
// The package provides two built-in Google speech transforms, [GeminiSTT] (over
// Gemini streaming live transcription) and [GeminiTTS] (over Gemini streaming
// text-to-speech), and supports custom transforms via [LiveIngress] and
// [LiveEgress]:
//
//   - [LiveIngress] reads a segment's audio blobs and yields sealed
//     [IngressEvent] values: [UserSpeechStarted], [PartialTranscript], and
//     [UserTurnFinished].
//   - [LiveEgress] reads streamed non-thought model text fragments and yields
//     sealed [EgressEvent] values: [AudioChunk] followed by [AgentSpokenOutput].
//
// When [UserSpeechStarted] or client ActivityStart arrives while the agent is
// thinking or speaking, [CascadeLive] cancels the active turn, emits an
// interrupted response, and records only the spoken prefix estimated to have
// played.
//
// EXPERIMENTAL: This package is experimental; its API and behavior may change
// or be removed in a later version.
package cascadelive
