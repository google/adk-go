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

import (
	"context"
	"errors"
	"iter"

	"google.golang.org/genai"
)

// ErrInvalidConfig is returned by [New] (and by methods on an uninitialized
// zero-value [CascadeLive]) when required configuration is missing or invalid.
//
// EXPERIMENTAL: ErrInvalidConfig is experimental; its API and behavior may
// change or be removed in a later version.
var ErrInvalidConfig = errors.New("cascadelive: invalid config")

// LiveIngress transforms a single segment's stream of audio/* blobs into
// [IngressEvent] values.
//
// Transcribe is called once per non-empty audio segment, starting on the first
// audio/* blob and ending on ActivityEnd, AudioStreamEnd, or Close.
// Implementations must observe ctx cancellation and stop iterating when ctx is
// done. Returning a non-nil error terminates the live connection with that
// error. Implementations must be safe for sequential segment invocations across
// the lifetime of a connection.
//
// EXPERIMENTAL: LiveIngress is experimental; its API and behavior may change or
// be removed in a later version.
type LiveIngress interface {
	Transcribe(ctx context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[IngressEvent, error]
}

// LiveEgress transforms a turn's stream of non-thought text fragments into
// synthesized [EgressEvent] values.
//
// Synthesize is called once per reasoning turn. Implementations must emit a
// sentence's [AudioChunk] events before its [AgentSpokenOutput] event so
// playback-time accounting aligns each sentence with its audio span. If text
// yields a non-nil error, or ctx is canceled (on barge-in or connection
// close), synthesis must stop promptly and return any non-cancellation error.
// Returning a non-nil error while the turn is not canceled holds the turn open
// until already-sent audio finishes playing (still interruptible by barge-in)
// and then ends the turn with CASCADE_TURN_FAILED while keeping already-yielded
// [AgentSpokenOutput] text in history and keeping the connection open.
// Implementations must be safe for concurrent use across separate connections.
//
// EXPERIMENTAL: LiveEgress is experimental; its API and behavior may change or
// be removed in a later version.
type LiveEgress interface {
	Synthesize(ctx context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error]
}
