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

package model

import (
	"context"
	"errors"

	"google.golang.org/genai"
)

// ErrLiveConnectionClosed is returned by [LiveConnection.Recv] when the live
// connection closed cleanly without an error.
var ErrLiveConnectionClosed = errors.New("live connection closed")

// LiveConnector is an optional interface implemented by an [LLM] that supports
// bidirectional live sessions.
//
// Implementations must be safe for concurrent Connect calls and must respect
// ctx cancellation while establishing the connection. Once Connect returns,
// canceling ctx does not tear down the returned connection; call Close instead.
type LiveConnector interface {
	// Connect opens a new bidirectional live session configured by req.
	//
	// Callers must pass a non-nil ctx and a non-nil req (whose Model field
	// names the target model when overriding the connector's default), and must
	// call Close on the returned [LiveConnection] when finished. Connect
	// returns a non-nil [LiveConnection] and a nil error on success, or a nil
	// connection and a non-nil error if configuration is invalid, credentials
	// are missing, or dialing fails.
	Connect(ctx context.Context, req *LLMRequest) (LiveConnection, error)
}

// LiveContextUpdate specifies mid-session updates to a [LiveConnection]'s
// system instruction or declared tools.
//
// Zero-value fields leave the corresponding session setting unchanged: an
// empty SystemInstruction keeps the current system instruction, and a nil
// Tools slice keeps the current tool declarations. To clear all declared
// tools, pass a non-nil empty slice ([]*genai.Tool{}).
//
// The zero value is valid and leaves both the system instruction and tool
// declarations unchanged. Callers must not mutate Tools or its elements
// concurrently with [LiveConnection.SendContextUpdate].
type LiveContextUpdate struct {
	// SystemInstruction replaces the session's system instruction when
	// non-empty. An empty string keeps the current system instruction.
	SystemInstruction string

	// Tools replaces the session's declared tools when non-nil. A nil slice
	// keeps the current tool declarations; a non-nil empty slice
	// ([]*genai.Tool{}) clears all declared tools. Nil elements in Tools are
	// ignored.
	Tools []*genai.Tool
}

// LiveConnection is an open bidirectional live session with a model.
//
// Callers may invoke Send* methods concurrently with Recv and Close, provided
// at most one goroutine calls Recv at a time and at most one goroutine calls
// Send* methods at a time (or the implementation documents stronger
// concurrency guarantees). Close may be called concurrently from any goroutine.
type LiveConnection interface {
	// SendHistory sends prior conversation history to prime the session.
	// Implementations may start a model turn when the trailing content belongs
	// to the user. Nil elements in history are ignored. Returns ctx.Err(), any
	// fatal connection error that closed the session, or
	// [ErrLiveConnectionClosed] if the connection closed cleanly.
	SendHistory(ctx context.Context, history []*genai.Content) error

	// SendContent sends user or tool-response content to the model. When partial
	// is true, the content is an intermediate turn update that must not
	// complete the model turn. Returns an error if content is nil or empty, or
	// if sending fails or the connection is closed (returning the stored fatal
	// error when closed due to an error).
	SendContent(ctx context.Context, content *genai.Content, partial bool) error

	// SendRealtime sends a real-time input (*genai.Blob, *genai.ActivityStart,
	// or *genai.ActivityEnd) to the model. Returns an error on unsupported input
	// types, transport failure, or closed connection (returning the stored
	// fatal error when closed due to an error).
	SendRealtime(ctx context.Context, input any) error

	// SendAudioStreamEnd signals that the client's current audio input stream
	// has ended without closing the live connection. Returns the stored fatal
	// error or [ErrLiveConnectionClosed] if the connection is closed.
	SendAudioStreamEnd(ctx context.Context) error

	// SendContextUpdate replaces the open session's system instruction or
	// declared tools without reconnecting.
	//
	// Implementations that do not support mid-session context updates for the
	// active model return an error wrapping [errors.ErrUnsupported] without
	// writing to the transport. Implementations whose turns read request
	// configuration per turn may treat this call as a no-op and return nil.
	// On transport-backed connections, SendContextUpdate transmits updates in
	// order with other inputs and returns ctx.Err() if ctx is canceled before
	// sending, an error wrapping [ErrLiveConnectionClosed] if the session is
	// unavailable, or a transport error if writing fails.
	SendContextUpdate(ctx context.Context, update LiveContextUpdate) error

	// Recv returns the next model response from the connection. When the
	// connection closes cleanly, Recv drains any queued responses first and
	// then returns a non-nil error matching [ErrLiveConnectionClosed]. On any
	// other failure or ctx cancellation, Recv returns (nil, err).
	Recv(ctx context.Context) (*LLMResponse, error)

	// Close terminates the live connection, cancels connection-owned workers,
	// unblocks any blocked Recv call, and waits for connection-owned goroutines
	// to exit. Close is idempotent and safe for concurrent use.
	Close() error
}
