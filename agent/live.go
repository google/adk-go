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
	"context"
	"maps"
	"sync"

	"google.golang.org/genai"
)

// LiveSession manages the bidirectional stream for a live session. It is the
// caller's side of a live run: Send passes input to the model, and the event
// stream returned with the session delivers what the run produces.
//
// When the event stream ends by itself, because the agent or an error ended
// the run or the run's context was canceled, the run has stopped: a caller
// that reads the stream to its end, or stops reading at its terminal error,
// can rely on that, except for background streaming tools, which are canceled
// and waited for at most one second. After Close the stream ends promptly,
// without an error, and Close is what returns once the run has stopped. Close
// may therefore be called from another goroutine than the reader, and a reader
// that calls Close after its loop gets the same guarantee. A caller that stops
// reading early must call Close or cancel the run's context; either ends the
// run and closes the model connection.
//
// When a run is started with a [LiveRequestQueue] (via
// runner.WithLiveRequestQueue or [WithLiveRequestQueue]), Close still tears
// down the run immediately, abandons unread items in the queue, joins the
// run's goroutines, and leaves [LiveRequestQueue.Closed] unchanged.
// [LiveRequestQueue.Close] queues a graceful stop behind prior sends without
// canceling the run's context; if Close is called on the LiveSession after
// [LiveRequestQueue.Close], immediate teardown takes precedence while
// [LiveRequestQueue.Closed] remains true.
type LiveSession interface {
	// Send passes req to the model. It returns a non-nil error once the run
	// has ended or Close has been called; a session started by an LLM agent
	// returns io.EOF. Input refused that way is never sent to the model and
	// is not recorded in the session.
	Send(req LiveRequest) error
	// Close ends the run and waits for it to stop. It cancels the context of
	// the run's request and response processors, callbacks and tool calls,
	// closes the model connection, and returns once the run's goroutines have
	// returned. After Close returns, no tool, callback or processor of the run
	// is running, the event stream has ended or ends at its next read, and
	// Send returns an error. A tool call that fails because Close canceled it
	// gets no on-tool-error or after-tool callback and no response, and an
	// error that user code returns because of that cancellation does not end
	// the stream. A tool that ignores its context delays Close, but not the
	// end of the stream, until it returns. Background streaming tools are
	// canceled, and Close waits at most one second for them. A model dial in
	// progress may finish in the background; the connection it returns is then
	// closed. Close also waits for a replay of the session history to the
	// model to finish, which has no bound when the model stops reading.
	//
	// Close may be called more than once and from any goroutine, except from
	// a tool, callback or processor of the same run: Close waits for those to
	// return, so such a call never returns. It returns nil.
	Close() error
}

// LiveRequest represents an incoming client event for a live session. A caller
// delivers one with [LiveSession.Send], or puts it in the [LiveRequestQueue]
// that a live run reads: the queue passed to runner.Runner.RunLive with
// runner.WithLiveRequestQueue, or attached with [WithLiveRequestQueue] to the
// context given to [RunLive].
//
// When multiple fields are set on one request, the live run processes
// StateDelta (if non-empty) and Close first: when Close is true, it records
// any non-empty StateDelta, stops sends, and closes the live model connection
// without validating or sending other fields of that request. Otherwise it
// validates and normalizes Content, records a user content event (when
// Content is non-empty, Partial is false, and Content contains no
// FunctionResponse) or a standalone state-delta event (when StateDelta is
// non-empty), sends at most one realtime signal in priority order
// (*genai.ActivityStart or *genai.ActivityEnd, then AudioStreamEnd, then
// *genai.Blob), and independently sends non-empty Content with Partial.
type LiveRequest struct {
	// RealtimeInput can be *genai.Blob, *genai.ActivityStart, or *genai.ActivityEnd.
	RealtimeInput any

	// Content represents standard text or multimodal content from the user.
	// Can also represent a reply to a tool call if it contains a FunctionResponse part.
	Content *genai.Content

	// Partial reports whether Content is an intermediate turn update that does
	// not complete the current model turn and is not appended as a user
	// content event in the session. Ignored when Content is nil or empty, when
	// Content consists solely of FunctionResponse parts, or when Close is true.
	Partial bool

	// StateDelta holds key-value session state updates applied when the
	// request is delivered to the session. When non-empty, it takes effect
	// even when Content is nil or empty, Partial is true, Content carries a
	// FunctionResponse, or Close is true. A nil or empty map makes no state
	// update.
	//
	// Callers must not mutate the map concurrently with Send; ADK shallow-copies
	// the top-level map when enqueueing onto a LiveRequestQueue or delivering
	// on a LiveSession. Nested mutable values inside the map must not be
	// mutated after Send.
	StateDelta map[string]any

	// AudioStreamEnd signals the end of the audio input stream to the model
	// when Voice Activity Detection is enabled.
	AudioStreamEnd bool

	// Close signals that the client has finished sending requests and the
	// live model connection should stop sending once preceding queued requests
	// have been sent.
	Close bool
}

// LiveRequestQueue is a concurrency-safe, unbounded FIFO queue of LiveRequest
// items with a sticky closed flag for bidirectional streaming runs.
//
// The zero value is an open, empty queue ready for use. All methods are safe
// for concurrent use by multiple goroutines, and require a non-nil receiver.
//
// Close and Send(LiveRequest{Close: true}) mark the queue closed stickily
// (Closed returns true forever, including after the close sentinel is
// dequeued), while subsequent sends do not return an error and are ignored once
// the active live connection stops at the first close sentinel. Use
// [LiveSession.Close] for immediate teardown and goroutine join.
type LiveRequestQueue struct {
	mu     sync.Mutex
	queue  []LiveRequest
	wake   chan struct{}
	closed bool
}

// NewLiveRequestQueue returns a new open, empty LiveRequestQueue.
func NewLiveRequestQueue() *LiveRequestQueue {
	return &LiveRequestQueue{}
}

// Closed reports whether the queue has been closed by [LiveRequestQueue.Close]
// or by sending a [LiveRequest] with Close set to true.
//
// Once true, Closed remains true even after the close sentinel has been
// dequeued by [LiveRequestQueue.Get].
func (q *LiveRequestQueue) Closed() bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.closed
}

// Close marks the queue closed stickily and enqueues a close sentinel
// (LiveRequest{Close: true}) behind any already queued requests.
//
// Close never blocks. Subsequent calls to Send* succeed without error, though
// a live run stops sending at the first close sentinel. Unlike
// [LiveSession.Close], Close does not cancel the run context or wait for
// goroutines to finish; consume the event stream or call [LiveSession.Close]
// to observe completion.
func (q *LiveRequestQueue) Close() {
	q.Send(LiveRequest{Close: true})
}

// Send appends req to the queue in FIFO order without blocking, shallow-copying
// req.StateDelta so subsequent top-level map mutations by the caller do not
// affect the queued request. If req.Close is true, Closed becomes true
// atomically with enqueueing req; otherwise Closed is unchanged. Sends after
// Close succeed without error and enqueue req as normal, though a live run
// stops sending at the first close sentinel.
func (q *LiveRequestQueue) Send(req LiveRequest) {
	req.StateDelta = maps.Clone(req.StateDelta)
	q.mu.Lock()
	defer q.mu.Unlock()
	if req.Close {
		q.closed = true
	}
	q.queue = append(q.queue, req)
	q.signal()
}

// SendContent enqueues LiveRequest{Content: content} (with Partial false and
// StateDelta nil) in FIFO order without blocking. A nil content is queued as-is
// and ignored when dequeued. To send partial content or attach a StateDelta,
// call [LiveRequestQueue.Send] directly.
func (q *LiveRequestQueue) SendContent(content *genai.Content) {
	q.Send(LiveRequest{Content: content})
}

// SendRealtime enqueues LiveRequest{RealtimeInput: blob} in FIFO order without
// blocking. A nil blob is queued as-is and ignored when dequeued.
func (q *LiveRequestQueue) SendRealtime(blob *genai.Blob) {
	q.Send(LiveRequest{RealtimeInput: blob})
}

// SendActivityStart enqueues LiveRequest{RealtimeInput: &genai.ActivityStart{}}
// in FIFO order without blocking.
func (q *LiveRequestQueue) SendActivityStart() {
	q.Send(LiveRequest{RealtimeInput: &genai.ActivityStart{}})
}

// SendActivityEnd enqueues LiveRequest{RealtimeInput: &genai.ActivityEnd{}}
// in FIFO order without blocking.
func (q *LiveRequestQueue) SendActivityEnd() {
	q.Send(LiveRequest{RealtimeInput: &genai.ActivityEnd{}})
}

// SendAudioStreamEnd enqueues LiveRequest{AudioStreamEnd: true} in FIFO
// order without blocking.
func (q *LiveRequestQueue) SendAudioStreamEnd() {
	q.Send(LiveRequest{AudioStreamEnd: true})
}

// Get removes and returns the oldest request from the queue, waiting until
// one is enqueued or ctx is done if the queue is empty.
//
// If a request is already queued when Get is called, Get returns it even if
// ctx is already canceled. If the queue is empty and ctx is canceled or
// expires, Get returns (LiveRequest{}, ctx.Err()) and leaves the queue
// unchanged.
//
// When multiple goroutines call Get concurrently on the same queue, each
// queued request is delivered to exactly one reader.
func (q *LiveRequestQueue) Get(ctx context.Context) (LiveRequest, error) {
	for {
		q.mu.Lock()
		if len(q.queue) > 0 {
			req := q.queue[0]
			q.queue = q.queue[1:]
			q.mu.Unlock()
			return req, nil
		}
		wake := q.wakeCh()
		q.mu.Unlock()

		select {
		case <-wake:
		case <-ctx.Done():
			return LiveRequest{}, ctx.Err()
		}
	}
}

func (q *LiveRequestQueue) wakeCh() chan struct{} {
	if q.wake == nil {
		q.wake = make(chan struct{})
	}
	return q.wake
}

func (q *LiveRequestQueue) signal() {
	if q.wake != nil {
		close(q.wake)
		q.wake = make(chan struct{})
	}
}

type liveRequestQueueKey struct{}

// WithLiveRequestQueue returns a copy of ctx carrying q for direct live agent
// invocations via [RunLive].
//
// Preconditions: ctx must be non-nil. Passing a nil q clears any queue
// inherited from a parent context.
//
// Postconditions: [LiveRequestQueueFromContext] on the returned context (and
// contexts derived from it, including [InvocationContext.WithICDelta] copies)
// returns q, leaving ctx and q unmodified. Safe for concurrent use.
func WithLiveRequestQueue(ctx context.Context, q *LiveRequestQueue) context.Context {
	return context.WithValue(ctx, liveRequestQueueKey{}, q)
}

// LiveRequestQueueFromContext returns the [LiveRequestQueue] attached to ctx
// via [WithLiveRequestQueue], or nil if ctx is nil or carries none. Safe for
// concurrent use.
func LiveRequestQueueFromContext(ctx context.Context) *LiveRequestQueue {
	if ctx == nil {
		return nil
	}
	q, _ := ctx.Value(liveRequestQueueKey{}).(*LiveRequestQueue)
	return q
}

// LiveRunConfig contains options for configuring a live session.
//
// The zero value is valid: when passed to runner.Runner.RunLive, a nil
// ResponseModalities defaults to []genai.Modality{genai.ModalityAudio} on an
// internal copy while leaving the caller's struct unmodified, whereas direct
// [RunLive] leaves a nil ResponseModalities unset (and an explicit empty slice
// []genai.Modality{} omits responseModalities on the wire in both).
// InputAudioTranscription and OutputAudioTranscription default to empty
// AudioTranscriptionConfig values when assembling the live connection config
// (enabling both audio transcriptions by default), while EnableAffectiveDialog
// and all other optional sub-configs are left unset (nil). Set
// DisableInputAudioTranscription and/or DisableOutputAudioTranscription to true
// to opt out and leave the corresponding field unset (nil); explicit non-nil
// InputAudioTranscription or OutputAudioTranscription pointers are forwarded
// unchanged unless their corresponding Disable flag is true, in which case
// Disable wins.
//
// LiveRunConfig is a value container of configuration pointers and slices.
// ADK snapshots the struct and deep-copies its live-connection sub-configs
// synchronously before RunLive returns, so callers may reuse and mutate a
// LiveRunConfig across invocations immediately after RunLive returns without
// data races or aliasing server-issued updates such as resumption handles.
// Callers must not mutate pointed-to fields concurrently with the RunLive call
// itself.
type LiveRunConfig struct {
	// ResponseModalities specifies the output modalities the model may return
	// (such as genai.ModalityAudio or genai.ModalityText). When nil in
	// runner.Runner.RunLive, the runner defaults it to
	// []genai.Modality{genai.ModalityAudio} on an internal copy while leaving
	// the caller's config unmodified. A non-nil empty slice ([]genai.Modality{})
	// is preserved and omitted from the live connect config on the wire.
	// Direct [RunLive] calls leave a nil ResponseModalities unset.
	ResponseModalities []genai.Modality
	// SpeechConfig is sent unchanged as the speech config of the live
	// connection, and is where a live run's voice and language are set: the
	// model has no speech config of its own. Nil leaves the setting unset, so
	// the server's default voice is used.
	SpeechConfig *genai.SpeechConfig
	// InputAudioTranscription configures server-side transcription of user audio
	// input. On a zero-value LiveRunConfig (nil InputAudioTranscription and
	// DisableInputAudioTranscription false), ADK sends an empty
	// &genai.AudioTranscriptionConfig{} by default while leaving this field nil.
	// Callers that provide a non-nil pointer see a deep copy forwarded unless
	// DisableInputAudioTranscription is true, in which case
	// DisableInputAudioTranscription wins and the field is left unset (nil) on
	// the live connection config. To opt out of default input transcription, set
	// DisableInputAudioTranscription to true.
	InputAudioTranscription *genai.AudioTranscriptionConfig
	// OutputAudioTranscription configures server-side transcription of model
	// audio output. On a zero-value LiveRunConfig (nil OutputAudioTranscription
	// and DisableOutputAudioTranscription false), ADK sends an empty
	// &genai.AudioTranscriptionConfig{} by default while leaving this field nil.
	// Callers that provide a non-nil pointer see a deep copy forwarded unless
	// DisableOutputAudioTranscription is true, in which case
	// DisableOutputAudioTranscription wins and the field is left unset (nil) on
	// the live connection config. To opt out of default output transcription,
	// set DisableOutputAudioTranscription to true.
	OutputAudioTranscription *genai.AudioTranscriptionConfig
	// DisableInputAudioTranscription opts out of default input audio
	// transcription. When false (the zero value), a nil InputAudioTranscription
	// defaults to an empty &genai.AudioTranscriptionConfig{} on the live
	// connection config, and a non-nil InputAudioTranscription is forwarded as
	// configured. When true, input audio transcription is omitted (nil) on the
	// live connection config even if InputAudioTranscription is non-nil; the
	// caller's LiveRunConfig struct remains unmodified.
	DisableInputAudioTranscription bool
	// DisableOutputAudioTranscription opts out of default output audio
	// transcription. When false (the zero value), a nil OutputAudioTranscription
	// defaults to an empty &genai.AudioTranscriptionConfig{} on the live
	// connection config, and a non-nil OutputAudioTranscription is forwarded as
	// configured. When true, output audio transcription is omitted (nil) on the
	// live connection config even if OutputAudioTranscription is non-nil; the
	// caller's LiveRunConfig struct remains unmodified.
	DisableOutputAudioTranscription bool
	// RealtimeInputConfig configures how the server handles realtime input,
	// such as automatic voice activity detection and what user activity does
	// to a model turn. It is sent unchanged as the live connection's realtime
	// input config, on every model. Nil leaves the setting unset.
	RealtimeInputConfig *genai.RealtimeInputConfig
	// ExplicitVADSignal configures whether the client sends explicit voice
	// activity detection signals. Nil leaves the setting unset.
	ExplicitVADSignal *bool
	// EnableAffectiveDialog enables emotion detection and affective response
	// adaptation on models that support it. When false and
	// EnableAffectiveDialogSet is false, the setting is left unset (nil) on
	// the live connect config; set EnableAffectiveDialogSet to true with
	// EnableAffectiveDialog false to send an explicit false. Ignored (forced
	// unset) for Gemini 3.x Live models other than Live Translate.
	EnableAffectiveDialog bool
	// EnableAffectiveDialogSet distinguishes an explicit EnableAffectiveDialog:
	// false from an unset zero value. When EnableAffectiveDialog is true, true
	// is sent regardless of EnableAffectiveDialogSet (subject to Gemini 3.x
	// Live model filtering).
	EnableAffectiveDialogSet bool
	// Proactivity configures proactive audio, which lets the model decide not
	// to answer input that is not meant for it. It is sent as the live
	// connection's proactivity config except for Gemini 3.x Live models other
	// than Live Translate, where it is left unset because those models either
	// always use proactive audio or do not support it. Nil leaves the setting
	// unset.
	Proactivity *genai.ProactivityConfig
	// SessionResumption is sent as the live connection's session resumption
	// config. Nil leaves session resumption unset.
	//
	// A non-empty Handle resumes the server-side session it names on the
	// run's first connection. Transparent set to true makes the stream end
	// with an error, before any connection is made, when the model's client
	// uses the Gemini API backend; transparent resumption needs Vertex AI.
	//
	// During the run, ADK keeps the newest handle the server sends, and the
	// event built from each such update carries it in
	// LLMResponse.SessionResumptionHandle. When the server sends a GoAway,
	// ADK reconnects at once with the newest handle, and the stream gets no
	// event for the GoAway or the reconnect. When the connection drops, ADK
	// reconnects with the newest handle after a backoff, and ends the stream
	// with an error after a bounded number of failed reconnects. While the run
	// holds a handle, a WebSocket close with code 1000, 1006 or 1011 also
	// leads to a reconnect rather than the end of the stream. Whenever a
	// handle is used on the Vertex AI backend, Transparent is sent as true.
	//
	// ADK writes the handles it receives into its own copy, leaving the
	// caller's struct unmodified, and an agent that a live run transfers to
	// starts without the handle.
	SessionResumption *genai.SessionResumptionConfig
	// HistoryConfig configures history exchange between client and server.
	// ADK deep-copies HistoryConfig into the live connect assembly while
	// leaving the caller's value unmodified; wire transmission requires GenAI
	// SDK LiveConnectConfig support.
	HistoryConfig *genai.HistoryConfig
	// ContextWindowCompression configures context window compression (such as
	// trigger tokens and sliding window target tokens) for the live session.
	// Nil leaves compression unset.
	ContextWindowCompression *genai.ContextWindowCompressionConfig
	// AvatarConfig configures avatar behavior for the live session. Nil leaves
	// avatar configuration unset.
	AvatarConfig *genai.AvatarConfig
	// TranslationConfig configures real-time speech-to-speech translation for
	// translation-capable live models. Nil leaves translation unset.
	TranslationConfig *genai.TranslationConfig
	// SaveLiveBlob saves the audio and user image frames of a live run as
	// artifacts. When true, the run keeps every audio blob the caller sends as
	// LiveRequest.RealtimeInput and every inline audio part the model returns
	// when its MIME type starts with "audio/", and every non-empty user image
	// blob sent as LiveRequest.RealtimeInput when its MIME type starts with
	// "image/" (case-sensitive, up to 600 frames per flush, dropping the oldest
	// first). Model image parts, video blobs, empty-MIME blobs, and other media
	// types are never kept.
	//
	// When the model signals that a turn is complete, the run joins the kept
	// user audio into one artifact, the kept model audio into another, and the
	// kept user image frames into one uncompressed ZIP archive (or saves the
	// kept model audio only when Interrupted is also set on the same response,
	// leaving user audio and image frames cached for a later non-interrupted
	// TurnComplete), emits one FileData event per saved artifact in that order
	// (user audio, model audio, user image frames), and then emits the
	// TurnComplete event. When the model signals an interruption without
	// TurnComplete (a barge-in), the run emits the Interrupted event first so
	// callers can stop queued playback without waiting on artifact storage,
	// and once the caller continues reading the stream, saves the kept model
	// audio only and emits its FileData event while keeping user audio and
	// image frames cached for TurnComplete; stopping or closing the session on
	// the Interrupted event leaves that model audio unsaved. TurnComplete and
	// Interrupted events are always preserved in the stream.
	//
	// Audio artifacts are named
	// "adk_live_audio_storage_<input_audio|output_audio>_<start time in Unix ms>.<subtype of the MIME type>"
	// and carry the audio's MIME type, authored by "user" for user audio and by
	// the agent for model audio. Each visual frame archive is named
	// "adk_live_visual_storage_input_visual_<start time in Unix ms>.zip" with
	// MIME type "application/zip", authored by "user", storing each frame under
	// "frames/frame_NNNN.<ext>" alongside a "metadata.json" manifest, and is
	// saved with summary custom metadata (the manifest without the per-frame
	// list). Every saved artifact is announced by an event whose content holds
	// one FileData part with an "artifact://" URI.
	//
	// Saving needs an artifact service on the runner. Without one, the kept
	// media is dropped at each flush point and no file event is produced. A
	// failed save drops that cache's data without producing a file event and
	// lets the stream continue. Caches are saved independently, so a failure on
	// one does not skip or drop the others.
	SaveLiveBlob bool
	// MaxLLMCalls has no effect. A live run leaves model turns on its live
	// connection uncounted, and neither runner.Runner.RunLive nor [RunLive]
	// reads this field. Use [RunConfig.MaxLLMCalls] to bound the model calls
	// of a non-live run.
	MaxLLMCalls int
}
