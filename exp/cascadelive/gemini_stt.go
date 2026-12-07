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
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"log/slog"
	"math"
	"net"
	"net/http"
	"net/url"
	"path"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/internal/version"
)

const (
	defaultSTTModel             = "gemini-3.5-transcribe-live"
	defaultSTTSilenceDurationMs = 500
	defaultSTTSampleRate        = 16000
	maxSTTSampleRate            = 1_000_000
	maxSTTFlushSilenceMs        = 10_000
	sttBytesPerSample           = 2
	defaultSTTFlushTimeout      = 5 * time.Second
	defaultSTTFlushQuiet        = 500 * time.Millisecond
	sttFlushSilenceMarginMs     = 200
	defaultSTTSessionRotation   = 480 * time.Second
	sttReplayTailMs             = 500
	defaultSTTMaxReplayMs       = 10_000
	defaultSTTMaxReconnects     = 2
	defaultSTTStableSession     = 30 * time.Second
	defaultSTTCloseDrainWait    = 100 * time.Millisecond
	liveWSHandshakeTimeout      = 45 * time.Second
)

var errSTTSessionEndedEarly = errors.New("the Gemini transcription session ended early")

// GeminiSTTConfig configures a [GeminiSTT] speech-to-text ingress transform.
//
// Leave Model empty to use the default streaming transcription model
// ("gemini-3.5-transcribe-live"). Supply at most one of Client or ClientConfig;
// when both are nil, a client is initialized lazily from the environment on
// first use. Callers must not mutate pointed-to structs or slices concurrently
// with [NewGeminiSTT].
//
// EXPERIMENTAL: GeminiSTTConfig is experimental; its API and behavior may change or be removed in a later version.
type GeminiSTTConfig struct {
	// Model is the Gemini streaming transcription model name.
	// Defaults to "gemini-3.5-transcribe-live" when empty.
	Model string

	// Client is an optional pre-constructed genai.Client used to open Live
	// transcription sessions. Mutually exclusive with ClientConfig.
	Client *genai.Client

	// ClientConfig optionally configures a genai.Client created lazily on first
	// use. Cloned by NewGeminiSTT so subsequent caller mutations have no effect.
	// When HTTPOptions.APIVersion is empty, an API version suffix on a
	// *.googleapis.com/<version> BaseURL is extracted (normalizing BaseURL to
	// "/"); otherwise GOOGLE_GENAI_API_VERSION (ignoring empty, whitespace-only,
	// or case-insensitive "beta" values) is applied before the genai SDK's
	// backend default. Mutually exclusive with Client.
	ClientConfig *genai.ClientConfig

	// AudioTranscriptionConfig configures speech transcription options such as
	// LanguageCodes and CustomVocabulary. Defaults to automatic language
	// detection when nil.
	AudioTranscriptionConfig *genai.AudioTranscriptionConfig

	// ActivityDetection configures voice activity detection on the Live session.
	// When nil, server-side VAD is enabled with SilenceDurationMs defaulting to
	// 500 ms. Setting Disabled to true switches to client-side turn detection
	// (bracketing each audio segment with ActivityStart and ActivityEnd) and
	// does not inject a default SilenceDurationMs.
	ActivityDetection *genai.AutomaticActivityDetection

	// MaxReplayMs bounds how many milliseconds of unfinalized audio are kept in
	// memory for replay to a replacement or reopened session. When nil, defaults
	// to 10000 ms (10 seconds). Explicit 0 disables audio replay buffering;
	// negative values are rejected with an error wrapping [ErrInvalidConfig].
	MaxReplayMs *int
}

// GeminiSTT is a [LiveIngress] implementation backed by Gemini streaming
// transcription over the Live API.
//
// Each audio segment streams PCM audio frames in order, emits speech onset
// ([UserSpeechStarted]), deduplicated interim hypotheses ([PartialTranscript]),
// and trimmed final transcripts ([UserTurnFinished]), rotates long-lived or
// GoAway sessions, and retries transient connection or session failures while
// replaying unfinalized audio.
//
// A zero-value GeminiSTT is invalid; construct instances with [NewGeminiSTT].
// Safe for concurrent use across separate connections and sequential segments.
//
// EXPERIMENTAL: GeminiSTT is experimental; its API and behavior may change or be removed in a later version.
type GeminiSTT struct {
	initialized       bool
	modelName         string
	client            *lazyGenAIClient
	liveConfig        *genai.LiveConnectConfig
	clientVAD         bool
	silenceDurationMs int
	maxReplayMs       int
	logger            *slog.Logger

	now             func() time.Time
	flushTimeout    time.Duration
	flushQuiet      time.Duration
	sessionRotation time.Duration
	stableSession   time.Duration
	closeDrainWait  time.Duration
	maxReconnects   int
	dialSession     func(ctx context.Context, client *genai.Client, model string, config *genai.LiveConnectConfig) (sttSession, error)
}

var _ LiveIngress = (*GeminiSTT)(nil)

// NewGeminiSTT validates cfg and returns a configured [GeminiSTT].
//
// At most one of cfg.Client or cfg.ClientConfig may be non-nil, and
// cfg.MaxReplayMs must be nil or non-negative. The returned instance holds
// defensive copies of all configuration structs and slices, and defers client
// initialization until first use when cfg.Client is nil. Returns an error
// wrapping [ErrInvalidConfig] when validation fails.
//
// EXPERIMENTAL: NewGeminiSTT is experimental; its API and behavior may change or be removed in a later version.
func NewGeminiSTT(cfg GeminiSTTConfig) (*GeminiSTT, error) {
	if cfg.Client != nil && cfg.ClientConfig != nil {
		return nil, fmt.Errorf("%w: Client and ClientConfig are mutually exclusive", ErrInvalidConfig)
	}
	maxReplayMs := defaultSTTMaxReplayMs
	if cfg.MaxReplayMs != nil {
		if *cfg.MaxReplayMs < 0 {
			return nil, fmt.Errorf("%w: max_replay_ms must not be negative", ErrInvalidConfig)
		}
		maxReplayMs = *cfg.MaxReplayMs
	}

	modelName := cfg.Model
	if modelName == "" {
		modelName = defaultSTTModel
	}

	detection := cloneAutomaticActivityDetection(cfg.ActivityDetection)
	if detection == nil {
		detection = &genai.AutomaticActivityDetection{}
	}
	clientVAD := detection.Disabled
	if !clientVAD && detection.SilenceDurationMs == nil {
		v := int32(defaultSTTSilenceDurationMs)
		detection.SilenceDurationMs = &v
	}

	silenceDurationMs := defaultSTTSilenceDurationMs
	if detection.SilenceDurationMs != nil && *detection.SilenceDurationMs > 0 {
		silenceDurationMs = int(*detection.SilenceDurationMs)
	}

	transcriptionCfg := cloneAudioTranscriptionConfig(cfg.AudioTranscriptionConfig)
	if transcriptionCfg == nil {
		transcriptionCfg = &genai.AudioTranscriptionConfig{}
	}

	liveConfig := &genai.LiveConnectConfig{
		ResponseModalities:      []genai.Modality{genai.ModalityText},
		InputAudioTranscription: transcriptionCfg,
		RealtimeInputConfig: &genai.RealtimeInputConfig{
			AutomaticActivityDetection: detection,
		},
	}

	return &GeminiSTT{
		initialized:       true,
		modelName:         modelName,
		client:            newLazyGenAIClient(modelName, cfg.Client, cfg.ClientConfig),
		liveConfig:        liveConfig,
		clientVAD:         clientVAD,
		silenceDurationMs: silenceDurationMs,
		maxReplayMs:       maxReplayMs,
		logger:            slog.New(slog.DiscardHandler),
		now:               time.Now,
		flushTimeout:      defaultSTTFlushTimeout,
		flushQuiet:        defaultSTTFlushQuiet,
		sessionRotation:   defaultSTTSessionRotation,
		stableSession:     defaultSTTStableSession,
		closeDrainWait:    defaultSTTCloseDrainWait,
		maxReconnects:     defaultSTTMaxReconnects,
		dialSession:       dialLiveTranscriptionSession,
	}, nil
}

// Transcribe streams audio from a single segment to Gemini Live transcription
// and yields [IngressEvent] values until the segment finishes, ctx is canceled,
// or an unrecovered error occurs.
//
// Empty or nil blobs are skipped. Non-transient errors and transient failures
// exceeding the reconnect limit are yielded directly and end the segment.
// Calling Transcribe on a nil or zero-value GeminiSTT yields an error wrapping
// [ErrInvalidConfig].
//
// EXPERIMENTAL: GeminiSTT.Transcribe is experimental; its API and behavior may change or be removed in a later version.
func (s *GeminiSTT) Transcribe(ctx context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[IngressEvent, error] {
	return func(yield func(IngressEvent, error) bool) {
		if s == nil || !s.initialized {
			yield(nil, fmt.Errorf("%w: GeminiSTT must be constructed with NewGeminiSTT", ErrInvalidConfig))
			return
		}
		if ctx == nil {
			ctx = context.Background()
		}
		if ctx.Err() != nil {
			return
		}

		client, err := s.client.get(ctx)
		if err != nil {
			if ctx.Err() != nil {
				return
			}
			yield(nil, err)
			return
		}

		segCtx, segCancel := context.WithCancel(ctx)
		events := newSTTEventQueue()
		stream := newSTTAudioStream(audio, min(sttReplayTailMs, s.silenceDurationMs), s.maxReplayMs)

		transcribeDone := make(chan struct{})
		go func() {
			defer close(transcribeDone)
			var runErr error
			defer func() {
				if r := recover(); r != nil {
					runErr = fmt.Errorf("cascadelive: stt panic: %v", r)
				}
				// Push the terminal status before closing the audio stream so callers
				// observe fatal errors without waiting on an open upstream iterator.
				events.finish(runErr)
				stream.close(ctx)
			}()
			runErr = s.transcribe(segCtx, client, stream, events.push)
		}()

		defer func() {
			segCancel()
			<-transcribeDone
		}()

		for {
			ev, ok, popErr := events.pop(segCtx)
			if segCtx.Err() != nil {
				return
			}
			if popErr != nil {
				yield(nil, popErr)
				return
			}
			if !ok {
				return
			}
			if !yield(ev, nil) {
				return
			}
		}
	}
}

func (s *GeminiSTT) transcribe(
	ctx context.Context,
	client *genai.Client,
	stream *sttAudioStream,
	emit func(IngressEvent),
) error {
	state := newSTTTranscriptionState(emit, stream.markFinalized)
	failures := 0
	for {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		startedAt := s.now()
		ended, err := s.runSession(ctx, client, stream, state)
		if err == nil {
			if ended {
				return nil
			}
			s.logger.DebugContext(ctx, "Replacing the Gemini transcription session.")
			continue
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if !isTransientSTTError(err) {
			return convertWSCloseError(err)
		}
		if s.now().Sub(startedAt) >= s.stableSession {
			failures = 0
		}
		failures++
		if failures > s.maxReconnects {
			return convertWSCloseError(err)
		}
		s.logger.WarnContext(ctx, "The Gemini transcription session failed; reopening it.", slog.String("error", err.Error()))
	}
}

func (s *GeminiSTT) runSession(
	ctx context.Context,
	client *genai.Client,
	stream *sttAudioStream,
	state *sttTranscriptionState,
) (bool, error) {
	sessionCtx, sessionCancel := context.WithCancel(ctx)
	defer sessionCancel()

	sess, err := s.dialSession(sessionCtx, client, s.modelName, s.liveConfig)
	if err != nil {
		return false, err
	}

	// Snapshot replay audio synchronously alongside session state reset before
	// launching sender or receiver goroutines.
	state.startSession()
	replayed := stream.replay()

	stopClose := context.AfterFunc(sessionCtx, func() {
		_ = sess.Close()
	})

	var (
		sendEnded bool
		sendErr   error
		recvErr   error
	)
	sendDone := make(chan struct{})
	recvDone := make(chan struct{})

	go func() {
		defer close(sendDone)
		defer func() {
			if r := recover(); r != nil {
				sendErr = fmt.Errorf("cascadelive: stt send panic: %v", r)
			}
		}()
		sendEnded, sendErr = s.sendLoop(sessionCtx, sess, stream, state, replayed)
	}()
	go func() {
		defer close(recvDone)
		defer func() {
			if r := recover(); r != nil {
				recvErr = fmt.Errorf("cascadelive: stt receive panic: %v", r)
			}
		}()
		recvErr = s.recvLoop(sess, state)
	}()

	defer func() {
		stopClose()
		sessionCancel()
		_ = sess.Close()
		<-sendDone
		<-recvDone
	}()

	select {
	case <-recvDone:
		if ctx.Err() != nil {
			return false, ctx.Err()
		}
		if recvErr != nil {
			return false, recvErr
		}
		return false, errSTTSessionEndedEarly
	case <-sendDone:
		if ctx.Err() != nil {
			return false, ctx.Err()
		}
		if sendErr != nil {
			return false, s.resolveSendError(ctx, sendErr, recvDone, &recvErr)
		}
		if sendEnded {
			if state.isGoAway() {
				return false, nil
			}
			if flushErr := s.flush(sessionCtx, sess, stream, state, recvDone, &recvErr); flushErr != nil {
				return false, flushErr
			}
			return true, nil
		}
		return false, nil
	}
}

// resolveSendError gives the receiver a brief drain window when a write fails
// with a transient error or ErrCloseSent so a buffered server close frame
// (such as 1008 or 1011) takes precedence over the concurrent write failure.
func (s *GeminiSTT) resolveSendError(
	ctx context.Context,
	sendErr error,
	recvDone <-chan struct{},
	recvErr *error,
) error {
	if isTransientSTTError(sendErr) || errors.Is(sendErr, websocket.ErrCloseSent) {
		timer := time.NewTimer(s.closeDrainWait)
		defer timer.Stop()
		select {
		case <-recvDone:
			if *recvErr != nil {
				return *recvErr
			}
			return sendErr
		case <-timer.C:
			return sendErr
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	select {
	case <-recvDone:
		if *recvErr != nil {
			return *recvErr
		}
	default:
	}
	return sendErr
}

func (s *GeminiSTT) sendLoop(
	ctx context.Context,
	sess sttSession,
	stream *sttAudioStream,
	state *sttTranscriptionState,
	replayed []*genai.Blob,
) (bool, error) {
	if s.clientVAD {
		if err := sess.SendRealtimeInput(genai.LiveRealtimeInput{
			ActivityStart: &genai.ActivityStart{},
		}); err != nil {
			return false, err
		}
	}
	for _, blob := range replayed {
		if err := sess.SendRealtimeInput(genai.LiveRealtimeInput{Audio: blob}); err != nil {
			return false, err
		}
	}
	startedAt := s.now()
	for {
		blob, err := stream.next(ctx)
		if err != nil {
			return false, err
		}
		if blob == nil {
			return true, nil
		}
		if err := sess.SendRealtimeInput(genai.LiveRealtimeInput{Audio: blob}); err != nil {
			return false, err
		}
		if state.isGoAway() || (!s.clientVAD && !state.isPending() && s.now().Sub(startedAt) >= s.sessionRotation) {
			return false, nil
		}
	}
}

func (s *GeminiSTT) recvLoop(sess sttSession, state *sttTranscriptionState) error {
	for {
		msg, err := sess.Receive()
		if err != nil {
			return err
		}
		if msg == nil {
			return nil
		}
		state.onMessage(msg)
	}
}

func (s *GeminiSTT) flush(
	ctx context.Context,
	sess sttSession,
	stream *sttAudioStream,
	state *sttTranscriptionState,
	recvDone <-chan struct{},
	recvErr *error,
) error {
	if s.clientVAD {
		if err := sess.SendRealtimeInput(genai.LiveRealtimeInput{
			ActivityEnd: &genai.ActivityEnd{},
		}); err != nil {
			return s.resolveSendError(ctx, err, recvDone, recvErr)
		}
		timer := time.NewTimer(s.flushTimeout)
		defer timer.Stop()
		select {
		case <-state.activityEndedSignal():
			return nil
		case <-recvDone:
			return *recvErr
		case <-ctx.Done():
			return ctx.Err()
		case <-timer.C:
			s.logger.WarnContext(
				ctx,
				"Gemini transcription did not end the activity before timeout; the last utterance may be lost.",
				slog.Duration("timeout", s.flushTimeout),
			)
			return nil
		}
	}

	if err := sess.SendRealtimeInput(genai.LiveRealtimeInput{AudioStreamEnd: true}); err != nil {
		return s.resolveSendError(ctx, err, recvDone, recvErr)
	}
	silenceBlob := stream.flushSilenceBlob(s.silenceDurationMs)
	if err := sess.SendRealtimeInput(genai.LiveRealtimeInput{Audio: silenceBlob}); err != nil {
		return s.resolveSendError(ctx, err, recvDone, recvErr)
	}

	deadline := s.now().Add(s.flushTimeout)
	for {
		select {
		case <-recvDone:
			return *recvErr
		default:
		}
		remaining := deadline.Sub(s.now())
		if remaining <= 0 {
			break
		}
		waitDur := min(s.flushQuiet, remaining)
		msgCh := state.msgSignal()
		timer := time.NewTimer(waitDur)
		select {
		case <-msgCh:
			timer.Stop()
		case <-recvDone:
			timer.Stop()
			return *recvErr
		case <-ctx.Done():
			timer.Stop()
			return ctx.Err()
		case <-timer.C:
			if !state.isPending() {
				return nil
			}
		}
	}

	select {
	case <-recvDone:
		return *recvErr
	default:
	}
	if state.isPending() {
		s.logger.WarnContext(
			ctx,
			"Gemini transcription returned no transcript for the end of the audio segment before timeout; the last utterance was dropped.",
			slog.Duration("timeout", s.flushTimeout),
		)
	}
	return nil
}

// sttSession is the unexported transport boundary for one Gemini Live
// transcription WebSocket session.
type sttSession interface {
	SendRealtimeInput(input genai.LiveRealtimeInput) error
	Receive() (*genai.LiveServerMessage, error)
	Close() error
}

type liveHandshakeError struct {
	statusCode int
	status     string
	err        error
}

func (e *liveHandshakeError) Error() string {
	return fmt.Sprintf("live websocket handshake failed with HTTP %d (%s): %v", e.statusCode, e.status, e.err)
}

func (e *liveHandshakeError) Unwrap() error {
	return e.err
}

type liveSetupGenerationConfig struct {
	ResponseModalities []genai.Modality `json:"responseModalities,omitempty"`
}

type liveSetupBody struct {
	Model                   string                          `json:"model,omitempty"`
	GenerationConfig        *liveSetupGenerationConfig      `json:"generationConfig,omitempty"`
	InputAudioTranscription *genai.AudioTranscriptionConfig `json:"inputAudioTranscription,omitempty"`
	RealtimeInputConfig     *genai.RealtimeInputConfig      `json:"realtimeInputConfig,omitempty"`
}

type liveSetupEnvelope struct {
	Setup liveSetupBody `json:"setup"`
}

type liveRealtimeEnvelope struct {
	RealtimeInput genai.LiveRealtimeInput `json:"realtimeInput"`
}

type liveWSSession struct {
	conn      *websocket.Conn
	writeMu   sync.Mutex
	closeOnce sync.Once
	closeErr  error
}

func (s *liveWSSession) SendRealtimeInput(input genai.LiveRealtimeInput) error {
	data, err := json.Marshal(liveRealtimeEnvelope{RealtimeInput: input})
	if err != nil {
		return fmt.Errorf("marshal realtime input: %w", err)
	}
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	return s.conn.WriteMessage(websocket.TextMessage, data)
}

func (s *liveWSSession) Receive() (*genai.LiveServerMessage, error) {
	_, msgBytes, err := s.conn.ReadMessage()
	if err != nil {
		return nil, convertWSCloseError(err)
	}
	var envelope struct {
		Error         json.RawMessage `json:"error"`
		VoiceActivity struct {
			Type              genai.VoiceActivityType `json:"type"`
			VoiceActivityType genai.VoiceActivityType `json:"voiceActivityType"`
		} `json:"voiceActivity"`
	}
	if err := json.Unmarshal(msgBytes, &envelope); err != nil {
		return nil, fmt.Errorf("invalid live server message: %w", err)
	}
	if len(envelope.Error) > 0 && string(envelope.Error) != "null" {
		var apiErr genai.APIError
		if json.Unmarshal(envelope.Error, &apiErr) == nil && (apiErr.Code != 0 || apiErr.Message != "" || apiErr.Status != "") {
			return nil, apiErr
		}
		return nil, fmt.Errorf("received error in live response: %s", string(envelope.Error))
	}

	var msg genai.LiveServerMessage
	if err := json.Unmarshal(msgBytes, &msg); err != nil {
		return nil, fmt.Errorf("decode live server message: %w", err)
	}
	if msg.VoiceActivity != nil && msg.VoiceActivity.VoiceActivityType == "" && envelope.VoiceActivity.Type != "" {
		msg.VoiceActivity.VoiceActivityType = envelope.VoiceActivity.Type
	}
	return &msg, nil
}

func (s *liveWSSession) Close() error {
	s.closeOnce.Do(func() {
		s.closeErr = s.conn.Close()
	})
	return s.closeErr
}

func dialLiveTranscriptionSession(
	ctx context.Context,
	client *genai.Client,
	model string,
	config *genai.LiveConnectConfig,
) (sttSession, error) {
	if client == nil {
		return nil, errors.New("live transcription client is nil")
	}
	cc := client.ClientConfig()
	wsURL, header, err := buildLiveWSRequest(ctx, cc)
	if err != nil {
		return nil, err
	}

	dialer := newLiveWSDialer(cc.HTTPClient)

	conn, resp, err := dialer.DialContext(ctx, wsURL, header)
	if err != nil {
		if resp != nil {
			if resp.Body != nil {
				_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
				_ = resp.Body.Close()
			}
			return nil, &liveHandshakeError{
				statusCode: resp.StatusCode,
				status:     resp.Status,
				err:        err,
			}
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if deadline, ok := ctx.Deadline(); ok && !time.Now().Before(deadline) {
			return nil, context.DeadlineExceeded
		}
		return nil, fmt.Errorf("connect to %s failed: %w", wsURL, err)
	}

	sess := &liveWSSession{conn: conn}
	stopCancel := context.AfterFunc(ctx, func() {
		_ = sess.Close()
	})
	defer stopCancel()

	modelFullName, err := formatLiveModelFullName(cc, model)
	if err != nil {
		_ = sess.Close()
		return nil, err
	}

	setup := liveSetupBody{Model: modelFullName}
	if config != nil {
		if len(config.ResponseModalities) > 0 {
			setup.GenerationConfig = &liveSetupGenerationConfig{
				ResponseModalities: slices.Clone(config.ResponseModalities),
			}
		}
		setup.InputAudioTranscription = config.InputAudioTranscription
		setup.RealtimeInputConfig = config.RealtimeInputConfig
	}
	setupBytes, err := json.Marshal(liveSetupEnvelope{Setup: setup})
	if err != nil {
		_ = sess.Close()
		return nil, fmt.Errorf("marshal live setup: %w", err)
	}
	if err := conn.WriteMessage(websocket.TextMessage, setupBytes); err != nil {
		_ = sess.Close()
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, fmt.Errorf("write live setup: %w", err)
	}

	setupMsg, err := sess.Receive()
	if err != nil {
		_ = sess.Close()
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, fmt.Errorf("receive setup complete: %w", err)
	}
	if setupMsg == nil || setupMsg.SetupComplete == nil {
		_ = sess.Close()
		return nil, fmt.Errorf("expected setupComplete message, got %v", setupMsg)
	}
	return sess, nil
}

func buildLiveWSRequest(ctx context.Context, cc genai.ClientConfig) (string, http.Header, error) {
	baseURLStr := cc.HTTPOptions.BaseURL
	apiVersion := cc.HTTPOptions.APIVersion
	if normURL, baseURLVer := googlellm.NormalizeGoogleBaseURLAndAPIVersion(baseURLStr); baseURLVer != "" {
		baseURLStr = normURL
		if apiVersion == "" {
			apiVersion = baseURLVer
		}
	}
	if apiVersion == "" {
		return "", nil, errors.New("live transcription requires HTTPOptions.APIVersion to be set")
	}
	baseURL, err := url.Parse(baseURLStr)
	if err != nil {
		return "", nil, fmt.Errorf("parse base URL: %w", err)
	}
	scheme := baseURL.Scheme
	if scheme != "ws" && scheme != "wss" {
		scheme = "wss"
	}

	destURL, _ := url.Parse(cc.HTTPOptions.BaseURL)
	header := version.WithTrackingHeaders(cc.HTTPOptions.Headers, destURL)

	var u url.URL
	if cc.Backend == genai.BackendVertexAI {
		hasStandardAuth := cc.Project != "" && cc.Location != ""
		if cc.Credentials != nil {
			token, err := cc.Credentials.Token(ctx)
			if err != nil {
				return "", nil, fmt.Errorf("obtain credentials token: %w", err)
			}
			header.Set("Authorization", "Bearer "+token.Value)
		} else if cc.APIKey != "" {
			header.Set("x-goog-api-key", cc.APIKey)
		}

		wsPath := path.Join("/", baseURL.Path, fmt.Sprintf("ws/google.cloud.aiplatform.%s.LlmBidiService/BidiGenerateContent", apiVersion))
		if baseURL.String() != "" && !hasStandardAuth {
			wsPath = baseURL.Path
		}
		u = url.URL{
			Scheme: scheme,
			Host:   baseURL.Host,
			Path:   wsPath,
		}
	} else {
		method := "BidiGenerateContent"
		if cc.APIKey != "" {
			if strings.HasPrefix(cc.APIKey, "auth_tokens/") {
				if apiVersion != "v1alpha" {
					return "", nil, errors.New("ephemeral token support requires APIVersion \"v1alpha\"")
				}
				header.Set("Authorization", "Token "+cc.APIKey)
				method = "BidiGenerateContentConstrained"
			} else {
				header.Set("x-goog-api-key", cc.APIKey)
			}
		}
		u = url.URL{
			Scheme: scheme,
			Host:   baseURL.Host,
			Path:   path.Join("/", baseURL.Path, fmt.Sprintf("ws/google.ai.generativelanguage.%s.GenerativeService.%s", apiVersion, method)),
		}
	}
	return u.String(), header, nil
}

func formatLiveModelFullName(cc genai.ClientConfig, model string) (string, error) {
	if model == "" {
		return "", errors.New("model is empty")
	}
	if strings.Contains(model, "?") || strings.Contains(model, "&") || strings.Contains(model, "..") {
		return "", fmt.Errorf("invalid model parameter %q", model)
	}
	if cc.Backend == genai.BackendVertexAI {
		var name string
		switch {
		case strings.HasPrefix(model, "projects/"),
			strings.HasPrefix(model, "models/"),
			strings.HasPrefix(model, "publishers/"):
			name = model
		case strings.Contains(model, "/"):
			parts := strings.SplitN(model, "/", 2)
			name = fmt.Sprintf("publishers/%s/models/%s", parts[0], parts[1])
		default:
			name = fmt.Sprintf("publishers/google/models/%s", model)
		}
		if cc.Project != "" && cc.Location != "" {
			if strings.HasPrefix(name, "publishers/") {
				return fmt.Sprintf("projects/%s/locations/%s/%s", cc.Project, cc.Location, name), nil
			}
			if strings.HasPrefix(name, "models/") {
				return fmt.Sprintf("projects/%s/locations/%s/publishers/google/%s", cc.Project, cc.Location, name), nil
			}
		}
		return name, nil
	}
	if strings.HasPrefix(model, "models/") || strings.HasPrefix(model, "tunedModels/") {
		return model, nil
	}
	return fmt.Sprintf("models/%s", model), nil
}

func newLiveWSDialer(hc *http.Client) websocket.Dialer {
	dialer := websocket.Dialer{
		Proxy:            http.ProxyFromEnvironment,
		HandshakeTimeout: liveWSHandshakeTimeout,
	}
	if tr := underlyingHTTPTransport(hc); tr != nil {
		dialer.TLSClientConfig = tr.TLSClientConfig
		dialer.Proxy = tr.Proxy
	}
	return dialer
}

func underlyingHTTPTransport(hc *http.Client) *http.Transport {
	if hc == nil || hc.Transport == nil {
		return nil
	}
	tr := hc.Transport
	if m, ok := tr.(*googlellm.MergeHeadersTransport); ok {
		tr = m.Base
	}
	httpTr, _ := tr.(*http.Transport)
	return httpTr
}

// sttAudioStream bridges a caller-owned audio iterator across multiple Live
// transcription sessions, preserving unfinalized audio for replay and carrying
// in-flight reads across session switches without dropping frames.
type sttAudioStream struct {
	pullReq   chan struct{}
	pullResp  chan sttBlobResult
	stopCh    chan struct{}
	done      chan struct{}
	closeOnce sync.Once

	tailMs int
	maxMs  int

	mu               sync.Mutex
	inFlight         bool
	ended            bool
	endErr           error
	mimeType         string
	sampleRate       int
	unfinalized      []*genai.Blob
	unfinalizedBytes int
}

type sttBlobResult struct {
	blob  *genai.Blob
	ended bool
	err   error
}

func newSTTAudioStream(audio iter.Seq[*genai.Blob], tailMs, maxMs int) *sttAudioStream {
	s := &sttAudioStream{
		pullReq:    make(chan struct{}, 1),
		pullResp:   make(chan sttBlobResult, 1),
		stopCh:     make(chan struct{}),
		done:       make(chan struct{}),
		tailMs:     tailMs,
		maxMs:      maxMs,
		mimeType:   fmt.Sprintf("audio/pcm;rate=%d", defaultSTTSampleRate),
		sampleRate: defaultSTTSampleRate,
	}
	go s.readLoop(audio)
	return s
}

func (s *sttAudioStream) readLoop(audio iter.Seq[*genai.Blob]) {
	defer close(s.done)
	defer func() {
		if r := recover(); r != nil {
			err := fmt.Errorf("cascadelive: audio stream panic: %v", r)
			s.mu.Lock()
			s.ended = true
			s.endErr = err
			s.mu.Unlock()
			select {
			case s.pullResp <- sttBlobResult{err: err}:
			default:
			}
		}
	}()
	if audio == nil {
		s.pullResp <- sttBlobResult{ended: true}
		return
	}
	next, stop := iter.Pull(audio)
	defer stop()
	for {
		select {
		case <-s.stopCh:
			return
		case <-s.pullReq:
		}
		blob, ok := next()
		if !ok {
			select {
			case s.pullResp <- sttBlobResult{ended: true}:
			case <-s.stopCh:
			}
			return
		}
		select {
		case s.pullResp <- sttBlobResult{blob: blob}:
		case <-s.stopCh:
			return
		}
	}
}

// next returns the next non-empty audio blob, or (nil, nil) when the segment
// ends. All replay buffer mutations occur exclusively on the caller goroutine.
func (s *sttAudioStream) next(ctx context.Context) (*genai.Blob, error) {
	for {
		s.mu.Lock()
		if s.ended {
			err := s.endErr
			s.mu.Unlock()
			return nil, err
		}
		if !s.inFlight {
			s.inFlight = true
			s.pullReq <- struct{}{}
		}
		s.mu.Unlock()

		select {
		case res := <-s.pullResp:
			s.mu.Lock()
			s.inFlight = false
			if res.err != nil {
				s.ended = true
				s.endErr = res.err
				s.mu.Unlock()
				return nil, res.err
			}
			if res.ended {
				s.ended = true
				err := s.endErr
				s.mu.Unlock()
				return nil, err
			}
			if res.blob == nil || len(res.blob.Data) == 0 {
				s.mu.Unlock()
				continue
			}
			if res.blob.MIMEType != "" {
				s.mimeType = res.blob.MIMEType
			}
			s.sampleRate = sampleRateOf(res.blob)
			s.unfinalized = append(s.unfinalized, res.blob)
			s.unfinalizedBytes += len(res.blob.Data)
			s.trimLocked(s.bytesForLocked(s.maxMs))
			s.mu.Unlock()
			return res.blob, nil
		case <-s.done:
			s.mu.Lock()
			s.inFlight = false
			s.ended = true
			err := s.endErr
			s.mu.Unlock()
			return nil, err
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
}

func (s *sttAudioStream) markFinalized() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.trimLocked(s.bytesForLocked(s.tailMs))
}

func (s *sttAudioStream) replay() []*genai.Blob {
	s.mu.Lock()
	defer s.mu.Unlock()
	return slices.Clone(s.unfinalized)
}

func (s *sttAudioStream) flushSilenceBlob(silenceDurationMs int) *genai.Blob {
	silenceMs := min(max(silenceDurationMs, 0), maxSTTFlushSilenceMs)
	s.mu.Lock()
	n := s.bytesForLocked(silenceMs + sttFlushSilenceMarginMs)
	mimeType := s.mimeType
	s.mu.Unlock()
	return &genai.Blob{
		Data:     make([]byte, n),
		MIMEType: mimeType,
	}
}

func (s *sttAudioStream) bytesForLocked(durationMs int) int {
	if durationMs <= 0 || s.sampleRate <= 0 {
		return 0
	}
	rate := int64(s.sampleRate)
	dur := int64(durationMs)
	maxEvenBytes := int64(math.MaxInt &^ 1)
	if dur > math.MaxInt64/rate {
		return int(maxEvenBytes)
	}
	samples := rate * dur / 1000
	if samples > maxEvenBytes/sttBytesPerSample {
		return int(maxEvenBytes)
	}
	return int(samples * sttBytesPerSample)
}

func (s *sttAudioStream) trimLocked(limit int) {
	dropped := 0
	for dropped < len(s.unfinalized) {
		headLen := len(s.unfinalized[dropped].Data)
		if s.unfinalizedBytes-headLen < limit {
			break
		}
		s.unfinalizedBytes -= headLen
		s.unfinalized[dropped] = nil
		dropped++
	}
	if dropped > 0 {
		remaining := len(s.unfinalized) - dropped
		copy(s.unfinalized, s.unfinalized[dropped:])
		for i := remaining; i < len(s.unfinalized); i++ {
			s.unfinalized[i] = nil
		}
		s.unfinalized = s.unfinalized[:remaining]
	}
}

// close signals the reader goroutine to stop. It waits for reader exit when the
// upstream iterator already finished, no pull is in flight, or the caller's ctx
// is canceled; it avoids deadlocking on an in-flight pull when callerCtx is
// still active.
func (s *sttAudioStream) close(callerCtx context.Context) {
	s.closeOnce.Do(func() {
		close(s.stopCh)
	})
	s.mu.Lock()
	shouldWait := !s.inFlight || s.ended || callerCtx.Err() != nil
	s.mu.Unlock()
	if shouldWait {
		<-s.done
		return
	}
	select {
	case <-s.done:
	default:
	}
}

// sttTranscriptionState tracks cross-session utterance state for one audio
// segment. Lock ordering: mu is never held while invoking emit or onFinalized.
type sttTranscriptionState struct {
	emit        func(IngressEvent)
	onFinalized func()

	mu              sync.Mutex
	speaking        bool
	partial         string
	resumed         bool
	goAway          bool
	activityEnded   bool
	activityEndedCh chan struct{}
	msgCh           chan struct{}
}

type sttStateAction struct {
	event    IngressEvent
	finalize bool
}

func newSTTTranscriptionState(emit func(IngressEvent), onFinalized func()) *sttTranscriptionState {
	return &sttTranscriptionState{
		emit:            emit,
		onFinalized:     onFinalized,
		activityEndedCh: make(chan struct{}),
		msgCh:           make(chan struct{}),
	}
}

func (st *sttTranscriptionState) startSession() {
	st.mu.Lock()
	defer st.mu.Unlock()
	st.resumed = st.speaking || st.partial != ""
	st.speaking = false
	st.partial = ""
	st.goAway = false
	st.activityEnded = false
	st.activityEndedCh = make(chan struct{})
	st.msgCh = make(chan struct{})
}

func (st *sttTranscriptionState) isPending() bool {
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.speaking || st.partial != ""
}

func (st *sttTranscriptionState) isGoAway() bool {
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.goAway
}

func (st *sttTranscriptionState) activityEndedSignal() <-chan struct{} {
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.activityEndedCh
}

func (st *sttTranscriptionState) msgSignal() <-chan struct{} {
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.msgCh
}

func (st *sttTranscriptionState) onMessage(msg *genai.LiveServerMessage) {
	if msg == nil {
		return
	}
	var actions []sttStateAction

	st.mu.Lock()
	close(st.msgCh)
	st.msgCh = make(chan struct{})

	if msg.GoAway != nil {
		st.goAway = true
	}
	if msg.VoiceActivity != nil {
		switch msg.VoiceActivity.VoiceActivityType {
		case genai.VoiceActivityTypeActivityStart:
			if ev := st.startSpeechLocked(); ev != nil {
				actions = append(actions, sttStateAction{event: ev})
			}
		case genai.VoiceActivityTypeActivityEnd:
			st.speaking = false
			if !st.activityEnded {
				st.activityEnded = true
				close(st.activityEndedCh)
			}
		}
	}
	if sc := msg.ServerContent; sc != nil {
		if interim := sc.InterimInputTranscription; interim != nil {
			if text := strings.TrimSpace(interim.Text); text != "" {
				if ev := st.startSpeechLocked(); ev != nil {
					actions = append(actions, sttStateAction{event: ev})
				}
				if text != st.partial {
					st.partial = text
					actions = append(actions, sttStateAction{event: PartialTranscript{Text: text}})
				}
			}
		}
		if final := sc.InputTranscription; final != nil {
			if text := strings.TrimSpace(final.Text); text != "" {
				st.finalizeLocked()
				actions = append(actions, sttStateAction{finalize: true})
				actions = append(actions, sttStateAction{event: UserTurnFinished{Text: text}})
			}
		}
		if sc.GenerationComplete {
			st.finalizeLocked()
			actions = append(actions, sttStateAction{finalize: true})
		}
	}
	st.mu.Unlock()

	for _, action := range actions {
		if action.finalize && st.onFinalized != nil {
			st.onFinalized()
		}
		if action.event != nil && st.emit != nil {
			st.emit(action.event)
		}
	}
}

func (st *sttTranscriptionState) startSpeechLocked() IngressEvent {
	if st.speaking {
		return nil
	}
	st.speaking = true
	if st.activityEnded {
		st.activityEnded = false
		st.activityEndedCh = make(chan struct{})
	}
	if st.resumed {
		st.resumed = false
		return nil
	}
	return UserSpeechStarted{}
}

func (st *sttTranscriptionState) finalizeLocked() {
	st.speaking = false
	st.partial = ""
	st.resumed = false
}

// sttEventQueue is an unbounded mutex-guarded FIFO event queue.
type sttEventQueue struct {
	mu     sync.Mutex
	items  []IngressEvent
	done   bool
	err    error
	notify chan struct{}
}

func newSTTEventQueue() *sttEventQueue {
	return &sttEventQueue{notify: make(chan struct{}, 1)}
}

func (q *sttEventQueue) push(ev IngressEvent) {
	q.mu.Lock()
	q.items = append(q.items, ev)
	q.mu.Unlock()
	q.signal()
}

func (q *sttEventQueue) finish(err error) {
	q.mu.Lock()
	q.done = true
	q.err = err
	q.mu.Unlock()
	q.signal()
}

func (q *sttEventQueue) signal() {
	select {
	case q.notify <- struct{}{}:
	default:
	}
}

func (q *sttEventQueue) pop(ctx context.Context) (IngressEvent, bool, error) {
	for {
		q.mu.Lock()
		if len(q.items) > 0 {
			ev := q.items[0]
			q.items[0] = nil
			q.items = q.items[1:]
			q.mu.Unlock()
			return ev, true, nil
		}
		if q.done {
			err := q.err
			q.mu.Unlock()
			return nil, false, err
		}
		q.mu.Unlock()

		select {
		case <-q.notify:
		case <-ctx.Done():
			return nil, false, ctx.Err()
		}
	}
}

// convertWSCloseError translates a WebSocket close error into a genai.APIError
// without wrapping *websocket.CloseError so upstream live flows do not treat
// an unrecovered transcription session close as a main-model WebSocket drop.
func convertWSCloseError(err error) error {
	if closeErr, ok := errors.AsType[*websocket.CloseError](err); ok {
		return genai.APIError{
			Code:    closeErr.Code,
			Message: closeErr.Text,
		}
	}
	return err
}

// isTransientSTTError reports whether a failed Live transcription connect or
// session error may succeed if reopened.
func isTransientSTTError(err error) bool {
	if err == nil || errors.Is(err, context.Canceled) {
		return false
	}
	if hsErr, ok := errors.AsType[*liveHandshakeError](err); ok {
		return isTransientHTTPStatus(hsErr.statusCode)
	}
	if closeErr, ok := errors.AsType[*websocket.CloseError](err); ok {
		return isTransientCloseCode(closeErr.Code)
	}
	if apiErr, ok := errors.AsType[genai.APIError](err); ok {
		return isTransientCloseCode(apiErr.Code) || isTransientHTTPStatus(apiErr.Code)
	}
	if apiErrPtr, ok := errors.AsType[*genai.APIError](err); ok && apiErrPtr != nil {
		return isTransientCloseCode(apiErrPtr.Code) || isTransientHTTPStatus(apiErrPtr.Code)
	}
	return isTransientNetworkError(err)
}

func isTransientHTTPStatus(code int) bool {
	switch code {
	case 408, 429, 500, 502, 503, 504:
		return true
	default:
		return false
	}
}

func isTransientCloseCode(code int) bool {
	switch code {
	case 1000, 1001, 1006, 1011, 1012, 1013, 1014:
		return true
	default:
		return false
	}
}

func isTransientNetworkError(err error) bool {
	if errors.Is(err, context.DeadlineExceeded) ||
		errors.Is(err, io.ErrUnexpectedEOF) ||
		errors.Is(err, io.EOF) ||
		errors.Is(err, syscall.ECONNRESET) ||
		errors.Is(err, syscall.ECONNREFUSED) ||
		errors.Is(err, syscall.EPIPE) ||
		errors.Is(err, syscall.ETIMEDOUT) {
		return true
	}
	if _, ok := errors.AsType[*net.OpError](err); ok {
		return true
	}
	if netErr, ok := errors.AsType[net.Error](err); ok && netErr.Timeout() {
		return true
	}
	return false
}

func sampleRateOf(blob *genai.Blob) int {
	if blob == nil || blob.MIMEType == "" {
		return defaultSTTSampleRate
	}
	parts := strings.Split(strings.ToLower(blob.MIMEType), ";")
	for _, param := range parts[1:] {
		name, value, ok := strings.Cut(param, "=")
		if !ok {
			continue
		}
		if strings.TrimSpace(name) == "rate" {
			if parsed, valid := parsePositiveDigits(strings.TrimSpace(value)); valid && parsed <= maxSTTSampleRate {
				return parsed
			}
		}
	}
	return defaultSTTSampleRate
}

func parsePositiveDigits(s string) (int, bool) {
	if s == "" {
		return 0, false
	}
	for i := range len(s) {
		if s[i] < '0' || s[i] > '9' {
			return 0, false
		}
	}
	v, err := strconv.Atoi(s)
	if err != nil || v <= 0 {
		return 0, false
	}
	return v, true
}

// lazyGenAIClient holds either a pre-built *genai.Client or a cloned
// *genai.ClientConfig initialized lazily on first use.
type lazyGenAIClient struct {
	modelName string
	cfg       *genai.ClientConfig

	mu     sync.Mutex
	client *genai.Client
}

func newLazyGenAIClient(modelName string, client *genai.Client, cfg *genai.ClientConfig) *lazyGenAIClient {
	return &lazyGenAIClient{
		modelName: modelName,
		cfg:       googlellm.CloneClientConfig(cfg),
		client:    client,
	}
}

func (l *lazyGenAIClient) get(ctx context.Context) (*genai.Client, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.client != nil {
		return l.client, nil
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	cfgCopy := googlellm.CloneClientConfig(l.cfg)
	if cfgCopy != nil && cfgCopy.HTTPOptions.APIVersion == "" {
		if normURL, baseURLVer := googlellm.NormalizeGoogleBaseURLAndAPIVersion(cfgCopy.HTTPOptions.BaseURL); baseURLVer != "" {
			cfgCopy.HTTPOptions.BaseURL = normURL
			cfgCopy.HTTPOptions.APIVersion = baseURLVer
		}
	}
	client, err := googlellm.NewGenAIClient(context.WithoutCancel(ctx), l.modelName, cfgCopy)
	if err != nil {
		return nil, err
	}
	l.client = client
	return client, nil
}

func cloneAutomaticActivityDetection(src *genai.AutomaticActivityDetection) *genai.AutomaticActivityDetection {
	if src == nil {
		return nil
	}
	cp := *src
	if src.PrefixPaddingMs != nil {
		v := *src.PrefixPaddingMs
		cp.PrefixPaddingMs = &v
	}
	if src.SilenceDurationMs != nil {
		v := *src.SilenceDurationMs
		cp.SilenceDurationMs = &v
	}
	return &cp
}

func cloneAudioTranscriptionConfig(src *genai.AudioTranscriptionConfig) *genai.AudioTranscriptionConfig {
	if src == nil {
		return nil
	}
	cp := *src
	cp.LanguageCodes = slices.Clone(src.LanguageCodes)
	cp.CustomVocabulary = slices.Clone(src.CustomVocabulary)
	cp.AdaptationPhrases = slices.Clone(src.AdaptationPhrases)
	if src.LanguageAuto != nil {
		v := *src.LanguageAuto
		cp.LanguageAuto = &v
	}
	if src.LanguageHints != nil {
		cp.LanguageHints = &genai.LanguageHints{
			LanguageCodes: slices.Clone(src.LanguageHints.LanguageCodes),
		}
	}
	if src.Diarization != nil {
		v := *src.Diarization
		cp.Diarization = &v
	}
	if src.WordTimestamp != nil {
		v := *src.WordTimestamp
		cp.WordTimestamp = &v
	}
	return &cp
}
