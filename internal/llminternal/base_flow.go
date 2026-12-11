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

package llminternal

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"log"
	"maps"
	"net"
	"runtime/debug"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/gorilla/websocket"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/adkcontext"
	"google.golang.org/adk/v2/internal/agent/parentmap"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/internal/plugininternal/plugincontext"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/internal/telemetry/genaiprovider"
	"google.golang.org/adk/v2/internal/toolerror"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolauth"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

// ErrModelNotConfigured is returned when the model is not configured.
var ErrModelNotConfigured = errors.New("model not configured; ensure Model is set in llmagent.Config")

type BeforeModelCallback func(ctx agent.Context, llmRequest *model.LLMRequest) (*model.LLMResponse, error)

type AfterModelCallback func(ctx agent.Context, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error)

type OnModelErrorCallback func(ctx agent.Context, llmRequest *model.LLMRequest, llmResponseError error) (*model.LLMResponse, error)

type BeforeToolCallback func(ctx agent.Context, tool tool.Tool, args map[string]any) (map[string]any, error)

type AfterToolCallback func(ctx agent.Context, tool tool.Tool, args, result map[string]any, err error) (map[string]any, error)

type OnToolErrorCallback func(ctx agent.Context, tool tool.Tool, args map[string]any, err error) (map[string]any, error)

// Flow is a base implementation of the agent flow.
type Flow struct {
	Model model.LLM

	Tools                 []tool.Tool
	RequestProcessors     []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]
	ResponseProcessors    []func(ctx agent.InvocationContext, req *model.LLMRequest, resp *model.LLMResponse) error
	BeforeModelCallbacks  []BeforeModelCallback
	AfterModelCallbacks   []AfterModelCallback
	OnModelErrorCallbacks []OnModelErrorCallback
	BeforeToolCallbacks   []BeforeToolCallback
	AfterToolCallbacks    []AfterToolCallback
	OnToolErrorCallbacks  []OnToolErrorCallback

	// reconnect bounds RunLive's reconnect attempts. Nil means the defaults;
	// only tests set it, to shrink the delays.
	reconnect *liveReconnectPolicy
}

var (
	DefaultRequestProcessors = []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{
		basicRequestProcessor,
		toolProcessor,
		authPreprocessor,
		RequestConfirmationRequestProcessor,
		instructionsRequestProcessor,
		identityRequestProcessor,
		// Compaction must run before contentsRequestProcessor so a summary it
		// appends is reflected in the history assembled for this very request.
		CompactionRequestProcessor,
		ContentsRequestProcessor,
		// The same position as in adk-python's single flow. The model fingerprints
		// the finished request when it is called, so processors after this one
		// still count towards the cached prefix.
		ContextCacheRequestProcessor,
		// Some implementations of NL Planning mark planning contents as thoughts in the post processor.
		// Since these need to be unmarked, NL Planning should be after contentsRequestProcessor.
		nlPlanningRequestProcessor,
		// Code execution should be after contentsRequestProcessor as it mutates the contents
		// to optimize data files.
		codeExecutionRequestProcessor,
		outputSchemaRequestProcessor,
		AgentTransferRequestProcessor,
		removeDisplayNameIfExists,
	}
	DefaultResponseProcessors = []func(ctx agent.InvocationContext, req *model.LLMRequest, resp *model.LLMResponse) error{
		nlPlanningResponseProcessor,
		codeExecutionResponseProcessor,
	}
)

// maxConsecutiveThoughtOnlyTurns bounds how many thought-only ("thinking")
// turns in a row the flow accepts before giving up, so the model is re-called
// at most maxConsecutiveThoughtOnlyTurns-1 times waiting for an answer. A model
// that keeps emitting thoughts without ever surfacing an answer would otherwise
// spin forever, appending an event per turn and re-sending an ever-growing
// history. Any turn that is not a final response resets the count.
//
// This is a safety net against a degenerate model, not a tuning knob: it is
// deliberately not configurable, because a caller has no basis for choosing a
// value. It is set high on purpose. A bound that is too low never requests an
// answer the model was about to give, which is worse than a few wasted calls
// before a degenerate model is cut off.
const maxConsecutiveThoughtOnlyTurns = 10

func (f *Flow) Run(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		thoughtOnlyTurns := 0
		for {
			var lastEvent *session.Event
			for ev, err := range f.runOneStep(ctx) {
				if err != nil {
					yield(nil, err)
					return
				}
				// forward the event first.
				if !yield(ev, nil) {
					return
				}
				lastEvent = ev
			}
			if lastEvent == nil {
				return
			}
			if lastEvent.IsFinalResponse() {
				// A thought-only ("thinking") turn reports as final but has no
				// answer; don't stop on it — call the model again. Give up once
				// the model has produced only thoughts too many times in a row,
				// leaving the last thinking event as the result.
				if !isThoughtOnlyTurn(lastEvent) {
					return
				}
				thoughtOnlyTurns++
				if thoughtOnlyTurns >= maxConsecutiveThoughtOnlyTurns {
					log.Printf("adk: model %q produced %d consecutive thought-only turns without an answer (limit %d) for agent %q (invocation %q); giving up and returning the last thinking event", //nolint:forbidigo // pre-slog call site
						f.Model.Name(), thoughtOnlyTurns, maxConsecutiveThoughtOnlyTurns, ctx.Agent().Name(), ctx.InvocationID())
					return
				}
			} else {
				thoughtOnlyTurns = 0
			}
			if lastEvent.LLMResponse.Partial {
				// The last event is a partial streaming response. The realistic cause
				// is a producer that ends a stream without a terminal aggregate (e.g.,
				// an a2a peer whose stream ends on an appended artifact chunk with no
				// terminal status). The turn was truncated, not completed, which is
				// not expected, so we log a warning and return instead of looping again.
				log.Printf("adk: agent %q (invocation %q): step ended on a partial event from %q; the producer did not close its stream with an aggregated final event, so the turn will not appear in session history", //nolint:forbidigo // pre-slog call site
					ctx.Agent().Name(), ctx.InvocationID(), lastEvent.Author)
				return
			}
		}
	}
}

// isThoughtOnlyTurn reports whether ev is a completed (non-partial) model turn
// whose parts are all model "thinking" (Thought) parts — no surfaced answer.
// Thought signatures ride on substantive parts (text, function calls), which
// are not Thought, so any such part makes the turn non-thought-only.
func isThoughtOnlyTurn(ev *session.Event) bool {
	if ev == nil || ev.LLMResponse.Partial {
		return false
	}
	content := ev.LLMResponse.Content
	if content == nil || len(content.Parts) == 0 {
		return false
	}
	for _, p := range content.Parts {
		if p != nil && !p.Thought {
			return false
		}
	}
	return true
}

// agentName returns the name of the invocation's agent, or "" without one.
func agentName(ctx agent.InvocationContext) string {
	if ctx == nil || ctx.Agent() == nil {
		return ""
	}
	return ctx.Agent().Name()
}

// stampAgentNameLabel records the name of the invocation's agent in
// req.Config.Labels under model.AgentNameLabel, so that billing reports can
// be split per agent, as adk-python's call_llm_async does
// (flows/llm_flows/core/_model_call.py). The name is used as it is, without
// sanitizing, as in adk-python. It keeps a value already set under the key.
// Neither the config nor the labels map found in the request is ever
// modified: the label is added to a copy of the map, set on a shallow copy of
// the config (a new config when req.Config is nil), and that copy replaces
// req.Config, because a before-model callback may have attached a config or
// map it shares with other invocations. Without an agent it does nothing.
func stampAgentNameLabel(ctx agent.InvocationContext, req *model.LLMRequest) {
	name := agentName(ctx)
	if name == "" {
		return
	}
	var cfg genai.GenerateContentConfig
	if req.Config != nil {
		if _, ok := req.Config.Labels[model.AgentNameLabel]; ok {
			return
		}
		cfg = *req.Config
	}
	labels := maps.Clone(cfg.Labels)
	if labels == nil {
		labels = make(map[string]string, 1)
	}
	labels[model.AgentNameLabel] = name
	cfg.Labels = labels
	req.Config = &cfg
}

type activeTask struct {
	callID string
	cancel context.CancelFunc
}

type liveSessionImpl struct {
	inputCh     chan agent.LiveRequest
	outputCh    chan eventOrError
	done        chan struct{}
	closeOnce   sync.Once
	audioMgr    *AudioCacheManager
	mu          sync.Mutex
	activeTools map[string][]activeTask
	pendingSent map[string]chan struct{}
	// finalErr buffers one terminal error for recvIter to deliver after
	// done is closed: the iterator cannot rely on outputCh (unbuffered)
	// once Close has been called, because the consumer may be parked in Send.
	finalMu  sync.Mutex
	finalErr error
}

func (s *liveSessionImpl) setFinalError(err error) {
	s.finalMu.Lock()
	defer s.finalMu.Unlock()
	if s.finalErr == nil {
		s.finalErr = err
	}
}

func (s *liveSessionImpl) takeFinalError() error {
	s.finalMu.Lock()
	defer s.finalMu.Unlock()
	err := s.finalErr
	s.finalErr = nil
	return err
}

func (s *liveSessionImpl) RegisterStreamingTool(toolName, callID string, cancel context.CancelFunc) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.activeTools == nil {
		s.activeTools = make(map[string][]activeTask)
	}
	s.activeTools[toolName] = append(s.activeTools[toolName], activeTask{
		callID: callID,
		cancel: cancel,
	})
}

// expectPendingSent records that callID's pending response has not yet been
// sent to the model.
func (s *liveSessionImpl) expectPendingSent(callID string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.pendingSent == nil {
		s.pendingSent = make(map[string]chan struct{})
	}
	if _, ok := s.pendingSent[callID]; !ok {
		s.pendingSent[callID] = make(chan struct{})
	}
}

// markPendingSent releases follow-ups for every function response in content.
func (s *liveSessionImpl) markPendingSent(content *genai.Content) {
	if content == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, part := range content.Parts {
		if part.FunctionResponse == nil {
			continue
		}
		if ch, ok := s.pendingSent[part.FunctionResponse.ID]; ok {
			close(ch)
			delete(s.pendingSent, part.FunctionResponse.ID)
		}
	}
}

// waitPendingSent blocks until callID's pending response was sent. It returns
// false if ctx ends or the session closes first.
func (s *liveSessionImpl) waitPendingSent(ctx context.Context, callID string) bool {
	s.mu.Lock()
	ch, ok := s.pendingSent[callID]
	s.mu.Unlock()
	if !ok {
		return true
	}
	select {
	case <-ch:
		return true
	case <-ctx.Done():
		return false
	case <-s.done:
		return false
	}
}

func (s *liveSessionImpl) UnregisterStreamingTool(toolName, callID string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	tasks, exists := s.activeTools[toolName]
	if !exists {
		return
	}
	for i, task := range tasks {
		if task.callID == callID {
			s.activeTools[toolName] = append(tasks[:i], tasks[i+1:]...)
			break
		}
	}
	if len(s.activeTools[toolName]) == 0 {
		delete(s.activeTools, toolName)
	}
}

func (s *liveSessionImpl) CancelAllStreamingTools(toolName string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	tasks, exists := s.activeTools[toolName]
	if !exists || len(tasks) == 0 {
		return false
	}
	for _, task := range tasks {
		task.cancel()
	}
	delete(s.activeTools, toolName)
	return true
}

type eventOrError struct {
	event *session.Event
	err   error
}

func newLiveSessionImpl() *liveSessionImpl {
	return &liveSessionImpl{
		inputCh:  make(chan agent.LiveRequest),
		outputCh: make(chan eventOrError),
		done:     make(chan struct{}),
		audioMgr: NewAudioCacheManager(),
	}
}

func (s *liveSessionImpl) Send(req agent.LiveRequest) error {
	select {
	case s.inputCh <- req:
		return nil
	case <-s.done:
		return io.EOF
	}
}

func (s *liveSessionImpl) recvIter() iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		for {
			if err := s.takeFinalError(); err != nil {
				// Deliver the buffered terminal error; no more events follow.
				_ = yield(nil, err)
				return
			}
			select {
			case res := <-s.outputCh:
				if !yield(res.event, res.err) {
					return
				}
			case <-s.done:
				// done closing and finalErr being set are not ordered with
				// the iterator's first check, so drain the terminal error
				// here too instead of dropping it.
				if err := s.takeFinalError(); err != nil {
					_ = yield(nil, err)
				}
				return
			}
		}
	}
}

func (s *liveSessionImpl) Close() error {
	s.closeOnce.Do(func() {
		close(s.done)
	})
	return nil
}

func (s *liveSessionImpl) pushEvent(ev *session.Event) bool {
	select {
	case s.outputCh <- eventOrError{event: ev}:
		return true
	case <-s.done:
		return false
	}
}

func (s *liveSessionImpl) pushError(err error) bool {
	select {
	case s.outputCh <- eventOrError{err: err}:
		return true
	case <-s.done:
		return false
	}
}

// tornDown reports whether the session was closed or the invocation canceled.
func tornDown(ctx context.Context, sess *liveSessionImpl) bool {
	select {
	case <-sess.done:
		return true
	case <-ctx.Done():
		return true
	default:
		return false
	}
}

// flushLiveAudio flushes the live session's audio caches and pushes any
// created file-data events. It cancels in-flight artifact saves if ctx cancels
// or sess closes, logs non-teardown flush errors without terminating the
// session (matching adk-python's best-effort flush), and records ctx.Err() as
// the terminal error when ctx cancels.
func flushLiveAudio(ctx agent.InvocationContext, sess *liveSessionImpl, flushUser bool, cleanup func()) bool {
	if tornDown(ctx, sess) {
		if ctxErr := ctx.Err(); ctxErr != nil {
			sess.setFinalError(ctxErr)
		}
		cleanup()
		return false
	}

	flushGoCtx, cancelFlush := context.WithCancel(ctx)
	stopWatch := make(chan struct{})
	watchDone := make(chan struct{})
	go func() {
		defer close(watchDone)
		select {
		case <-sess.done:
			cancelFlush()
		case <-stopWatch:
		}
	}()
	flushedEvents, err := sess.audioMgr.FlushCaches(ctx.WithContext(flushGoCtx), flushUser, true)
	close(stopWatch)
	<-watchDone
	cancelFlush()

	if tornDown(ctx, sess) {
		if ctxErr := ctx.Err(); ctxErr != nil {
			sess.setFinalError(ctxErr)
		}
		cleanup()
		return false
	}
	if err != nil {
		// TODO(foxfrikses): switch to structured logging (log/slog) once ADK
		// provides a library logger on Flow/Runner.
		log.Printf("failed to flush live audio cache: %v", err) //nolint:forbidigo // best-effort live audio flush cannot return the error without terminating the session
	}
	for _, fev := range flushedEvents {
		if !sess.pushEvent(fev) {
			cleanup()
			return false
		}
	}
	return true
}

// waitBeforeReconnect paces a reconnect, reporting whether it should go ahead.
// Teardown during the wait cuts it short, so Close stays prompt.
//
// The re-check after the timer matters: select picks uniformly among ready
// cases, so a teardown landing as the timer fires would otherwise report
// "proceed" half the time and dial a socket nobody reads.
func waitBeforeReconnect(ctx context.Context, sess *liveSessionImpl, d time.Duration) bool {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return !tornDown(ctx, sess)
	case <-sess.done:
		return false
	case <-ctx.Done():
		return false
	}
}

// isResumable reports whether a live-connection error means the socket is
// gone and the flow should reconnect, rather than surface the error and stop.
//
// Both the reader and the sender goroutine report into the same errChan and
// the flow acts on whichever arrives first, so the two must classify the same
// connection loss the same way. They do not produce the same text. The reader
// usually sees the websocket close ("close 1006 ... unexpected EOF"), and on a
// reset it can get the raw socket error instead. The sender sees the raw
// socket write failure, whose wording is platform-specific ("write: broken
// pipe" on Linux, "wsasend: An established connection was aborted by the
// software in your host machine." on Windows), and over wss:// it arrives
// wrapped by crypto/tls. Matching the *net.OpError by type rather than by text
// gives a dropped or reset connection the same verdict on both goroutines and
// on every platform.
//
// A timed-out connection does not always get one verdict, because the kernel
// reports the timeout to only one call. On Linux every later call sees a
// closed connection instead: a read gets EOF, which gorilla reports as
// close 1006, and a write gets EPIPE, and both resume. The call that does get
// ETIMEDOUT is fatal if gorilla/websocket hides it, which it does for any
// net.Error whose Temporary() is true (hideTempErr). That is the case for a
// read over ws:// or wss:// and for a write over ws://. crypto/tls wraps a
// failed write in an error whose Temporary() is always false, so a timed-out
// write over wss:// keeps the *net.OpError and resumes. So on Linux a
// timed-out connection resumes or ends depending on which goroutine reaches
// errChan first, unless the timeout lands on a wss:// write. On Windows the
// timeout is WSAETIMEDOUT (10060) and the other call gets WSAECONNRESET
// (10054). Go treats neither as temporary, so both keep the *net.OpError and
// the connection resumes whichever goroutine reports first.
func isResumable(err error) bool {
	if err == nil {
		return false
	}
	if err == io.EOF {
		return true
	}
	// A failed read or write on the underlying socket of an already-established
	// connection. The dial lives on a different path, which handles its own
	// errors, so reaching here means a live connection dropped.
	if _, ok := errors.AsType[*net.OpError](err); ok {
		return true
	}
	// Match the close code rather than the text: gorilla puts the socket
	// addresses in its error text, so a port such as 41008 would match "1008".
	var closeErr *websocket.CloseError
	if errors.As(err, &closeErr) && closeErr.Code == websocket.ClosePolicyViolation {
		return true
	}
	errStr := err.Error()
	return strings.Contains(errStr, "broken pipe") ||
		strings.Contains(errStr, "connection reset") ||
		strings.Contains(errStr, "EOF") ||
		strings.Contains(errStr, "GoAway")
}

// hasRealtimeInput reports whether v should be passed to SendRealtime. A nil
// pointer of one of the types LiveRequest.RealtimeInput documents carries no
// input, as a None field in adk-python does.
func hasRealtimeInput(v any) bool {
	switch v := v.(type) {
	case nil:
		return false
	case *genai.Blob:
		return v != nil
	case *genai.ActivityStart:
		return v != nil
	case *genai.ActivityEnd:
		return v != nil
	}
	return true
}

// isEmptyLiveResponse reports whether r carries nothing worth an event, as
// the response built from the Live API's setupComplete does. adk-python's live
// flow skips the same responses.
func isEmptyLiveResponse(r *model.LLMResponse) bool {
	return r.Content == nil && r.ErrorCode == "" && !r.Interrupted && !r.TurnComplete &&
		r.InputTranscription == nil && r.OutputTranscription == nil && r.UsageMetadata == nil &&
		r.SessionResumptionHandle == "" && r.GroundingMetadata == nil
}

// CloneLiveRunConfig returns a copy of live with its slices and pointed-to
// sub-configs deep-copied, or nil when live is nil.
func CloneLiveRunConfig(live *agent.LiveRunConfig) *agent.LiveRunConfig {
	return clone(live)
}

func (f *Flow) RunLive(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
	clientProvider, ok := f.Model.(interface {
		Client() *genai.Client
	})
	if !ok {
		return nil, nil, fmt.Errorf("model does not support live connection")
	}
	client := clientProvider.Client()

	runCfg := runconfig.FromContext(ctx)
	if runCfg == nil || runCfg.Live == nil {
		return nil, nil, fmt.Errorf("live run config not found")
	}
	// Snapshot synchronously before starting the background goroutine so
	// callers may reuse or mutate LiveRunConfig once RunLive returns, and
	// reconnect handle updates never leak back into runCfg.Live.
	live := CloneLiveRunConfig(runCfg.Live)

	sess := newLiveSessionImpl()

	go func() {
		defer func() {
			_ = sess.Close()
		}()

		nreq := &model.LLMRequest{
			Model: f.Model.Name(),
		}
		// Scope live preprocessing to this Flow's preprocess call so nested
		// non-live runs (e.g., tools invoked from handleFunctionCalls) keep
		// their OutputSchema handling.
		for ev, err := range f.preprocess(withLivePreprocess(ctx, f), nreq) {
			if err != nil {
				sess.pushError(err)
				return
			}
			if ev != nil {
				if !sess.pushEvent(ev) {
					return
				}
			}
		}

		reqConfig := nreq.Config
		if reqConfig == nil {
			reqConfig = &genai.GenerateContentConfig{}
		}

		// ThinkingConfig is not forwarded because shared-config agents may target
		// live models that do not support thinking budgets.
		liveConnectConfig := &genai.LiveConnectConfig{
			ResponseModalities:       live.ResponseModalities,
			SpeechConfig:             live.SpeechConfig,
			SystemInstruction:        reqConfig.SystemInstruction,
			Tools:                    reqConfig.Tools,
			SessionResumption:        live.SessionResumption,
			InputAudioTranscription:  live.InputAudioTranscription,
			OutputAudioTranscription: live.OutputAudioTranscription,
			RealtimeInputConfig:      live.RealtimeInputConfig,
			ContextWindowCompression: live.ContextWindowCompression,
			AvatarConfig:             live.AvatarConfig,
			TranslationConfig:        live.TranslationConfig,
			Temperature:              reqConfig.Temperature,
			TopP:                     reqConfig.TopP,
			TopK:                     reqConfig.TopK,
			MaxOutputTokens:          reqConfig.MaxOutputTokens,
			Seed:                     reqConfig.Seed,
			MediaResolution:          reqConfig.MediaResolution,
			SafetySettings:           reqConfig.SafetySettings,
		}
		// Leave affective dialog and proactivity unset for the models
		// IsGemini3xLive matches. Affective dialog is not supported on them,
		// and proactive audio is either always on (Gemini 3.8 Live, where
		// sending proactive_audio: false is an error) or not supported
		// (Gemini 3.1 Flash Live). Live Translate is excluded by
		// IsGemini3xLive and still gets both.
		if !googlellm.IsGemini3xLive(f.Model.Name()) {
			liveConnectConfig.EnableAffectiveDialog = live.EnableAffectiveDialog
			liveConnectConfig.Proactivity = live.Proactivity
		}

		iCtx, isIContext := ctx.(*icontext.InvocationContext)

		policy := f.reconnect
		if policy == nil {
			policy = defaultLiveReconnectPolicy()
		}
		// reconnectAttempts counts consecutive reconnects since a connection
		// last worked and drives the backoff; a connection works by delivering
		// content or by outliving healthyUptime. shortLivedReconnects counts
		// only the connections that died inside healthyUptime, and never
		// resets.
		reconnectAttempts := 0
		shortLivedReconnects := 0
		currentBackoff := policy.initialBackoff
		// lastConnWasBrief records whether the connection that just dropped
		// died inside healthyUptime. A connection the server cycles after
		// minutes of service is routine, so it spends neither budget and clears
		// the consecutive one; charging it would let a long call die of old
		// age.
		lastConnWasBrief := false
		var lastErr error
		// isReconnect is false only for the very first dial; every path back to
		// the loop top sets it. It is what makes a first-ever connect failure
		// fatal while a failed redial is charged to the budget.
		isReconnect := false

		for {
			if isReconnect {
				reconnectAttempts++
				if lastConnWasBrief {
					shortLivedReconnects++
				}
				if reconnectAttempts > policy.maxAttempts {
					// Resumable errors are swallowed while retrying, so
					// without this the caller's stream just goes quiet.
					sess.pushError(liveReconnectGaveUpError(
						fmt.Sprintf("%d consecutive attempts delivered no content", policy.maxAttempts), lastErr))
					return
				}
				if shortLivedReconnects > policy.maxTotal {
					sess.pushError(liveReconnectGaveUpError(
						fmt.Sprintf("%d short-lived connections in one invocation", policy.maxTotal), lastErr))
					return
				}
				sleepDuration := policy.jittered(currentBackoff)
				currentBackoff = policy.nextBackoff(currentBackoff)

				log.Printf("live session: reconnect attempt %d/%d (%d short-lived) in %v", //nolint:forbidigo // pre-slog call site
					reconnectAttempts, policy.maxAttempts, shortLivedReconnects, sleepDuration)
				if !waitBeforeReconnect(ctx, sess, sleepDuration) {
					// Cancellation reports itself, matching the consumer
					// loop's ctx.Done arm; Close is a clean teardown.
					if err := ctx.Err(); err != nil {
						sess.pushError(err)
					}
					return
				}
			}
			if isIContext {
				handle := iCtx.LiveSessionResumptionHandle()
				if handle != "" {
					if liveConnectConfig.SessionResumption == nil {
						liveConnectConfig.SessionResumption = &genai.SessionResumptionConfig{}
					}
					liveConnectConfig.SessionResumption.Handle = handle
					if googlellm.GetGoogleLLMVariant(f.Model) == genai.BackendVertexAI {
						liveConnectConfig.SessionResumption.Transparent = true
					}
				}
			}
			// TODO(kdroste): refactor underlying context
			connCtx, cancelConn := context.WithCancel(ctx)

			if liveConnectConfig.SessionResumption != nil {
				log.Printf("connecting with live session handle: %s\n", liveConnectConfig.SessionResumption.Handle) //nolint:forbidigo // pre-slog call site
			}
			liveSession, err := client.Live.Connect(connCtx, f.Model.Name(), liveConnectConfig)
			if err != nil {
				cancelConn()
				log.Printf("failed to connect live session: %v\n", err) //nolint:forbidigo // pre-slog call site
				if isReconnect {
					// genai returns without closing the socket it dialed when
					// the setup write fails, and it dials with a context-less
					// dialer, so cancelConn cannot release it either. Each
					// budgeted redial against such an endpoint strands one fd
					// until the process exits; the bounds above cap how many.
					lastErr = err
					lastConnWasBrief = true
					continue
				}
				sess.pushError(fmt.Errorf("failed to connect live session: %w", err))
				return
			}

			connectedAt := time.Now()
			liveConn := googlellm.NewLiveConnection(liveSession, f.Model.Name())

			cleanup := func() {
				cancelConn()
				_ = liveConn.Close()
			}

			eventsChan := make(chan *session.Event)
			// Producers must guard sends with connCtx: once a reconnect (or any
			// teardown) abandons this unbuffered channel, cleanup's cancelConn is
			// what unblocks them (issue #1152).
			errChan := make(chan liveConnError, 2)

			// Send preprocessed content directly to model if any exists after
			// early preprocessing, unless this connection resumes a session: the
			// server restores that session's history from the handle, so
			// replaying it would put the conversation in twice and, when it ends
			// on a user turn, have the model answer that turn again. This
			// matches adk-python, which skips send_history while it holds a
			// resumption handle (live/_live_llm_flow.py).
			resuming := liveConnectConfig.SessionResumption != nil && liveConnectConfig.SessionResumption.Handle != ""
			if len(nreq.Contents) > 0 && !resuming {
				if err := liveConn.SendHistory(ctx, nreq.Contents); err != nil {
					log.Printf("failed to send history: %v\n", err) //nolint:forbidigo // pre-slog call site
					sess.pushError(err)
					// cleanup, not a bare return: genai dials the live socket
					// with a context-less websocket.DefaultDialer.Dial, and
					// nothing in the SDK watches a context, so only an explicit
					// Close releases it. Returning without cleanup strands the
					// connection for the life of the process.
					cleanup()
					return
				}
			}

			// Reading from model loop
			go func() {
				for {
					resp, err := liveConn.Recv(connCtx)
					if err != nil {
						select {
						case errChan <- liveConnError{err: err, at: time.Now()}:
						case <-connCtx.Done():
						}
						return
					}
					if resp != nil {
						if resp.SessionResumptionHandle != "" {
							if isIContext {
								log.Printf("received session resumption handle: %s\n", resp.SessionResumptionHandle) //nolint:forbidigo // pre-slog call site
								iCtx.SetLiveSessionResumptionHandle(resp.SessionResumptionHandle)
							}
						}
						if isEmptyLiveResponse(resp) {
							continue
						}
						ev := session.NewEvent(ctx, ctx.InvocationID())
						ev.Author = ctx.Agent().Name()
						ev.LLMResponse = *resp
						select {
						case eventsChan <- ev:
						case <-connCtx.Done():
							return
						}
					}
				}
			}()

			// Sending to model loop
			// reportTarget names the one content whose gate the loop is holding.
			// It is a pointer, not a channel: a sender that took a value after
			// every write would drop the target when some other content was what
			// it wrote, and a user write landing between the loop naming the
			// pending response and the sender dequeuing it would cost the gate
			// its report, leaving the loop armed on nothing and hung. With a
			// pointer the sender claims the target only when it is the very
			// content it just wrote, so ordinary traffic cannot consume it.
			// The gate opens once the model has the pending response and never
			// for a response still queued. The sender selects connCtx.Done and
			// inputCh at random once both are ready, so a gate opened on dequeue
			// let a still-parked sender take the follow-up and write it to the
			// dropped socket, where Send reports nil and the follow-up is lost.
			// Nothing but that one content is ever reported, so ordinary traffic
			// never waits on the loop draining written. senderDone is closed when
			// the sender has exited; the reconnect path waits on it before
			// opening a gate itself.
			var reportTarget atomic.Pointer[genai.Content]
			written := make(chan *genai.Content, 1)
			senderDone := make(chan struct{})
			go func() {
				defer close(senderDone)
				for {
					select {
					case <-connCtx.Done():
						return
					case req, ok := <-sess.inputCh:
						if !ok {
							return
						}
						if req.Content != nil {
							if err := liveConn.SendContent(connCtx, req.Content); err != nil {
								select {
								case errChan <- liveConnError{err: err, at: time.Now()}:
								case <-connCtx.Done():
								}
								return
							}
							// Reported, not acted on here: the loop owns the gate.
							// Claimed only by the write that this target names, so
							// a write of other content leaves it for its own.
							if target := reportTarget.Load(); target == req.Content {
								if reportTarget.CompareAndSwap(target, nil) {
									select {
									case written <- req.Content:
									case <-connCtx.Done():
										return
									}
								}
							}
						}
						if hasRealtimeInput(req.RealtimeInput) {
							if blob, ok := req.RealtimeInput.(*genai.Blob); ok && live.SaveLiveBlob && isValidAudioMIMEType(blob.MIMEType) {
								sess.audioMgr.CacheInput(ctx, blob.Data, blob.MIMEType)
							}
							if err := liveConn.SendRealtime(connCtx, req.RealtimeInput); err != nil {
								select {
								case errChan <- liveConnError{err: err, at: time.Now()}:
								case <-connCtx.Done():
								}
								return
							}
						}
					}
				}
			}()

			// pendingSend holds a function response awaiting delivery to the
			// model, queued on sess.inputCh so the sender goroutine is the
			// connection's only writer; a direct write from this loop races
			// it and panics (#1819). It is declared inside the per-connection
			// loop: the response itself is discarded with a dropped socket, and
			// what crosses to the next connection is only its gate, opened after
			// this connection's sender has exited. handedOff records that the
			// sender has taken pendingSend off inputCh but not yet reported
			// writing it.
			var pendingSend *genai.Content
			handedOff := false

			reconnect := false
			// handleConnError is the one policy for a failed connection,
			// shared by the loop's priority check and its blocking select. It
			// reports whether to reconnect; a terminal error is recorded and
			// cleaned up here, so the caller only returns on false.
			handleConnError := func(ce liveConnError) bool {
				if !isResumable(ce.err) {
					// pushError would park here until the consumer pulls from
					// outputCh, but the consumer may already be blocked in Send,
					// which only Close can release. Buffer the terminal error so
					// the iterator can deliver it; the deferred Close above ends
					// waits in Send and recvIter when this goroutine returns.
					sess.setFinalError(ce.err)
					cleanup()
					return false
				}
				log.Printf("Connection error, attempting to resume: %v\n", ce.err) //nolint:forbidigo // pre-slog call site
				lastErr = ce.err
				// Score the connection's life from where the error was
				// produced, not from here: this loop also runs tools
				// and blocks on the caller, and crediting that time as
				// uptime would let a flapping backend pass as healthy.
				lastConnWasBrief = ce.at.Sub(connectedAt) < policy.healthyUptime
				if !lastConnWasBrief {
					// The connection served for as long as a healthy
					// one does, which is the only evidence a session
					// the model has nothing to say on ever produces.
					// Without this the consecutive budget ends such a
					// call after maxAttempts of the cycles the Live API
					// performs as ordinary lifecycle.
					reconnectAttempts = 0
					currentBackoff = policy.initialBackoff
				}
				reconnect = true
				return true
			}

			for !reconnect {
				// A connection error outranks everything else this loop can
				// do. The reader parks an error on errChan the moment Recv
				// fails, but a select picks among ready cases at random, so
				// without this the loop could hand pendingSend to a sender
				// whose socket is already gone, or act on the write it
				// reports, before it sees the error. Either would open the
				// gate on a dead connection and let that sender take the
				// follow-up. Check here first, every iteration, so the error
				// is handled before any case below is armed or read.
				select {
				case ce := <-errChan:
					if !handleConnError(ce) {
						return // terminal: handleConnError already cleaned up
					}
				default:
				}
				if reconnect {
					break // The error ends this connection
				}

				// Arm the inputCh send only while a response is pending, and
				// hold further events until it is written, so a second tool
				// response cannot overwrite the first (nil channel cases never
				// fire in a select). The gate opens on the sender's report, not
				// on the dequeue: a dequeued response can still fail to write.
				eventCase := eventsChan
				var inputCase chan agent.LiveRequest
				var inputReq agent.LiveRequest
				// written is always drained so the sender never blocks on its
				// report; only a report that matches pendingSend opens the gate.
				writtenCase := written
				if pendingSend != nil {
					eventCase = nil
					if !handedOff {
						inputCase = sess.inputCh
						inputReq = agent.LiveRequest{Content: pendingSend}
					}
				}
				select {
				case ev := <-eventCase:
					if live.SaveLiveBlob && ev.LLMResponse.Content != nil {
						for _, part := range ev.LLMResponse.Content.Parts {
							if part != nil && part.InlineData != nil && isValidAudioMIMEType(part.InlineData.MIMEType) {
								sess.audioMgr.CacheOutput(ctx, part.InlineData.Data, part.InlineData.MIMEType)
							}
						}
					}
					fnCalls := utils.FunctionCalls(ev.LLMResponse.Content)
					var tools map[string]tool.Tool
					if len(fnCalls) > 0 {
						tools = make(map[string]tool.Tool, len(f.Tools))
						for _, t := range f.Tools {
							tools[t.Name()] = t
						}
						ev.LongRunningToolIDs = findLongRunningFunctionCallIDs(ev.LLMResponse.Content, tools)
					}
					// Snapshot fields read after sess.pushEvent(ev); downstream
					// consumers (e.g. runner OnEvent plugins) may mutate *ev in place.
					hasContent := ev.LLMResponse.Content != nil
					interrupted := ev.LLMResponse.Interrupted
					turnComplete := ev.LLMResponse.TurnComplete
					shouldFlush := live.SaveLiveBlob && (interrupted || turnComplete)
					// On a barge-in (interrupted without turnComplete), deliver interrupted
					// before saving model audio so callers can stop playback immediately;
					// otherwise save before turnComplete so callers stopping at turnComplete
					// still receive the flushed audio events (matching adk-python's
					// live/_live_llm_flow.py postprocess_live_flow).
					isBargeIn := interrupted && !turnComplete
					flushUser := turnComplete && !interrupted
					if shouldFlush && !isBargeIn {
						if !flushLiveAudio(ctx, sess, flushUser, cleanup) {
							return
						}
					}
					if !sess.pushEvent(ev) {
						cleanup()
						return
					}
					if shouldFlush && isBargeIn {
						if !flushLiveAudio(ctx, sess, false, cleanup) {
							return
						}
					}
					// Content proves this connection is serving, so the
					// consecutive budget starts over; shortLivedReconnects does
					// not, which is what bounds a backend that serves one frame
					// per connection and then hangs up.
					if hasContent {
						reconnectAttempts = 0
						currentBackoff = policy.initialBackoff
					}
					if len(fnCalls) > 0 {
						respEv, err := f.handleFunctionCalls(ctx, tools, &ev.LLMResponse, nil, sess)
						if err != nil {
							sess.pushError(err)
							cleanup()
							return
						}
						if respEv != nil {
							if !sess.pushEvent(respEv) {
								cleanup()
								return
							}
							// Check if task_completed was invoked.
							var isTaskCompleted bool
							if respEv.LLMResponse.Content != nil {
								for _, part := range respEv.LLMResponse.Content.Parts {
									if part.FunctionResponse != nil && part.FunctionResponse.Name == "task_completed" {
										isTaskCompleted = true
										break
									}
								}
							}
							if isTaskCompleted {
								time.Sleep(100 * time.Millisecond)
								cleanup()
								return
							}
							// Queue the function response for the sender
							// goroutine, the connection's only writer, and name it
							// as the one to report once written, before the sender
							// can take it.
							pendingSend = respEv.LLMResponse.Content
							handedOff = false
							reportTarget.Store(pendingSend)
						}
					}
				case inputCase <- inputReq:
					// Dequeued, not yet written: the gate stays closed until the
					// sender reports the write.
					handedOff = true
				case c := <-writtenCase:
					if c == pendingSend {
						sess.markPendingSent(pendingSend)
						pendingSend = nil
					}
				case ce := <-errChan:
					if !handleConnError(ce) {
						return // terminal: handleConnError already cleaned up
					}
				case <-sess.done:
					cleanup()
					return
				case <-ctx.Done():
					sess.pushError(ctx.Err())
					cleanup()
					return
				}
				if reconnect {
					break // Break the for loop
				}
			}

			// Cleanup before reconnecting
			cleanup()
			// A pending response that this connection never wrote is
			// discarded with it. Open its gate only once this connection's
			// sender has exited, so the streaming tool's follow-ups go to the
			// next connection rather than being dequeued by a sender still
			// parked on inputCh and written to the closed socket, where Send
			// reports nil and the follow-up is lost. A pending response the
			// sender did write already opened its gate.
			<-senderDone
			sess.markPendingSent(pendingSend)

			if !reconnect {
				break
			}
			isReconnect = true
		}
	}()

	return sess, sess.recvIter(), nil
}

func (f *Flow) runOneStep(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		if f.Model == nil {
			yield(nil, fmt.Errorf("agent %q: %w", ctx.Agent().Name(), ErrModelNotConfigured))
			return
		}

		req := &model.LLMRequest{
			Model: f.Model.Name(),
		}

		// Preprocess before calling the LLM.
		preprocessYieldedFinalResponse := false
		for ev, err := range f.preprocess(ctx, req) {
			if err != nil {
				yield(nil, err)
				return
			}
			if ev != nil {
				if len(utils.FunctionResponses(ev.Content)) > 0 && ev.IsFinalResponse() {
					preprocessYieldedFinalResponse = true
				}
				if !yield(ev, nil) {
					return
				}
			}
		}
		// A preprocessor can run a tool itself, such as a call resumed after
		// confirmation. When that tool's response is final, because the tool
		// set SkipSummarization, the turn ends there, as it does when the tool
		// runs after a model call; calling the model now would summarize what
		// the tool asked to be the answer. adk-python stops on the same
		// condition (base_llm_flow.py).
		if ctx.Ended() || preprocessYieldedFinalResponse {
			return
		}
		// Create event to pass to callback state delta
		stateDelta := make(map[string]any)
		artifactDelta := make(map[string]int64)
		// Calls the LLM.
		for resp, err := range f.callLLM(ctx, req, stateDelta, artifactDelta) {
			if err != nil {
				yield(nil, err)
				return
			}
			if err := f.postprocess(ctx, req, resp); err != nil {
				yield(nil, err)
				return
			}
			// Skip the model response event if it carries no content, error code,
			// interruption or grounding metadata.
			// This is needed for the code executor to trigger another loop according to
			// adk-python src/google/adk/flows/llm_flows/base_llm_flow.py BaseLlmFlow._postprocess_async.
			if resp.Content == nil && resp.ErrorCode == "" && !resp.Interrupted && resp.GroundingMetadata == nil {
				continue
			}

			// TODO: temporarily convert
			tools := make(map[string]tool.Tool)
			for k, v := range req.Tools {
				tool, ok := v.(tool.Tool)
				if !ok {
					if !yield(nil, fmt.Errorf("unexpected tool type %T for tool %v", v, k)) {
						return
					}
					continue
				}
				tools[k] = tool
			}

			// Build the event and yield.
			modelResponseEvent := f.finalizeModelResponseEvent(ctx, resp, tools, stateDelta, artifactDelta)
			if !yield(modelResponseEvent, nil) {
				return
			}

			if resp.Partial {
				continue
			}
			// Handle function calls.

			ev, err := f.handleFunctionCalls(ctx, tools, resp.LLMResponse, nil, nil)
			if err != nil {
				yield(nil, err)
				return
			}
			if ev == nil {
				// nothing to yield/process.
				continue
			}

			toolConfirmationEvent := generateRequestConfirmationEvent(ctx, modelResponseEvent, ev)

			// Yield function responses before confirmation and credential requests
			// so consumers that pause for the user still persist completed tool
			// results.
			if !yieldWithAuthRequest(ctx, ev, yield) {
				return
			}

			if toolConfirmationEvent != nil {
				if !yield(toolConfirmationEvent, nil) {
					return
				}
			}

			// If the model response is structured, yield it as a final model response event.
			outputSchemaResponse, err := retrieveStructuredModelResponse(ev)
			if err != nil {
				yield(nil, err)
				return
			}
			if outputSchemaResponse != "" {
				if !yield(createFinalModelResponseEvent(ctx, outputSchemaResponse), nil) {
					return
				}
			}
			// Actually handle "transfer_to_agent" tool. The function call sets the ev.Actions.TransferToAgent field.
			// We are following python's execution flow which is
			//   BaseLlmFlow._postprocess_async
			//    -> _postprocess_handle_function_calls_async
			// TODO(hakim): figure out why this isn't handled by the runner.
			if ev.Actions.TransferToAgent == "" {
				return
			}
			nextAgent := f.agentToRun(ctx, ev.Actions.TransferToAgent)
			if nextAgent == nil {
				yield(nil, fmt.Errorf("failed to find agent: %s", ev.Actions.TransferToAgent))
				return
			}
			type nodeRunner interface {
				RunNode(ctx agent.Context, nodeInput any) iter.Seq2[*session.Event, error]
			}
			var nextStream iter.Seq2[*session.Event, error]
			if nr, ok := nextAgent.(nodeRunner); ok {
				nextStream = nr.RunNode(agent.Promote(ctx), nil)
			} else {
				nextStream = nextAgent.Run(ctx)
			}
			for ev, err := range nextStream {
				if !yield(ev, err) || err != nil { // forward
					return
				}
			}
		}
	}
}

func (f *Flow) preprocess(ctx agent.InvocationContext, req *model.LLMRequest) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		// apply request processor functions to the request in the configured order.
		for _, processor := range f.RequestProcessors {
			for ev, err := range processor(ctx, req, f) {
				if err != nil {
					yield(nil, err)
					return
				}
				if ev != nil && !yield(ev, nil) {
					return
				}
			}
		}

		if err := toolPreprocess(ctx, req, f.Tools); err != nil {
			yield(nil, err)
			return
		}
		if err := toolsetPreprocess(ctx, req); err != nil {
			yield(nil, err)
			return
		}
	}
}

// toolPreprocess runs tool preprocess on the given request
// If a tool set is encountered, it's expanded recursively in DFS fashion.
// TODO: check need/feasibility of running this concurrently.
func toolPreprocess(ctx agent.InvocationContext, req *model.LLMRequest, tools []tool.Tool) error {
	for _, t := range tools {
		requestProcessor, ok := t.(toolinternal.RequestProcessor)
		if !ok {
			return fmt.Errorf("tool %q does not implement RequestProcessor() method", t.Name())
		}
		// TODO: how to prevent mutation on this?
		toolCtx := agent.NewToolContext(ctx, "", &session.EventActions{}, nil)
		if err := requestProcessor.ProcessRequest(toolCtx, req); err != nil {
			return err
		}
	}
	return nil
}

func toolsetPreprocess(ctx agent.InvocationContext, req *model.LLMRequest) error {
	llmAgent, ok := ctx.Agent().(Agent)
	if !ok {
		return nil
	}
	for _, toolset := range Reveal(llmAgent).Toolsets {
		processor, ok := toolset.(toolinternal.RequestProcessor)
		if !ok {
			continue // Not all toolsets implement RequestProcessor.
		}
		toolCtx := agent.NewToolContext(ctx, "", nil, nil)
		if err := processor.ProcessRequest(toolCtx, req); err != nil {
			return fmt.Errorf("process request by toolset %q: %w", toolset.Name(), err)
		}
	}
	return nil
}

func newResponseWithEventID(ctx context.Context, resp *model.LLMResponse) *responseWithEventID {
	return &responseWithEventID{resp, platform.NewUUID(ctx)}
}

func (f *Flow) callLLM(ctx agent.InvocationContext, req *model.LLMRequest, stateDelta map[string]any, artifactDelta map[string]int64) iter.Seq2[*responseWithEventID, error] {
	return func(yield func(*responseWithEventID, error) bool) {
		pluginManager := pluginManagerFromContext(ctx)
		if pluginManager != nil {
			cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
			callbackResponse, callbackErr := pluginManager.RunBeforeModelCallback(cctx, req)
			if callbackResponse != nil || callbackErr != nil {
				yield(newResponseWithEventID(ctx, callbackResponse), callbackErr)
				return
			}
		}

		for _, callback := range f.BeforeModelCallbacks {
			cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
			callbackResponse, callbackErr := callback(cctx, req)

			if callbackResponse != nil || callbackErr != nil {
				yield(newResponseWithEventID(ctx, callbackResponse), callbackErr)
				return
			}
		}

		stampAgentNameLabel(ctx, req)

		// TODO: RunLive mode when invocation_context.run_config.support_cfc is true.
		// Streaming mode comes from the invocation context's RunConfig rather than
		// the runconfig context value: agent.Run() may be invoked directly (outside
		// the runner), in which case no runconfig is stored in the Go context and
		// runconfig.FromContext returns nil (issue #586).
		useStream := false
		if rc := ctx.RunConfig(); rc != nil {
			useStream = rc.StreamingMode == agent.StreamingModeSSE
		}

		// Count this call against the invocation's budget before making it. The
		// run config is absent when an agent is run directly rather than through
		// the runner (issue #586), and that imposes no limit.
		if err := runconfig.FromContext(ctx).IncrementAndEnforceLLMCallsLimit(); err != nil {
			yield(nil, err)
			return
		}

		for resp, err := range generateContent(ctx, f.Model, req, useStream) {
			if err != nil {
				cbResp, cbErr := f.runOnModelErrorCallbacks(ctx, req, stateDelta, artifactDelta, err)
				if cbErr != nil {
					yield(nil, cbErr)
					return
				}
				if cbResp == nil {
					yield(nil, err)
					return
				}
				resp = &responseWithEventID{
					LLMResponse: cbResp,
					eventID:     resp.eventID,
				}
				err = cbErr
			}
			// Function call ID is optional in genai API and some models do not use the field.
			// Set it in case after model callbacks use it.
			utils.PopulateClientFunctionCallID(ctx, resp.Content)

			callbackResp, callbackErr := f.runAfterModelCallbacks(ctx, resp.LLMResponse, stateDelta, artifactDelta, err)
			// TODO: check if we should stop iterator on the first error from stream or continue yielding next results.
			if callbackErr != nil {
				yield(nil, callbackErr)
				return
			}

			if callbackResp != nil {
				resp := &responseWithEventID{
					LLMResponse: inheritModelFields(resp.LLMResponse, callbackResp),
					eventID:     resp.eventID,
				}
				if !yield(resp, nil) {
					return
				}
				continue
			}

			// TODO: check if we should stop iterator on the first error from stream or continue yielding next results.
			if err != nil {
				yield(nil, err)
				return
			}

			if !yield(resp, nil) {
				return
			}
		}
	}
}

// inheritModelFields carries fields that describe the model call, rather than
// the response content, from a response onto the after-model callback's
// replacement for it.
//
// A callback that rebuilds the response, for example to scrub its text, is
// still answering the same model call. If the replacement drops Partial, every
// streamed delta looks final: SSE clients render each delta as a complete
// turn and the runner persists each one as a separate session event. If it
// drops TurnComplete, clients never see the turn end. If it drops
// UsageMetadata, the call disappears from token accounting, and context
// caching, which sizes a cache from the previous prompt's token count, never
// creates one. If it drops CacheMetadata, the session loses track of the cache
// the call used: the next turn creates another instead of reusing it.
//
// Partial and TurnComplete are plain bools, so an unset value cannot be told
// apart from an explicit false; a delta is never final while the stream
// continues, so a partial original keeps its replacement partial, and a
// response that ended the turn keeps its replacement ending it. UsageMetadata
// and CacheMetadata set on the replacement are respected. The replacement is
// copied rather than modified, and returned as is when nothing needs filling.
//
// adk-python carries the first three fields but not the cache state
// (flows/llm_flows/core/_finalizer.py, _inherit_unset_model_fields), so a
// callback that replaces every reply leaves it caching nothing.
func inheritModelFields(original, replacement *model.LLMResponse) *model.LLMResponse {
	if original == nil {
		return replacement
	}
	inheritPartial := original.Partial && !replacement.Partial
	inheritTurnComplete := original.TurnComplete && !replacement.TurnComplete
	inheritUsage := original.UsageMetadata != nil && replacement.UsageMetadata == nil
	inheritCache := original.CacheMetadata != nil && replacement.CacheMetadata == nil
	if !inheritPartial && !inheritTurnComplete && !inheritUsage && !inheritCache {
		return replacement
	}
	merged := *replacement
	if inheritPartial {
		merged.Partial = true
	}
	if inheritTurnComplete {
		merged.TurnComplete = true
	}
	if inheritUsage {
		merged.UsageMetadata = original.UsageMetadata
	}
	if inheritCache {
		merged.CacheMetadata = original.CacheMetadata
	}
	return &merged
}

type responseWithEventID struct {
	*model.LLMResponse
	eventID string
}

// generateContent wraps the LLM call with tracing and logging.
// The generate_content span should cover only calls to LLM. Plugins and callbacks should be outside of this span.
func generateContent(ctx agent.InvocationContext, m model.LLM, req *model.LLMRequest, useStream bool) iter.Seq2[*responseWithEventID, error] {
	backend := googlellm.GetGoogleLLMVariant(m)
	params := telemetry.GenerateContentParams{
		ModelName:    m.Name(),
		InvocationID: ctx.InvocationID(),
		Request:      req,
		Backend:      backend,
		Provider:     genaiprovider.Resolve(m, backend),
		Stream:       useStream,
	}
	response := func(r *responseWithEventID) (*model.LLMResponse, string) { return r.LLMResponse, r.eventID }
	return telemetry.InstrumentGenerateContent(ctx, params, response, func(spanCtx context.Context) iter.Seq2[*responseWithEventID, error] {
		ctx := ctx.WithContext(spanCtx)
		return func(yield func(*responseWithEventID, error) bool) {
			// The partial chunks of a streamed response share one event id with
			// the response that completes them. A complete response ends the id,
			// and so does an error, because an on-model-error callback may turn
			// it into a saved event. A new id is drawn when the next response
			// arrives, never ahead of one.
			var eventID string
			for resp, err := range m.GenerateContent(ctx, req, useStream) {
				if resp == nil && err == nil {
					// Third-party model implementations may yield an empty response.
					continue
				}
				if eventID == "" {
					eventID = platform.NewUUID(ctx)
				}
				if !yield(&responseWithEventID{resp, eventID}, err) {
					return
				}
				// resp is non-nil whenever err is nil; the empty case is skipped above.
				if err != nil || !resp.Partial {
					eventID = ""
				}
			}
		}
	})
}

func (f *Flow) runAfterModelCallbacks(ctx agent.InvocationContext, llmResp *model.LLMResponse, stateDelta map[string]any, artifactDelta map[string]int64, llmErr error) (*model.LLMResponse, error) {
	pluginManager := pluginManagerFromContext(ctx)
	if pluginManager != nil {
		cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
		callbackResponse, callbackErr := pluginManager.RunAfterModelCallback(cctx, llmResp, llmErr)
		if callbackResponse != nil || callbackErr != nil {
			return callbackResponse, callbackErr
		}
	}

	for _, callback := range f.AfterModelCallbacks {
		cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
		callbackResponse, callbackErr := callback(cctx, llmResp, llmErr)

		if callbackResponse != nil || callbackErr != nil {
			return callbackResponse, callbackErr
		}
	}

	return nil, nil
}

func (f *Flow) runOnModelErrorCallbacks(ctx agent.InvocationContext, llmReq *model.LLMRequest, stateDelta map[string]any, artifactDelta map[string]int64, llmErr error) (*model.LLMResponse, error) {
	pluginManager := pluginManagerFromContext(ctx)
	if pluginManager != nil {
		cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
		callbackResponse, callbackErr := pluginManager.RunOnModelErrorCallback(cctx, llmReq, llmErr)
		if callbackResponse != nil || callbackErr != nil {
			return callbackResponse, callbackErr
		}
	}

	for _, callback := range f.OnModelErrorCallbacks {
		cctx := icontext.NewCallbackContextWithDelta(ctx, stateDelta, artifactDelta)
		callbackResponse, callbackErr := callback(cctx, llmReq, llmErr)

		if callbackResponse != nil || callbackErr != nil {
			return callbackResponse, callbackErr
		}
	}

	return nil, nil
}

func (f *Flow) postprocess(ctx agent.InvocationContext, req *model.LLMRequest, resp *responseWithEventID) error {
	// apply response processor functions to the response in the configured order.
	for _, processor := range f.ResponseProcessors {
		if err := processor(ctx, req, resp.LLMResponse); err != nil {
			return err
		}
	}
	return nil
}

func (f *Flow) agentToRun(ctx agent.InvocationContext, agentName string) agent.Agent {
	// NOTE: in python, BaseLlmFlow._get_agent_to_run searches the entire agent
	// tree from the root_agent when processing _postprocess_handle_function_calls_async.
	// I think that is strange. In our version, we check the agents included in transferTarget.
	parents := parentmap.FromContext(ctx)
	agents := transferTargets(ctx.Agent(), parents[ctx.Agent().Name()])
	for _, agent := range agents {
		if agent.Name() == agentName {
			return agent
		}
	}
	return nil
}

func (f *Flow) finalizeModelResponseEvent(ctx agent.InvocationContext, resp *responseWithEventID, tools map[string]tool.Tool, stateDelta map[string]any, artifactDelta map[string]int64) *session.Event {
	// FunctionCall & FunctionResponse matching algorithm assumes non-empty function call IDs
	// but function call ID is optional in genai API and some models do not use the field.
	// Generate function call ids. (see functions.populate_client_function_call_id in python SDK)
	utils.PopulateClientFunctionCallID(ctx, resp.Content)

	ev := session.NewEvent(ctx, ctx.InvocationID())
	ev.ID = resp.eventID // TODO change NewEvent to accept event id
	ev.Author = ctx.Agent().Name()
	ev.Branch = ctx.Branch()
	ev.LLMResponse = *resp.LLMResponse
	ev.Actions.StateDelta = stateDelta
	ev.Actions.ArtifactDelta = artifactDelta

	// Populate ev.LongRunningToolIDs
	ev.LongRunningToolIDs = findLongRunningFunctionCallIDs(resp.Content, tools)

	return ev
}

// findLongRunningFunctionCallIDs iterates over the FunctionCalls and
// returns the callIDs of the long running functions
func findLongRunningFunctionCallIDs(c *genai.Content, tools map[string]tool.Tool) []string {
	set := make(map[string]struct{})
	// Iterate over function calls.
	for _, fc := range utils.FunctionCalls(c) {
		if tool, ok := tools[fc.Name]; ok && fc.ID != "" && tool.IsLongRunning() {
			// If the tool exists and is long-running, add its ID to the set.
			set[fc.ID] = struct{}{}
		}
	}
	// Transform the set (map keys) into a slice.
	return slices.Collect(maps.Keys(set))
}

type fakeTool struct {
	name string
}

func (f *fakeTool) Name() string      { return f.name }
func (*fakeTool) Description() string { return "Tool not found" }
func (*fakeTool) IsLongRunning() bool { return false }

var _ tool.Tool = (*fakeTool)(nil)

// newToolNotFoundError creates an error matching the specific Python format
func newToolNotFoundError(toolName string, availableTools []string) error {
	joinedTools := strings.Join(availableTools, ", ")

	return fmt.Errorf(`tool '%s' not found.
Available tools: %s

Possible causes:
  1. LLM hallucinated the function name - review agent instruction clarity
  2. Tool not registered - verify agent.tools list
  3. Name mismatch - check for typos

Suggested fixes:
  - Review agent instruction to ensure tool usage is clear
  - Verify tool is included in agent.tools list
  - Check for typos in function name`, toolName, joinedTools)
}

// toolNotFoundResponse is the function response the model gets for a call to
// toolName when no tool of that name is available and no callback answers
// it. The text is adk-python's, and it tells the model which tools it can
// call instead.
func toolNotFoundResponse(toolName string, availableTools []string) map[string]any {
	available := strings.Join(availableTools, ", ")
	if available == "" {
		available = "none"
	}
	return map[string]any{"error": fmt.Sprintf("Invoking `%s()` failed as no tool with that name is available. The tools you can call are: %s. You could retry, but it is IMPORTANT that you only call a tool from that list.", toolName, available)}
}

type cancelledToolContext struct {
	agent.Context
	// Marker: this is one of ADK's own context types, so the identity procedure
	// asks it rather than reading a session it does not have. Without it the
	// procedure would fall back to the embedded tool context's Session(), which
	// is nil by design, and a streaming tool that re-derives its context would
	// lose the acting user.
	adkcontext.Marker
	cancelCtx context.Context
}

func (c *cancelledToolContext) Done() <-chan struct{} {
	return c.cancelCtx.Done()
}

func (c *cancelledToolContext) Err() error {
	return c.cancelCtx.Err()
}

func (c *cancelledToolContext) Deadline() (deadline time.Time, ok bool) {
	return c.cancelCtx.Deadline()
}

func (c *cancelledToolContext) Value(key any) any {
	// Fails closed rather than dereferencing: this type carries the identity
	// marker, so the identity procedure asks it directly, and that ask can arrive
	// from inside http.RoundTripper where net/http does not recover.
	if c == nil || c.cancelCtx == nil {
		return nil
	}
	return c.cancelCtx.Value(key)
}

// displayableToolResultText renders a tool result as text for the case where
// SkipSummarization suppresses the LLM's own summary of it. It returns
// ok=false for results that carry nothing worth showing: error responses,
// and empty or null results such as those from control-flow-only tools
// (e.g. exitlooptool), which return no meaningful output of their own.
//
// Tools that wrap a single plain-text result under a "result" key (the
// convention used by agenttool) are shown as-is; anything else is rendered
// as JSON so structured results remain readable.
func displayableToolResultText(result map[string]any) (string, bool) {
	if len(result) == 0 {
		return "", false
	}
	if _, isErr := result["error"]; isErr {
		return "", false
	}
	if len(result) == 1 {
		if v, ok := result["result"]; ok {
			if v == nil {
				return "", false
			}
			if text, ok := v.(string); ok {
				return text, text != ""
			}
		}
	}
	b, err := marshalJSONNoHTMLEscape(result)
	if err != nil {
		return "", false
	}
	return string(b), true
}

// marshalJSONNoHTMLEscape is json.Marshal without HTML-escaping the output.
// json.Marshal escapes '<', '>' and '&' (e.g. a URL's "&" becomes "&"),
// which is meant for embedding JSON in HTML but only hurts readability of
// text meant for a chat transcript.
func marshalJSONNoHTMLEscape(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimRight(buf.Bytes(), "\n"), nil
}

// handleFunctionCalls calls the functions and returns the function response event.
//
// TODO: accept filters to include/exclude function calls.
// TODO: check feasibility of running tool.Run concurrently.
func (f *Flow) handleFunctionCalls(ctx agent.InvocationContext, toolsDict map[string]tool.Tool, resp *model.LLMResponse, toolConfirmations map[string]*toolconfirmation.ToolConfirmation, liveSess agent.LiveSession) (mergedEvent *session.Event, err error) {
	fnCalls := utils.FunctionCalls(resp.Content)
	// adk-python lists tools in declaration order; toolsDict is a map, so the
	// names are sorted to keep the not-found error text deterministic.
	toolNames := slices.Sorted(maps.Keys(toolsDict))

	// Merged span for parallel tool calls - create only if there is more than one tool call.
	if len(fnCalls) > 1 {
		mergedCtx, mergedToolCallSpan := telemetry.StartTrace(ctx, "execute_tool (merged)")
		ctx = ctx.WithContext(mergedCtx)
		defer func() {
			telemetry.TraceMergedToolCallsResult(mergedToolCallSpan, mergedEvent, err)
			mergedToolCallSpan.End()
		}()
	}

	fnResponseEvents := make([]*session.Event, len(fnCalls))

	// Tool calls run via the context's task runner: concurrent goroutines by
	// default, or a caller-installed runner (platform.WithTaskRunner).
	tasks := make([]func(context.Context), len(fnCalls))
	for i, fnCall := range fnCalls {
		tasks[i] = func(taskCtx context.Context) {
			sctx, span := telemetry.StartExecuteToolSpan(taskCtx, telemetry.StartExecuteToolSpanParams{
				ToolName: fnCall.Name,
				Args:     fnCall.Args,
			})
			defer span.End()
			toolCallCtx := ctx.WithContext(sctx)
			var confirmation *toolconfirmation.ToolConfirmation
			if toolConfirmations != nil {
				confirmation = toolConfirmations[fnCall.ID]
			}
			toolCtx := agent.NewToolContext(toolCallCtx, fnCall.ID, &session.EventActions{StateDelta: make(map[string]any)}, confirmation)
			// The callbacks and the tool may edit the arguments; the function
			// call event keeps the ones the model sent. A call without args
			// reaches them as an empty map, so a tool that returns its args, as
			// set_model_response does, returns an object rather than nil.
			args := cloneArgs(fnCall.Args)

			var result map[string]any
			var curTool tool.Tool
			if fnCall.Name == "stop_streaming" {
				funcToStop, _ := fnCall.Args["function_name"].(string)
				var status string
				if impl, ok := liveSess.(*liveSessionImpl); ok && impl.CancelAllStreamingTools(funcToStop) {
					status = fmt.Sprintf("Successfully stopped all running instances of %s", funcToStop)
				} else {
					status = fmt.Sprintf("No active streaming function named %s found", funcToStop)
				}
				result = map[string]any{"status": status}
			} else {
				var found bool
				curTool, found = toolsDict[fnCall.Name]
				if !found {
					// Before-tool callbacks may answer a call to a tool that does not
					// exist. Their answer then goes through the on-tool-error and
					// after-tool callbacks, as for a tool that exists.
					missing := &fakeTool{name: fnCall.Name}
					var err error
					result, err = f.runBeforeToolCallbacks(toolCtx, missing, args)
					if result != nil || err != nil {
						result = f.finishToolCall(toolCtx, missing, args, result, err)
					} else {
						// Nothing answered and no tool runs, so the after-tool
						// callbacks are skipped.
						lookupErr := newToolNotFoundError(fnCall.Name, toolNames)
						result, err = f.runOnToolErrorCallbacks(toolCtx, missing, args, lookupErr)
						switch {
						case err == lookupErr: // No on-tool-error callback answered.
							result = toolNotFoundResponse(fnCall.Name, toolNames)
						case err != nil:
							errText, _ := toolinternal.ModelErrorText(fnCall.Name, err)
							result = map[string]any{"error": errText}
						}
					}
				} else if streamTool, ok := curTool.(toolinternal.StreamingFunctionTool); ok {
					// A streaming tool goes through the same callback pipeline as
					// a plain function tool, in live mode and outside it, as it
					// does in adk-python. A callback that answers the call or
					// fails it keeps the stream from starting.
					response, cbErr := f.runBeforeToolCallbacks(toolCtx, streamTool, args)
					switch {
					case response != nil || cbErr != nil:
						// A callback answered the call, so the tool never runs.
						result = f.finishToolCall(toolCtx, streamTool, args, response, cbErr)
					case liveSess != nil:
						cancelCtx, cancel := toolCtx.WithAgentCancel()
						cancelToolCtx := &cancelledToolContext{
							Context:   toolCtx,
							cancelCtx: cancelCtx,
						}
						liveImpl, _ := liveSess.(*liveSessionImpl)
						// The stream outlives this call, so it gets its own copy
						// of the arguments: the before-tool callbacks' rewrites
						// reach it, but a callback that keeps args, or an
						// after-tool callback that edits them, never shares a
						// map with the background goroutine.
						streamArgs := cloneArgs(args)
						// Registering before the after-tool callbacks run keeps a
						// stop_streaming call from the same batch able to find
						// this one, as it was before the callbacks ran here.
						if liveImpl != nil {
							liveImpl.RegisterStreamingTool(streamTool.Name(), fnCall.ID, cancel)
						}
						// The after-tool callbacks see the pending-result
						// placeholder the model gets, and one that fails the call
						// stops the stream before it starts.
						pending := map[string]any{"status": "The function is running asynchronously and the results are pending."}
						response, cbErr := f.finishToolCallResult(toolCtx, streamTool, args, pending, nil)
						if cbErr != nil {
							if liveImpl != nil {
								liveImpl.UnregisterStreamingTool(streamTool.Name(), fnCall.ID)
							}
							cancel()
							errText, _ := toolinternal.ModelErrorText(streamTool.Name(), cbErr)
							result = map[string]any{"error": errText}
							break
						}
						result = response
						// A stop_streaming call in the same batch can run while
						// the after-tool callbacks do. It finds this tool
						// registered, cancels it and reports success, so the
						// stream must not start once they return.
						if cancelCtx.Err() != nil {
							if liveImpl != nil {
								liveImpl.UnregisterStreamingTool(streamTool.Name(), fnCall.ID)
							}
							break
						}
						if liveImpl != nil {
							liveImpl.expectPendingSent(fnCall.ID)
						}
						go func() {
							defer func() {
								if liveImpl != nil {
									liveImpl.UnregisterStreamingTool(streamTool.Name(), fnCall.ID)
								}
								cancel()
							}()
							waited := false
							for chunk, err := range recoverStreamPanic(streamTool, cancelToolCtx, streamArgs) {
								select {
								case <-cancelCtx.Done():
									return
								default:
								}
								// Hold every follow-up until this call's pending response has
								// reached the model, so the model never sees "pending" last.
								if !waited {
									waited = true
									if impl, ok := liveSess.(*liveSessionImpl); ok && !impl.waitPendingSent(cancelCtx, fnCall.ID) {
										return
									}
								}
								if err != nil {
									errorContent := &genai.Content{
										Role: "user",
										Parts: []*genai.Part{
											{
												FunctionResponse: &genai.FunctionResponse{
													ID:   fnCall.ID,
													Name: streamTool.Name(),
													Response: map[string]any{
														"error": streamingToolErrorMessage(streamTool.Name(), err),
													},
												},
											},
										},
									}
									// The send error has nowhere to go: this goroutine has no caller,
									// and a failed send means the session is already closing.
									_ = liveSess.Send(agent.LiveRequest{Content: errorContent})
									return
								}
								updatedContent := &genai.Content{
									Role: "user",
									Parts: []*genai.Part{
										{
											Text: fmt.Sprintf("Function %s returned: %s", streamTool.Name(), chunk),
										},
									},
								}
								if err := liveSess.Send(agent.LiveRequest{Content: updatedContent}); err != nil {
									fmt.Printf("Failed to send content from streaming tool %s: %v\n", streamTool.Name(), err) //nolint:forbidigo // pre-slog call site
									return
								}
							}
						}()
					default:
						var sb strings.Builder
						var runErr error
						for chunk, err := range recoverStreamPanic(streamTool, toolCtx, args) {
							if err != nil {
								runErr = err
								break
							}
							sb.WriteString(chunk)
						}
						var streamed map[string]any
						if runErr == nil {
							streamed = map[string]any{"result": sb.String()}
						}
						result = f.finishToolCall(toolCtx, streamTool, args, streamed, runErr)
					}
				} else if funcTool, ok := curTool.(toolinternal.FunctionTool); !ok {
					err := newToolNotFoundError(fnCall.Name, toolNames)
					result, err = f.runOnToolErrorCallbacks(toolCtx, &fakeTool{name: fnCall.Name}, args, err)
					if err != nil {
						errText, _ := toolinternal.ModelErrorText(fnCall.Name, err)
						result = map[string]any{"error": errText}
					}
				} else {
					result = f.callTool(toolCtx, funcTool, args)
				}
			}

			if result == nil {
				if d, ok := curTool.(toolinternal.ResponseDeferrer); ok && d.DefersResponse() {
					return
				}
				if curTool != nil && curTool.IsLongRunning() {
					return
				}
				result = map[string]any{"result": nil}
			}

			parts := []*genai.Part{
				{
					FunctionResponse: &genai.FunctionResponse{
						ID:       fnCall.ID,
						Name:     fnCall.Name,
						Response: result,
					},
				},
			}
			// SkipSummarization causes the parent agent loop to terminate on this
			// event (see session.Event.IsFinalResponse) without the LLM ever
			// seeing the function response. Since most UIs don't render function
			// response parts, attach the result as a visible text part so it
			// isn't silently dropped from the terminal event.
			//
			// This only applies to tools that opt in via
			// SkipSummarizationResultDisplayer (agenttool): SkipSummarization is
			// also set by tools whose result is an internal detail never meant
			// for display - e.g. a pending tool confirmation (see
			// RequestedToolConfirmations above) or a UI/widget tool's
			// acknowledgement - and those must not have their result leaked into
			// a visible text part.
			if actions := toolCtx.Actions(); actions.SkipSummarization {
				if displayer, ok := curTool.(toolinternal.SkipSummarizationResultDisplayer); ok && displayer.DisplayResultOnSkipSummarization() {
					if text, ok := displayableToolResultText(result); ok {
						parts = append(parts, &genai.Part{Text: text})
					}
				}
			}

			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.LLMResponse = model.LLMResponse{
				Content: &genai.Content{
					Role:  "user",
					Parts: parts,
				},
			}
			ev.Author = ctx.Agent().Name()
			ev.Branch = ctx.Branch()
			ev.Actions = *toolCtx.Actions()
			// A tool handler holds this EventActions for the whole call, and
			// everything on it lands on the persisted event. Compaction is the
			// framework's to write: see session.EventActions.Compaction.
			ev.Actions.Compaction = nil

			traceTool := curTool
			if traceTool == nil {
				traceTool = &fakeTool{name: fnCall.Name}
			}
			var toolErr error
			resultErr := result["error"]
			if resultErr != nil {
				if err, ok := resultErr.(error); ok {
					toolErr = err
				} else if errStr, ok := resultErr.(string); ok {
					toolErr = errors.New(errStr)
				}
			}
			telemetry.TraceToolResult(span, telemetry.TraceToolResultParams{
				Description:   traceTool.Description(),
				ResponseEvent: ev,
				Error:         toolErr,
			})

			fnResponseEvents[i] = ev
		}
	}
	platform.RunTasks(ctx, tasks)
	mergedEvent, err = mergeParallelFunctionResponseEvents(fnResponseEvents)
	if err != nil {
		return mergedEvent, err
	}
	return mergedEvent, nil
}

func (f *Flow) runOnToolErrorCallbacks(toolCtx agent.Context, tool tool.Tool, fArgs map[string]any, err error) (map[string]any, error) {
	return recoverToolPanic(toolCtx, tool.Name(), "OnToolError", func() (map[string]any, error) {
		pluginManager := pluginManagerFromContext(toolCtx)
		if pluginManager != nil {
			result, err := pluginManager.RunOnToolErrorCallback(toolCtx, tool, fArgs, err)
			if result != nil || err != nil {
				return result, err
			}
		}
		return f.invokeOnToolErrorCallbacks(toolCtx, tool, fArgs, err)
	})
}

// recoverToolPanic runs one step of a tool call and turns a panic in it into
// the error a panicking function tool returns, so that the step fails the call
// instead of ending the process. callback is the kind of callback the step
// runs, or empty when it runs the tool itself.
//
// adk-python ends the run when one of these steps raises, unless the step runs
// the tool and an on_tool_error callback answers, and cancels the calls of the
// turn that are still running. ADK Go fails only this call, because an error
// from a tool callback already becomes the call's function response.
//
// The error is also recorded on the tool's span when content capture on spans
// is enabled, because callbacks are optional. A panic recovered inside a tool
// built with functiontool, or inside recoverStreamPanic, does not reach this
// function and is not recorded here.
func recoverToolPanic(toolCtx agent.Context, toolName, callback string, step func() (map[string]any, error)) (result map[string]any, err error) {
	defer func() {
		if r := recover(); r != nil {
			stack := debug.Stack()
			var panicErr *toolinternal.PanicError
			if callback == "" {
				panicErr = toolinternal.NewPanicError(toolName, r, stack)
			} else {
				panicErr = toolinternal.NewCallbackPanicError(callback, toolName, r, stack)
			}
			telemetry.RecordPanic(trace.SpanFromContext(toolCtx), panicErr)
			result, err = nil, panicErr
		}
	}()
	return step()
}

// recoverStreamPanic returns the stream of streamTool with a panic in it turned
// into the error a panicking streaming function tool yields.
func recoverStreamPanic(streamTool toolinternal.StreamingFunctionTool, toolCtx agent.Context, args any) iter.Seq2[string, error] {
	return func(yield func(string, error) bool) {
		// Consumer panics must propagate, and a stopped consumer cannot receive errors.
		canYield := true
		callerYield := yield
		yield = func(chunk string, err error) bool {
			canYield = false
			canYield = callerYield(chunk, err)
			return canYield
		}
		defer func() {
			if r := recover(); r != nil {
				if !canYield {
					panic(r)
				}
				yield("", toolinternal.NewPanicError(streamTool.Name(), r, debug.Stack()))
			}
		}()
		streamTool.RunStream(toolCtx, args)(yield)
	}
}

func (f *Flow) runBeforeToolCallbacks(toolCtx agent.Context, tool tool.Tool, fArgs map[string]any) (map[string]any, error) {
	return recoverToolPanic(toolCtx, tool.Name(), "BeforeTool", func() (map[string]any, error) {
		if pluginManager := pluginManagerFromContext(toolCtx); pluginManager != nil {
			if result, err := pluginManager.RunBeforeToolCallback(toolCtx, tool, fArgs); result != nil || err != nil {
				return result, err
			}
		}
		return f.invokeBeforeToolCallbacks(toolCtx, tool, fArgs)
	})
}

func (f *Flow) callTool(toolCtx agent.Context, tool toolinternal.FunctionTool, fArgs map[string]any) map[string]any {
	response, err := f.runBeforeToolCallbacks(toolCtx, tool, fArgs)
	if response == nil && err == nil {
		response, err = recoverToolPanic(toolCtx, tool.Name(), "", func() (map[string]any, error) {
			return tool.Run(toolCtx, fArgs)
		})
	}
	return f.finishToolCall(toolCtx, tool, fArgs, response, err)
}

// finishToolCall passes the error of a tool call to the on-tool-error
// callbacks and its outcome to the after-tool callbacks, and returns the
// function response for the model.
func (f *Flow) finishToolCall(toolCtx agent.Context, tool tool.Tool, fArgs, response map[string]any, err error) map[string]any {
	response, err = f.finishToolCallResult(toolCtx, tool, fArgs, response, err)
	if err != nil {
		errText, _ := toolinternal.ModelErrorText(tool.Name(), err)
		return map[string]any{"error": errText}
	}
	return response
}

// finishToolCallResult is finishToolCall without the final step of turning an
// error into a function response, for a caller that acts on the error itself:
// a live streaming tool does not start when a callback has failed its call.
func (f *Flow) finishToolCallResult(toolCtx agent.Context, tool tool.Tool, fArgs, response map[string]any, err error) (map[string]any, error) {
	pluginManager := pluginManagerFromContext(toolCtx)
	var errorResponse map[string]any
	var cbErr error
	if err != nil {
		errorResponse, cbErr = f.runOnToolErrorCallbacks(toolCtx, tool, fArgs, err)
	}
	if errorResponse != nil || cbErr != nil {
		response = errorResponse
		err = cbErr
	}

	var alteredResponse map[string]any
	var alteredErr error
	if pluginManager != nil {
		alteredResponse, alteredErr = recoverToolPanic(toolCtx, tool.Name(), "AfterTool", func() (map[string]any, error) {
			return pluginManager.RunAfterToolCallback(toolCtx, tool, fArgs, response, err)
		})
	}
	if alteredResponse == nil && alteredErr == nil {
		alteredResponse, alteredErr = recoverToolPanic(toolCtx, tool.Name(), "AfterTool", func() (map[string]any, error) {
			return f.invokeAfterToolCallbacks(toolCtx, tool, fArgs, response, err)
		})
	}
	if alteredResponse != nil || alteredErr != nil {
		response = alteredResponse
		err = alteredErr
	}

	return response, err
}

// cloneArgs returns a copy of a function call's arguments for the callbacks
// and the tool to edit. Nested map[string]any and []any values, the shapes
// decoded JSON arguments hold, are copied too; other values are shared. A nil
// map becomes an empty one, so a callback can add an argument to a call that
// had none.
func cloneArgs(args map[string]any) map[string]any {
	out := make(map[string]any, len(args))
	for k, v := range args {
		out[k] = cloneArgValue(v)
	}
	return out
}

func cloneArgValue(v any) any {
	switch t := v.(type) {
	case map[string]any:
		if t == nil {
			return t
		}
		return cloneArgs(t)
	case []any:
		if t == nil {
			return t
		}
		out := make([]any, len(t))
		for i, e := range t {
			out[i] = cloneArgValue(e)
		}
		return out
	}
	return v
}

func (f *Flow) invokeBeforeToolCallbacks(toolCtx agent.Context, tool tool.Tool, fArgs map[string]any) (map[string]any, error) {
	for _, callback := range f.BeforeToolCallbacks {
		result, err := callback(toolCtx, tool, fArgs)
		if err != nil {
			return nil, err
		}
		// When a list of callbacks is provided, the callbacks will be called in the
		// order they are listed while a callback returns nil.
		if result != nil {
			return result, nil
		}
	}
	return nil, nil
}

func (f *Flow) invokeAfterToolCallbacks(toolCtx agent.Context, tool tool.Tool, fArgs, fResult map[string]any, fErr error) (map[string]any, error) {
	for _, callback := range f.AfterToolCallbacks {
		result, err := callback(toolCtx, tool, fArgs, fResult, fErr)
		if err != nil {
			return nil, err
		}
		// When a list of callbacks is provided, the callbacks will be called in the
		// order they are listed while a callback returns nil.
		if result != nil {
			return result, nil
		}
	}
	// If no callback returned a result/error, return the original result/error.
	return fResult, fErr
}

func (f *Flow) invokeOnToolErrorCallbacks(toolCtx agent.Context, tool tool.Tool, fArgs map[string]any, fErr error) (map[string]any, error) {
	for _, callback := range f.OnToolErrorCallbacks {
		result, err := callback(toolCtx, tool, fArgs, fErr)
		if err != nil {
			return nil, err
		}
		// When a list of callbacks is provided, the callbacks will be called in the
		// order they are listed while a callback returns nil.
		if result != nil {
			return result, nil
		}
	}
	// If no callback returned a result/error, return the original result/error.
	return nil, fErr
}

// streamingToolErrorMessage preserves only framework errors in live mode raised before the
// handler runs. Custom tools need not use ADK's handler wrapper, so unknown
// errors must also be sanitized, as in adk-python's _live_caller.
func streamingToolErrorMessage(toolName string, err error) string {
	if before, ok := err.(*toolerror.BeforeHandler); ok {
		return before.Error()
	}
	return streamingToolInternalError(toolName)
}

// streamingToolInternalError is the generic FunctionResponse error text for a
// failed streaming tool. Panic values, handler errors and stacks stay out of
// the model-facing payload (parity with adk-python _live_caller).
func streamingToolInternalError(toolName string) string {
	return fmt.Sprintf("Invoking `%s()` failed with an internal error.", toolName)
}

func mergeParallelFunctionResponseEvents(events []*session.Event) (*session.Event, error) {
	switch len(events) {
	case 0:
		return nil, nil
	case 1:
		return events[0], nil
	}
	var parts []*genai.Part
	var actions *session.EventActions
	var result *session.Event // first non-nil event, reused as the merged result
	for _, ev := range events {
		if ev == nil || ev.LLMResponse.Content == nil {
			continue
		}
		if result == nil {
			result = ev
		}
		parts = append(parts, ev.LLMResponse.Content.Parts...)
		actions = mergeEventActions(actions, &ev.Actions)
	}
	// All entries were nil (e.g. every call was long-running/deferred).
	if result == nil {
		return nil, nil
	}
	result.LLMResponse = model.LLMResponse{
		Content: &genai.Content{
			Role:  "user",
			Parts: parts,
		},
	}
	result.Actions = *actions
	return result, nil
}

func mergeEventActions(base, other *session.EventActions) *session.EventActions {
	// flows/llm_flows/functions.py merge_parallel_function_response_events
	if other == nil {
		return base
	}
	if base == nil {
		return other
	}
	if other.SkipSummarization {
		base.SkipSummarization = true
	}
	if other.TransferToAgent != "" {
		base.TransferToAgent = other.TransferToAgent
	}
	if other.Escalate {
		base.Escalate = true
	}
	if other.StateDelta != nil {
		base.StateDelta = deepMergeMap(base.StateDelta, other.StateDelta)
	}
	if other.ArtifactDelta != nil {
		base.ArtifactDelta = mergeArtifactDeltas(base.ArtifactDelta, other.ArtifactDelta)
	}
	if other.RequestedToolConfirmations != nil {
		if base.RequestedToolConfirmations == nil {
			base.RequestedToolConfirmations = make(map[string]toolconfirmation.ToolConfirmation)
		}
		maps.Copy(base.RequestedToolConfirmations, other.RequestedToolConfirmations)
	}
	if other.RequestedAuthConfigs != nil {
		if base.RequestedAuthConfigs == nil {
			base.RequestedAuthConfigs = make(map[string]toolauth.Config)
		}
		maps.Copy(base.RequestedAuthConfigs, other.RequestedAuthConfigs)
	}
	return base
}

// mergeArtifactDeltas merges artifact deltas, preferring higher versions.
// This is a deliberate divergance from adk-python which uses last-write-wins.
func mergeArtifactDeltas(dst, src map[string]int64) map[string]int64 {
	if dst == nil {
		return maps.Clone(src)
	}
	for key, value := range src {
		if dstVal, ok := dst[key]; ok {
			dst[key] = max(dstVal, value)
		} else {
			dst[key] = value
		}
	}
	return dst
}

func deepMergeMap(dst, src map[string]any) map[string]any {
	if dst == nil {
		dst = make(map[string]any)
	}
	for key, value := range src {
		if srcMap, ok := value.(map[string]any); ok {
			if dstMap, ok := dst[key].(map[string]any); ok {
				dst[key] = deepMergeMap(dstMap, srcMap)
				continue
			}
		}
		dst[key] = value
	}
	return dst
}

func pluginManagerFromContext(ctx context.Context) pluginManager {
	m, ok := ctx.Value(plugincontext.PluginManagerCtxKey).(pluginManager)
	if !ok {
		return nil
	}
	return m
}

type pluginManager interface {
	RunBeforeModelCallback(cctx agent.Context, llmRequest *model.LLMRequest) (*model.LLMResponse, error)
	RunAfterModelCallback(cctx agent.Context, llmResponse *model.LLMResponse, llmResponseError error) (*model.LLMResponse, error)
	RunOnModelErrorCallback(ctx agent.Context, llmRequest *model.LLMRequest, llmResponseError error) (*model.LLMResponse, error)
	RunBeforeToolCallback(ctx agent.Context, t tool.Tool, args map[string]any) (map[string]any, error)
	RunAfterToolCallback(ctx agent.Context, t tool.Tool, args, result map[string]any, err error) (map[string]any, error)
	RunOnToolErrorCallback(ctx agent.Context, t tool.Tool, args map[string]any, err error) (map[string]any, error)
}

// Asserted rather than left to the [adkcontext.Marker] embed: dropping the embed
// would also drop the import, breaking the build for an unrelated reason. This
// fails on the type.
var _ adkcontext.Source = (*cancelledToolContext)(nil)
