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
	// done is closed when the tool's goroutine has returned.
	done <-chan struct{}
}

type liveSendRequest struct {
	req agent.LiveRequest
	ack chan error
}

type liveSessionImpl struct {
	inputCh     chan agent.LiveRequest
	sendCh      chan liveSendRequest
	onSend      func(agent.LiveRequest) error
	outputCh    chan eventOrError
	done        chan struct{}
	closeOnce   sync.Once
	audioMgr    *AudioCacheManager
	mu          sync.Mutex
	activeTools map[string][]activeTask
	// finalErr buffers one terminal error for recvIter to deliver after
	// done is closed: the iterator cannot rely on outputCh (unbuffered)
	// once Close has been called, because the consumer may be parked in Send.
	finalMu  sync.Mutex
	finalErr error
	// cancelRun cancels the context of the run's processors and tool calls;
	// stop calls it. Nil until RunLive starts the run.
	cancelRun context.CancelCauseFunc
	// finished is closed by the flow goroutine once it, and every goroutine it
	// started for a connection, has returned. It is nil for a session whose
	// run was never started, so that Close has nothing to wait for.
	finished chan struct{}
	// closeCalled is set by Close before it tears the session down. The
	// stream then ends without waiting for finished: Close is what waits.
	closeCalled atomic.Bool
	// liveQueue holds the caller's LiveRequestQueue on direct-queue runs so
	// Send enqueues onto it instead of inputCh.
	liveQueue *agent.LiveRequestQueue
	// consumedClose is set once a close sentinel (LiveRequest{Close: true}) has
	// been accepted by this session's sender.
	consumedClose atomic.Bool

	// A live transfer hands the session to the target agent's session in
	// three steps. beginHandoff closes handoffCh when the consumer receives
	// the transfer's function response event: the connection's sender stops
	// reading requests, and a Send made from then on waits. completeHandoff
	// stores the target's session in childSess and closes handoffDone: the
	// waiting Sends, and every later Send, Close and ConsumedQueueClose, go
	// to childSess. abortHandoff closes handoffDone without a target, which
	// refuses the waiting Sends with io.EOF.
	handoffCh       chan struct{}
	handoffDone     chan struct{}
	handoffOnce     sync.Once
	handoffDoneOnce sync.Once
	// delegateMu guards childSess. It is never held across a call of
	// childSess or a channel wait.
	delegateMu sync.Mutex
	childSess  agent.LiveSession
}

var errLiveHandedOff = errors.New("live session handed off")

const (
	liveHandoffSettle   = 100 * time.Millisecond
	toolShutdownTimeout = time.Second
)

type liveFlushRequest struct {
	content *genai.Content
	ack     chan error
}

type liveHandoff struct {
	respEvID      string
	target        string
	respContent   *genai.Content
	taskCompleted bool
}

var errLiveSessionClosed = errors.New("live session closed")

func liveSessionClosed(ctx context.Context) bool {
	return errors.Is(context.Cause(ctx), errLiveSessionClosed)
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

func (s *liveSessionImpl) RegisterStreamingTool(toolName, callID string, cancel context.CancelFunc, done <-chan struct{}) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.activeTools == nil {
		s.activeTools = make(map[string][]activeTask)
	}
	s.activeTools[toolName] = append(s.activeTools[toolName], activeTask{
		callID: callID,
		cancel: cancel,
		done:   done,
	})
}

func (s *liveSessionImpl) UnregisterStreamingTool(toolName string, done <-chan struct{}) {
	s.mu.Lock()
	defer s.mu.Unlock()
	tasks := s.activeTools[toolName]
	i := slices.IndexFunc(tasks, func(task activeTask) bool { return task.done == done })
	if i < 0 {
		return
	}
	tasks = slices.Delete(tasks, i, i+1)
	if len(tasks) == 0 {
		delete(s.activeTools, toolName)
		return
	}
	s.activeTools[toolName] = tasks
}

func (s *liveSessionImpl) stopStreamingTools(ctx context.Context, toolName string) (found, timedOut bool, err error) {
	s.mu.Lock()
	tasks := slices.Clone(s.activeTools[toolName])
	for _, task := range tasks {
		task.cancel()
	}
	s.mu.Unlock()
	if len(tasks) == 0 {
		return false, false, nil
	}
	dones := make([]<-chan struct{}, len(tasks))
	for i, task := range tasks {
		dones[i] = task.done
	}
	if !awaitStreamingTools(ctx, dones, toolShutdownTimeout) && ctx.Err() != nil {
		return true, false, context.Cause(ctx)
	}
	for _, done := range dones {
		select {
		case <-done:
		default:
			timedOut = true
		}
	}
	return true, timedOut, nil
}

func (s *liveSessionImpl) cancelAllStreamingTools() []<-chan struct{} {
	s.mu.Lock()
	defer s.mu.Unlock()
	var dones []<-chan struct{}
	for name, tasks := range s.activeTools {
		for _, task := range tasks {
			task.cancel()
			if task.done != nil {
				dones = append(dones, task.done)
			}
		}
		delete(s.activeTools, name)
	}
	return dones
}

func (s *liveSessionImpl) shutdownStreamingTools(unawaited []<-chan struct{}) {
	awaitStreamingTools(context.Background(), slices.Concat(unawaited, s.cancelAllStreamingTools()), toolShutdownTimeout)
}

func awaitStreamingTools(ctx context.Context, dones []<-chan struct{}, limit time.Duration) bool {
	if len(dones) == 0 {
		return true
	}
	t := time.NewTimer(limit)
	defer t.Stop()
	for _, done := range dones {
		if done == nil {
			continue
		}
		select {
		case <-done:
		case <-t.C:
			return false
		case <-ctx.Done():
			return false
		}
	}
	return true
}

type eventOrError struct {
	event         *session.Event
	err           error
	ack           chan struct{}
	ackOnContinue bool
	onReceive     func()
}

func newLiveSessionImpl() *liveSessionImpl {
	return &liveSessionImpl{
		inputCh:     make(chan agent.LiveRequest),
		outputCh:    make(chan eventOrError),
		done:        make(chan struct{}),
		audioMgr:    NewAudioCacheManager(),
		handoffCh:   make(chan struct{}),
		handoffDone: make(chan struct{}),
	}
}

func (s *liveSessionImpl) ConsumedQueueClose() bool {
	if s.consumedClose.Load() {
		return true
	}
	child, ok := s.getChildSession().(interface{ ConsumedQueueClose() bool })
	return ok && child.ConsumedQueueClose()
}

func (s *liveSessionImpl) beginHandoff() {
	s.handoffOnce.Do(func() { close(s.handoffCh) })
}

func (s *liveSessionImpl) handoffStarted() bool {
	select {
	case <-s.handoffCh:
		return true
	default:
		return false
	}
}

func (s *liveSessionImpl) completeHandoff(child agent.LiveSession) {
	s.delegateMu.Lock()
	closed := s.closeCalled.Load()
	if !closed {
		s.childSess = child
	}
	s.delegateMu.Unlock()
	if closed {
		_ = child.Close()
	}
	s.handoffDoneOnce.Do(func() { close(s.handoffDone) })
}

func (s *liveSessionImpl) abortHandoff() {
	s.handoffDoneOnce.Do(func() { close(s.handoffDone) })
}

func (s *liveSessionImpl) getChildSession() agent.LiveSession {
	s.delegateMu.Lock()
	defer s.delegateMu.Unlock()
	return s.childSess
}

func (s *liveSessionImpl) sendAfterHandoff(req agent.LiveRequest) (bool, error) {
	select {
	case <-s.handoffDone:
	case <-s.done:
		return false, io.EOF
	}
	child := s.getChildSession()
	if child == nil {
		return false, io.EOF
	}
	return sendAndRecordTo(child, req)
}

func sendAndRecordTo(sess agent.LiveSession, req agent.LiveRequest) (bool, error) {
	if r, ok := sess.(interface {
		SendAndRecord(agent.LiveRequest) (bool, error)
	}); ok {
		return r.SendAndRecord(req)
	}
	return false, sess.Send(req)
}

func (s *liveSessionImpl) Send(req agent.LiveRequest) error {
	_, err := s.SendAndRecord(req)
	return err
}

func (s *liveSessionImpl) SendAndRecord(req agent.LiveRequest) (bool, error) {
	select {
	case <-s.done:
		return false, io.EOF
	default:
	}
	if child := s.getChildSession(); child != nil {
		return sendAndRecordTo(child, req)
	}
	orig := req
	if err := utils.PrepareLiveRequest(&req); err != nil {
		return false, err
	}
	if s.liveQueue != nil {
		s.liveQueue.Send(req)
		return false, nil
	}
	if s.handoffStarted() {
		return s.sendAfterHandoff(orig)
	}
	if s.sendCh != nil {
		ack := make(chan error, 1)
		select {
		case s.sendCh <- liveSendRequest{req: req, ack: ack}:
		case <-s.handoffCh:
			return s.sendAfterHandoff(orig)
		case <-s.done:
			return false, io.EOF
		}
		err := <-ack
		if errors.Is(err, errLiveHandedOff) {
			return s.sendAfterHandoff(orig)
		}
		return err == nil && s.onSend != nil, err
	}
	select {
	case s.inputCh <- req:
		if req.Close {
			s.consumedClose.Store(true)
		}
		return false, nil
	case <-s.handoffCh:
		return s.sendAfterHandoff(orig)
	case <-s.done:
		return false, io.EOF
	}
}

func (s *liveSessionImpl) sendInternal(ctxDone <-chan struct{}, req agent.LiveRequest) error {
	select {
	case <-s.done:
		return io.EOF
	case <-ctxDone:
		return context.Canceled
	default:
	}
	if err := utils.PrepareLiveRequest(&req); err != nil {
		return err
	}
	select {
	case s.inputCh <- req:
		if req.Close {
			s.consumedClose.Store(true)
		}
		return nil
	case <-ctxDone:
		return context.Canceled
	case <-s.done:
		return io.EOF
	}
}

func (s *liveSessionImpl) runEnded() bool {
	select {
	case <-s.done:
		return true
	default:
		return false
	}
}

func (s *liveSessionImpl) yieldWithAck(yield func(*session.Event, error) bool, res eventOrError) bool {
	if res.ack == nil {
		return yield(res.event, res.err)
	}
	endedBefore := s.runEnded()
	ok := yield(res.event, res.err)
	if (!res.ackOnContinue || ok) && (endedBefore || !s.runEnded()) {
		close(res.ack)
	}
	return ok
}

func (s *liveSessionImpl) recvIter() iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		for {
			select {
			case res := <-s.outputCh:
				if res.onReceive != nil {
					res.onReceive()
				}
				if !s.yieldWithAck(yield, res) {
					return
				}
			case <-s.done:
				if s.finished != nil && !s.closeCalled.Load() {
					<-s.finished
				}
				if err := s.takeFinalError(); err != nil {
					_ = yield(nil, err)
				}
				return
			}
		}
	}
}

func (s *liveSessionImpl) Close() error {
	s.closeCalled.Store(true)
	s.stop(errLiveSessionClosed)
	if child := s.getChildSession(); child != nil {
		_ = child.Close()
	}
	if s.finished != nil {
		<-s.finished
	}
	return nil
}

func (s *liveSessionImpl) stop(cause error) {
	s.closeOnce.Do(func() {
		close(s.done)
		if s.cancelRun != nil {
			s.cancelRun(cause)
		}
	})
}

func (s *liveSessionImpl) pushEvent(ev *session.Event) bool {
	return s.pushEventWithAck(ev, nil)
}

func (s *liveSessionImpl) pushEventWithAck(ev *session.Event, ack chan struct{}) bool {
	select {
	case s.outputCh <- eventOrError{event: ev, ack: ack}:
		return true
	case <-s.done:
		return false
	}
}

func (s *liveSessionImpl) pushEventWithContinueAck(ev *session.Event, ack chan struct{}) bool {
	select {
	case s.outputCh <- eventOrError{event: ev, ack: ack, ackOnContinue: true}:
		return true
	case <-s.done:
		return false
	}
}

func (s *liveSessionImpl) pushHandoffEvent(ev *session.Event) bool {
	select {
	case s.outputCh <- eventOrError{event: ev, onReceive: s.beginHandoff}:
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

// sendLiveHistory replays history on conn. Canceling ctx closes conn, which
// ends a replay whose transport write ignores ctx; sendLiveHistory returns only
// after that close has returned.
func sendLiveHistory(ctx context.Context, conn model.LiveConnection, history []*genai.Content) error {
	closed := make(chan struct{})
	stopClose := context.AfterFunc(ctx, func() {
		_ = conn.Close()
		close(closed)
	})
	err := conn.SendHistory(ctx, history)
	if !stopClose() {
		<-closed
	}
	return err
}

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

func dialLive(connCtx context.Context, connect func(context.Context) (model.LiveConnection, error)) (model.LiveConnection, error) {
	type dialResult struct {
		conn model.LiveConnection
		err  error
	}
	if connCtx.Err() != nil {
		return nil, context.Cause(connCtx)
	}
	dialed := make(chan dialResult)
	go func() {
		s, err := connect(connCtx)
		select {
		case dialed <- dialResult{conn: s, err: err}:
		case <-connCtx.Done():
			if s != nil {
				_ = s.Close()
			}
		}
	}()
	select {
	case r := <-dialed:
		return r.conn, r.err
	case <-connCtx.Done():
		return nil, context.Cause(connCtx)
	}
}

func isResumable(err error) bool {
	if err == nil {
		return false
	}
	if err == io.EOF {
		return true
	}
	if _, ok := errors.AsType[*net.OpError](err); ok {
		return true
	}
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

func isNormalClose(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, model.ErrLiveConnectionClosed) {
		return true
	}
	if closeErr, ok := errors.AsType[*websocket.CloseError](err); ok && closeErr.Code == websocket.CloseNormalClosure {
		return true
	}
	if apiErr, ok := errors.AsType[genai.APIError](err); ok && apiErr.Code == websocket.CloseNormalClosure {
		return true
	}
	if apiErr, ok := errors.AsType[*genai.APIError](err); ok && apiErr != nil && apiErr.Code == websocket.CloseNormalClosure {
		return true
	}
	return false
}

func isBenignFlushClose(err error) bool {
	return isNormalClose(err) || errors.Is(err, net.ErrClosed) || errors.Is(err, websocket.ErrCloseSent)
}

func isResumableWithHandle(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, model.ErrLiveConnectionClosed) {
		return true
	}
	if closeErr, ok := errors.AsType[*websocket.CloseError](err); ok {
		return closeErr.Code == websocket.CloseNormalClosure ||
			closeErr.Code == websocket.CloseAbnormalClosure ||
			closeErr.Code == websocket.CloseInternalServerErr
	}
	if apiErr, ok := errors.AsType[genai.APIError](err); ok {
		return apiErr.Code == websocket.CloseNormalClosure ||
			apiErr.Code == websocket.CloseAbnormalClosure ||
			apiErr.Code == websocket.CloseInternalServerErr
	}
	if apiErr, ok := errors.AsType[*genai.APIError](err); ok && apiErr != nil {
		return apiErr.Code == websocket.CloseNormalClosure ||
			apiErr.Code == websocket.CloseAbnormalClosure ||
			apiErr.Code == websocket.CloseInternalServerErr
	}
	return false
}

func isActivitySignal(v any) bool {
	switch v := v.(type) {
	case *genai.ActivityStart:
		return v != nil
	case *genai.ActivityEnd:
		return v != nil
	default:
		return false
	}
}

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

func isEmptyLiveResponse(r *model.LLMResponse) bool {
	return r.Content == nil && r.ErrorCode == "" && !r.Interrupted && !r.TurnComplete &&
		r.InputTranscription == nil && r.OutputTranscription == nil && r.UsageMetadata == nil &&
		r.SessionResumptionHandle == "" && r.GroundingMetadata == nil && r.VoiceActivity == nil && r.GoAway == nil
}

func liveEventAuthor(ctx agent.InvocationContext, resp *model.LLMResponse) string {
	if resp != nil && (resp.InputTranscription != nil || (resp.Content != nil && resp.Content.Role == genai.RoleUser)) {
		return genai.RoleUser
	}
	return ctx.Agent().Name()
}

func resolveAudioTranscription(cfg *genai.AudioTranscriptionConfig, disabled bool) *genai.AudioTranscriptionConfig {
	if disabled {
		return nil
	}
	if cfg != nil {
		return cfg
	}
	return &genai.AudioTranscriptionConfig{}
}

// CloneLiveRunConfig returns a copy of live with its slices and pointed-to
// sub-configs cloned, or nil when live is nil.
func CloneLiveRunConfig(live *agent.LiveRunConfig) *agent.LiveRunConfig {
	if live == nil {
		return nil
	}
	return &agent.LiveRunConfig{
		ResponseModalities:              slices.Clone(live.ResponseModalities),
		SpeechConfig:                    clone(live.SpeechConfig),
		InputAudioTranscription:         clone(live.InputAudioTranscription),
		OutputAudioTranscription:        clone(live.OutputAudioTranscription),
		DisableInputAudioTranscription:  live.DisableInputAudioTranscription,
		DisableOutputAudioTranscription: live.DisableOutputAudioTranscription,
		RealtimeInputConfig:             clone(live.RealtimeInputConfig),
		ExplicitVADSignal:               clone(live.ExplicitVADSignal),
		EnableAffectiveDialog:           live.EnableAffectiveDialog,
		EnableAffectiveDialogSet:        live.EnableAffectiveDialogSet,
		Proactivity:                     clone(live.Proactivity),
		SessionResumption:               clone(live.SessionResumption),
		HistoryConfig:                   clone(live.HistoryConfig),
		ContextWindowCompression:        clone(live.ContextWindowCompression),
		AvatarConfig:                    clone(live.AvatarConfig),
		TranslationConfig:               clone(live.TranslationConfig),
		SaveLiveBlob:                    live.SaveLiveBlob,
		MaxLLMCalls:                     live.MaxLLMCalls,
	}
}

func (f *Flow) RunLive(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
	if f.Model == nil {
		return nil, nil, fmt.Errorf("agent %q: %w", ctx.Agent().Name(), ErrModelNotConfigured)
	}
	connector, hasConnector := f.Model.(model.LiveConnector)
	clientProvider, hasClient := f.Model.(interface {
		Client() *genai.Client
	})
	if !hasConnector && !hasClient {
		return nil, nil, fmt.Errorf("model does not support live connection")
	}
	var client *genai.Client
	if !hasConnector {
		client = clientProvider.Client()
	}

	rc := runconfig.FromContext(ctx)
	var live *agent.LiveRunConfig
	if rc != nil && rc.Live != nil {
		live = rc.Live
	} else if callerRC := ctx.RunConfig(); callerRC != nil {
		if callerRC.Live != nil {
			live = callerRC.Live
		} else {
			live = &agent.LiveRunConfig{}
		}
	} else {
		return nil, nil, fmt.Errorf("live run config not found")
	}
	live = CloneLiveRunConfig(live)
	if hasConnector {
		if checker, ok := f.Model.(googlellm.LiveClientChecker); ok && !checker.HasLiveClient() {
			return f.runLiveWithoutClient(ctx, live)
		}
	} else if client == nil {
		return f.runLiveWithoutClient(ctx, live)
	}

	if rc == nil || !rc.RunnerQueueLocked {
		if qFromCtx := agent.LiveRequestQueueFromContext(ctx); qFromCtx != nil {
			if rc == nil || rc.LiveRequestQueue != qFromCtx {
				rc = rc.WithLiveRequestQueue(qFromCtx)
			}
		} else if rc != nil && rc.LiveRequestQueue != nil && (rc.Live == nil || rc.RunnerManagedLive) {
			rc = rc.WithLiveRequestQueue(nil)
		}
	}
	var liveQueue *agent.LiveRequestQueue
	if rc != nil {
		liveQueue = rc.LiveRequestQueue
	}
	directQueue := rc != nil && liveQueue != nil

	sess := newLiveSessionImpl()
	if directQueue {
		sess.liveQueue = liveQueue
	} else {
		sess.sendCh = make(chan liveSendRequest)
		if rc != nil {
			sess.onSend = rc.OnLiveRequestSend
		}
	}
	clientClosed := func() bool {
		return sess.consumedClose.Load() || (liveQueue != nil && liveQueue.Closed())
	}

	runCtx, cancelRun := context.WithCancelCause(ctx)
	runICtx := ctx.WithContext(runCtx)
	sess.cancelRun = cancelRun
	sess.finished = make(chan struct{})

	go func() {
		defer close(sess.finished)
		var unawaitedToolDones []<-chan struct{}
		defer func() { sess.shutdownStreamingTools(unawaitedToolDones) }()
		defer sess.stop(errLiveSessionClosed)
		defer context.AfterFunc(ctx, func() { sess.stop(context.Cause(ctx)) })()
		defer func() {
			if err := ctx.Err(); err != nil {
				sess.setFinalError(err)
			}
		}()
		endWithUserError := func(err error) {
			if !liveSessionClosed(runCtx) {
				sess.setFinalError(err)
			}
		}
		waitAck := func(ack <-chan struct{}) bool {
			select {
			case <-ack:
				return true
			case <-sess.done:
				return false
			case <-runCtx.Done():
				return false
			}
		}
		pushAndWaitContinue := func(ev *session.Event) bool {
			ack := make(chan struct{})
			return sess.pushEventWithContinueAck(ev, ack) && waitAck(ack)
		}

		nreq := &model.LLMRequest{
			Model: f.Model.Name(),
		}
		prepICtx := withLiveSettings(runICtx, f, live)
		for ev, err := range f.preprocess(prepICtx, nreq) {
			if err != nil {
				endWithUserError(err)
				return
			}
			if ev != nil {
				if !sess.pushEvent(ev) {
					return
				}
			}
		}
		if prepICtx.Ended() {
			ctx.EndInvocation()
			return
		}

		reqConfig := nreq.Config
		if reqConfig == nil {
			reqConfig = &genai.GenerateContentConfig{}
		}
		liveConnectConfig := nreq.LiveConnectConfig
		if liveConnectConfig == nil {
			liveConnectConfig = newLiveConnectConfig(live, reqConfig, f.Model.Name())
		} else {
			liveConnectConfig = clone(liveConnectConfig)
			if liveConnectConfig.Temperature == nil {
				liveConnectConfig.Temperature = clone(reqConfig.Temperature)
			}
			if liveConnectConfig.TopP == nil {
				liveConnectConfig.TopP = clone(reqConfig.TopP)
			}
			if liveConnectConfig.TopK == nil {
				liveConnectConfig.TopK = clone(reqConfig.TopK)
			}
			if liveConnectConfig.MaxOutputTokens == 0 && reqConfig.MaxOutputTokens != 0 {
				liveConnectConfig.MaxOutputTokens = reqConfig.MaxOutputTokens
			}
			if liveConnectConfig.Seed == nil {
				liveConnectConfig.Seed = clone(reqConfig.Seed)
			}
			if liveConnectConfig.MediaResolution == "" && reqConfig.MediaResolution != "" {
				liveConnectConfig.MediaResolution = reqConfig.MediaResolution
			}
		}
		if liveConnectConfig.SystemInstruction == nil {
			liveConnectConfig.SystemInstruction = reqConfig.SystemInstruction
		}
		if liveConnectConfig.Tools == nil {
			liveConnectConfig.Tools = reqConfig.Tools
		}
		if reqConfig.SafetySettings != nil && liveConnectConfig.SafetySettings == nil {
			liveConnectConfig.SafetySettings = clone(reqConfig.SafetySettings)
		}
		if !hasConnector &&
			liveConnectConfig.SessionResumption != nil &&
			liveConnectConfig.SessionResumption.Transparent &&
			client.ClientConfig().Backend == genai.BackendGeminiAPI {
			sess.setFinalError(errors.New("transparent session resumption is only supported for Vertex AI backend"))
			return
		}

		iCtx, isIContext := ctx.(*icontext.InvocationContext)
		var resumptionHandle string
		if liveConnectConfig.SessionResumption != nil && liveConnectConfig.SessionResumption.Handle != "" {
			if isIContext {
				if iCtx.LiveSessionResumptionHandle() == "" {
					iCtx.SetLiveSessionResumptionHandle(liveConnectConfig.SessionResumption.Handle)
				}
			} else {
				resumptionHandle = liveConnectConfig.SessionResumption.Handle
			}
		}
		activeHandle := func() string {
			if isIContext {
				return iCtx.LiveSessionResumptionHandle()
			}
			return resumptionHandle
		}

		policy := f.reconnect
		if policy == nil {
			policy = defaultLiveReconnectPolicy()
		}
		reconnectAttempts := 0
		shortLivedReconnects := 0
		currentBackoff := policy.initialBackoff
		lastConnWasBrief := false
		var lastErr error
		isReconnect := false
		var connectedAt time.Time

		for {
			if isReconnect {
				if clientClosed() {
					if lastErr != nil && !isNormalClose(lastErr) {
						sess.setFinalError(lastErr)
					}
					return
				}
				reconnectAttempts++
				if lastConnWasBrief {
					shortLivedReconnects++
				}
				if reconnectAttempts > policy.maxAttempts {
					sess.setFinalError(liveReconnectGaveUpError(
						fmt.Sprintf("%d consecutive attempts delivered no content", policy.maxAttempts), lastErr))
					return
				}
				if shortLivedReconnects > policy.maxTotal {
					sess.setFinalError(liveReconnectGaveUpError(
						fmt.Sprintf("%d short-lived connections in one invocation", policy.maxTotal), lastErr))
					return
				}
				sleepDuration := policy.jittered(currentBackoff)
				currentBackoff = policy.nextBackoff(currentBackoff)

				if !tornDown(ctx, sess) {
					log.Printf("live session: reconnect attempt %d/%d (%d short-lived) in %v", //nolint:forbidigo // pre-slog call site
						reconnectAttempts, policy.maxAttempts, shortLivedReconnects, sleepDuration)
				}
				if !waitBeforeReconnect(ctx, sess, sleepDuration) {
					if err := ctx.Err(); err != nil {
						sess.setFinalError(err)
					}
					return
				}
				if clientClosed() {
					if lastErr != nil && !isNormalClose(lastErr) {
						sess.setFinalError(lastErr)
					}
					return
				}
			}
			handle := activeHandle()
			if handle != "" {
				if liveConnectConfig.SessionResumption == nil {
					liveConnectConfig.SessionResumption = &genai.SessionResumptionConfig{}
				}
				liveConnectConfig.SessionResumption.Handle = handle
				var isVertexAI bool
				if hasConnector {
					isVertexAI = googlellm.GetGoogleLLMVariant(f.Model) == genai.BackendVertexAI
				} else {
					isVertexAI = client.ClientConfig().Backend == genai.BackendVertexAI
				}
				if isVertexAI {
					liveConnectConfig.SessionResumption.Transparent = true
				}
			}
			connCtx, cancelConn := context.WithCancel(runCtx)

			if liveConnectConfig.SessionResumption != nil {
				log.Printf("connecting with live session handle: %s\n", liveConnectConfig.SessionResumption.Handle) //nolint:forbidigo // pre-slog call site
			}
			modelName := f.Model.Name()
			var connectReq *model.LLMRequest
			if hasConnector {
				connectReq = &model.LLMRequest{
					Model:             modelName,
					Contents:          slices.Clone(nreq.Contents),
					Config:            nreq.Config,
					Tools:             nreq.Tools,
					LiveConnectConfig: clone(liveConnectConfig),
				}
			}
			liveConn, err := dialLive(connCtx, func(dialCtx context.Context) (model.LiveConnection, error) {
				if hasConnector {
					return connector.Connect(dialCtx, connectReq)
				}
				liveSession, err := client.Live.Connect(dialCtx, modelName, liveConnectConfig)
				if err != nil {
					return nil, err
				}
				return googlellm.NewLiveConnection(liveSession, modelName), nil
			})
			if err != nil {
				cancelConn()
				if tornDown(ctx, sess) {
					if err := ctx.Err(); err != nil {
						sess.setFinalError(err)
					}
					return
				}
				log.Printf("failed to connect live session: %v\n", err) //nolint:forbidigo // pre-slog call site
				if isReconnect {
					lastErr = err
					lastConnWasBrief = true
					continue
				}
				if hasConnector {
					sess.setFinalError(err)
				} else {
					sess.setFinalError(fmt.Errorf("failed to connect live session: %w", err))
				}
				return
			}

			connectedAt = time.Now()

			var (
				connWG           sync.WaitGroup
				cleanupOnce      sync.Once
				pendingStartGate func()
			)
			releasePendingStartGate := func() {
				if pendingStartGate != nil {
					fn := pendingStartGate
					pendingStartGate = nil
					fn()
				}
			}
			cleanup := func() {
				cleanupOnce.Do(func() {
					releasePendingStartGate()
					cancelConn()
					_ = liveConn.Close()
					connWG.Wait()
				})
			}

			eventsChan := make(chan *session.Event, 16)
			errChan := make(chan liveConnError)
			var goAwayAt time.Time

			if len(nreq.Contents) > 0 && handle == "" {
				if err := sendLiveHistory(connCtx, liveConn, nreq.Contents); err != nil {
					if tornDown(ctx, sess) {
						cleanup()
						return
					}
					log.Printf("failed to send history: %v\n", err) //nolint:forbidigo // pre-slog call site
					sess.setFinalError(err)
					cleanup()
					return
				}
			}

			connWG.Go(func() {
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
							} else {
								resumptionHandle = resp.SessionResumptionHandle
							}
						}
						if isEmptyLiveResponse(resp) {
							continue
						}
						ev := session.NewEvent(ctx, ctx.InvocationID())
						ev.Author = liveEventAuthor(ctx, resp)
						ev.Branch = ctx.Branch()
						ev.LLMResponse = *resp
						if resp.GoAway != nil {
							goAwayAt = time.Now()
						}
						select {
						case eventsChan <- ev:
							if resp.GoAway != nil {
								return
							}
						case <-connCtx.Done():
							return
						}
					}
				}
			})

			var (
				localClose atomic.Bool
				needReq    = make(chan struct{})
				queueCh    = make(chan agent.LiveRequest)
			)
			sendConnErr := func(err error, fatal bool) {
				if !fatal && !localClose.Load() && errors.Is(err, websocket.ErrCloseSent) {
					return
				}
				select {
				case errChan <- liveConnError{err: err, at: time.Now(), fatal: fatal}:
				case <-connCtx.Done():
				}
			}
			sendLiveRequest := func(req agent.LiveRequest, fromQueue bool) bool {
				if fromQueue {
					if rc != nil && rc.OnLiveRequestRead != nil {
						if err := rc.OnLiveRequestRead(&req); err != nil {
							sendConnErr(err, true)
							return false
						}
					} else {
						if err := utils.PrepareLiveRequest(&req); err != nil {
							sendConnErr(err, true)
							return false
						}
						if rc == nil || !rc.RunnerManagedLive {
							if err := applyDirectLiveRequest(ctx, req, !strings.Contains(ctx.Branch(), ".")); err != nil {
								sendConnErr(err, true)
								return false
							}
						}
					}
				}
				if req.Close {
					sess.consumedClose.Store(true)
					localClose.Store(true)
					_ = liveConn.Close()
					return false
				}
				if isActivitySignal(req.RealtimeInput) {
					if err := liveConn.SendRealtime(connCtx, req.RealtimeInput); err != nil {
						sendConnErr(err, false)
						return false
					}
				} else if req.AudioStreamEnd {
					if err := liveConn.SendAudioStreamEnd(connCtx); err != nil {
						sendConnErr(err, false)
						return false
					}
				} else if hasRealtimeInput(req.RealtimeInput) {
					if blob, ok := req.RealtimeInput.(*genai.Blob); ok && live.SaveLiveBlob {
						switch {
						case strings.HasPrefix(blob.MIMEType, "audio/"):
							sess.audioMgr.CacheInput(ctx, blob.Data, blob.MIMEType)
						case strings.HasPrefix(blob.MIMEType, "image/"):
							sess.audioMgr.CacheVisualFrame(ctx, blob.Data, blob.MIMEType)
						}
					}
					if err := liveConn.SendRealtime(connCtx, req.RealtimeInput); err != nil {
						sendConnErr(err, false)
						return false
					}
				}
				if req.Content != nil && len(req.Content.Parts) > 0 {
					if err := liveConn.SendContent(connCtx, req.Content, req.Partial); err != nil {
						sendConnErr(err, false)
						return false
					}
				}
				return true
			}
			handleExternalSend := func(msg liveSendRequest) bool {
				if sess.onSend != nil {
					if err := sess.onSend(msg.req); err != nil {
						msg.ack <- err
						return true
					}
				} else if rc == nil || (!rc.RunnerManagedLive && rc.OnLiveRequestRead == nil) {
					if err := applyDirectLiveRequest(ctx, msg.req, !strings.Contains(ctx.Branch(), ".")); err != nil {
						msg.ack <- err
						return true
					}
				}
				if msg.req.Close {
					sess.consumedClose.Store(true)
				}
				msg.ack <- nil
				return sendLiveRequest(msg.req, false)
			}

			if directQueue {
				connWG.Go(func() {
					for {
						select {
						case <-connCtx.Done():
							return
						case <-needReq:
						}
						req, ok := rc.PopUnreadLiveRequest()
						if !ok {
							var err error
							req, err = liveQueue.Get(connCtx)
							if err != nil {
								return
							}
						}
						select {
						case queueCh <- req:
							if req.Close {
								return
							}
						case <-connCtx.Done():
							rc.PushUnreadLiveRequest(req)
							return
						}
					}
				})
			}

			flushCh := make(chan liveFlushRequest)
			senderDone := make(chan struct{})
			flush := func(fReq liveFlushRequest) {
				fReq.ack <- liveConn.SendContent(connCtx, fReq.content, false)
			}
			afterHandoff := func() {
				select {
				case <-connCtx.Done():
				case fReq := <-flushCh:
					flush(fReq)
				}
			}
			handleSend := func(msg liveSendRequest) bool {
				if sess.handoffStarted() {
					msg.ack <- errLiveHandedOff
					afterHandoff()
					return false
				}
				return handleExternalSend(msg)
			}

			connWG.Go(func() {
				defer close(senderDone)
				var needCase chan<- struct{}
				if directQueue {
					needCase = needReq
				}
				for {
					select {
					case <-connCtx.Done():
						return
					case <-sess.handoffCh:
						afterHandoff()
						return
					case req, ok := <-sess.inputCh:
						if !ok {
							return
						}
						if !sendLiveRequest(req, false) {
							return
						}
						continue
					case msg, ok := <-sess.sendCh:
						if !ok {
							return
						}
						if !handleSend(msg) {
							return
						}
						continue
					default:
					}

					select {
					case <-connCtx.Done():
						return
					case <-sess.handoffCh:
						afterHandoff()
						return
					case fReq := <-flushCh:
						flush(fReq)
						return
					case needCase <- struct{}{}:
						needCase = nil
					case req, ok := <-sess.inputCh:
						if !ok {
							return
						}
						if !sendLiveRequest(req, false) {
							return
						}
					case msg, ok := <-sess.sendCh:
						if !ok {
							return
						}
						if !handleSend(msg) {
							return
						}
					case req := <-queueCh:
						if sess.handoffStarted() {
							rc.PushUnreadLiveRequest(req)
							afterHandoff()
							return
						}
						if !sendLiveRequest(req, true) {
							return
						}
						needCase = needReq
					}
				}
			})

			handOff := func(h liveHandoff) {
				abort := func(err error) {
					cleanup()
					sess.abortHandoff()
					if err != nil {
						endWithUserError(err)
					}
				}
				if connCtx.Err() == nil {
					settle := true
					fReq := liveFlushRequest{content: h.respContent, ack: make(chan error, 1)}
					var flushErr error
					select {
					case flushCh <- fReq:
						select {
						case flushErr = <-fReq.ack:
						case <-runCtx.Done():
							abort(nil)
							return
						}
					case <-senderDone:
						settle = false
						if !localClose.Load() {
							select {
							case ce := <-errChan:
								flushErr = ce.err
							case <-runCtx.Done():
								abort(nil)
								return
							}
						}
					case ce := <-errChan:
						settle = false
						flushErr = ce.err
					case <-runCtx.Done():
						abort(nil)
						return
					}
					if flushErr != nil {
						if !h.taskCompleted && !isBenignFlushClose(flushErr) {
							abort(flushErr)
							return
						}
						settle = false
					}
					if settle {
						t := time.NewTimer(liveHandoffSettle)
						select {
						case <-t.C:
						case <-runCtx.Done():
							t.Stop()
							abort(nil)
							return
						}
					}
				}
				cleanup()
				if h.target == "" {
					return
				}
				target := f.agentToRun(runICtx, h.target)
				if target == nil {
					sess.abortHandoff()
					endWithUserError(fmt.Errorf("failed to find agent: %s", h.target))
					return
				}
				if rc != nil && rc.WaitLiveTransferPersist != nil && !rc.WaitLiveTransferPersist(runCtx, h.respEvID) {
					sess.abortHandoff()
					return
				}
				childLive := CloneLiveRunConfig(live)
				if childLive.SessionResumption != nil {
					childLive.SessionResumption.Handle = ""
				}
				childRC := rc.ForNewLiveSession(childLive)
				callerRC := ctx.RunConfig()
				childCtx := runICtx.WithContext(runconfig.ToContext(runCtx, childRC))
				if ic, ok := childCtx.(*icontext.InvocationContext); ok {
					var childCallerRC *agent.RunConfig
					if callerRC != nil {
						cp := *callerRC
						cp.Live = childLive
						childCallerRC = &cp
					}
					childCtx = ic.ForLiveTransfer(childCallerRC)
				}
				childSess, childEvents, err := agent.RunLive(childCtx, target)
				if err != nil {
					sess.abortHandoff()
					endWithUserError(err)
					return
				}
				sess.completeHandoff(childSess)
				defer func() { _ = childSess.Close() }()
				for cev, cerr := range childEvents {
					if cerr != nil {
						endWithUserError(cerr)
						return
					}
					if cev != nil && !sess.pushEvent(cev) {
						return
					}
				}
			}

			var pendingSend *genai.Content

			reconnect := false
			handleModelEvent := func(ev *session.Event) bool {
				if ev.LLMResponse.GoAway != nil {
					lastErr = nil
					lastConnWasBrief = goAwayAt.Sub(connectedAt) < policy.healthyUptime
					if !lastConnWasBrief {
						reconnectAttempts = 0
						currentBackoff = policy.initialBackoff
					}
					reconnect = true
					return true
				}
				for _, processor := range f.ResponseProcessors {
					if err := processor(runICtx, nreq, &ev.LLMResponse); err != nil {
						endWithUserError(err)
						cleanup()
						return false
					}
				}
				if isEmptyLiveResponse(&ev.LLMResponse) {
					return true
				}
				if live.SaveLiveBlob && ev.LLMResponse.Content != nil {
					for _, part := range ev.LLMResponse.Content.Parts {
						if part != nil && part.InlineData != nil && strings.HasPrefix(part.InlineData.MIMEType, "audio/") {
							sess.audioMgr.CacheOutput(ctx, part.InlineData.Data, part.InlineData.MIMEType)
						}
					}
				}
				if ev.LLMResponse.Content == nil && !ev.TurnComplete && !ev.Interrupted &&
					(ev.InputTranscription != nil || ev.OutputTranscription != nil || ev.SessionResumptionHandle != "" || ev.VoiceActivity != nil) {
					ev.LiveSessionID = ""
				}
				utils.PopulateClientFunctionCallID(ctx, ev.LLMResponse.Content)
				fnCalls := utils.FunctionCalls(ev.LLMResponse.Content)
				var tools map[string]tool.Tool
				if len(fnCalls) > 0 {
					tools = make(map[string]tool.Tool, len(f.Tools)+len(nreq.Tools))
					for _, t := range f.Tools {
						tools[t.Name()] = t
					}
					for name, v := range nreq.Tools {
						if _, ok := tools[name]; ok {
							continue
						}
						t, ok := v.(tool.Tool)
						if !ok {
							if !sess.pushError(fmt.Errorf("unexpected tool type %T for tool %v", v, name)) {
								cleanup()
								return false
							}
							continue
						}
						tools[name] = t
					}
					ev.LongRunningToolIDs = findLongRunningFunctionCallIDs(ev.LLMResponse.Content, tools)
				}
				// Snapshot the response fields this loop reads after publishing ev:
				// downstream consumers such as OnEvent callbacks may rewrite *ev in place.
				hasContent := ev.LLMResponse.Content != nil
				interrupted := ev.LLMResponse.Interrupted
				turnComplete := ev.LLMResponse.TurnComplete
				shouldFlush := live.SaveLiveBlob && (interrupted || turnComplete)
				isBargeIn := interrupted && !turnComplete
				flushUser := turnComplete && !interrupted
				callResp := ev.LLMResponse
				if len(fnCalls) > 0 && callResp.Content != nil {
					callResp.Content = copyContent(callResp.Content)
					for _, part := range callResp.Content.Parts {
						if part != nil && part.FunctionCall != nil && part.FunctionCall.Args != nil {
							part.FunctionCall.Args = cloneArgs(part.FunctionCall.Args)
						}
					}
				}
				flushAndPush := func(flushUser bool) bool {
					flushedEvents, _ := sess.audioMgr.FlushCaches(runICtx, flushUser, true)
					if tornDown(runCtx, sess) {
						cleanup()
						return false
					}
					for _, fev := range flushedEvents {
						if !sess.pushEvent(fev) {
							cleanup()
							return false
						}
					}
					return true
				}
				if shouldFlush && !isBargeIn {
					if !flushAndPush(flushUser) {
						return false
					}
				}
				var pushed bool
				if shouldFlush && isBargeIn {
					pushed = pushAndWaitContinue(ev)
				} else {
					pushed = sess.pushEvent(ev)
				}
				if !pushed {
					cleanup()
					return false
				}
				if shouldFlush && isBargeIn {
					if !flushAndPush(false) {
						return false
					}
				}
				if hasContent {
					reconnectAttempts = 0
					currentBackoff = policy.initialBackoff
				}
				if len(fnCalls) > 0 {
					startGate := make(chan struct{})
					closeStartGate := sync.OnceFunc(func() { close(startGate) })
					respEv, err := f.handleFunctionCallsWithGate(runICtx, tools, &callResp, nil, sess, startGate)
					if err != nil {
						closeStartGate()
						endWithUserError(err)
						cleanup()
						return false
					}
					if respEv == nil {
						closeStartGate()
					} else {
						h := liveHandoff{
							respEvID:      respEv.ID,
							target:        respEv.Actions.TransferToAgent,
							respContent:   clone(respEv.LLMResponse.Content),
							taskCompleted: respondsTaskCompleted(respEv.LLMResponse.Content),
						}
						endsConn := h.target != "" || h.taskCompleted
						var toolDones []<-chan struct{}
						if endsConn {
							toolDones = sess.cancelAllStreamingTools()
							unawaitedToolDones = toolDones
						}
						if endsConn && h.target != "" {
							if !sess.pushHandoffEvent(respEv) {
								cleanup()
								return false
							}
						} else if !sess.pushEvent(respEv) {
							if !endsConn {
								closeStartGate()
							}
							cleanup()
							return false
						}
						if endsConn {
							if awaitStreamingTools(runCtx, toolDones, toolShutdownTimeout) || runCtx.Err() == nil {
								unawaitedToolDones = nil
							}
							handOff(h)
							return false
						}
						pendingSend = respEv.LLMResponse.Content
						pendingStartGate = closeStartGate
					}
				}
				return true
			}

			drainReadyEvents := func() bool {
				for pendingSend == nil && !reconnect {
					select {
					case ev := <-eventsChan:
						if !handleModelEvent(ev) {
							return false
						}
					default:
						return true
					}
				}
				return true
			}

			drainBufferedEventsAfterClose := func() bool {
				for {
					pendingSend = nil
					releasePendingStartGate()
					if !drainReadyEvents() {
						return false
					}
					if pendingSend == nil {
						return true
					}
				}
			}

			for !reconnect {
				if pendingSend == nil {
					if !drainReadyEvents() {
						return
					}
					if reconnect {
						break
					}
				}

				eventCase := eventsChan
				var inputCase chan agent.LiveRequest
				var inputReq agent.LiveRequest
				var senderDoneCase <-chan struct{}
				if pendingSend != nil {
					inputCase = sess.inputCh
					inputReq = agent.LiveRequest{Content: pendingSend}
					eventCase = nil
					senderDoneCase = senderDone
				}
				select {
				case ev := <-eventCase:
					if !handleModelEvent(ev) {
						return
					}
				case inputCase <- inputReq:
					pendingSend = nil
					releasePendingStartGate()
					if !drainReadyEvents() {
						return
					}
				case <-senderDoneCase:
					pendingSend = nil
					releasePendingStartGate()
					if !drainReadyEvents() {
						return
					}
				case ce := <-errChan:
					if !ce.fatal && localClose.Load() && errors.Is(ce.err, net.ErrClosed) {
						cleanup()
						return
					}
					cleanup()
					if !ce.fatal {
						if !drainBufferedEventsAfterClose() {
							return
						}
						if reconnect {
							break
						}
					}
					hasHandle := activeHandle() != ""
					if !ce.fatal && !clientClosed() && (isResumable(ce.err) || (hasHandle && isResumableWithHandle(ce.err))) {
						log.Printf("Connection error, attempting to resume: %v\n", ce.err) //nolint:forbidigo // pre-slog call site
						lastErr = ce.err
						lastConnWasBrief = ce.at.Sub(connectedAt) < policy.healthyUptime
						if !lastConnWasBrief {
							reconnectAttempts = 0
							currentBackoff = policy.initialBackoff
						}
						reconnect = true
						break
					}
					if !isNormalClose(ce.err) {
						sess.setFinalError(ce.err)
					}
					return
				case <-sess.done:
					if err := ctx.Err(); err != nil {
						sess.setFinalError(err)
					}
					cleanup()
					return
				case <-ctx.Done():
					sess.setFinalError(ctx.Err())
					cleanup()
					return
				}
				if reconnect {
					break
				}
			}

			cleanup()

			if !reconnect {
				break
			}
			isReconnect = true
		}
	}()

	return sess, sess.recvIter(), nil
}

func respondsTaskCompleted(content *genai.Content) bool {
	if content == nil {
		return false
	}
	for _, part := range content.Parts {
		if part != nil && part.FunctionResponse != nil && part.FunctionResponse.Name == "task_completed" {
			return true
		}
	}
	return false
}

func (f *Flow) runLiveWithoutClient(ctx agent.InvocationContext, live *agent.LiveRunConfig) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
	prepICtx := withLiveSettings(ctx.WithContext(ctx), f, live)
	var (
		preEvents []*session.Event
		preErr    error
	)
	for ev, err := range f.preprocess(prepICtx, &model.LLMRequest{Model: f.Model.Name()}) {
		if err != nil {
			preErr = err
			break
		}
		if ev != nil {
			preEvents = append(preEvents, ev)
		}
	}
	if prepICtx.Ended() {
		ctx.EndInvocation()
	}
	if preErr != nil && len(preEvents) == 0 {
		return nil, nil, preErr
	}
	if preErr == nil && !ctx.Ended() {
		return nil, nil, fmt.Errorf("agent %q: model %q has no live client; check the model's credentials and configuration", ctx.Agent().Name(), f.Model.Name())
	}
	sess := newLiveSessionImpl()
	sess.stop(nil)
	seq := func(yield func(*session.Event, error) bool) {
		for _, ev := range preEvents {
			if sess.closeCalled.Load() || !yield(ev, nil) {
				return
			}
		}
		if preErr != nil && !sess.closeCalled.Load() {
			yield(nil, preErr)
		}
	}
	return sess, seq, nil
}

func applyDirectLiveRequest(ctx agent.InvocationContext, req agent.LiveRequest, appendUserContent bool) error {
	sess := ctx.Session()
	if sess == nil {
		return nil
	}
	type directCommitter interface {
		CommitDirectEvent(event *session.Event) error
	}
	if appendUserContent {
		ev := utils.NewLiveUserEvent(ctx, ctx.InvocationID(), req)
		if ev == nil {
			return nil
		}
		if dc, ok := sess.(directCommitter); ok {
			return dc.CommitDirectEvent(ev)
		}
	} else if len(req.StateDelta) > 0 {
		if dc, ok := sess.(directCommitter); ok {
			ev := session.NewEvent(ctx, ctx.InvocationID())
			ev.Author = genai.RoleUser
			ev.Actions.StateDelta = maps.Clone(req.StateDelta)
			return dc.CommitDirectEvent(ev)
		}
	} else {
		return nil
	}
	st := sess.State()
	if st == nil {
		return nil
	}
	for k, v := range req.StateDelta {
		if err := st.Set(k, v); err != nil {
			return fmt.Errorf("failed to apply live request state delta: %w", err)
		}
	}
	return nil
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
func (f *Flow) handleFunctionCalls(ctx agent.InvocationContext, toolsDict map[string]tool.Tool, resp *model.LLMResponse, toolConfirmations map[string]*toolconfirmation.ToolConfirmation, liveSess agent.LiveSession) (*session.Event, error) {
	return f.handleFunctionCallsWithGate(ctx, toolsDict, resp, toolConfirmations, liveSess, nil)
}

func (f *Flow) handleFunctionCallsWithGate(ctx agent.InvocationContext, toolsDict map[string]tool.Tool, resp *model.LLMResponse, toolConfirmations map[string]*toolconfirmation.ToolConfirmation, liveSess agent.LiveSession, startGate <-chan struct{}) (mergedEvent *session.Event, err error) {
	fnCalls := utils.FunctionCalls(resp.Content)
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
	callDone := make([]chan struct{}, len(fnCalls))
	for i := range callDone {
		callDone[i] = make(chan struct{})
	}
	var stopErrMu sync.Mutex
	var firstStopErr error
	recordStopErr := func(e error) {
		if e == nil {
			return
		}
		stopErrMu.Lock()
		if firstStopErr == nil {
			firstStopErr = e
		}
		stopErrMu.Unlock()
	}

	// Tool calls run via the context's task runner: concurrent goroutines by
	// default, or a caller-installed runner (platform.WithTaskRunner).
	tasks := make([]func(context.Context), len(fnCalls))
	for i, fnCall := range fnCalls {
		tasks[i] = func(taskCtx context.Context) {
			defer close(callDone[i])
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
			args := cloneArgs(fnCall.Args)

			if liveSess != nil {
				regName := streamingToolName(toolsDict[fnCall.Name])
				if regName != "" {
					for j := range i {
						if stopName, ok := fnCalls[j].Args["function_name"].(string); fnCalls[j].Name == "stop_streaming" && ok && stopName == regName {
							select {
							case <-callDone[j]:
							case <-toolCallCtx.Done():
								return
							}
						}
					}
				}
			}

			var result map[string]any
			var curTool tool.Tool
			funcToStop, hasFuncToStop := fnCall.Args["function_name"]
			if liveSess != nil && fnCall.Name == "stop_streaming" && hasFuncToStop {
				target, _ := funcToStop.(string)
				_, isImpl := liveSess.(*liveSessionImpl)
				if isImpl && target != "" {
					for j := range i {
						if streamingToolName(toolsDict[fnCalls[j].Name]) == target {
							select {
							case <-callDone[j]:
							case <-toolCallCtx.Done():
								return
							}
						}
					}
				}
				var stopErr error
				result, stopErr = stopStreaming(toolCallCtx, liveSess, funcToStop)
				if stopErr != nil {
					if !liveSessionClosed(toolCallCtx) {
						recordStopErr(stopErr)
					}
					return
				}
			} else {
				var found bool
				curTool, found = toolsDict[fnCall.Name]
				if !found {
					missing := &fakeTool{name: fnCall.Name}
					var cbErr error
					result, cbErr = f.runBeforeToolCallbacks(toolCtx, missing, args)
					if cbErr != nil && liveSessionClosed(toolCtx) {
						return
					}
					if result != nil || cbErr != nil {
						var stopped bool
						result, stopped = f.finishToolCall(toolCtx, missing, args, result, cbErr)
						if stopped {
							return
						}
					} else {
						lookupErr := newToolNotFoundError(fnCall.Name, toolNames)
						result, cbErr = f.runOnToolErrorCallbacks(toolCtx, missing, args, lookupErr)
						if cbErr != nil && liveSessionClosed(toolCtx) {
							return
						}
						switch {
						case cbErr == lookupErr:
							result = toolNotFoundResponse(fnCall.Name, toolNames)
						case cbErr != nil:
							errText, _ := toolinternal.ModelErrorText(fnCall.Name, cbErr)
							result = map[string]any{"error": errText}
						}
					}
				} else if streamTool, ok := curTool.(toolinternal.StreamingFunctionTool); ok {
					// A streaming tool goes through the same callback pipeline as
					// a plain function tool, in live mode and outside it, as it
					// does in adk-python. A callback that answers the call or
					// fails it keeps the stream from starting.
					response, cbErr := f.runBeforeToolCallbacks(toolCtx, streamTool, args)
					if cbErr != nil && liveSessionClosed(toolCtx) {
						return
					}
					switch {
					case response != nil || cbErr != nil:
						// A callback answered the call, so the tool never runs.
						var stopped bool
						result, stopped = f.finishToolCall(toolCtx, streamTool, args, response, cbErr)
						if stopped {
							return
						}
					case liveSess != nil:
						cancelCtx, cancel := toolCtx.WithAgentCancel()
						cancelToolCtx := &cancelledToolContext{
							Context:   toolCtx,
							cancelCtx: cancelCtx,
						}
						// The stream outlives this call, so it gets its own copy
						// of the arguments: the before-tool callbacks' rewrites
						// reach it, but a callback that keeps args, or an
						// after-tool callback that edits them, never shares a
						// map with the background goroutine.
						streamArgs := cloneArgs(args)
						toolDone := make(chan struct{})
						impl, isImpl := liveSess.(*liveSessionImpl)
						var implDone <-chan struct{}
						// Registering before the after-tool callbacks run keeps a
						// concurrent stop_streaming call able to find this one.
						if isImpl {
							implDone = impl.done
							impl.RegisterStreamingTool(streamTool.Name(), fnCall.ID, cancel, toolDone)
						}
						// The after-tool callbacks see the pending-result
						// placeholder the model gets, and one that fails the call
						// stops the stream before it starts.
						pending := map[string]any{"status": "The function is running asynchronously and the results are pending."}
						var stopped bool
						response, cbErr, stopped = f.finishToolCallResult(toolCtx, streamTool, args, pending, nil)
						if stopped {
							if isImpl {
								impl.UnregisterStreamingTool(streamTool.Name(), toolDone)
							}
							close(toolDone)
							cancel()
							return
						}
						if cbErr != nil {
							if isImpl {
								impl.UnregisterStreamingTool(streamTool.Name(), toolDone)
							}
							close(toolDone)
							cancel()
							errText, _ := toolinternal.ModelErrorText(streamTool.Name(), cbErr)
							result = map[string]any{"error": errText}
							break
						}
						result = response
						// A concurrent stop_streaming call can run while the
						// after-tool callbacks do. It finds this tool registered,
						// cancels it and waits on toolDone, so the stream must
						// not start once they return.
						if cancelCtx.Err() != nil {
							if isImpl {
								impl.UnregisterStreamingTool(streamTool.Name(), toolDone)
							}
							close(toolDone)
							cancel()
							break
						}
						go func() {
							defer close(toolDone)
							defer func() {
								if isImpl {
									impl.UnregisterStreamingTool(streamTool.Name(), toolDone)
								}
								cancel()
							}()
							if startGate != nil {
								select {
								case <-startGate:
								case <-cancelCtx.Done():
								case <-implDone:
								}
								select {
								case <-startGate:
								default:
									return
								}
							}
							for chunk, err := range recoverStreamPanic(streamTool, cancelToolCtx, streamArgs) {
								select {
								case <-cancelCtx.Done():
									return
								default:
								}
								if err != nil {
									fmt.Printf("Error in streaming tool %s: %v\n", streamTool.Name(), err) //nolint:forbidigo // pre-slog call site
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
								var sendErr error
								if isImpl {
									sendErr = impl.sendInternal(cancelCtx.Done(), agent.LiveRequest{Content: updatedContent})
								} else {
									sendErr = liveSess.Send(agent.LiveRequest{Content: updatedContent})
								}
								if sendErr != nil {
									fmt.Printf("Failed to send content from streaming tool %s: %v\n", streamTool.Name(), sendErr) //nolint:forbidigo // pre-slog call site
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
						if runErr != nil && liveSessionClosed(toolCtx) {
							return
						}
						var streamed map[string]any
						if runErr == nil {
							streamed = map[string]any{"result": sb.String()}
						}
						var stopped bool
						result, stopped = f.finishToolCall(toolCtx, streamTool, args, streamed, runErr)
						if stopped {
							return
						}
					}
				} else if funcTool, ok := curTool.(toolinternal.FunctionTool); !ok {
					lookupErr := newToolNotFoundError(fnCall.Name, toolNames)
					result, lookupErr = f.runOnToolErrorCallbacks(toolCtx, &fakeTool{name: fnCall.Name}, args, lookupErr)
					if lookupErr != nil && liveSessionClosed(toolCtx) {
						return
					}
					if lookupErr != nil {
						errText, _ := toolinternal.ModelErrorText(fnCall.Name, lookupErr)
						result = map[string]any{"error": errText}
					}
				} else {
					var stopped bool
					result, stopped = f.callToolClosing(toolCtx, funcTool, args)
					if stopped {
						return
					}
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
			if liveSess != nil {
				ev.LiveSessionID = resp.LiveSessionID
			}
			ev.Author = ctx.Agent().Name()
			ev.Branch = ctx.Branch()
			ev.Actions = *toolCtx.Actions()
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
	if liveSessionClosed(ctx) {
		return nil, nil
	}
	if firstStopErr != nil {
		return nil, firstStopErr
	}
	mergedEvent, err = mergeParallelFunctionResponseEvents(fnResponseEvents)
	if err != nil {
		return mergedEvent, err
	}
	return mergedEvent, nil
}

func streamingToolName(t tool.Tool) string {
	if st, ok := t.(toolinternal.StreamingFunctionTool); ok {
		return st.Name()
	}
	return ""
}

func stopStreaming(ctx context.Context, liveSess agent.LiveSession, funcToStop any) (map[string]any, error) {
	name, ok := funcToStop.(string)
	if !ok {
		return nil, errors.New("stop_streaming requires a string function_name")
	}
	impl, ok := liveSess.(*liveSessionImpl)
	if !ok {
		return map[string]any{"status": fmt.Sprintf("No active streaming function named %s found", name)}, nil
	}
	found, timedOut, err := impl.stopStreamingTools(ctx, name)
	switch {
	case err != nil:
		return nil, err
	case !found:
		return map[string]any{"status": fmt.Sprintf("No active streaming function named %s found", name)}, nil
	case timedOut:
		return map[string]any{"status": fmt.Sprintf("The task is not cancelled yet for %s.", name)}, nil
	default:
		return map[string]any{"status": fmt.Sprintf("Successfully stopped all running instances of %s", name)}, nil
	}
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
	res, _ := f.callToolClosing(toolCtx, tool, fArgs)
	return res
}

func (f *Flow) callToolClosing(toolCtx agent.Context, tool toolinternal.FunctionTool, fArgs map[string]any) (map[string]any, bool) {
	response, err := f.runBeforeToolCallbacks(toolCtx, tool, fArgs)
	if err != nil && liveSessionClosed(toolCtx) {
		return nil, true
	}
	if response == nil && err == nil {
		response, err = recoverToolPanic(toolCtx, tool.Name(), "", func() (map[string]any, error) {
			return tool.Run(toolCtx, fArgs)
		})
		if err != nil && liveSessionClosed(toolCtx) {
			return nil, true
		}
	}
	return f.finishToolCall(toolCtx, tool, fArgs, response, err)
}

// finishToolCall passes the error of a tool call to the on-tool-error
// callbacks and its outcome to the after-tool callbacks, and returns the
// function response for the model. The boolean reports whether the live
// session closed while a callback failed.
func (f *Flow) finishToolCall(toolCtx agent.Context, tool tool.Tool, fArgs, response map[string]any, err error) (map[string]any, bool) {
	response, err, stopped := f.finishToolCallResult(toolCtx, tool, fArgs, response, err)
	if stopped {
		return nil, true
	}
	if err != nil {
		errText, _ := toolinternal.ModelErrorText(tool.Name(), err)
		return map[string]any{"error": errText}, false
	}
	return response, false
}

// finishToolCallResult is finishToolCall without the final step of turning an
// error into a function response, for a caller that acts on the error itself:
// a live streaming tool does not start when a callback has failed its call.
func (f *Flow) finishToolCallResult(toolCtx agent.Context, tool tool.Tool, fArgs, response map[string]any, err error) (map[string]any, error, bool) {
	pluginManager := pluginManagerFromContext(toolCtx)
	var errorResponse map[string]any
	var cbErr error
	if err != nil {
		errorResponse, cbErr = f.runOnToolErrorCallbacks(toolCtx, tool, fArgs, err)
		if cbErr != nil && liveSessionClosed(toolCtx) {
			return nil, nil, true
		}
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
		if alteredErr != nil && liveSessionClosed(toolCtx) {
			return nil, nil, true
		}
	}
	if alteredResponse == nil && alteredErr == nil {
		alteredResponse, alteredErr = recoverToolPanic(toolCtx, tool.Name(), "AfterTool", func() (map[string]any, error) {
			return f.invokeAfterToolCallbacks(toolCtx, tool, fArgs, response, err)
		})
		if alteredErr != nil && liveSessionClosed(toolCtx) {
			return nil, nil, true
		}
	}
	if alteredResponse != nil || alteredErr != nil {
		response = alteredResponse
		err = alteredErr
	}

	return response, err, false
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
		LiveSessionID: result.LiveSessionID,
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
