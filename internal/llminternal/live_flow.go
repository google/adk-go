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

package llminternal

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"iter"
	"log"
	"runtime/debug"
	"sync"
	"time"

	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
)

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

// flushLiveAudio flushes the live run's non-nil audioCache and pushes any
// created file-data events. It cancels in-flight artifact saves if ctx cancels
// or sess closes, logs non-teardown flush errors without terminating the
// session (matching adk-python's best-effort flush), and records ctx.Err() as
// the terminal error when ctx cancels.
func flushLiveAudio(ctx agent.InvocationContext, sess *liveSessionImpl, audioCache *AudioCacheManager, flushUser bool) bool {
	if tornDown(ctx, sess) {
		if ctxErr := ctx.Err(); ctxErr != nil {
			sess.setFinalError(ctxErr)
		}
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
	flushedEvents, err := audioCache.FlushCaches(ctx.WithContext(flushGoCtx), flushUser, true)
	close(stopWatch)
	<-watchDone
	cancelFlush()

	if tornDown(ctx, sess) {
		if ctxErr := ctx.Err(); ctxErr != nil {
			sess.setFinalError(ctxErr)
		}
		return false
	}
	if err != nil {
		// TODO(foxfrikses): switch to structured logging (log/slog) once ADK
		// provides a library logger on Flow/Runner.
		log.Printf("failed to flush live audio cache: %v", err) //nolint:forbidigo // best-effort live audio flush cannot return the error without terminating the session
	}
	for _, fev := range flushedEvents {
		if !sess.pushEvent(ctx, fev) {
			return false
		}
	}
	return true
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
	liveRunConfig := CloneLiveRunConfig(runCfg.Live)

	sess := newLiveSessionImpl()

	go func() {
		// A panic that reaches this goroutine would end the process, so the
		// live run ends with an error instead. The panic value can carry
		// anything the agent held, and the run error can reach REST clients:
		// the error is a generic one, and the value and the stack go to
		// telemetry.RecordPanic, which records them on the span only when
		// content capture allows it. The record and the error both come
		// before Close: once done is closed, recvIter takes the final error
		// and returns, and the caller can then end the span.
		defer func() {
			if r := recover(); r != nil {
				name := agentName(ctx)
				telemetry.RecordPanic(trace.SpanFromContext(ctx), fmt.Errorf("agent %q panicked: %v\nstack: %s", name, r, debug.Stack()))
				sess.setFinalError(fmt.Errorf("agent %q panicked", name))
			}
			_ = sess.Close()
		}()
		var audioCache *AudioCacheManager
		if liveRunConfig.SaveLiveBlob {
			audioCache = NewAudioCacheManager()
		}
		r := &liveRun{
			flow:       f,
			sess:       sess,
			streams:    newToolStreams(sess.Send),
			audioCache: audioCache,
		}
		r.run(ctx, client, liveRunConfig)
	}()

	return sess, sess.recvIter(), nil
}

// liveRun orchestrates one Flow.RunLive invocation across reconnects,
// composing the caller pipe (sess), active streaming tools (streams),
// optional audio cache (audioCache), and resolved tool lookup map.
type liveRun struct {
	flow       *Flow
	sess       *liveSessionImpl
	streams    *toolStreams
	audioCache *AudioCacheManager
	tools      map[string]tool.Tool
}

func (r *liveRun) run(ctx agent.InvocationContext, client *genai.Client, liveRunConfig *agent.LiveRunConfig) {
	req := &model.LLMRequest{
		Model: r.flow.Model.Name(),
	}
	// Scope live preprocessing to this Flow's preprocess call so nested
	// non-live runs (e.g., tools invoked from handleFunctionCalls) keep
	// their OutputSchema handling. The scoped context is a copy, so a request
	// processor that ends the invocation ends preprocessCtx, not ctx.
	preprocessCtx := withLivePreprocess(ctx, r.flow)
	for ev, err := range r.flow.preprocess(preprocessCtx, req) {
		if err != nil {
			r.sess.setFinalError(err)
			return
		}
		if ev != nil && !r.sess.pushEvent(ctx, ev) {
			return
		}
	}
	if preprocessCtx.Ended() {
		return
	}
	if delta := r.flow.takeToolsetAuthStateDelta(); len(delta) > 0 {
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Author = ctx.Agent().Name()
		ev.Branch = ctx.Branch()
		ev.Actions.StateDelta = delta
		if !r.sess.pushEvent(ev) {
			return
		}
	}

	// Snapshot tools after preprocess (toolProcessor populates r.flow.Tools).
	r.tools = make(map[string]tool.Tool, len(r.flow.Tools))
	for _, t := range r.flow.Tools {
		r.tools[t.Name()] = t
	}

	connectCfg := buildLiveConnectConfig(r.flow.Model.Name(), req.Config, liveRunConfig)
	isVertexAI := googlellm.GetGoogleLLMVariant(r.flow.Model) == genai.BackendVertexAI
	reconnector := newLiveReconnector(r.flow.reconnect)

	for firstConnect := true; ; firstConnect = false {
		var handle string
		if connectCfg.SessionResumption != nil {
			handle = connectCfg.SessionResumption.Handle
			log.Printf("connecting with live session handle: %s\n", handle) //nolint:forbidigo // pre-slog call site
		}
		// Replay preprocessed history only on a fresh connection: when resuming
		// with a handle, the server restores history itself and replaying it
		// would duplicate the conversation (matching adk-python's live flow).
		var history []*genai.Content
		if handle == "" {
			history = req.Contents
		}

		res := r.newConnLoop().dialAndServe(ctx, client, connectCfg, history)
		connectCfg.SessionResumption = resumptionConfig(connectCfg.SessionResumption, res.resumptionHandle, isVertexAI)
		if res.dialErr != nil && firstConnect {
			r.sess.setFinalError(fmt.Errorf("failed to connect live session: %w", res.dialErr))
			return
		}
		if retryErr := cmp.Or(res.dialErr, res.resumableErr); retryErr != nil {
			if err := reconnector.wait(ctx, r.sess.done, retryErr, res.uptime, res.deliveredContent); err != nil {
				if !errors.Is(err, errLiveSessionClosed) {
					r.sess.setFinalError(err)
				}
				return
			}
			continue
		}
		return
	}
}

func (r *liveRun) handleModelEvent(ctx agent.InvocationContext, ev *session.Event) (toolResp *genai.Content, stop bool, err error) {
	if ev.LLMResponse.Content == nil && !ev.TurnComplete && !ev.Interrupted &&
		(ev.InputTranscription != nil || ev.OutputTranscription != nil || ev.SessionResumptionHandle != "") {
		ev.LiveSessionID = ""
	}
	if r.audioCache != nil && ev.LLMResponse.Content != nil {
		for _, part := range ev.LLMResponse.Content.Parts {
			if part != nil && part.InlineData != nil && isValidAudioMIMEType(part.InlineData.MIMEType) {
				r.audioCache.CacheOutput(ctx, part.InlineData.Data, part.InlineData.MIMEType)
			}
		}
	}

	fnCalls := utils.FunctionCalls(ev.LLMResponse.Content)
	if len(fnCalls) > 0 {
		ev.LongRunningToolIDs = findLongRunningFunctionCallIDs(ev.LLMResponse.Content, r.tools)
	}

	// Snapshot fields read after sess.pushEvent(ev); downstream consumers
	// (e.g. runner OnEvent plugins) may mutate *ev in place.
	interrupted := ev.LLMResponse.Interrupted
	turnComplete := ev.LLMResponse.TurnComplete
	callResp := ev.LLMResponse
	if len(fnCalls) > 0 && callResp.Content != nil {
		callResp.Content = copyContent(callResp.Content)
		for _, part := range callResp.Content.Parts {
			if part != nil && part.FunctionCall != nil && part.FunctionCall.Args != nil {
				part.FunctionCall.Args = cloneArgs(part.FunctionCall.Args)
			}
		}
	}
	shouldFlush := r.audioCache != nil && (interrupted || turnComplete)
	// On a barge-in (interrupted without turnComplete), deliver interrupted
	// before saving model audio so callers can stop playback immediately;
	// otherwise save before turnComplete so callers stopping at turnComplete
	// still receive the flushed audio events (matching adk-python's
	// live/_live_llm_flow.py postprocess_live_flow).
	isBargeIn := interrupted && !turnComplete
	flushUser := turnComplete && !interrupted
	if shouldFlush && !isBargeIn {
		if !flushLiveAudio(ctx, r.sess, r.audioCache, flushUser) {
			return nil, true, nil
		}
	}
	if !r.sess.pushEvent(ctx, ev) {
		return nil, true, nil
	}
	if shouldFlush && isBargeIn {
		if !flushLiveAudio(ctx, r.sess, r.audioCache, false) {
			return nil, true, nil
		}
	}

	if len(fnCalls) == 0 {
		return nil, false, nil
	}
	respEv, err := r.flow.handleLiveFunctionCalls(ctx, r.tools, &callResp, r.streams)
	if err != nil {
		return nil, true, err
	}
	if respEv == nil {
		return nil, false, nil
	}
	if !r.sess.pushEvent(ctx, respEv) {
		return nil, true, nil
	}
	for fr := range respEv.LLMResponse.FunctionResponses() {
		if fr.Name == "task_completed" {
			time.Sleep(100 * time.Millisecond)
			return nil, true, nil
		}
	}
	return respEv.LLMResponse.Content, false, nil
}

// liveConnResult summarizes how a single live WebSocket connection ended.
// At most one of dialErr or resumableErr is non-nil; both are nil when the
// connection ended cleanly or already buffered its terminal error on sess via
// setFinalError.
type liveConnResult struct {
	dialErr          error
	resumableErr     error
	uptime           time.Duration
	deliveredContent bool
	resumptionHandle string
}

// liveConnLoop owns one live WebSocket connection from dial and initial
// history replay through directional server-receive/server-send pump teardown.
// A fresh liveConnLoop is created for each dial so per-connection channels and
// state cannot leak across reconnects.
type liveConnLoop struct {
	run           *liveRun
	conn          *googlellm.LiveConnection
	liveSessionID string
	eventsCh      chan *session.Event
	errCh         chan liveConnError
	// latestHandle is written only by receiveFromServer and read in
	// dialAndServe's defer after wg.Wait() joins receiveFromServer.
	latestHandle string
}

func (r *liveRun) newConnLoop() *liveConnLoop {
	return &liveConnLoop{
		run:      r,
		eventsCh: make(chan *session.Event),
		// Producers must guard sends with connCtx: once a reconnect (or any
		// teardown) abandons these unbuffered channels, dialAndServe's deferred
		// cancelConn is what unblocks them (issue #1152).
		errCh: make(chan liveConnError),
	}
}

// dialAndServe establishes one live WebSocket connection and runs its
// server-receive/server-send pumps and event loop until teardown or error.
// Opening and deferring close/join in the same function guarantees every
// post-connect exit path releases the socket (which genai dials with a
// context-less dialer) and joins both pumps before returning, so an old
// sendToServer pump can never outlive the connection or compete with a
// reconnected one on sess.inputCh.
func (c *liveConnLoop) dialAndServe(ctx agent.InvocationContext, client *genai.Client, connectCfg *genai.LiveConnectConfig, history []*genai.Content) (res liveConnResult) {
	// TODO(kdroste): refactor underlying context
	connCtx, cancelConn := context.WithCancel(ctx)

	// genai returns (nil, err) without closing the socket if the setup write
	// fails, and dials without ctx; the caller's reconnector bounds how many
	// fds a broken endpoint can strand.
	rawConn, err := client.Live.Connect(connCtx, c.run.flow.Model.Name(), connectCfg)
	if err != nil {
		cancelConn()
		log.Printf("failed to connect live session: %v\n", err) //nolint:forbidigo // pre-slog call site
		return liveConnResult{dialErr: err}
	}
	connectedAt := time.Now()
	if rawConn.SetupComplete != nil {
		c.liveSessionID = rawConn.SetupComplete.SessionID
	}
	c.conn = googlellm.NewLiveConnection(rawConn, c.run.flow.Model.Name())

	var wg sync.WaitGroup
	defer func() {
		cancelConn()
		// Close explicitly: genai dials the live socket with a context-less
		// websocket.DefaultDialer.Dial, so only Close releases it.
		_ = c.conn.Close()
		wg.Wait()
		res.resumptionHandle = c.latestHandle
	}()

	if len(history) > 0 {
		if err := c.conn.SendHistory(ctx, history); err != nil {
			log.Printf("failed to send history: %v\n", err) //nolint:forbidigo // pre-slog call site
			c.run.sess.setFinalError(err)
			return liveConnResult{}
		}
	}

	wg.Go(func() { c.receiveFromServer(ctx, connCtx) })
	wg.Go(func() { c.sendToServer(ctx, connCtx) })

	// pendingSend holds a function response awaiting delivery to the model,
	// queued on sess.inputCh so sendToServer is the connection's only writer;
	// a direct write from this loop races it and panics (#1819). It lives on
	// this connection, so a response pending when the socket drops is
	// discarded with the socket (tracked on #1819).
	var pendingSend *genai.Content
	var deliveredContent bool

	for {
		// Arm the inputCh send only while a response is pending, and hold
		// further events until it is delivered, so a second tool response
		// cannot overwrite the first (nil channel cases never fire in select).
		eventCase := c.eventsCh
		var inputCase chan agent.LiveRequest
		var inputReq agent.LiveRequest
		if pendingSend != nil {
			inputCase = c.run.sess.inputCh
			inputReq = agent.LiveRequest{Content: pendingSend}
			eventCase = nil
		}

		select {
		case ev := <-eventCase:
			// Check before handleModelEvent: downstream OnEvent plugins may
			// mutate *ev in place during pushEvent.
			if ev.LLMResponse.Content != nil {
				deliveredContent = true
			}
			toolResp, stop, err := c.run.handleModelEvent(ctx, ev)
			if err != nil {
				c.run.sess.setFinalError(err)
				return liveConnResult{}
			}
			if stop {
				return liveConnResult{}
			}
			pendingSend = toolResp
		case inputCase <- inputReq:
			pendingSend = nil
		case ce := <-c.errCh:
			if isResumable(ce.err) {
				log.Printf("Connection error, attempting to resume: %v\n", ce.err) //nolint:forbidigo // pre-slog call site
				// Score the connection's life from where the error was
				// produced, not from here: this loop also runs tools and
				// blocks on the caller, and crediting that time as uptime
				// would let a flapping backend pass as healthy.
				return liveConnResult{
					resumableErr:     ce.err,
					uptime:           ce.at.Sub(connectedAt),
					deliveredContent: deliveredContent,
				}
			}
			// Buffer the terminal error before deferred socket teardown so a
			// caller parked in Send never deadlocks waiting on outputCh, and a
			// peer reacting to TCP close cannot race sess.Close() ahead of it.
			// RunLive's deferred Close closes sess.done after teardown finishes,
			// unblocking Send and delivering finalErr via recvIter.
			c.run.sess.setFinalError(ce.err)
			return liveConnResult{}
		case <-c.run.sess.done:
			return liveConnResult{}
		case <-ctx.Done():
			c.run.sess.setFinalError(ctx.Err())
			return liveConnResult{}
		}
	}
}

func (c *liveConnLoop) receiveFromServer(ctx agent.InvocationContext, connCtx context.Context) {
	for {
		resp, err := c.conn.Recv(connCtx)
		if err != nil {
			c.reportErr(connCtx, err)
			return
		}
		if resp == nil {
			continue
		}
		if resp.LiveSessionID == "" {
			resp.LiveSessionID = c.liveSessionID
		}
		if h := resp.SessionResumptionHandle; h != "" {
			log.Printf("received session resumption handle: %s\n", h) //nolint:forbidigo // pre-slog call site
			c.latestHandle = h
		}
		if isEmptyLiveResponse(resp) {
			continue
		}
		ev := session.NewEvent(ctx, ctx.InvocationID())
		ev.Author = ctx.Agent().Name()
		ev.LLMResponse = *resp
		select {
		case c.eventsCh <- ev:
		case <-connCtx.Done():
			return
		}
	}
}

func (c *liveConnLoop) sendToServer(ctx agent.InvocationContext, connCtx context.Context) {
	for {
		select {
		case <-connCtx.Done():
			return
		case req := <-c.run.sess.inputCh:
			if connCtx.Err() != nil {
				return
			}
			if req.Content != nil {
				if err := c.conn.SendContent(connCtx, req.Content); err != nil {
					c.reportErr(connCtx, err)
					return
				}
			}
			if hasRealtimeInput(req.RealtimeInput) {
				if blob, ok := req.RealtimeInput.(*genai.Blob); ok && c.run.audioCache != nil && isValidAudioMIMEType(blob.MIMEType) {
					c.run.audioCache.CacheInput(ctx, blob.Data, blob.MIMEType)
				}
				if err := c.conn.SendRealtime(connCtx, req.RealtimeInput); err != nil {
					c.reportErr(connCtx, err)
					return
				}
			}
		}
	}
}

func (c *liveConnLoop) reportErr(connCtx context.Context, err error) {
	select {
	case c.errCh <- liveConnError{err: err, at: time.Now()}:
	case <-connCtx.Done():
	}
}

func buildLiveConnectConfig(modelName string, reqConfig *genai.GenerateContentConfig, liveRunConfig *agent.LiveRunConfig) *genai.LiveConnectConfig {
	if reqConfig == nil {
		reqConfig = &genai.GenerateContentConfig{}
	}
	// ThinkingConfig is not forwarded because shared-config agents may target
	// live models that do not support thinking budgets.
	cfg := &genai.LiveConnectConfig{
		ResponseModalities:       liveRunConfig.ResponseModalities,
		SpeechConfig:             liveRunConfig.SpeechConfig,
		SystemInstruction:        reqConfig.SystemInstruction,
		Tools:                    reqConfig.Tools,
		SessionResumption:        liveRunConfig.SessionResumption,
		InputAudioTranscription:  liveRunConfig.InputAudioTranscription,
		OutputAudioTranscription: liveRunConfig.OutputAudioTranscription,
		RealtimeInputConfig:      liveRunConfig.RealtimeInputConfig,
		ContextWindowCompression: liveRunConfig.ContextWindowCompression,
		AvatarConfig:             liveRunConfig.AvatarConfig,
		TranslationConfig:        liveRunConfig.TranslationConfig,
		Temperature:              reqConfig.Temperature,
		TopP:                     reqConfig.TopP,
		TopK:                     reqConfig.TopK,
		MaxOutputTokens:          reqConfig.MaxOutputTokens,
		Seed:                     reqConfig.Seed,
		MediaResolution:          reqConfig.MediaResolution,
		SafetySettings:           reqConfig.SafetySettings,
	}
	// Leave affective dialog and proactivity unset for the models
	// IsGemini3OrNewerLive matches. Affective dialog is not supported on them,
	// and proactive audio is either always on (Gemini 3.8 Live, where
	// sending proactive_audio: false is an error) or not supported
	// (Gemini 3.1 Flash Live). Live Translate is excluded by
	// IsGemini3OrNewerLive and still gets both. The exception is Gemini 4 and
	// later, including current Live models whose names have no version number,
	// which, as in adk-python's flows/llm_flows/basic.py, keep the proactivity
	// settings other than proactive audio.
	switch {
	case !googlellm.IsGemini3OrNewerLive(modelName):
		cfg.EnableAffectiveDialog = liveRunConfig.EnableAffectiveDialog
		cfg.Proactivity = liveRunConfig.Proactivity
	case googlellm.IsGemini4OrNewerLive(modelName) && liveRunConfig.Proactivity != nil:
		proactivity := *liveRunConfig.Proactivity
		proactivity.ProactiveAudio = nil
		if proactivity != (genai.ProactivityConfig{}) {
			cfg.Proactivity = &proactivity
		}
	}
	return cfg
}

// resumptionConfig returns a copy of existing with handle applied (and
// Transparent enabled on Vertex AI), or existing unchanged when handle is empty
// (preserving any existing handle).
func resumptionConfig(existing *genai.SessionResumptionConfig, handle string, isVertexAI bool) *genai.SessionResumptionConfig {
	if handle == "" {
		return existing
	}
	cfg := &genai.SessionResumptionConfig{}
	if existing != nil {
		*cfg = *existing
	}
	cfg.Handle = handle
	if isVertexAI {
		cfg.Transparent = true
	}
	return cfg
}
