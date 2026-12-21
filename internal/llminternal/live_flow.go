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
	"context"
	"fmt"
	"iter"
	"log"
	"sync/atomic"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal/googlellm"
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
		// IsGemini3xLive and still gets both. The exception is a Live model
		// whose name has no version number: it is newer than 3.x and, as in
		// adk-python's flows/llm_flows/basic.py, keeps the proactivity
		// settings other than proactive audio.
		modelName := f.Model.Name()
		switch {
		case !googlellm.IsGemini3xLive(modelName):
			liveConnectConfig.EnableAffectiveDialog = live.EnableAffectiveDialog
			liveConnectConfig.Proactivity = live.Proactivity
		case googlellm.IsUnnumberedGeminiLive(modelName) && live.Proactivity != nil:
			proactivity := *live.Proactivity
			proactivity.ProactiveAudio = nil
			if proactivity != (genai.ProactivityConfig{}) {
				liveConnectConfig.Proactivity = &proactivity
			}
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
			var liveSessionID string
			if liveSession.SetupComplete != nil {
				liveSessionID = liveSession.SetupComplete.SessionID
			}
			liveConn := googlellm.NewLiveConnection(liveSession, f.Model.Name())

			cleanup := func() {
				cancelConn()
				_ = liveConn.Close()
			}

			eventsChan := make(chan *session.Event)
			// Producers guard sends with connCtx so teardown also releases a
			// producer if both error slots are already occupied (issue #1152).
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
						if resp.LiveSessionID == "" {
							resp.LiveSessionID = liveSessionID
						}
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

			// Report only writes of the pending response; user writes must not
			// consume its acknowledgment. Release follow-ups after that response
			// is written, or after a disconnected sender exits, so they reach
			// the next connection.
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
							if reportTarget.CompareAndSwap(req.Content, nil) {
								select {
								case written <- req.Content:
								case <-connCtx.Done():
									return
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
				// Handle an already queued error before offering the sender
				// more work. A single select could choose a pending write
				// even when the reader has already reported a disconnect.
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
				if pendingSend != nil {
					eventCase = nil
					if !handedOff {
						inputCase = sess.inputCh
						inputReq = agent.LiveRequest{Content: pendingSend}
					}
				}
				select {
				case ev := <-eventCase:
					if ev.LLMResponse.Content == nil && !ev.TurnComplete && !ev.Interrupted &&
						(ev.InputTranscription != nil || ev.OutputTranscription != nil || ev.SessionResumptionHandle != "") {
						ev.LiveSessionID = ""
					}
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
					callResp := ev.LLMResponse
					if len(fnCalls) > 0 && callResp.Content != nil {
						callResp.Content = copyContent(callResp.Content)
						for _, part := range callResp.Content.Parts {
							if part != nil && part.FunctionCall != nil && part.FunctionCall.Args != nil {
								part.FunctionCall.Args = cloneArgs(part.FunctionCall.Args)
							}
						}
					}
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
						respEv, err := f.handleLiveFunctionCalls(ctx, tools, &callResp, sess)
						if err != nil {
							sess.pushError(err)
							cleanup()
							return
						}
						if respEv != nil {
							// Event callbacks may rewrite response IDs in place. Keep
							// the sender and its acknowledgment on the original IDs.
							responseContent := copyContent(respEv.LLMResponse.Content)
							if !sess.pushEvent(respEv) {
								cleanup()
								return
							}
							// Check if task_completed was invoked.
							var isTaskCompleted bool
							if responseContent != nil {
								for _, part := range responseContent.Parts {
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
							pendingSend = responseContent
							handedOff = false
							reportTarget.Store(pendingSend)
						}
					}
				case inputCase <- inputReq:
					// Dequeued, not yet written: the gate stays closed until the
					// sender reports the write.
					handedOff = true
				case c := <-written:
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
			select {
			case <-senderDone:
			case <-ctx.Done():
				sess.setFinalError(ctx.Err())
				return
			case <-sess.done:
				return
			}
			sess.markPendingSent(pendingSend)

			if !reconnect {
				break
			}
			isReconnect = true
		}
	}()

	return sess, sess.recvIter(), nil
}
