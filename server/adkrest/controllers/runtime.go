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

package controllers

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"time"
	"unicode/utf8"

	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/agent"
	"google.golang.org/adk/artifact"
	"google.golang.org/adk/internal/fileuriinternal"
	"google.golang.org/adk/memory"
	"google.golang.org/adk/runner"
	"google.golang.org/adk/server/adkrest/internal/models"
	"google.golang.org/adk/server/fileuri"
	"google.golang.org/adk/session"
)

// defaultSSETimeout is the write deadline for an SSE response when none is
// configured. It matches the web launcher's --sse-write-timeout default.
const defaultSSETimeout = 120 * time.Second

// RuntimeAPIController is the controller for the Runtime API.
type RuntimeAPIController struct {
	sseTimeout        time.Duration
	sessionService    session.Service
	memoryService     memory.Service
	artifactService   artifact.Service
	agentLoader       agent.Loader
	pluginConfig      runner.PluginConfig
	autoCreateSession bool
	fileURIPolicy     *fileuri.Policy

	liveKeepaliveTimeout time.Duration
	// livePingInterval is how often the server pings a live connection. Zero
	// when the keepalive is off.
	livePingInterval time.Duration
}

// defaultLiveKeepaliveTimeout follows uvicorn, which serves adk-python's
// /run_live: ws_ping_interval and ws_ping_timeout are 20s each, so a peer that
// stops answering pings is dropped after roughly 40s.
const defaultLiveKeepaliveTimeout = 40 * time.Second

// maxLiveMessageBytes is the read limit RunLiveHandler applies to a single
// client-sent WebSocket message. Matches uvicorn's ws_max_size default,
// which adk-python's dev servers (adk web, adk api_server) leave unset, so
// a message either server accepts, the other does too.
//
// Unexported: nothing currently overrides it. If that's needed later, make
// it configurable with zero meaning this default, the same way
// ServerConfig.MaxPayloadSize works.
const maxLiveMessageBytes = 16 << 20 // 16 MiB

// NewRuntimeAPIController creates the controller for the Runtime API. It sets
// no file URI policy, so file URIs in messages are denied unless
// [RuntimeAPIController.WithFileURIPolicy] sets one or the
// ADK_ALLOW_ALL_FILE_URIS environment variable is "1" or "true".
//
// sseTimeout is the write deadline for a /run_sse response, measured from
// when the request arrives. Zero means 120 seconds. Negative means no
// deadline, which also clears the http.Server's WriteTimeout.
func NewRuntimeAPIController(sessionService session.Service, memoryService memory.Service, agentLoader agent.Loader, artifactService artifact.Service, sseTimeout time.Duration, pluginConfig runner.PluginConfig, autoCreateSession bool) *RuntimeAPIController {
	if sseTimeout == 0 {
		sseTimeout = defaultSSETimeout
	}
	c := &RuntimeAPIController{sessionService: sessionService, memoryService: memoryService, agentLoader: agentLoader, artifactService: artifactService, sseTimeout: sseTimeout, pluginConfig: pluginConfig, autoCreateSession: autoCreateSession}
	c.setLiveKeepalive(defaultLiveKeepaliveTimeout)
	return c
}

// WithFileURIPolicy sets the policy that decides which file URIs in the
// messages of /run, /run_sse and /run_live reach the model. A denied file part
// reaches it as a text placeholder. A nil policy, the default, denies every
// file URI, unless the ADK_ALLOW_ALL_FILE_URIS environment variable is "1" or
// "true". See [fileuri.Policy]. Call it before the controller serves requests;
// to change what is admitted while serving, use a [fileuri.Predicate].
func (c *RuntimeAPIController) WithFileURIPolicy(policy *fileuri.Policy) {
	c.fileURIPolicy = policy
}

// setLiveKeepalive sets the /run_live keepalive timeout and the ping interval
// derived from it. A timeout of zero or less turns the keepalive off.
func (c *RuntimeAPIController) setLiveKeepalive(timeout time.Duration) {
	c.liveKeepaliveTimeout = timeout
	c.livePingInterval = 0
	if timeout > 0 {
		// A timeout under 2ns would halve to zero, which time.NewTicker rejects.
		c.livePingInterval = max(timeout/2, time.Nanosecond)
	}
}

// RunAgent executes a non-streaming agent run for a given session and message.
func (c *RuntimeAPIController) RunHandler(rw http.ResponseWriter, req *http.Request) error {
	runAgentRequest, err := decodeRequestBody(req)
	if err != nil {
		return err
	}
	sessionEvents, err := c.runAgent(req.Context(), runAgentRequest)
	if err != nil {
		return err
	}
	// Not `var events []models.Event`: a nil slice encodes as JSON null, and
	// clients expect a list, empty for a run that produced no events.
	events := []models.Event{}
	for _, event := range sessionEvents {
		events = append(events, models.FromSessionEvent(*event))
	}
	EncodeJSONResponse(events, http.StatusOK, rw)
	return nil
}

// RunAgent executes a non-streaming agent run for a given session and message.
func (c *RuntimeAPIController) runAgent(ctx context.Context, runAgentRequest models.RunAgentRequest) ([]*session.Event, error) {
	err := c.validateSessionExists(ctx, runAgentRequest.AppName, runAgentRequest.UserId, runAgentRequest.SessionId)
	if err != nil {
		return nil, err
	}

	r, rCfg, err := c.getRunner(runAgentRequest)
	if err != nil {
		return nil, err
	}
	// Last, so a request the session lookup or getRunner refuses never reaches
	// the policy.
	runAgentRequest.NewMessage = *fileuriinternal.CheckContent(ctx, &runAgentRequest.NewMessage, c.fileURIPolicy.CheckPart)

	var opts []runner.RunOption
	if runAgentRequest.StateDelta != nil {
		opts = append(opts, runner.WithStateDelta(*runAgentRequest.StateDelta))
	}
	resp := r.Run(ctx, runAgentRequest.UserId, runAgentRequest.SessionId, &runAgentRequest.NewMessage, *rCfg, opts...)

	var events []*session.Event
	for event, err := range resp {
		if err != nil {
			return nil, newStatusError(fmt.Errorf("failed to run agent: %w", err), http.StatusInternalServerError)
		}
		events = append(events, event)
	}
	return events, nil
}

// checkLiveContent applies the file URI policy to a /run_live message. It
// runs on the connection's reader goroutine, which net/http does not recover,
// so a panicking policy predicate would otherwise stop the process. ok is
// false when the check panicked. The panic value is dropped unread, so it
// cannot reach the close reason the caller sees.
func (c *RuntimeAPIController) checkLiveContent(ctx context.Context, content *genai.Content) (checked *genai.Content, ok bool) {
	defer func() {
		if recover() != nil {
			checked, ok = nil, false
		}
	}()
	return fileuriinternal.CheckContent(ctx, content, c.fileURIPolicy.CheckPart), true
}

// RunSSEHandler executes an agent run and streams the resulting events using Server-Sent Events (SSE).
func (c *RuntimeAPIController) RunSSEHandler(rw http.ResponseWriter, req *http.Request) {
	// set custom deadlines for this request - it overrides server-wide timeouts
	rc := http.NewResponseController(rw)
	var deadline time.Time // the zero time clears any deadline
	if c.sseTimeout > 0 {
		deadline = time.Now().Add(c.sseTimeout)
	}
	err := rc.SetWriteDeadline(deadline)
	if err != nil {
		http.Error(rw, "failed to set write deadline: "+err.Error(), http.StatusInternalServerError)
		return
	}

	runAgentRequest, err := decodeRequestBody(req)
	if err != nil {
		http.Error(rw, "failed to decode request body: "+err.Error(), http.StatusBadRequest)
		return
	}

	err = c.validateSessionExists(req.Context(), runAgentRequest.AppName, runAgentRequest.UserId, runAgentRequest.SessionId)
	if err != nil {
		http.Error(rw, "failed to find the session: "+err.Error(), statusOf(err))
		return
	}

	r, rCfg, err := c.getRunner(runAgentRequest)
	if err != nil {
		http.Error(rw, "failed to get runner: "+err.Error(), http.StatusInternalServerError)
		return
	}
	// After the refusals above, and before the flush below, so a predicate
	// that panics aborts the request before a 200 is committed.
	runAgentRequest.NewMessage = *fileuriinternal.CheckContent(req.Context(), &runAgentRequest.NewMessage, c.fileURIPolicy.CheckPart)

	// Flush as soon as possible so the client doesn't drop connection.
	// Add the headers after the error handling to avoid wrong content type.
	// The charset is redundant — text/event-stream is always UTF-8 — but is
	// stated anyway, which is what its registration allows the parameter for.
	// RFC 7231 removed the old ISO-8859-1 default for text/*, yet clients
	// still implement it and mojibake every non-ASCII rune when it is absent.
	rw.Header().Set("Content-Type", "text/event-stream; charset=UTF-8")
	rw.Header().Set("Cache-Control", "no-cache")
	rw.Header().Set("Connection", "keep-alive")
	if err := rc.Flush(); err != nil {
		http.Error(rw, "failed to flush headers", http.StatusInternalServerError)
		return
	}

	opts := []runner.RunOption{}
	if runAgentRequest.StateDelta != nil {
		opts = append(opts, runner.WithStateDelta(*runAgentRequest.StateDelta))
	}
	resp := r.Run(req.Context(), runAgentRequest.UserId, runAgentRequest.SessionId, &runAgentRequest.NewMessage, *rCfg, opts...)

	for event, err := range resp {
		if err != nil {
			err := flashErrorEvent(rc, rw, err)
			// The error is returned only when we cannot communicate with the client
			// Exit the handler as connection is closed.
			if err != nil {
				log.Printf("failed to flash error event: %v", err)
				return
			}
			continue
		}
		if event == nil {
			continue
		}
		// Skip reporting error if it fails to marshal to the client (to avoid recursive error reporting).
		marshalledData, err := json.Marshal(models.FromSessionEvent(*event))
		if err != nil {
			log.Printf("failed to marshal event: %v", err)
			return
		}
		err = flashEvent(rc, rw, string(marshalledData))
		if err != nil {
			log.Printf("failed to flash event: %v", err)
			return
		}
	}
}

func flashErrorEvent(rc *http.ResponseController, rw http.ResponseWriter, origError error) error {
	_, err := fmt.Fprintf(rw, "event: error\n")
	if err != nil {
		return fmt.Errorf("write error event: %w", err)
	}
	safeErrorJSON, err := json.Marshal(map[string]string{"error": origError.Error()})
	if err != nil {
		// Skip reporting error if it fails to marshal to the client (to avoid recursive error reporting).
		return fmt.Errorf("marshal error event: %w", err)
	}
	return flashEvent(rc, rw, string(safeErrorJSON))
}

func flashEvent(rc *http.ResponseController, rw http.ResponseWriter, data string) error {
	_, err := fmt.Fprintf(rw, "data: %s\n\n", data)
	if err != nil {
		return fmt.Errorf("write response: %w", err)
	}
	err = rc.Flush()
	if err != nil {
		return fmt.Errorf("flush event: %w", err)
	}
	return nil
}

// validateSessionExists answers 404 before a run starts when the session is
// missing.
func (c *RuntimeAPIController) validateSessionExists(ctx context.Context, appName, userID, sessionID string) error {
	// When AutoCreateSession is enabled, the runner is responsible for
	// creating a missing session. Skip the existence check so the request
	// can reach the runner, matching ADK-Python behavior.
	if c.autoCreateSession {
		return nil
	}
	_, err := c.sessionService.Get(ctx, &session.GetRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	})
	if err != nil {
		// A session the service reports missing, or one the request does not
		// fully name, is the client's 404. A service that failed to answer is
		// the server's fault, as in writeSessionServiceError.
		code := http.StatusInternalServerError
		if errors.Is(err, session.ErrNotFound) || appName == "" || userID == "" || sessionID == "" {
			code = http.StatusNotFound
		}
		return newStatusError(fmt.Errorf("failed to get session: %w", err), code)
	}
	return nil
}

func (c *RuntimeAPIController) getRunner(req models.RunAgentRequest) (*runner.Runner, *agent.RunConfig, error) {
	curAgent, err := c.agentLoader.LoadAgent(req.AppName)
	if err != nil {
		return nil, nil, newStatusError(fmt.Errorf("failed to load agent: %w", err), http.StatusInternalServerError)
	}

	r, err := runner.New(runner.Config{
		AppName:           req.AppName,
		Agent:             curAgent,
		SessionService:    c.sessionService,
		MemoryService:     c.memoryService,
		ArtifactService:   c.artifactService,
		PluginConfig:      c.pluginConfig,
		AutoCreateSession: c.autoCreateSession,
	},
	)
	if err != nil {
		return nil, nil, newStatusError(fmt.Errorf("failed to create runner: %w", err), http.StatusInternalServerError)
	}

	streamingMode := agent.StreamingModeNone
	if req.Streaming {
		streamingMode = agent.StreamingModeSSE
	}
	return r, &agent.RunConfig{
		StreamingMode: streamingMode,
	}, nil
}

func decodeRequestBody(req *http.Request) (models.RunAgentRequest, error) {
	var runAgentRequest models.RunAgentRequest
	d := json.NewDecoder(req.Body)
	d.DisallowUnknownFields()
	if err := d.Decode(&runAgentRequest); err != nil {
		return runAgentRequest, newStatusError(fmt.Errorf("failed to decode request: %w", err), http.StatusBadRequest)
	}
	return runAgentRequest, nil
}

func (c *RuntimeAPIController) RunLiveHandler(rw http.ResponseWriter, req *http.Request) error {
	upgrader := websocket.Upgrader{
		ReadBufferSize:  1024,
		WriteBufferSize: 1024,
	}

	q := req.URL.Query()
	appName := q.Get("appName")
	if appName == "" {
		appName = q.Get("app_name")
	}
	userID := q.Get("userId")
	if userID == "" {
		userID = q.Get("user_id")
	}
	sessionID := q.Get("sessionId")
	if sessionID == "" {
		sessionID = q.Get("session_id")
	}

	if appName == "" || userID == "" || sessionID == "" {
		return fmt.Errorf("appName, userId, and sessionId are required")
	}

	ws, err := upgrader.Upgrade(rw, req, nil)
	if err != nil {
		return fmt.Errorf("failed to upgrade to websocket: %w", err)
	}
	defer func() {
		_ = ws.Close()
	}()

	// The upgrade bypasses MaxBytesMiddleware, and gorilla/websocket has no default limit.
	ws.SetReadLimit(maxLiveMessageBytes)

	stopPings, peerGone := c.startLiveKeepalive(req.Context(), ws)
	defer stopPings()

	sendClose := func(code int, reason string) {
		_ = ws.WriteMessage(websocket.CloseMessage, websocket.FormatCloseMessage(code, truncateCloseReason(reason)))
		// Only the close reply matters from here. The keepalive's pong handler
		// would push the deadline below out on every pong, so a client sending
		// pongs could hold the connection open past the drain.
		ws.SetPongHandler(nil)
		_ = ws.SetReadDeadline(time.Now().Add(time.Second))
		for {
			if _, _, err := ws.ReadMessage(); err != nil {
				break
			}
		}
	}

	r, _, err := c.getRunner(models.RunAgentRequest{AppName: appName, UserId: userID, SessionId: sessionID})
	if err != nil {
		closeReason := err.Error()
		if _, loadErr := c.agentLoader.LoadAgent(appName); loadErr != nil {
			closeReason = fmt.Sprintf("agent %s not found for original error: %v", appName, err)
		}
		log.Printf("Failed to get runner for app %s: %v", appName, err)
		sendClose(websocket.CloseInternalServerErr, closeReason)
		return nil
	}

	// Read from Runner and write back to client over the WebSocket
	liveSession, eventIter, err := r.RunLive(req.Context(), userID, sessionID, agent.LiveRunConfig{
		MaxLLMCalls:              100, // Reasonable default
		ResponseModalities:       []genai.Modality{genai.ModalityAudio},
		InputAudioTranscription:  &genai.AudioTranscriptionConfig{},
		OutputAudioTranscription: &genai.AudioTranscriptionConfig{},
	})
	if err != nil {
		log.Printf("RunLive failed for app %s: %v", appName, err)
		sendClose(websocket.CloseInternalServerErr, err.Error())
		return nil
	}
	defer func() {
		_ = liveSession.Close()
	}()
	// Once the keepalive gives up, neither a reader blocked in Send nor the
	// loop below waiting on the agent would see the socket close. Closing the
	// session returns both.
	defer context.AfterFunc(peerGone, func() { _ = liveSession.Close() })()

	// checkPanicked is closed by the reader when the file URI check panics,
	// and readerDone when the reader returns.
	checkPanicked := make(chan struct{})
	readerDone := make(chan struct{})

	// Spawning goroutine for reading from the client over WebSocket and pushing it to Runner
	go func() {
		defer close(readerDone)
		defer func() {
			_ = liveSession.Close()
		}()
		for {
			// Armed only while waiting on the client, so neither session
			// setup nor a slow hand-off to the agent counts against a peer
			// that answers every ping.
			_ = ws.SetReadDeadline(c.liveDeadline())
			messageType, p, err := ws.ReadMessage()
			if err != nil {
				if !websocket.IsCloseError(err, websocket.CloseNormalClosure, websocket.CloseGoingAway) {
					log.Printf("WebSocket read error for app %s: %v", appName, err)
				}
				_ = ws.Close()
				break
			}

			if messageType == websocket.BinaryMessage {
				if err := liveSession.Send(agent.LiveRequest{
					RealtimeInput: &genai.Blob{
						MIMEType: "audio/pcm;rate=16000",
						Data:     p,
					},
				}); err != nil {
					log.Printf("Failed to send binary data to Gemini for app %s: %v", appName, err)
					break
				}
			} else if messageType == websocket.TextMessage {
				var apiReq models.LiveRequest
				if err := json.Unmarshal(p, &apiReq); err != nil {
					log.Printf("Failed to unmarshal client message for app %s: %v", appName, err)
					continue
				}

				if apiReq.Close {
					break
				}

				content, ok := c.checkLiveContent(req.Context(), apiReq.Content)
				if !ok {
					// The handler sends the close once this goroutine stops
					// reading; see below.
					close(checkPanicked)
					break
				}
				liveReq := agent.LiveRequest{
					Content: content,
				}

				if apiReq.ActivityStart != nil {
					liveReq.RealtimeInput = apiReq.ActivityStart
				} else if apiReq.ActivityEnd != nil {
					liveReq.RealtimeInput = apiReq.ActivityEnd
				} else if apiReq.Blob != nil {
					liveReq.RealtimeInput = &genai.Blob{
						MIMEType: apiReq.Blob.MIMEType,
						Data:     apiReq.Blob.Data,
					}
				}

				if err := liveSession.Send(liveReq); err != nil {
					log.Printf("Failed to send message to Gemini for app %s: %v", appName, err)
					break
				}
			}
		}
	}()

	for event, err := range eventIter {
		// A peer that accepts nothing for the keepalive timeout has stopped
		// responding too, even if it keeps sending messages or pongs that
		// extend the read deadline. Set on every pass, before either write
		// below, so neither blocks without bound or inherits a deadline that
		// expired while the agent was quiet.
		_ = ws.SetWriteDeadline(c.liveDeadline())
		if err != nil {
			log.Printf("RunLive failed: %v\n", err)
			_ = ws.WriteMessage(websocket.CloseMessage, websocket.FormatCloseMessage(websocket.CloseInternalServerErr, truncateCloseReason(err.Error())))
			break
		}

		err = ws.WriteJSON(models.FromSessionEvent(*event))
		if err != nil {
			break
		}
	}

	select {
	case <-checkPanicked:
		// Here rather than on the reader: sendClose writes, which only this
		// goroutine does, and drains the client's frames, which it may do once
		// the reader has returned. A fixed reason, so the panic never reaches
		// the caller.
		<-readerDone
		// The loop's last deadline may have passed while the agent was quiet.
		_ = ws.SetWriteDeadline(time.Now().Add(time.Second))
		sendClose(websocket.CloseInternalServerErr, "internal error")
	default:
	}
	return nil
}

// startLiveKeepalive starts the pings and pong handler of the /run_live
// keepalive, so a peer that stops responding is dropped. The keepalive's
// deadlines are set around each read and write, from
// [RuntimeAPIController.liveDeadline]. It returns the function that stops the
// pinger, which the caller must call, and a context that is cancelled once a
// ping cannot be written within the timeout.
func (c *RuntimeAPIController) startLiveKeepalive(ctx context.Context, ws *websocket.Conn) (stop func(), peerGone context.Context) {
	// Detached from the request so only the keepalive cancels it.
	peerGone, giveUp := context.WithCancel(context.WithoutCancel(ctx))
	if c.liveKeepaliveTimeout <= 0 {
		return giveUp, peerGone
	}

	ws.SetPongHandler(func(string) error {
		// A failure means the connection is already gone, which the read in
		// progress reports.
		_ = ws.SetReadDeadline(c.liveDeadline())
		return nil
	})

	// Ping from a goroutine of its own: the caller's write loop blocks on the
	// event iterator, so it cannot also keep the clock running. WriteControl is
	// the one write method gorilla allows concurrently with the others.
	done := make(chan struct{})
	ticker := time.NewTicker(c.livePingInterval)
	go func() {
		defer ticker.Stop()
		for {
			select {
			case <-done:
				return
			case <-ticker.C:
				// The same deadline as an event write, so a slow event write
				// that finishes within its own deadline does not fail a queued
				// ping and close the connection. The read deadline still runs
				// from the last pong or client message, so the client stays
				// connected only while the next pong or message lands within
				// the timeout of the previous one.
				if err := ws.WriteControl(websocket.PingMessage, nil, c.liveDeadline()); err != nil {
					_ = ws.Close()
					giveUp()
					return
				}
			}
		}
	}()
	return func() { close(done); giveUp() }, peerGone
}

// liveDeadline returns the deadline for the next read or write on a live
// connection: the keepalive timeout from now, or the zero time, which sets no
// deadline, when the keepalive is off.
func (c *RuntimeAPIController) liveDeadline() time.Time {
	if c.liveKeepaliveTimeout <= 0 {
		return time.Time{}
	}
	return time.Now().Add(c.liveKeepaliveTimeout)
}

// maxCloseReason is the longest reason a websocket close frame can carry: a
// control frame payload is capped at 125 bytes and the close code takes two.
const maxCloseReason = 123

// truncateCloseReason trims reason to fit a close frame, on a rune boundary
// because the reason must be valid UTF-8. gorilla refuses to send an over-long
// control frame at all, so without this a long error reaches the browser as a
// bare abnormal closure carrying no explanation.
func truncateCloseReason(reason string) string {
	if len(reason) <= maxCloseReason {
		return reason
	}
	truncated := reason[:maxCloseReason]
	for len(truncated) > 0 && !utf8.ValidString(truncated) {
		truncated = truncated[:len(truncated)-1]
	}
	return truncated
}
