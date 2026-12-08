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
	"fmt"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"
	"unicode/utf8"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/model"
)

const (
	cascadeTurnFailedCode    = "CASCADE_TURN_FAILED"
	cascadeTurnFailedMessage = "Cascaded reasoning turn encountered an error."
	defaultPCMRate           = 24000
)

type turnPhase int

const (
	phaseListening turnPhase = iota
	phaseThinking
	phaseAgentSpeaking
)

type spokenMark struct {
	startMs float64
	text    string
}

type turnHandle struct {
	ctx    context.Context
	cancel context.CancelFunc
	seq    uint64
}

type audioItem struct {
	blob       *genai.Blob
	endSegment bool
}

// cascadeLiveConnection adapts a text-only [model.LLM] with [LiveIngress] and
// [LiveEgress] transforms to satisfy [model.LiveConnection].
type cascadeLiveConnection struct {
	llmReq  *model.LLMRequest
	llm     model.LLM
	ingress LiveIngress
	egress  LiveEgress

	ctx    context.Context
	cancel context.CancelFunc

	// Lock ordering: mu -> outMu and mu -> audioMu. Neither outMu nor audioMu
	// ever acquires mu.
	mu                  sync.Mutex
	now                 func() time.Time
	contents            []*genai.Content
	closed              bool
	err                 error
	phase               turnPhase
	turnActive          bool
	pendingTurn         *turnHandle
	rerunRequested      bool
	turnSeq             uint64
	turnCanceled        bool
	turnCancel          context.CancelFunc
	spokenMarks         []spokenMark
	turnAudioMs         float64
	sentenceStartMs     float64
	playbackStart       time.Time
	hasPlaybackStart    bool
	pendingFunctionCall *model.LLMResponse

	turnWake chan struct{}

	audioMu     sync.Mutex
	audioQueue  []audioItem
	audioWake   chan struct{}
	audioClosed bool

	outMu     sync.Mutex
	outQueue  []*model.LLMResponse
	outWake   chan struct{}
	outClosed bool
	outErr    error

	wg sync.WaitGroup
}

var _ model.LiveConnection = (*cascadeLiveConnection)(nil)

func newCascadeLiveConnection(
	dialCtx context.Context,
	req *model.LLMRequest,
	llm model.LLM,
	ingress LiveIngress,
	egress LiveEgress,
) *cascadeLiveConnection {
	var baseReq model.LLMRequest
	if req != nil {
		baseReq = *req
	}
	connCtx, cancel := context.WithCancel(context.WithoutCancel(dialCtx))
	c := &cascadeLiveConnection{
		llmReq:   &baseReq,
		llm:      llm,
		ingress:  ingress,
		egress:   egress,
		ctx:      connCtx,
		cancel:   cancel,
		now:      time.Now,
		contents: filterMediaHistory(baseReq.Contents),
		phase:    phaseListening,
		turnWake: make(chan struct{}, 1),
	}
	c.wg.Add(2)
	go c.pumpIngress()
	go c.driveTurns()
	return c
}

// SendHistory replaces the connection's conversation history with a filtered
// copy of history (dropping nil entries, audio parts, and internal live
// artifact references). When the surviving history ends with a user turn,
// SendHistory starts a reasoning turn immediately without waiting for new
// input. Caller slices and contents are not modified.
func (c *cascadeLiveConnection) SendHistory(ctx context.Context, history []*genai.Content) error {
	if ctx == nil {
		return errors.New("cascadelive: nil context")
	}
	c.mu.Lock()
	if err := c.closedErrLocked(); err != nil {
		c.mu.Unlock()
		return err
	}
	if err := ctx.Err(); err != nil {
		c.mu.Unlock()
		return err
	}
	c.contents = filterMediaHistory(history)
	wake := false
	if len(c.contents) > 0 && c.contents[len(c.contents)-1].Role == genai.RoleUser {
		wake = c.startReasoningLocked()
	}
	c.mu.Unlock()
	if wake {
		c.signalTurnWake()
	}
	return nil
}

// SendContent appends a non-partial user or tool-response content and starts a
// reasoning turn (queuing a rerun if one is already in flight). Partial
// content updates are ignored.
func (c *cascadeLiveConnection) SendContent(ctx context.Context, content *genai.Content, partial bool) error {
	if ctx == nil {
		return errors.New("cascadelive: nil context")
	}
	c.mu.Lock()
	if err := c.closedErrLocked(); err != nil {
		c.mu.Unlock()
		return err
	}
	if err := ctx.Err(); err != nil {
		c.mu.Unlock()
		return err
	}
	if content == nil || len(content.Parts) == 0 {
		c.mu.Unlock()
		return errors.New("cascadelive: empty content")
	}
	if partial {
		c.mu.Unlock()
		return nil
	}
	c.contents = append(c.contents, content)
	wake := c.startReasoningLocked()
	c.mu.Unlock()
	if wake {
		c.signalTurnWake()
	}
	return nil
}

// SendRealtime accepts audio/* blobs, ActivityStart, and ActivityEnd signals.
// Non-audio blobs and nil values are dropped silently without ending an active
// audio segment. ActivityStart triggers barge-in when the agent is thinking or
// speaking and is ignored while idle.
func (c *cascadeLiveConnection) SendRealtime(ctx context.Context, input any) error {
	if ctx == nil {
		return errors.New("cascadelive: nil context")
	}
	if err := c.closedErr(); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	switch v := input.(type) {
	case nil:
		return nil
	case *genai.ActivityStart:
		if v == nil {
			return nil
		}
		c.onSpeechStarted()
		return nil
	case genai.ActivityStart:
		c.onSpeechStarted()
		return nil
	case *genai.ActivityEnd:
		if v == nil {
			return nil
		}
		return c.pushAudio(audioItem{endSegment: true})
	case genai.ActivityEnd:
		return c.pushAudio(audioItem{endSegment: true})
	case *genai.Blob:
		if v == nil || !strings.HasPrefix(v.MIMEType, "audio/") {
			return nil
		}
		return c.pushAudio(audioItem{blob: v})
	case genai.Blob:
		if !strings.HasPrefix(v.MIMEType, "audio/") {
			return nil
		}
		blob := v
		return c.pushAudio(audioItem{blob: &blob})
	default:
		return fmt.Errorf("cascadelive: unsupported real-time input type: %T", input)
	}
}

// SendAudioStreamEnd terminates the current audio segment without closing the
// connection. When no segment is open, it is a no-op.
func (c *cascadeLiveConnection) SendAudioStreamEnd(ctx context.Context) error {
	if ctx == nil {
		return errors.New("cascadelive: nil context")
	}
	if err := c.closedErr(); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return c.pushAudio(audioItem{endSegment: true})
}

// SendContextUpdate is a no-op that returns nil without invoking the
// underlying text model, ingress, or egress, because each reasoning turn reads
// the shared request configuration. It returns nil unconditionally, including
// after Close or an ingress error, and is safe for concurrent use.
func (c *cascadeLiveConnection) SendContextUpdate(context.Context, model.LiveContextUpdate) error {
	return nil
}

// Recv returns the next queued response in FIFO order. After the connection
// closes, Recv drains any remaining queued responses before returning the
// stored fatal ingress error or [model.ErrLiveConnectionClosed].
func (c *cascadeLiveConnection) Recv(ctx context.Context) (*model.LLMResponse, error) {
	if ctx == nil {
		return nil, errors.New("cascadelive: nil context")
	}
	for {
		c.outMu.Lock()
		if len(c.outQueue) > 0 {
			resp := c.outQueue[0]
			c.outQueue[0] = nil
			c.outQueue = c.outQueue[1:]
			if len(c.outQueue) == 0 {
				c.outQueue = nil
			}
			c.outMu.Unlock()
			return resp, nil
		}
		if c.outClosed {
			err := c.outErr
			c.outMu.Unlock()
			if err != nil {
				return nil, err
			}
			return nil, model.ErrLiveConnectionClosed
		}
		wake := c.outWakeChLocked()
		c.outMu.Unlock()

		select {
		case <-wake:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
}

// Close initiates shutdown, cancels connection-owned workers, wakes Recv, and
// waits until all background goroutines exit. Close is idempotent and safe for
// concurrent use.
func (c *cascadeLiveConnection) Close() error {
	c.beginClose(nil)
	c.wg.Wait()
	return nil
}

// beginClose transitions the connection into the closed state without waiting
// for background goroutines so pumpIngress can initiate shutdown on fatal
// ingress errors without deadlocking on its own WaitGroup entry.
func (c *cascadeLiveConnection) beginClose(fatalErr error) {
	c.mu.Lock()
	first := !c.closed
	c.closed = true
	if first && fatalErr != nil && c.err == nil {
		c.err = fatalErr
	}
	cancelTurn := c.turnCancel
	c.turnCanceled = true
	c.pendingTurn = nil
	c.rerunRequested = false
	c.pendingFunctionCall = nil
	c.phase = phaseListening
	errToPublish := c.err
	c.mu.Unlock()

	if cancelTurn != nil {
		cancelTurn()
	}
	c.cancel()

	c.audioMu.Lock()
	c.audioClosed = true
	c.signalAudioLocked()
	c.audioMu.Unlock()

	c.outMu.Lock()
	if !c.outClosed {
		c.outClosed = true
		c.outErr = errToPublish
	}
	c.signalOutLocked()
	c.outMu.Unlock()
}

func (c *cascadeLiveConnection) closedErr() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.closedErrLocked()
}

func (c *cascadeLiveConnection) closedErrLocked() error {
	if !c.closed {
		return nil
	}
	if c.err != nil {
		return c.err
	}
	return model.ErrLiveConnectionClosed
}

func (c *cascadeLiveConnection) pushAudio(item audioItem) error {
	c.audioMu.Lock()
	if c.audioClosed {
		c.audioMu.Unlock()
		return c.closedErr()
	}
	c.audioQueue = append(c.audioQueue, item)
	c.signalAudioLocked()
	c.audioMu.Unlock()
	return nil
}

func (c *cascadeLiveConnection) popAudio() (audioItem, bool) {
	for {
		c.audioMu.Lock()
		if len(c.audioQueue) > 0 {
			item := c.audioQueue[0]
			c.audioQueue[0] = audioItem{}
			c.audioQueue = c.audioQueue[1:]
			if len(c.audioQueue) == 0 {
				c.audioQueue = nil
			}
			c.audioMu.Unlock()
			return item, true
		}
		if c.audioClosed {
			c.audioMu.Unlock()
			return audioItem{}, false
		}
		wake := c.audioWakeChLocked()
		c.audioMu.Unlock()

		select {
		case <-wake:
		case <-c.ctx.Done():
			return audioItem{}, false
		}
	}
}

func (c *cascadeLiveConnection) audioWakeChLocked() chan struct{} {
	if c.audioWake == nil {
		c.audioWake = make(chan struct{})
	}
	return c.audioWake
}

func (c *cascadeLiveConnection) signalAudioLocked() {
	if c.audioWake != nil {
		close(c.audioWake)
		c.audioWake = make(chan struct{})
	}
}

func (c *cascadeLiveConnection) outWakeChLocked() chan struct{} {
	if c.outWake == nil {
		c.outWake = make(chan struct{})
	}
	return c.outWake
}

func (c *cascadeLiveConnection) signalOutLocked() {
	if c.outWake != nil {
		close(c.outWake)
		c.outWake = make(chan struct{})
	}
}

func (c *cascadeLiveConnection) emit(resp *model.LLMResponse) {
	if resp == nil {
		return
	}
	c.outMu.Lock()
	if !c.outClosed {
		c.outQueue = append(c.outQueue, resp)
		c.signalOutLocked()
	}
	c.outMu.Unlock()
}

func (c *cascadeLiveConnection) pumpIngress() {
	defer c.wg.Done()
	for {
		if c.ctx.Err() != nil {
			return
		}
		item, ok := c.popAudio()
		if !ok || c.ctx.Err() != nil {
			return
		}
		if item.endSegment || item.blob == nil {
			continue
		}
		if err := c.runIngressSegment(item.blob); err != nil {
			if c.ctx.Err() != nil {
				return
			}
			c.beginClose(err)
			return
		}
	}
}

func (c *cascadeLiveConnection) runIngressSegment(first *genai.Blob) (err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("cascadelive: ingress panic: %v", r)
		}
	}()
	audioSeq := func(yield func(*genai.Blob) bool) {
		if !yield(first) {
			return
		}
		for {
			if c.ctx.Err() != nil {
				return
			}
			item, ok := c.popAudio()
			if !ok || item.endSegment || c.ctx.Err() != nil {
				return
			}
			if item.blob == nil {
				continue
			}
			if !yield(item.blob) {
				return
			}
		}
	}

	seq := c.ingress.Transcribe(c.ctx, audioSeq)
	if seq == nil {
		return nil
	}
	for ev, err := range seq {
		if err != nil {
			return err
		}
		if c.ctx.Err() != nil {
			return nil
		}
		c.onIngressEvent(ev)
	}
	return nil
}

func (c *cascadeLiveConnection) onIngressEvent(ingressEvent IngressEvent) {
	switch ev := ingressEvent.(type) {
	case PartialTranscript:
		c.onPartialTranscript(ev)
	case *PartialTranscript:
		if ev != nil {
			c.onPartialTranscript(*ev)
		}
	case UserSpeechStarted:
		c.onSpeechStarted()
	case *UserSpeechStarted:
		if ev != nil {
			c.onSpeechStarted()
		}
	case UserTurnFinished:
		c.onUserTurnFinished(ev)
	case *UserTurnFinished:
		if ev != nil {
			c.onUserTurnFinished(*ev)
		}
	}
}

func (c *cascadeLiveConnection) onPartialTranscript(ev PartialTranscript) {
	c.emit(&model.LLMResponse{
		InputTranscription: &genai.Transcription{
			Text:     ev.Text,
			Finished: false,
		},
		Partial: true,
	})
}

func (c *cascadeLiveConnection) onSpeechStarted() {
	c.mu.Lock()
	if c.closed || (c.phase != phaseThinking && c.phase != phaseAgentSpeaking) {
		c.mu.Unlock()
		return
	}
	cancel := c.turnCancel
	c.turnCanceled = true
	c.pendingTurn = nil
	c.rerunRequested = false
	c.pendingFunctionCall = nil
	c.recordSpokenLocked(true)
	c.phase = phaseListening
	c.emit(&model.LLMResponse{Interrupted: true})
	c.mu.Unlock()

	if cancel != nil {
		cancel()
	}
}

func (c *cascadeLiveConnection) onUserTurnFinished(ev UserTurnFinished) {
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return
	}
	c.contents = append(c.contents, &genai.Content{
		Role:  genai.RoleUser,
		Parts: []*genai.Part{{Text: ev.Text}},
	})
	wake := c.startReasoningLocked()
	c.emit(&model.LLMResponse{
		InputTranscription: &genai.Transcription{
			Text:     ev.Text,
			Finished: true,
		},
		Partial: false,
	})
	c.mu.Unlock()
	if wake {
		c.signalTurnWake()
	}
}

func (c *cascadeLiveConnection) beginTurnLocked() *turnHandle {
	c.turnSeq++
	c.turnCanceled = false
	c.rerunRequested = false
	c.spokenMarks = nil
	c.turnAudioMs = 0
	c.sentenceStartMs = 0
	c.hasPlaybackStart = false
	c.pendingFunctionCall = nil
	turnCtx, turnCancel := context.WithCancel(c.ctx)
	c.turnCancel = turnCancel
	c.phase = phaseThinking
	return &turnHandle{
		ctx:    turnCtx,
		cancel: turnCancel,
		seq:    c.turnSeq,
	}
}

func (c *cascadeLiveConnection) isTurnCanceledLocked(seq uint64) bool {
	return c.closed || c.turnCanceled || c.turnSeq != seq
}

func (c *cascadeLiveConnection) signalTurnWake() {
	select {
	case c.turnWake <- struct{}{}:
	default:
	}
}

func (c *cascadeLiveConnection) startReasoningLocked() bool {
	if c.closed {
		return false
	}
	switch {
	case c.pendingTurn != nil:
		// A pre-claimed turn has not started runTurn yet, so it will snapshot
		// the newly appended contents without queuing an extra rerun.
		return false
	case !c.turnActive || c.phase == phaseListening:
		// Either idle or an interrupted turn is unwinding: claim the next turn
		// synchronously so phase transitions to phaseThinking before any
		// transcription reaches Recv.
		c.pendingTurn = c.beginTurnLocked()
		return true
	default:
		c.rerunRequested = true
		return false
	}
}

func (c *cascadeLiveConnection) driveTurns() {
	defer c.wg.Done()
	for {
		c.mu.Lock()
		if c.closed {
			pending := c.pendingTurn
			c.pendingTurn = nil
			c.rerunRequested = false
			c.turnActive = false
			c.mu.Unlock()
			if pending != nil {
				pending.cancel()
			}
			return
		}
		var h *turnHandle
		switch {
		case c.pendingTurn != nil:
			h = c.pendingTurn
			c.pendingTurn = nil
			c.turnActive = true
		case c.rerunRequested:
			c.rerunRequested = false
			h = c.beginTurnLocked()
			c.turnActive = true
		default:
			c.turnActive = false
		}
		c.mu.Unlock()

		if h == nil {
			select {
			case <-c.turnWake:
				continue
			case <-c.ctx.Done():
				return
			}
		}

		c.runTurn(h.ctx, h.seq)
		h.cancel()
	}
}

func (c *cascadeLiveConnection) runTurn(turnCtx context.Context, turnSeq uint64) {
	c.mu.Lock()
	if c.isTurnCanceledLocked(turnSeq) {
		c.mu.Unlock()
		return
	}
	c.rerunRequested = false
	req := c.buildRequestLocked()
	c.mu.Unlock()

	var (
		textMu          sync.Mutex
		llmIterErr      error
		llmErrorEmitted bool
	)

	textSeq := func(yield func(string, error) bool) {
		streamed := false
		seq := c.llm.GenerateContent(turnCtx, req, true)
		if seq == nil {
			return
		}
		for resp, err := range seq {
			if err != nil {
				textMu.Lock()
				llmIterErr = err
				textMu.Unlock()
				yield("", err)
				return
			}
			if resp == nil {
				continue
			}
			if resp.ErrorCode != "" {
				c.mu.Lock()
				if !c.isTurnCanceledLocked(turnSeq) {
					c.emit(resp)
					textMu.Lock()
					llmErrorEmitted = true
					textMu.Unlock()
				}
				c.mu.Unlock()
				return
			}
			if resp.Content == nil || len(resp.Content.Parts) == 0 {
				continue
			}
			if hasFunctionCallPart(resp.Content.Parts) {
				if resp.Partial {
					continue
				}
				// Stash before yielding preamble text so the call survives an
				// egress transform that stops reading early.
				c.mu.Lock()
				if c.isTurnCanceledLocked(turnSeq) {
					c.mu.Unlock()
					return
				}
				c.pendingFunctionCall = resp
				c.mu.Unlock()
				if !streamed {
					for _, part := range resp.Content.Parts {
						if part != nil && part.Text != "" && !part.Thought {
							if !yield(part.Text, nil) {
								return
							}
						}
					}
				}
				return
			}
			if streamed && !resp.Partial {
				continue
			}
			for _, part := range resp.Content.Parts {
				if part != nil && part.Text != "" && !part.Thought {
					streamed = true
					if !yield(part.Text, nil) {
						return
					}
				}
			}
		}
	}

	var (
		egressErr     error
		turnPanicked  bool
		canceledEarly bool
	)
	func() {
		defer func() {
			if recover() != nil {
				turnPanicked = true
			}
		}()
		if seq := c.egress.Synthesize(turnCtx, textSeq); seq != nil {
			for ev, err := range seq {
				if err != nil {
					egressErr = err
					break
				}
				if !c.onEgressEvent(ev, turnSeq) {
					canceledEarly = true
					return
				}
			}
		}
	}()
	if !turnPanicked && canceledEarly {
		return
	}

	textMu.Lock()
	iterErr := llmIterErr
	errEmitted := llmErrorEmitted
	textMu.Unlock()

	if (egressErr != nil || iterErr != nil || turnPanicked) && !errEmitted {
		c.mu.Lock()
		if c.isTurnCanceledLocked(turnSeq) {
			c.mu.Unlock()
			return
		}
		c.mu.Unlock()

		c.awaitPlayback(turnCtx, turnSeq)

		c.mu.Lock()
		defer c.mu.Unlock()
		if c.isTurnCanceledLocked(turnSeq) {
			return
		}
		c.pendingFunctionCall = nil
		c.recordSpokenLocked(false)
		c.phase = phaseListening
		c.emit(&model.LLMResponse{
			ErrorCode:    cascadeTurnFailedCode,
			ErrorMessage: cascadeTurnFailedMessage,
			TurnComplete: true,
		})
		return
	}

	c.mu.Lock()
	if c.isTurnCanceledLocked(turnSeq) {
		c.mu.Unlock()
		return
	}
	c.mu.Unlock()

	c.awaitPlayback(turnCtx, turnSeq)

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.isTurnCanceledLocked(turnSeq) {
		return
	}
	c.recordSpokenLocked(false)

	if c.pendingFunctionCall != nil {
		callResp := *c.pendingFunctionCall
		c.pendingFunctionCall = nil
		functionCalls := extractFunctionCallContent(callResp.Content)
		c.contents = append(c.contents, functionCalls)
		callResp.Content = functionCalls
		c.phase = phaseListening
		c.emit(&callResp)
		return
	}

	c.phase = phaseListening
	c.emit(&model.LLMResponse{TurnComplete: true})
}

func (c *cascadeLiveConnection) onEgressEvent(egressEvent EgressEvent, turnSeq uint64) bool {
	switch ev := egressEvent.(type) {
	case AudioChunk:
		return c.onAudioChunk(ev, turnSeq)
	case *AudioChunk:
		if ev != nil {
			return c.onAudioChunk(*ev, turnSeq)
		}
	case AgentSpokenOutput:
		return c.onAgentSpokenOutput(ev, turnSeq)
	case *AgentSpokenOutput:
		if ev != nil {
			return c.onAgentSpokenOutput(*ev, turnSeq)
		}
	}
	return true
}

func (c *cascadeLiveConnection) onAudioChunk(ev AudioChunk, turnSeq uint64) bool {
	if ev.Blob == nil {
		return true
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.isTurnCanceledLocked(turnSeq) {
		return false
	}
	c.phase = phaseAgentSpeaking
	if !c.hasPlaybackStart {
		c.playbackStart = c.now()
		c.hasPlaybackStart = true
	}
	c.turnAudioMs += pcmDurationMs(ev.Blob)
	c.emit(&model.LLMResponse{
		Content: &genai.Content{
			Role:  genai.RoleModel,
			Parts: []*genai.Part{{InlineData: ev.Blob}},
		},
	})
	return true
}

func (c *cascadeLiveConnection) onAgentSpokenOutput(ev AgentSpokenOutput, turnSeq uint64) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.isTurnCanceledLocked(turnSeq) {
		return false
	}
	c.spokenMarks = append(c.spokenMarks, spokenMark{
		startMs: c.sentenceStartMs,
		text:    ev.Text,
	})
	c.sentenceStartMs = c.turnAudioMs
	c.emit(&model.LLMResponse{
		OutputTranscription: &genai.Transcription{
			Text:     ev.Text,
			Finished: false,
		},
		Partial: true,
	})
	return true
}

func (c *cascadeLiveConnection) awaitPlayback(turnCtx context.Context, turnSeq uint64) {
	c.mu.Lock()
	if c.isTurnCanceledLocked(turnSeq) || !c.hasPlaybackStart {
		c.mu.Unlock()
		return
	}
	remainingSec := c.turnAudioMs/1000.0 - c.now().Sub(c.playbackStart).Seconds()
	c.mu.Unlock()

	if remainingSec <= 0 {
		return
	}
	remaining := time.Duration(remainingSec * float64(time.Second))
	if remaining <= 0 {
		return
	}
	timer := time.NewTimer(remaining)
	defer timer.Stop()
	select {
	case <-turnCtx.Done():
	case <-timer.C:
	}
}

func (c *cascadeLiveConnection) recordSpokenLocked(heardOnly bool) {
	var texts []string
	switch {
	case !heardOnly:
		texts = make([]string, 0, len(c.spokenMarks))
		for _, m := range c.spokenMarks {
			texts = append(texts, m.text)
		}
	case !c.hasPlaybackStart:
		// Interrupted before any audio played: nothing was heard.
	default:
		texts = c.extractHeardSentencesLocked(c.playbackStart)
	}
	c.spokenMarks = nil
	if len(texts) == 0 {
		return
	}
	spokenText := strings.Join(texts, "")
	c.contents = append(c.contents, &genai.Content{
		Role:  genai.RoleModel,
		Parts: []*genai.Part{{Text: spokenText}},
	})
	c.emit(&model.LLMResponse{
		OutputTranscription: &genai.Transcription{
			Text:     spokenText,
			Finished: true,
		},
		Partial: false,
	})
}

func (c *cascadeLiveConnection) extractHeardSentencesLocked(playbackStart time.Time) []string {
	elapsedMs := float64(c.now().Sub(playbackStart)) / float64(time.Millisecond)
	var texts []string
	for i, mark := range c.spokenMarks {
		if mark.startMs >= elapsedMs {
			break
		}
		var endMs float64
		if i+1 < len(c.spokenMarks) {
			endMs = c.spokenMarks[i+1].startMs
		} else {
			endMs = c.sentenceStartMs
		}
		if endMs <= elapsedMs {
			texts = append(texts, mark.text)
			continue
		}
		frac := (elapsedMs - mark.startMs) / (endMs - mark.startMs)
		if prefix := playedPrefix(mark.text, frac); prefix != "" {
			texts = append(texts, prefix)
		}
		break
	}
	return texts
}

func (c *cascadeLiveConnection) buildRequestLocked() *model.LLMRequest {
	req := *c.llmReq
	req.Model = c.llm.Name()
	req.Contents = slices.Clone(c.contents)
	req.Config = llminternal.CloneGenerateContentConfig(c.llmReq.Config)
	return &req
}

func isAudioPart(part *genai.Part) bool {
	if part == nil {
		return false
	}
	if part.InlineData != nil && strings.HasPrefix(part.InlineData.MIMEType, "audio/") {
		return true
	}
	return part.FileData != nil && strings.HasPrefix(part.FileData.MIMEType, "audio/")
}

func filterMediaParts(content *genai.Content) *genai.Content {
	if content == nil || len(content.Parts) == 0 {
		return nil
	}
	filtered := make([]*genai.Part, 0, len(content.Parts))
	for _, part := range content.Parts {
		if part == nil || isAudioPart(part) || googlellm.IsInternalLiveArtifactPart(part) {
			continue
		}
		filtered = append(filtered, part)
	}
	if len(filtered) == 0 {
		return nil
	}
	return &genai.Content{
		Role:  content.Role,
		Parts: filtered,
	}
}

func filterMediaHistory(history []*genai.Content) []*genai.Content {
	if len(history) == 0 {
		return nil
	}
	out := make([]*genai.Content, 0, len(history))
	for _, content := range history {
		if filtered := filterMediaParts(content); filtered != nil {
			out = append(out, filtered)
		}
	}
	return out
}

// pcmDurationMs returns the estimated playback duration in milliseconds of a
// 16-bit mono PCM audio blob, parsing rate=<int> from semicolon-separated MIME
// parameters and falling back to 24000 Hz when missing, malformed, or <= 0.
func pcmDurationMs(blob *genai.Blob) float64 {
	if blob == nil || len(blob.Data) == 0 {
		return 0
	}
	rate := defaultPCMRate
	for token := range strings.SplitSeq(blob.MIMEType, ";") {
		token = strings.TrimSpace(token)
		if raw, ok := strings.CutPrefix(token, "rate="); ok {
			if parsed, err := strconv.Atoi(strings.TrimSpace(raw)); err == nil && parsed > 0 {
				rate = parsed
			}
			break
		}
	}
	return float64(len(blob.Data)) / 2.0 / float64(rate) * 1000.0
}

// playedPrefix returns the whole-word prefix of text whose rune span falls
// within frac of text's rune length, dropping any word in progress while
// preserving original punctuation and spacing.
func playedPrefix(text string, frac float64) string {
	clamped := max(0.0, min(1.0, frac))
	budget := clamped * float64(utf8.RuneCountInString(text))
	cutByte := 0
	inWord := false
	runeIdx := 0
	for byteIdx, r := range text {
		if unicode.IsSpace(r) {
			if inWord {
				if float64(runeIdx) <= budget {
					cutByte = byteIdx
				} else {
					return text[:cutByte]
				}
				inWord = false
			}
		} else {
			inWord = true
		}
		runeIdx++
	}
	if inWord && float64(runeIdx) <= budget {
		cutByte = len(text)
	}
	return text[:cutByte]
}

func hasFunctionCallPart(parts []*genai.Part) bool {
	for _, part := range parts {
		if part != nil && part.FunctionCall != nil {
			return true
		}
	}
	return false
}

func extractFunctionCallContent(src *genai.Content) *genai.Content {
	var parts []*genai.Part
	if src != nil {
		for _, part := range src.Parts {
			if part != nil && part.FunctionCall != nil {
				parts = append(parts, part)
			}
		}
	}
	return &genai.Content{
		Role:  genai.RoleModel,
		Parts: parts,
	}
}
