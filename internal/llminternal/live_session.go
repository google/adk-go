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
	"io"
	"iter"
	"sync"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
)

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

// waitPendingSent blocks until callID's follow-ups may proceed after a successful
// pending write or retirement of a disconnected sender. It returns false if ctx
// ends or the session closes first.
func (s *liveSessionImpl) waitPendingSent(ctx context.Context, callID string) bool {
	s.mu.Lock()
	ch, ok := s.pendingSent[callID]
	s.mu.Unlock()
	if ok {
		select {
		case <-ch:
		case <-ctx.Done():
			return false
		case <-s.done:
			return false
		}
	}
	// Acknowledgment may have removed the gate before the waiter ran, or
	// raced with a stop. In both cases cancellation takes precedence.
	select {
	case <-ctx.Done():
		return false
	case <-s.done:
		return false
	default:
		return true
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
