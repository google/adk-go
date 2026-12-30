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
	"slices"
	"sync"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
)

// The writer classifies external results with their accompanying decisions
// before Send returns. It never waits for a tool or a socket write to do so.
type liveInput struct {
	agent.LiveRequest
	answers  map[string]*liveAnswer
	accepted chan error
}

type liveSessionImpl struct {
	inputCh       chan liveInput
	writeErr      chan error
	outputCh      chan *session.Event
	done          chan struct{}
	closeOnce     sync.Once
	cancel        context.CancelFunc
	confirmations liveConfirmations
	// finalErr buffers one terminal error for recvIter to deliver after
	// done is closed: the iterator cannot rely on outputCh (unbuffered)
	// once Close has been called, because the consumer may be parked in Send.
	finalMu  sync.Mutex
	finalErr error
}

func (s *liveSessionImpl) setFinalError(err error) {
	s.finalMu.Lock()
	defer s.finalMu.Unlock()
	// A caller-initiated Close cancels running tools. That cancellation
	// must not turn a clean shutdown into a terminal error.
	select {
	case <-s.done:
		return
	default:
	}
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

func newLiveSessionImpl() *liveSessionImpl {
	return &liveSessionImpl{
		inputCh:  make(chan liveInput),
		writeErr: make(chan error),
		outputCh: make(chan *session.Event),
		done:     make(chan struct{}),
		confirmations: liveConfirmations{
			ready:     make(chan struct{}, 1),
			requested: make(chan struct{}, 1),
			released:  make(chan struct{}, 1),
		},
	}
}

func (s *liveSessionImpl) Send(req agent.LiveRequest) error {
	select {
	case <-s.done:
		return io.EOF
	default:
	}
	in := liveInput{LiveRequest: req}
	if req.Content != nil && slices.ContainsFunc(req.Content.Parts, func(p *genai.Part) bool {
		return p != nil && p.FunctionResponse != nil
	}) {
		var err error
		in.Content, in.answers, err = splitLiveConfirmations(req.Content)
		if err != nil {
			return err
		}
		if in.Content == nil && !hasRealtimeInput(in.RealtimeInput) {
			s.confirmations.accept(in.answers)
			return nil
		}
		in.accepted = make(chan error, 1)
	}
	select {
	case s.inputCh <- in:
		if in.accepted != nil {
			return <-in.accepted
		}
		return nil
	case err := <-s.writeErr:
		return err
	case <-s.done:
		return io.EOF
	}
}

func (s *liveSessionImpl) recvIter() iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		for {
			select {
			case ev := <-s.outputCh:
				if !yield(ev, nil) {
					return
				}
			case <-s.done:
				// Terminal errors are buffered in finalErr before RunLive's
				// deferred Close closes done, so draining here guarantees
				// socket teardown and pump joins finish before the error is
				// yielded.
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
		if s.cancel != nil {
			s.cancel()
		}
	})
	return nil
}

func (s *liveSessionImpl) pushEvent(ctx context.Context, ev *session.Event) bool {
	select {
	case s.outputCh <- ev:
		return true
	case <-s.done:
		return false
	case <-ctx.Done():
		s.setFinalError(ctx.Err())
		return false
	}
}
