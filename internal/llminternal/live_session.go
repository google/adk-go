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

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
)

type liveSessionImpl struct {
	inputCh   chan agent.LiveRequest
	outputCh  chan *session.Event
	done      chan struct{}
	closeOnce sync.Once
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

func newLiveSessionImpl() *liveSessionImpl {
	return &liveSessionImpl{
		inputCh:  make(chan agent.LiveRequest),
		outputCh: make(chan *session.Event),
		done:     make(chan struct{}),
	}
}

func (s *liveSessionImpl) Send(req agent.LiveRequest) error {
	return s.send(context.Background(), req)
}

// A tool stopped while waiting for the session writer must abandon its follow-up.
func (s *liveSessionImpl) send(ctx context.Context, req agent.LiveRequest) error {
	select {
	case <-ctx.Done():
		return ctx.Err()
	case s.inputCh <- req:
		return nil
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
