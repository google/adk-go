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

package remoteagent

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"time"
)

// idleTimeout is how long an A2A request waits for the remote agent to send
// something. adk-python's RemoteA2aAgent has the same default
// (src/google/adk/a2a/agent/_remote_a2a_agent.py, DEFAULT_TIMEOUT), and httpx
// applies it to each read, not to the whole response.
const idleTimeout = 10 * time.Minute

// NewIdleTimeoutTransport returns a RoundTripper that sends requests through
// base and fails one when nothing arrives for ten minutes: no response headers,
// or no more of the body. An SSE keep-alive counts as something. The time a
// caller takes between two reads does not count.
//
// http.Client.Timeout cannot do this. It also covers reading the body, and the
// body of a streaming A2A call stays open until the remote task ends, so it
// would limit how long a task may run.
func NewIdleTimeoutTransport(base http.RoundTripper) http.RoundTripper {
	return &idleTimeoutTransport{base: base}
}

type idleTimeoutTransport struct{ base http.RoundTripper }

// RoundTrip implements [http.RoundTripper].
func (t *idleTimeoutTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	ctx, cancel := context.WithCancelCause(req.Context())
	timer := time.AfterFunc(idleTimeout, func() { cancel(errIdle) })
	resp, err := t.base.RoundTrip(req.WithContext(ctx))
	timer.Stop()
	if err != nil {
		err = idleErr(ctx, err)
		cancel(nil)
		return nil, err
	}
	if resp == nil || resp.Body == nil {
		// http.Client handles both, and there is nothing to wait for.
		cancel(nil)
		return resp, nil
	}
	resp.Body = &idleTimeoutBody{ReadCloser: resp.Body, ctx: ctx, cancel: cancel, timer: timer}
	return resp, nil
}

type idleTimeoutBody struct {
	io.ReadCloser
	ctx    context.Context
	cancel context.CancelCauseFunc
	timer  *time.Timer
}

func (b *idleTimeoutBody) Read(p []byte) (int, error) {
	b.timer.Reset(idleTimeout)
	n, err := b.ReadCloser.Read(p)
	b.timer.Stop()
	if err != nil {
		err = idleErr(b.ctx, err)
	}
	return n, err
}

// Close has the same limit, because it can wait for the connection. The context
// ends last: canceled first, net/http would not reuse the connection.
func (b *idleTimeoutBody) Close() error {
	b.timer.Reset(idleTimeout)
	defer b.timer.Stop()
	defer b.cancel(nil)
	return b.ReadCloser.Close()
}

// errIdle is the cause a request's context ends with when the timeout ends it.
var errIdle = fmt.Errorf("remote agent sent nothing for %v", idleTimeout)

// idleErr returns err, or an idleTimeoutError if the timeout is what ended ctx.
func idleErr(ctx context.Context, err error) error {
	if context.Cause(ctx) != errIdle {
		return err
	}
	return &idleTimeoutError{err: err}
}

// idleTimeoutError is the error of a request that the timeout ended. Callers can
// detect it the way they detect the error of http.Client.Timeout.
type idleTimeoutError struct{ err error }

// Error includes the error of the base transport, which may have been waiting
// for something else, such as a credential.
func (e *idleTimeoutError) Error() string {
	if e.err == errIdle {
		return errIdle.Error()
	}
	return fmt.Sprintf("%v: %v", errIdle, e.err)
}
func (*idleTimeoutError) Timeout() bool { return true }
func (*idleTimeoutError) Unwrap() error { return context.DeadlineExceeded }
