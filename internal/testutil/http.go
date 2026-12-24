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

package testutil

import (
	"io"
	"net/http"
	"sync"
)

// HandlerTransport is an [http.RoundTripper] that serves requests from Handler
// in memory, streaming the response. Use it in a testing/synctest bubble, where
// a real connection would keep the fake clock from advancing. Every response
// has status 200.
type HandlerTransport struct {
	Handler http.Handler
}

// RoundTrip implements [http.RoundTripper].
func (t HandlerTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Body == nil {
		// A handler can rely on having a body to read.
		req = req.Clone(req.Context())
		req.Body = http.NoBody
	}
	body, w := io.Pipe()
	rw := &pipeResponseWriter{PipeWriter: w, header: http.Header{}, started: make(chan struct{})}
	go func() {
		t.Handler.ServeHTTP(rw, req)
		// A handler that writes nothing still sends a response.
		rw.WriteHeader(http.StatusOK)
		// A nil error ends the body normally.
		_ = w.CloseWithError(req.Context().Err())
	}()
	select {
	case <-rw.started:
		return &http.Response{StatusCode: http.StatusOK, Header: rw.header, Body: body, Request: req}, nil
	case <-req.Context().Done():
		_ = body.Close()
		return nil, req.Context().Err()
	}
}

type pipeResponseWriter struct {
	*io.PipeWriter
	header  http.Header
	once    sync.Once
	started chan struct{}
}

func (w *pipeResponseWriter) Header() http.Header { return w.header }

func (w *pipeResponseWriter) WriteHeader(int) { w.once.Do(func() { close(w.started) }) }

func (w *pipeResponseWriter) Write(p []byte) (int, error) {
	w.WriteHeader(http.StatusOK)
	return w.PipeWriter.Write(p)
}

// Flush implements [http.Flusher]. Every write reaches the reader at once.
func (w *pipeResponseWriter) Flush() {}
