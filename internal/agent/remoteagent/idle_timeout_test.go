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
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"testing"
	"testing/synctest"
	"time"
)

type roundTripperFunc func(*http.Request) (*http.Response, error)

func (f roundTripperFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

// peer answers a request with the body that write produces. A body cut short by
// the end of the request's context fails without saying why, as net/http's can.
func peer(write func(ctx context.Context, w io.Writer)) http.RoundTripper {
	return roundTripperFunc(func(req *http.Request) (*http.Response, error) {
		r, w := io.Pipe()
		go func() {
			write(req.Context(), w)
			if req.Context().Err() != nil {
				_ = w.CloseWithError(errCanceled)
				return
			}
			_ = w.Close()
		}()
		return &http.Response{StatusCode: http.StatusOK, Body: r, Request: req}, nil
	})
}

var errCanceled = errors.New("request canceled")

func send(ctx context.Context, t *testing.T, base http.RoundTripper) (*http.Response, error) {
	t.Helper()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "https://agent.example.test/rpc", nil)
	if err != nil {
		t.Fatalf("http.NewRequestWithContext() error = %v", err)
	}
	return NewIdleTimeoutTransport(base).RoundTrip(req)
}

func TestIdleTimeoutTransport_Body(t *testing.T) {
	silent := func(ctx context.Context, _ io.Writer) { <-ctx.Done() }
	for _, tc := range []struct {
		name  string
		write func(ctx context.Context, w io.Writer)
		// pause is how long the caller waits before each read.
		pause    time.Duration
		cancelAt time.Duration
		want     string
		wantErr  error
		wantTook time.Duration
	}{
		{
			name: "a body that keeps arriving has no limit",
			write: func(_ context.Context, w io.Writer) {
				for range 7 {
					time.Sleep(9 * time.Minute)
					_, _ = io.WriteString(w, ".")
				}
			},
			want:     ".......",
			wantErr:  io.EOF,
			wantTook: 63 * time.Minute,
		},
		{
			name:     "a silent body fails after ten minutes",
			write:    silent,
			wantErr:  context.DeadlineExceeded,
			wantTook: 10 * time.Minute,
		},
		{
			name: "data that arrives late is not lost",
			write: func(_ context.Context, w io.Writer) {
				time.Sleep(11 * time.Minute)
				_, _ = io.WriteString(w, "..")
			},
			want:     "..",
			wantErr:  context.DeadlineExceeded,
			wantTook: 11 * time.Minute,
		},
		{
			name:     "the caller's own time does not count",
			write:    func(_ context.Context, w io.Writer) { _, _ = io.WriteString(w, "..") },
			pause:    time.Hour,
			want:     "..",
			wantErr:  io.EOF,
			wantTook: 3 * time.Hour,
		},
		{
			name:     "the caller's cancellation is not a timeout",
			write:    silent,
			cancelAt: time.Minute,
			wantErr:  errCanceled,
			wantTook: time.Minute,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				if tc.cancelAt > 0 {
					time.AfterFunc(tc.cancelAt, cancel)
				}
				start := time.Now()
				resp, err := send(ctx, t, peer(tc.write))
				if err != nil {
					t.Fatalf("RoundTrip() error = %v", err)
				}
				defer func() { _ = resp.Body.Close() }()

				var got []byte
				buf := make([]byte, 1)
				for err == nil {
					time.Sleep(tc.pause)
					var n int
					n, err = resp.Body.Read(buf)
					got = append(got, buf[:n]...)
				}
				if !errors.Is(err, tc.wantErr) {
					t.Errorf("Read() error = %v, want %v", err, tc.wantErr)
				}
				if string(got) != tc.want {
					t.Errorf("body = %q, want %q", got, tc.want)
				}
				if took := time.Since(start); took != tc.wantTook {
					t.Errorf("reading the body took %v, want %v", took, tc.wantTook)
				}
			})
		})
	}
}

func TestIdleTimeoutTransport_Headers(t *testing.T) {
	for _, tc := range []struct {
		name string
		// err makes the base transport's error once its context has ended.
		err      func(context.Context) error
		wantText string
	}{
		{name: "waiting for the remote agent", err: context.Cause, wantText: "remote agent sent nothing for 10m0s"},
		{
			name:     "waiting for a credential",
			err:      func(ctx context.Context) error { return fmt.Errorf("resolve credential: %w", ctx.Err()) },
			wantText: "remote agent sent nothing for 10m0s: resolve credential: context canceled",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				client := &http.Client{Transport: NewIdleTimeoutTransport(roundTripperFunc(func(req *http.Request) (*http.Response, error) {
					<-req.Context().Done()
					return nil, tc.err(req.Context())
				}))}
				start := time.Now()
				_, err := client.Get("https://agent.example.test/rpc")
				if !errors.Is(err, context.DeadlineExceeded) {
					t.Fatalf("Get() error = %v, want %v", err, context.DeadlineExceeded)
				}
				if netErr := net.Error(nil); !errors.As(err, &netErr) || !netErr.Timeout() {
					t.Errorf("Get() error = %v, want a net.Error that is a timeout", err)
				}
				if !strings.HasSuffix(err.Error(), `rpc": `+tc.wantText) {
					t.Errorf("Get() error = %q, want it to end with %q", err, tc.wantText)
				}
				if took := time.Since(start); took != 10*time.Minute {
					t.Errorf("Get() took %v, want 10m", took)
				}
			})
		})
	}
}

type closerFunc func() error

func (f closerFunc) Close() error { return f() }

// Close must neither wait forever nor end the request's context first. This
// body closes only once the context has ended, so it shows both.
func TestIdleTimeoutTransport_Close(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		resp, err := send(t.Context(), t, roundTripperFunc(func(req *http.Request) (*http.Response, error) {
			body := struct {
				io.Reader
				io.Closer
			}{http.NoBody, closerFunc(func() error {
				<-req.Context().Done()
				return nil
			})}
			return &http.Response{StatusCode: http.StatusOK, Body: body, Request: req}, nil
		}))
		if err != nil {
			t.Fatalf("RoundTrip() error = %v", err)
		}
		start := time.Now()
		if err := resp.Body.Close(); err != nil {
			t.Errorf("Close() error = %v", err)
		}
		if took := time.Since(start); took != 10*time.Minute {
			t.Errorf("Close() took %v, want 10m", took)
		}
	})
}

// http.Client accepts a response without a body and reports a missing response
// as an error. The transport must leave both to it.
func TestIdleTimeoutTransport_NoBody(t *testing.T) {
	for _, tc := range []struct {
		name    string
		resp    *http.Response
		wantErr bool
	}{
		{name: "no body", resp: &http.Response{StatusCode: http.StatusOK}},
		{name: "no response", wantErr: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			client := &http.Client{Transport: NewIdleTimeoutTransport(roundTripperFunc(func(*http.Request) (*http.Response, error) {
				return tc.resp, nil
			}))}
			resp, err := client.Get("https://agent.example.test/rpc")
			if (err != nil) != tc.wantErr {
				t.Fatalf("Get() error = %v, want error presence = %v", err, tc.wantErr)
			}
			if err != nil {
				return
			}
			defer func() { _ = resp.Body.Close() }()
			if got, err := io.ReadAll(resp.Body); err != nil || len(got) != 0 {
				t.Errorf("reading the body = %q, %v, want nothing and no error", got, err)
			}
		})
	}
}

// The request's context has to end with the request: until then its parent, the
// context of the whole run, keeps it alive.
func TestIdleTimeoutTransport_EndsContext(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
	}{
		{name: "body closed"},
		{name: "request failed", err: errors.New("connection refused")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var ctx context.Context
			resp, err := send(t.Context(), t, roundTripperFunc(func(req *http.Request) (*http.Response, error) {
				ctx = req.Context()
				if tc.err != nil {
					return nil, tc.err
				}
				return &http.Response{StatusCode: http.StatusOK, Body: http.NoBody, Request: req}, nil
			}))
			if !errors.Is(err, tc.err) {
				t.Fatalf("RoundTrip() error = %v, want %v", err, tc.err)
			}
			if resp != nil {
				if ctx.Err() != nil {
					t.Fatalf("request context ended before the body was closed: %v", ctx.Err())
				}
				if err := resp.Body.Close(); err != nil {
					t.Fatalf("Close() error = %v", err)
				}
			}
			if ctx.Err() == nil {
				t.Error("request context is still open")
			}
		})
	}
}
