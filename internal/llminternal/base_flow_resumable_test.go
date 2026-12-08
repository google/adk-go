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
	"crypto/tls"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"sync/atomic"
	"syscall"
	"testing"

	"github.com/gorilla/websocket"
	"google.golang.org/genai"
)

// socketErr rebuilds the error the net package returns for a failed read or
// write on a live socket: *net.OpError wrapping *os.SyscallError wrapping the
// platform errno. The errno value is what differs across platforms, so each
// case passes one explicitly rather than relying on the host's own spelling.
func socketErr(op, syscallName string, errno syscall.Errno) error {
	return &net.OpError{
		Op:     op,
		Net:    "tcp",
		Source: &net.TCPAddr{IP: net.IPv4(127, 0, 0, 1), Port: 1000},
		Addr:   &net.TCPAddr{IP: net.IPv4(127, 0, 0, 1), Port: 1001},
		Err:    os.NewSyscallError(syscallName, errno),
	}
}

// Windows sockets report a dropped connection with WSA error numbers, which Go
// does not map onto the POSIX ECONN* constants. Spelled numerically so the test
// compiles and means the same thing on every platform.
const (
	wsaeConnAborted = syscall.Errno(10053)
	wsaeConnReset   = syscall.Errno(10054)
)

// failingConn passes traffic through until fail is set, then returns err
// from every Write.
type failingConn struct {
	net.Conn
	fail atomic.Bool
	err  error
}

func (c *failingConn) Write(b []byte) (int, error) {
	if c.fail.Load() {
		return 0, c.err
	}
	return c.Conn.Write(b)
}

// tlsWriteErr returns the error crypto/tls hands back when the socket under an
// established TLS connection fails a write with sockErr. That is the error the
// sender sees over wss://, and crypto/tls does not return the socket error
// as is, so the test builds it for real rather than guessing its shape.
func tlsWriteErr(t *testing.T, sockErr error) error {
	t.Helper()
	srv := httptest.NewTLSServer(http.NotFoundHandler())
	t.Cleanup(srv.Close)
	raw, err := net.Dial("tcp", srv.Listener.Addr().String())
	if err != nil {
		t.Fatalf("dial: %v", err)
	}
	t.Cleanup(func() { _ = raw.Close() })
	fc := &failingConn{Conn: raw, err: sockErr}
	cfg := srv.Client().Transport.(*http.Transport).TLSClientConfig.Clone()
	cfg.ServerName = "example.com" // a name on the httptest certificate
	conn := tls.Client(fc, cfg)
	if err := conn.Handshake(); err != nil {
		t.Fatalf("handshake: %v", err)
	}
	fc.fail.Store(true)
	_, err = conn.Write([]byte("x"))
	if err == nil {
		t.Fatal("write on a failed socket succeeded")
	}
	if _, ok := err.(*net.OpError); ok {
		t.Fatalf("crypto/tls returned the socket error unwrapped (%T); this case no longer covers the wss:// shape", err)
	}
	return err
}

func TestIsResumable(t *testing.T) {
	wssWriteErr := tlsWriteErr(t, socketErr("write", "wsasend", wsaeConnAborted))

	tests := []struct {
		name string
		err  error
		want bool
	}{
		{"nil is not resumable", nil, false},
		{"io.EOF", io.EOF, true},

		// The reader path. The websocket layer turns a dropped connection into
		// a close error whose text carries the code, on every platform.
		{
			name: "reader: abnormal closure 1006",
			err:  errors.New("failed to receive message: websocket: close 1006 (abnormal closure): unexpected EOF"),
			want: true,
		},
		{
			name: "reader: policy violation 1008",
			err:  fmt.Errorf("failed to receive message: %w", &websocket.CloseError{Code: websocket.ClosePolicyViolation}),
			want: true,
		},
		{"reader: GoAway", errors.New("GoAway received"), true},

		// The sender path. A write straight to the socket surfaces the raw
		// platform error, and its wording is not the reader's. All four of
		// these mean the same thing: the connection this flow was using is
		// gone, so the flow must reconnect rather than give up.
		{
			name: "sender: linux EPIPE",
			err:  socketErr("write", "write", syscall.EPIPE),
			want: true,
		},
		{
			name: "sender: linux ECONNRESET",
			err:  socketErr("write", "write", syscall.ECONNRESET),
			want: true,
		},
		{
			name: "sender: windows WSAECONNABORTED",
			err:  socketErr("write", "wsasend", wsaeConnAborted),
			want: true,
		},
		{
			name: "sender: windows WSAECONNRESET",
			err:  socketErr("write", "wsasend", wsaeConnReset),
			want: true,
		},
		{
			name: "reader: windows WSAECONNRESET on recv",
			err:  socketErr("read", "wsarecv", wsaeConnReset),
			want: true,
		},
		{
			name: "sender: SendContent wrapper around a socket error",
			err:  fmt.Errorf("failed to send content: %w", socketErr("write", "wsasend", wsaeConnAborted)),
			want: true,
		},
		{
			name: "sender: wss write error wrapped by crypto/tls",
			err:  wssWriteErr,
			want: true,
		},

		// Errors that are about the exchange rather than the transport must
		// still terminate the flow.
		{
			name: "protocol error 1002 is fatal",
			err:  errors.New("websocket: close 1002 (protocol error): fatal"),
			want: false,
		},
		{
			// gorilla hides a temporary net.Error (hideTempErr) behind its own
			// type, so only the text reaches isResumable, and the text carries
			// the socket addresses.
			name: "timeout with 1008 in a port is fatal",
			err:  errors.New("failed to receive message: read tcp 127.0.0.1:41008->127.0.0.1:42207: i/o timeout"),
			want: false,
		},
		{
			name: "close frame with 1008 only in its reason is fatal",
			err:  fmt.Errorf("failed to receive message: %w", &websocket.CloseError{Code: websocket.CloseProtocolError, Text: "error 1008"}),
			want: false,
		},
		{
			name: "application error is fatal",
			err:  errors.New("model refused the request"),
			want: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := isResumable(tc.err); got != tc.want {
				t.Errorf("isResumable(%v) = %v, want %v", tc.err, got, tc.want)
			}
		})
	}
}

// The reader and the sender both report into the same errChan and RunLive acts
// on whichever lands first, so a single dropped connection must get the same
// verdict whichever goroutine saw it. Before the *net.OpError check, the two
// disagreed on Windows: the reader's close text matched "EOF" and resumed,
// while the sender's wsasend error matched nothing and terminated the session.
func TestIsResumableAgreesAcrossReaderAndSender(t *testing.T) {
	platforms := []struct {
		name      string
		readerErr error
		senderErr error
	}{
		{
			name:      "linux",
			readerErr: errors.New("failed to receive message: websocket: close 1006 (abnormal closure): unexpected EOF"),
			senderErr: socketErr("write", "write", syscall.EPIPE),
		},
		{
			name:      "windows",
			readerErr: errors.New("failed to receive message: websocket: close 1006 (abnormal closure): unexpected EOF"),
			senderErr: socketErr("write", "wsasend", wsaeConnAborted),
		},
	}

	for _, p := range platforms {
		t.Run(p.name, func(t *testing.T) {
			reader, sender := isResumable(p.readerErr), isResumable(p.senderErr)
			if reader != sender {
				t.Errorf("same connection loss classified differently: reader=%v sender=%v; "+
					"whether the session resumes would depend on which goroutine reported first",
					reader, sender)
			}
			if !reader {
				t.Errorf("a dropped connection should be resumable, got reader=%v sender=%v", reader, sender)
			}
		})
	}
}

func TestIsResumableWithHandle(t *testing.T) {
	tests := []struct {
		name string
		err  error
		want bool
	}{
		{
			name: "nil error",
			err:  nil,
			want: false,
		},
		{
			name: "typed nil *genai.APIError",
			err:  (*genai.APIError)(nil),
			want: false,
		},
		{
			name: "wrapped websocket CloseNormalClosure 1000",
			err:  fmt.Errorf("failed to receive message: %w", &websocket.CloseError{Code: websocket.CloseNormalClosure}),
			want: true,
		},
		{
			name: "wrapped websocket CloseAbnormalClosure 1006",
			err:  fmt.Errorf("failed to receive message: %w", &websocket.CloseError{Code: websocket.CloseAbnormalClosure}),
			want: true,
		},
		{
			name: "wrapped websocket CloseInternalServerErr 1011",
			err:  fmt.Errorf("failed to receive message: %w", &websocket.CloseError{Code: websocket.CloseInternalServerErr}),
			want: true,
		},
		{
			name: "value genai.APIError 1000",
			err:  genai.APIError{Code: 1000},
			want: true,
		},
		{
			name: "value genai.APIError 1006",
			err:  genai.APIError{Code: 1006},
			want: true,
		},
		{
			name: "value genai.APIError 1011",
			err:  genai.APIError{Code: 1011},
			want: true,
		},
		{
			name: "pointer *genai.APIError 1000",
			err:  &genai.APIError{Code: 1000},
			want: true,
		},
		{
			name: "pointer *genai.APIError 1006",
			err:  &genai.APIError{Code: 1006},
			want: true,
		},
		{
			name: "pointer *genai.APIError 1011",
			err:  &genai.APIError{Code: 1011},
			want: true,
		},
		{
			name: "websocket CloseProtocolError 1002 with 1011 in text",
			err:  &websocket.CloseError{Code: websocket.CloseProtocolError, Text: "1011"},
			want: false,
		},
		{
			name: "websocket CloseUnsupportedData 1003",
			err:  &websocket.CloseError{Code: websocket.CloseUnsupportedData},
			want: false,
		},
		{
			name: "websocket CloseInvalidFramePayloadData 1007",
			err:  &websocket.CloseError{Code: websocket.CloseInvalidFramePayloadData},
			want: false,
		},
		{
			name: "value genai.APIError 400",
			err:  genai.APIError{Code: 400, Message: "1000"},
			want: false,
		},
		{
			name: "value genai.APIError 500 with 1011 in message",
			err:  genai.APIError{Code: 500, Message: "1011"},
			want: false,
		},
		{
			name: "plain error mentioning 1011",
			err:  errors.New("server closed with 1011"),
			want: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := isResumableWithHandle(tc.err); got != tc.want {
				t.Errorf("isResumableWithHandle(%v) = %v, want %v", tc.err, got, tc.want)
			}
		})
	}
}
