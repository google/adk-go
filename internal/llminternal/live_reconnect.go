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
	"errors"
	"fmt"
	"io"
	"log"
	"math/rand/v2"
	"net"
	"strings"
	"time"

	"github.com/gorilla/websocket"
)

// Defaults for RunLive's reconnect policy.
//
// The attempt limit matches adk-python's DEFAULT_MAX_RECONNECT_ATTEMPTS. The
// rest have no Python counterpart: adk-python neither paces its reconnects nor
// bounds a backend that keeps accepting connections and dropping them.
//
// healthyUptime is the threshold the invocation-wide ceiling turns on, so it
// has to sit between two real intervals. Above it is how often an intermediary
// cuts a working websocket: a Google Cloud load balancer does so on the backend
// service's timeoutSec, which caps total duration rather than idle time and
// defaults to 30 seconds. Below it is how fast a backend that hangs up after
// every frame comes back, which is initialBackoff, because content restarts the
// backoff.
const (
	defaultLiveReconnectInitialBackoff = 250 * time.Millisecond
	defaultLiveReconnectMaxBackoff     = 2 * time.Second
	defaultLiveReconnectJitter         = 0.2
	defaultLiveReconnectMaxAttempts    = 5
	defaultLiveReconnectMaxTotal       = 20
	defaultLiveReconnectHealthyUptime  = 5 * time.Second
)

// errLiveReconnectExhausted reports that RunLive stopped reconnecting a live
// session because it hit a retry bound.
//
// The package is internal, so a caller outside the module reaches this only as
// message text. Exposing a public sentinel is a separate API decision.
var errLiveReconnectExhausted = errors.New("live session: reconnect budget exhausted")

// errLiveSessionClosed indicates the live session closed cleanly during a
// reconnect wait and should stop without surfacing an error.
var errLiveSessionClosed = errors.New("live session closed")

// liveReconnectGaveUpError builds the error handed to the caller when a bound
// fires. bound names which one, so a flapping backend is distinguishable from a
// dead one, and cause is the failure that triggered the last attempt.
func liveReconnectGaveUpError(bound string, cause error) error {
	if cause == nil {
		return fmt.Errorf("%w: %s", errLiveReconnectExhausted, bound)
	}
	return fmt.Errorf("%w: %s: %w", errLiveReconnectExhausted, bound, cause)
}

// liveConnError is a failure on one live connection, carrying when it happened.
// The time is taken where the failure is produced rather than where it is
// consumed: the consumer loop also runs tools and blocks on the caller, so
// reading the clock there would credit that delay to the connection as uptime.
type liveConnError struct {
	err error
	at  time.Time
}

// liveReconnectPolicy bounds how hard RunLive retries a live connection that
// keeps dropping. Nil means the defaults; only tests supply one, to shrink the
// delays. Every duration field must be positive.
//
// Two counters bound the loop, because either alone leaves a hole:
//
//   - maxAttempts bounds consecutive reconnects and drives the backoff. It
//     resets whenever a connection works — the model delivers content, or the
//     connection outlives healthyUptime — so a call that rides out an
//     occasional dropped connection is never killed for it. On its own it never
//     fires against a backend that serves one frame per connection and then
//     hangs up, because that backend keeps resetting it.
//   - maxTotal bounds reconnects across the whole invocation and resets
//     nowhere. Only a connection that died inside healthyUptime counts towards
//     it, so the routine cycling the Live API does to a long session is free
//     while a backend that flaps is not.
//
// What this does not bound is a backend that serves for longer than
// healthyUptime and then drops, over and over. That is indistinguishable from a
// healthy session the server keeps cycling, so it is left to run; healthyUptime
// is at the same time the floor on how often such a loop can dial. A caller slow
// enough to stretch every connection past healthyUptime buys the same
// treatment, which is safe for the failure this bounds: the loop can only run
// as fast as the caller consumes it, so it cannot become a redial storm.
type liveReconnectPolicy struct {
	initialBackoff time.Duration
	// maxBackoff caps the delay before jitter is applied.
	maxBackoff time.Duration
	// jitter spreads each delay over ±jitter, so clients that dropped together
	// do not redial together. Non-positive means no jitter.
	jitter float64
	// maxAttempts bounds consecutive reconnects since a connection last
	// delivered content or outlived healthyUptime.
	maxAttempts int
	// maxTotal bounds short-lived connections over the invocation's life.
	maxTotal int
	// healthyUptime is how long a connection must last to count as ordinary
	// service rather than a symptom of a failing endpoint.
	healthyUptime time.Duration
}

func defaultLiveReconnectPolicy() *liveReconnectPolicy {
	return &liveReconnectPolicy{
		initialBackoff: defaultLiveReconnectInitialBackoff,
		maxBackoff:     defaultLiveReconnectMaxBackoff,
		jitter:         defaultLiveReconnectJitter,
		maxAttempts:    defaultLiveReconnectMaxAttempts,
		maxTotal:       defaultLiveReconnectMaxTotal,
		healthyUptime:  defaultLiveReconnectHealthyUptime,
	}
}

// nextBackoff returns the delay to grow into after waiting for d, doubling it
// up to maxBackoff. Saturating at the cap is also what stops the doubling
// overflowing to a negative duration, which would fire the next timer at once
// and restore the loop this policy exists to bound.
func (p *liveReconnectPolicy) nextBackoff(d time.Duration) time.Duration {
	if d >= p.maxBackoff/2 {
		return p.maxBackoff
	}
	return d * 2
}

// jittered spreads d over ±jitter.
func (p *liveReconnectPolicy) jittered(d time.Duration) time.Duration {
	if d <= 0 || p.jitter <= 0 {
		return max(d, 0)
	}
	spread := time.Duration(float64(d) * (1 + (rand.Float64()*2-1)*p.jitter))
	return max(spread, 0)
}

// liveReconnector enforces reconnect retry budgets and backoff pacing for one
// Flow.RunLive invocation.
type liveReconnector struct {
	policy *liveReconnectPolicy
	// attempts counts consecutive reconnects since a connection last worked and
	// drives the backoff; shortLived counts only failed dials and connections
	// that died inside healthyUptime, and never resets.
	attempts       int
	shortLived     int
	currentBackoff time.Duration
}

func newLiveReconnector(policy *liveReconnectPolicy) *liveReconnector {
	if policy == nil {
		policy = defaultLiveReconnectPolicy()
	}
	return &liveReconnector{
		policy:         policy,
		currentBackoff: policy.initialBackoff,
	}
}

// wait applies the reconnect policy after a failed redial (uptime == 0) or a
// resumable connection drop and sleeps the backoff delay before the next dial.
// It returns nil to proceed, errLiveSessionClosed if stop closes during
// backoff, or a terminal error when a retry bound fires or ctx is canceled.
func (r *liveReconnector) wait(ctx context.Context, stop <-chan struct{}, cause error, uptime time.Duration, deliveredContent bool) error {
	brief := uptime <= 0 || uptime < r.policy.healthyUptime
	if deliveredContent || !brief {
		// Content proves this connection served, and outliving healthyUptime is
		// the only evidence an idle session produces. Either clears the
		// consecutive counter and backoff; shortLived never resets, which is
		// what bounds a backend that serves one frame per connection and hangs up.
		r.attempts = 0
		r.currentBackoff = r.policy.initialBackoff
	}
	r.attempts++
	if brief {
		r.shortLived++
	}
	if r.attempts > r.policy.maxAttempts {
		// Resumable errors are swallowed while retrying, so without this the
		// caller's stream just goes quiet.
		return liveReconnectGaveUpError(
			fmt.Sprintf("%d consecutive attempts delivered no content", r.policy.maxAttempts), cause)
	}
	if r.shortLived > r.policy.maxTotal {
		return liveReconnectGaveUpError(
			fmt.Sprintf("%d short-lived connections in one invocation", r.policy.maxTotal), cause)
	}
	sleepDuration := r.policy.jittered(r.currentBackoff)
	r.currentBackoff = r.policy.nextBackoff(r.currentBackoff)

	log.Printf("live session: reconnect attempt %d/%d (%d short-lived) in %v", //nolint:forbidigo // pre-slog call site
		r.attempts, r.policy.maxAttempts, r.shortLived, sleepDuration)
	return waitBeforeReconnect(ctx, stop, sleepDuration)
}

// waitBeforeReconnect sleeps for d before the next reconnect dial. It returns
// nil when the delay completes without teardown, errLiveSessionClosed if stop
// closes, or ctx.Err() if ctx was canceled.
func waitBeforeReconnect(ctx context.Context, stop <-chan struct{}, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		// Re-check: select picks randomly if t.C and teardown are ready together.
		if err := ctx.Err(); err != nil {
			return err
		}
		select {
		case <-stop:
			return errLiveSessionClosed
		default:
			return nil
		}
	case <-ctx.Done():
		return ctx.Err()
	case <-stop:
		if err := ctx.Err(); err != nil {
			return err
		}
		return errLiveSessionClosed
	}
}

// isResumable reports whether a live-connection error means the socket is
// gone and the flow should reconnect, rather than surface the error and stop.
//
// Both the reader and the sender goroutine report into the same errChan and
// the flow acts on whichever arrives first, so the two must classify the same
// connection loss the same way. They do not produce the same text. The reader
// usually sees the websocket close ("close 1006 ... unexpected EOF"), and on a
// reset it can get the raw socket error instead. The sender sees the raw
// socket write failure, whose wording is platform-specific ("write: broken
// pipe" on Linux, "wsasend: An established connection was aborted by the
// software in your host machine." on Windows), and over wss:// it arrives
// wrapped by crypto/tls. Matching the *net.OpError by type rather than by text
// gives a dropped or reset connection the same verdict on both goroutines and
// on every platform.
//
// A timed-out connection does not always get one verdict, because the kernel
// reports the timeout to only one call. On Linux every later call sees a
// closed connection instead: a read gets EOF, which gorilla reports as
// close 1006, and a write gets EPIPE, and both resume. The call that does get
// ETIMEDOUT is fatal if gorilla/websocket hides it, which it does for any
// net.Error whose Temporary() is true (hideTempErr). That is the case for a
// read over ws:// or wss:// and for a write over ws://. crypto/tls wraps a
// failed write in an error whose Temporary() is always false, so a timed-out
// write over wss:// keeps the *net.OpError and resumes. So on Linux a
// timed-out connection resumes or ends depending on which goroutine reaches
// errChan first, unless the timeout lands on a wss:// write. On Windows the
// timeout is WSAETIMEDOUT (10060) and the other call gets WSAECONNRESET
// (10054). Go treats neither as temporary, so both keep the *net.OpError and
// the connection resumes whichever goroutine reports first.
func isResumable(err error) bool {
	if err == nil {
		return false
	}
	if err == io.EOF {
		return true
	}
	// A failed read or write on the underlying socket of an already-established
	// connection. The dial lives on a different path, which handles its own
	// errors, so reaching here means a live connection dropped.
	if _, ok := errors.AsType[*net.OpError](err); ok {
		return true
	}
	// Match the close code rather than the text: gorilla puts the socket
	// addresses in its error text, so a port such as 41008 would match "1008".
	var closeErr *websocket.CloseError
	if errors.As(err, &closeErr) && closeErr.Code == websocket.ClosePolicyViolation {
		return true
	}
	errStr := err.Error()
	return strings.Contains(errStr, "broken pipe") ||
		strings.Contains(errStr, "connection reset") ||
		strings.Contains(errStr, "EOF") ||
		strings.Contains(errStr, "GoAway")
}
