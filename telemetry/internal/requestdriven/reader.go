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

// Package requestdriven provides a request-driven, sleepless OpenTelemetry
// metric reader for request-billed runtimes where CPU is throttled between
// HTTP requests (such as Vertex AI Agent Engine and Cloud Run).
package requestdriven

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"math"
	"net"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"go.opentelemetry.io/otel"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/metric/metricdata"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
)

const (
	envMetricsFloorMS           = "GOOGLE_CLOUD_AGENT_ENGINE_METRICS_COLLECTION_INTERVAL_FLOOR_MS"
	envOTelMetricExportInterval = "OTEL_METRIC_EXPORT_INTERVAL"
	envOTelMetricExportTimeout  = "OTEL_METRIC_EXPORT_TIMEOUT"

	defaultPeriod        = 60 * time.Second
	defaultFloor         = 5 * time.Second
	defaultExportTimeout = 30 * time.Second
)

var generateContentOperation = semconv.GenAIOperationNameGenerateContent.Value.AsString()

type option func(*readerConfig)

type readerConfig struct {
	period        time.Duration
	floor         time.Duration
	exportTimeout time.Duration
	now           func() time.Time
}

func withPeriod(d time.Duration) option {
	return func(c *readerConfig) { c.period = d }
}

func withFloor(d time.Duration) option {
	return func(c *readerConfig) { c.floor = d }
}

func withClock(now func() time.Time) option {
	return func(c *readerConfig) { c.now = now }
}

// envDurationMS reads a positive millisecond float from name. Stricter than
// adk-python's float parse: non-positive, non-finite, and overflowing values
// fall back to default so time.Duration conversion and period division stay safe.
func envDurationMS(name string, fallback time.Duration) time.Duration {
	raw, ok := os.LookupEnv(name)
	if !ok {
		return fallback
	}
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return fallback
	}
	ms, err := strconv.ParseFloat(raw, 64)
	if err != nil || math.IsNaN(ms) || math.IsInf(ms, 0) || ms <= 0 || ms > float64(math.MaxInt64/int64(time.Millisecond)) {
		otel.Handle(fmt.Errorf("invalid %s: using default %v", name, fallback))
		return fallback
	}
	d := time.Duration(ms * float64(time.Millisecond))
	if d <= 0 {
		otel.Handle(fmt.Errorf("invalid %s: using default %v", name, fallback))
		return fallback
	}
	return d
}

// MetricReader is a request-driven, sleepless OpenTelemetry metric reader
// (paired with [MetricReader.HTTPMiddleware] and [MetricReader.SpanProcessor])
// that exports metrics from an agent running on a request-billed runtime (such
// as Vertex AI Agent Engine or Cloud Run) without adding payload latency to
// requests, trading a narrow residual-loss window at idle for zero background
// polling and strict floor spacing.
//
// This is a Go port of ADK Python's telemetry/_agent_engine_metric_exporter.py
// (and its request-lifecycle middleware in telemetry/_agent_engine.py).
//
// # The problem
//
// Request-billed runtimes throttle CPU the instant a request finishes. A
// standard periodic metric reader exports from a background ticker goroutine;
// between requests that goroutine gets no CPU, so periodic exports are starved
// and metric points are dropped.
//
// # Residual loss
//
// This design is not fully lossless. A request that brings inFlight to 0 gets
// no drain if either condition holds when it ends:
//
//   - Within the floor of the last export: a non-empty export ran less than
//     FLOOR ago (from an earlier drain, a request-start guidepost, a
//     generate_content backstop — including one on the same request — or an
//     explicit ForceFlush). The drain is muted to preserve the floor (I2).
//   - A collect is already in progress: matching adk-python, while any collect
//     (request-start guidepost, generate_content backstop, or another
//     request's drain) is still running, the ending request neither arms a
//     drain nor waits; if that collect is fire-and-forget, it may keep running
//     after all responses have finished.
//
// In either case, metrics recorded after the prior or in-flight collect's
// snapshot wait for a later collect and are lost if the process goes idle or
// shuts down first (Shutdown also skips a final export to protect the floor).
//
// Three constraints shape the design:
//
//   - I1: export only while serving. A collect+export must run while a request
//     is in flight (the only time CPU is guaranteed).
//   - I2: never collect more often than the floor. Two collects closer than the
//     floor (5s default) are rejected by the collection path.
//   - I3: never collect too rarely. A single export carries at most ~200
//     points, so collect at least once per configured period.
//
// # Design
//
// There is no background ticker and no sleep. The reader embeds
// [sdkmetric.ManualReader] (because [sdkmetric.Reader] has unexported methods),
// so no background goroutine runs at idle; collects are invoked only from the
// HTTP request lifecycle and from generate_content span starts. The configured
// export period is demoted from a hard schedule to a guidepost grid — hint
// times used to decide whether an event-driven collect is warranted. Every
// collect runs on the request path so it always has CPU (I1); the floor is
// enforced by skipping a collect that would land too soon (I2); guideposts
// force a collect during sustained load so points cannot pile up (I3).
//
// Timeline legend:
//
//	[====]   a request being served (holds CPU until its response finishes)
//	C        a collect: drain SDK aggregation + export, driven from a request
//	P        a guidepost: a periodic "would-be" collect time (hint only)
//	FLOOR    minimum spacing between two collects (default 5s)
//	PERIOD   spacing of the guidepost grid (default 60s)
//
// Baseline — an isolated request collects when it drains to zero:
//
//	req1  [==========]
//	                  +- inFlight 1->0  ->  C
//
// Overlap batches into one collect:
//
//	req1  [======]
//	req2     [========]
//	req3        [==========]
//	                       +- inFlight -> 0 only here  ->  C  (one collect)
//
// Point 2 — under continuous overlap, a guidepost fires at the next start:
//
//	req1  [====]
//	req2    [=======]
//	req3      [==========]
//	req4             [==========]
//	               P +- guidepost crossed while req3 in flight; req4 arrives -> C
//
// Point 3 — a guidepost too close to the last collect is muted (nextDue += PERIOD).
//
// Point 4 — a lone very long request uses its own inference spans: once
// 1.5*PERIOD has elapsed in the current busy period without a collect, the next
// generate_content span start collects.
//
// Example loss case — a short final request drains within FLOOR of the prior
// collect, and nothing follows:
//
//	req1  [==========]
//	                  +- inFlight 1->0  ->  C
//	req2               [=]   (drains < FLOOR after C)
//	                     +- inFlight 1->0, muted by floor (I2); points wait for
//	                        next collect ... process goes idle -> req2's points lost
//
// # Concurrency model
//
// Each committed collect runs in an on-demand goroutine serialized by exportMu,
// and all scheduling state is guarded by mu. Start and generate_content
// collects are fire-and-forget. The drain collect is the only awaited path:
// unless the handler panicked or hijacked the connection, HTTPMiddleware
// flushes buffered response bytes and — when the flush succeeds or is
// unsupported — disarms the response write deadline before waiting for the
// export, so clients receive the body immediately and a slow export cannot
// truncate the response while net/http keeps CPU allocated.
//
// Besides the residual-loss conditions above, omitting
// [MetricReader.SpanProcessor] from the active TracerProvider leaves Point 4
// inactive; these are rare and accepted.
type MetricReader struct {
	// Embedded only to satisfy sdkmetric.Reader's unexported methods; do not
	// call Collect directly. Drive scheduled exports via HTTPMiddleware and
	// SpanProcessor so the floor invariant holds; ForceFlush exports
	// immediately and updates lastCollect so subsequent drains still honor
	// the floor.
	*sdkmetric.ManualReader

	exporter      sdkmetric.Exporter
	period        time.Duration
	floor         time.Duration
	exportTimeout time.Duration
	now           func() time.Time

	baseCtx    context.Context
	baseCancel context.CancelFunc

	// exportMu serializes Collect+Export and exporter Shutdown/ForceFlush.
	// Lock ordering: exportMu may be held while acquiring mu, never the reverse.
	exportMu sync.Mutex

	mu          sync.Mutex
	inFlight    int
	lastCollect time.Time
	busyStart   time.Time
	collecting  bool
	nextDue     time.Time
	shutdown    bool

	wg           sync.WaitGroup
	shutdownOnce sync.Once
}

// NewMetricReader creates a request-driven [MetricReader] wrapping exporter.
// Export period, timeout, and floor spacing are read from
// OTEL_METRIC_EXPORT_INTERVAL (default 60s), OTEL_METRIC_EXPORT_TIMEOUT
// (default 30s), and GOOGLE_CLOUD_AGENT_ENGINE_METRICS_COLLECTION_INTERVAL_FLOOR_MS
// (defaulting to minFloor when > 0, else 5s).
func NewMetricReader(ctx context.Context, exporter sdkmetric.Exporter, minFloor time.Duration) *MetricReader {
	if minFloor <= 0 {
		minFloor = defaultFloor
	}
	return newMetricReader(ctx, exporter, minFloor)
}

func newMetricReader(ctx context.Context, exporter sdkmetric.Exporter, minFloor time.Duration, opts ...option) *MetricReader {
	cfg := readerConfig{
		period:        envDurationMS(envOTelMetricExportInterval, defaultPeriod),
		floor:         envDurationMS(envMetricsFloorMS, minFloor),
		exportTimeout: envDurationMS(envOTelMetricExportTimeout, defaultExportTimeout),
		now:           time.Now,
	}
	for _, opt := range opts {
		opt(&cfg)
	}

	manual := sdkmetric.NewManualReader(
		sdkmetric.WithTemporalitySelector(exporter.Temporality),
		sdkmetric.WithAggregationSelector(exporter.Aggregation),
	)
	baseCtx, baseCancel := context.WithCancel(context.WithoutCancel(ctx))

	return &MetricReader{
		ManualReader:  manual,
		exporter:      exporter,
		period:        cfg.period,
		floor:         cfg.floor,
		exportTimeout: cfg.exportTimeout,
		now:           cfg.now,
		baseCtx:       baseCtx,
		baseCancel:    baseCancel,
		nextDue:       cfg.now().Add(cfg.period),
	}
}

func (r *MetricReader) due(now time.Time) bool {
	return !now.Before(r.nextDue)
}

func (r *MetricReader) floorOK(now time.Time) bool {
	return r.lastCollect.IsZero() || now.Sub(r.lastCollect) >= r.floor
}

// overdue15 reports whether 1.5*period has elapsed in the current busy period
// without a collect. Measuring from busyStart keeps a short request after a
// long idle gap from firing a premature generate_content collect that would
// mute its end-of-request drain.
func (r *MetricReader) overdue15(now time.Time) bool {
	if r.busyStart.IsZero() {
		return false
	}
	ref := r.busyStart
	if !r.lastCollect.IsZero() && r.lastCollect.After(ref) {
		ref = r.lastCollect
	}
	return now.Sub(ref) >= r.period+r.period/2
}

// arm commits to a collect and advances the guidepost grid strictly past now.
// lastCollect is stamped only when the export actually runs.
func (r *MetricReader) arm(now time.Time) {
	r.collecting = true
	if !now.Before(r.nextDue) {
		missed := now.Sub(r.nextDue)/r.period + 1
		r.nextDue = r.nextDue.Add(missed * r.period)
	}
}

// noteRequestStart records a request entering and reports whether to trigger a
// fire-and-forget guidepost collect (overlapping requests past nextDue).
func (r *MetricReader) noteRequestStart() bool {
	r.mu.Lock()
	defer r.mu.Unlock()

	now := r.now()
	overlap := r.inFlight >= 1
	if !overlap {
		r.busyStart = now
	}
	r.inFlight++
	if r.collecting {
		return false
	}
	if overlap && r.due(now) {
		if r.floorOK(now) {
			r.arm(now)
			return true
		}
		// Guidepost landed within the floor of the last collect: mute it.
		r.nextDue = r.nextDue.Add(r.period)
	}
	return false
}

// noteRequestEnd records a request completing and reports whether to run a
// drain collect before the HTTP response closes.
func (r *MetricReader) noteRequestEnd() bool {
	r.mu.Lock()
	defer r.mu.Unlock()

	now := r.now()
	r.inFlight--
	if r.inFlight < 0 {
		r.inFlight = 0
	}
	if r.inFlight == 0 && !r.collecting && r.floorOK(now) {
		r.arm(now)
		return true
	}
	return false
}

// noteGenerateContentStart reports whether a long-running request should run a
// backstop collect on a generate_content span start.
func (r *MetricReader) noteGenerateContentStart() bool {
	r.mu.Lock()
	defer r.mu.Unlock()

	now := r.now()
	if !r.collecting && r.inFlight >= 1 && r.overdue15(now) && r.floorOK(now) {
		r.arm(now)
		return true
	}
	return false
}

func (r *MetricReader) collectNow() {
	defer func() {
		if p := recover(); p != nil {
			otel.Handle(fmt.Errorf("request-driven metric collect panicked: %v", p))
		}
		r.mu.Lock()
		r.collecting = false
		r.mu.Unlock()
	}()

	ctx, cancel := context.WithTimeout(r.baseCtx, r.exportTimeout)
	defer cancel()
	if err := r.collectAndExport(ctx); err != nil && !errors.Is(err, sdkmetric.ErrReaderShutdown) {
		otel.Handle(err)
	}
}

func (r *MetricReader) collectAndExport(ctx context.Context) error {
	r.exportMu.Lock()
	defer r.exportMu.Unlock()

	var rm metricdata.ResourceMetrics
	if err := r.ManualReader.Collect(ctx, &rm); err != nil {
		return err
	}
	if len(rm.ScopeMetrics) == 0 {
		// Unlike adk-python (which stamps last_collect before collect), skip
		// stamping on empty collections so a cold-start non-inference request
		// before any metric is recorded cannot mute the first real drain.
		return nil
	}

	r.mu.Lock()
	r.lastCollect = r.now()
	r.mu.Unlock()

	return r.exporter.Export(ctx, &rm)
}

// submitCollect runs a committed collect asynchronously and returns a channel
// closed when it finishes, or nil if the reader is shutting down.
func (r *MetricReader) submitCollect() <-chan struct{} {
	r.mu.Lock()
	if r.shutdown {
		r.collecting = false
		r.mu.Unlock()
		return nil
	}
	r.wg.Add(1)
	r.mu.Unlock()

	done := make(chan struct{})
	go func() {
		defer r.wg.Done()
		defer close(done)
		r.collectNow()
	}()
	return done
}

// ForceFlush synchronously collects and exports recorded metrics without
// waiting for the floor. Unlike adk-python, it stamps lastCollect when data is
// exported so a subsequent request drain still honors the minimum write
// interval.
func (r *MetricReader) ForceFlush(ctx context.Context) error {
	r.mu.Lock()
	if r.shutdown {
		r.mu.Unlock()
		return sdkmetric.ErrReaderShutdown
	}
	r.wg.Add(1)
	r.mu.Unlock()
	defer r.wg.Done()

	var cancel context.CancelFunc
	if _, ok := ctx.Deadline(); !ok {
		ctx, cancel = context.WithTimeout(ctx, r.exportTimeout)
	} else {
		ctx, cancel = context.WithCancel(ctx)
	}
	defer cancel()
	stop := context.AfterFunc(r.baseCtx, cancel)
	defer stop()

	if err := r.collectAndExport(ctx); err != nil {
		return err
	}
	r.exportMu.Lock()
	defer r.exportMu.Unlock()
	return r.exporter.ForceFlush(ctx)
}

// Shutdown drains any in-flight collect and shuts down the reader and exporter
// without triggering an extra final export.
func (r *MetricReader) Shutdown(ctx context.Context) error {
	err := sdkmetric.ErrReaderShutdown
	r.shutdownOnce.Do(func() {
		r.mu.Lock()
		r.shutdown = true
		r.mu.Unlock()

		drained := make(chan struct{})
		go func() {
			r.wg.Wait()
			close(drained)
		}()
		var drainErr error
		select {
		case <-drained:
		case <-ctx.Done():
			drainErr = ctx.Err()
		}
		r.baseCancel()

		// Unlike adk-python's explicit RequestDrivenMetricReader.shutdown
		// (which runs a final collect), Go skips the final export here to match
		// noFinalExportReader and avoid violating Cloud Monitoring's minimum
		// write interval when Shutdown runs shortly after a request drain.
		r.exportMu.Lock()
		mrErr := r.ManualReader.Shutdown(ctx)
		expErr := r.exporter.Shutdown(ctx)
		r.exportMu.Unlock()
		err = errors.Join(drainErr, mrErr, expErr)
	})
	return err
}

// hijackObservingWriter tracks whether a handler hijacked the connection (e.g.
// WebSocket upgrades) so the middleware skips Flush, which panics on a hijacked
// net/http response.
type hijackObservingWriter struct {
	http.ResponseWriter
	hijacked bool
}

func (w *hijackObservingWriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

func (w *hijackObservingWriter) Flush() {
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (w *hijackObservingWriter) FlushError() error {
	return http.NewResponseController(w.ResponseWriter).Flush()
}

func (w *hijackObservingWriter) Hijack() (net.Conn, *bufio.ReadWriter, error) {
	conn, rw, err := http.NewResponseController(w.ResponseWriter).Hijack()
	if err == nil {
		w.hijacked = true
	}
	return conn, rw, err
}

// HTTPMiddleware drives request-start and request-end collection around next.
// Before awaiting a drain collect, it flushes buffered response bytes and —
// when the flush succeeds or is unsupported — disarms the response write
// deadline so clients receive the payload promptly and a slow export cannot
// truncate a completed response when net/http writes the final chunk
// terminator (or HTTP/2 END_STREAM) after ServeHTTP returns.
//
// Long-lived upgraded connections whose handler blocks until close (such as
// WebSocket sessions on /api/run_live) count as in flight for the whole
// session; while one is open, other requests that finish do not drop inFlight
// to zero and their metrics wait for the next guidepost or session close.
func (r *MetricReader) HTTPMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if r.noteRequestStart() {
			r.submitCollect()
		}
		ow := &hijackObservingWriter{ResponseWriter: w}
		completed := false
		defer func() {
			if r.noteRequestEnd() {
				if done := r.submitCollect(); done != nil {
					if completed && !ow.hijacked {
						rc := http.NewResponseController(w)
						if err := rc.Flush(); err == nil || errors.Is(err, http.ErrNotSupported) {
							// Disarm any server/handler write deadline before waiting on
							// the export so net/http can still terminate the response
							// cleanly after ServeHTTP returns.
							_ = rc.SetWriteDeadline(time.Time{})
						}
					}
					<-done
				}
			}
		}()
		next.ServeHTTP(ow, req)
		completed = true
	})
}

// SpanProcessor returns a [sdktrace.SpanProcessor] that triggers asynchronous
// backstop collects on generate_content span starts during long requests.
func (r *MetricReader) SpanProcessor() sdktrace.SpanProcessor {
	return &metricsFlushingSpanProcessor{reader: r}
}

type metricsFlushingSpanProcessor struct {
	reader *MetricReader
}

func (p *metricsFlushingSpanProcessor) OnStart(_ context.Context, s sdktrace.ReadWriteSpan) {
	if s == nil || !isGenerateContentSpan(s) {
		return
	}
	if p.reader.noteGenerateContentStart() {
		p.reader.submitCollect()
	}
}

func (p *metricsFlushingSpanProcessor) OnEnd(sdktrace.ReadOnlySpan)      {}
func (p *metricsFlushingSpanProcessor) Shutdown(context.Context) error   { return nil }
func (p *metricsFlushingSpanProcessor) ForceFlush(context.Context) error { return nil }

func isGenerateContentSpan(s sdktrace.ReadOnlySpan) bool {
	if strings.HasPrefix(s.Name(), generateContentOperation) {
		return true
	}
	for _, attr := range s.Attributes() {
		if attr.Key == semconv.GenAIOperationNameKey && attr.Value.AsString() == generateContentOperation {
			return true
		}
	}
	return false
}
