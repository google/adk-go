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

package requestdriven

import (
	"bytes"
	"context"
	"errors"
	"io"
	"log"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/metric/metricdata"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"go.opentelemetry.io/otel/trace"
)

const (
	testScenarioPeriod = 10 * time.Second
	testScenarioFloor  = 3 * time.Second
)

// fakeClock advances explicitly in seconds and converts to time.Time via Unix
// epoch so large simulated timelines do not overflow time.Duration.
type fakeClock struct {
	mu  sync.Mutex
	sec float64
}

func (c *fakeClock) set(sec float64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.sec = sec
}

func (c *fakeClock) seconds() float64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.sec
}

func (c *fakeClock) now() time.Time {
	s := c.seconds()
	whole := math.Floor(s)
	nsec := math.Round((s - whole) * 1e9)
	return time.Unix(int64(whole), int64(nsec)).UTC()
}

type clockedExporter struct {
	clock      *fakeClock
	mu         sync.Mutex
	times      []float64
	exportFn   func(context.Context, *metricdata.ResourceMetrics) error
	flushes    int
	shutdowns  int
	inFlight   atomic.Int32
	maxConc    atomic.Int32
	shutdownFn func(context.Context) error
}

func (e *clockedExporter) Temporality(k sdkmetric.InstrumentKind) metricdata.Temporality {
	return sdkmetric.DefaultTemporalitySelector(k)
}

func (e *clockedExporter) Aggregation(k sdkmetric.InstrumentKind) sdkmetric.Aggregation {
	return sdkmetric.DefaultAggregationSelector(k)
}

func (e *clockedExporter) Export(ctx context.Context, rm *metricdata.ResourceMetrics) error {
	cur := e.inFlight.Add(1)
	defer e.inFlight.Add(-1)
	for {
		prev := e.maxConc.Load()
		if cur <= prev || e.maxConc.CompareAndSwap(prev, cur) {
			break
		}
	}
	if e.exportFn != nil {
		if err := e.exportFn(ctx, rm); err != nil {
			return err
		}
	}
	e.mu.Lock()
	if e.clock != nil {
		e.times = append(e.times, e.clock.seconds())
	} else {
		e.times = append(e.times, 0)
	}
	e.mu.Unlock()
	return nil
}

func (e *clockedExporter) ForceFlush(context.Context) error {
	e.mu.Lock()
	e.flushes++
	e.mu.Unlock()
	return nil
}

func (e *clockedExporter) Shutdown(ctx context.Context) error {
	e.mu.Lock()
	e.shutdowns++
	e.mu.Unlock()
	if e.shutdownFn != nil {
		return e.shutdownFn(ctx)
	}
	return nil
}

func (e *clockedExporter) recordedTimes() []float64 {
	e.mu.Lock()
	defer e.mu.Unlock()
	return slices.Clone(e.times)
}

func (e *clockedExporter) exportCount() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return len(e.times)
}

type lockedWriter struct {
	mu *sync.Mutex
	w  io.Writer
}

func (lw *lockedWriter) Write(p []byte) (int, error) {
	lw.mu.Lock()
	defer lw.mu.Unlock()
	return lw.w.Write(p)
}

type requestWindow struct {
	start, end float64
}

// readerHarness drives MetricReader deterministically with a fake clock and
// inline collects, mirroring ADK Python's _Harness.
type readerHarness struct {
	clock    *fakeClock
	exporter *clockedExporter
	reader   *MetricReader
	mp       *sdkmetric.MeterProvider
	open     map[string]float64
	windows  []requestWindow
}

type testReporter interface {
	Fatalf(format string, args ...any)
	Errorf(format string, args ...any)
}

func newReaderHarness(t testReporter, period, floor time.Duration) *readerHarness {
	if h, ok := t.(interface{ Helper() }); ok {
		h.Helper()
	}
	clock := &fakeClock{}
	exp := &clockedExporter{clock: clock}
	reader := newMetricReader(
		context.Background(),
		exp,
		floor,
		withPeriod(period),
		withFloor(floor),
		withClock(clock.now),
	)
	mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
	// Record one cumulative measurement so every collect has data to export.
	counter, err := mp.Meter("test").Int64Counter("c")
	if err != nil {
		t.Fatalf("Int64Counter() failed: %v", err)
	}
	counter.Add(context.Background(), 1)
	return &readerHarness{
		clock:    clock,
		exporter: exp,
		reader:   reader,
		mp:       mp,
		open:     make(map[string]float64),
	}
}

func (h *readerHarness) at(sec float64) *readerHarness {
	h.clock.set(sec)
	return h
}

func (h *readerHarness) start(rid string) {
	h.open[rid] = h.clock.seconds()
	if h.reader.noteRequestStart() {
		h.reader.collectNow()
	}
}

func (h *readerHarness) end(rid string) {
	start := h.open[rid]
	delete(h.open, rid)
	h.windows = append(h.windows, requestWindow{start: start, end: h.clock.seconds()})
	if h.reader.noteRequestEnd() {
		h.reader.collectNow()
	}
}

func (h *readerHarness) generateContent() {
	if h.reader.noteGenerateContentStart() {
		h.reader.collectNow()
	}
}

func (h *readerHarness) collects() []float64 {
	return h.exporter.recordedTimes()
}

func (h *readerHarness) close(t testReporter) {
	if helper, ok := t.(interface{ Helper() }); ok {
		helper.Helper()
	}
	if err := h.mp.Shutdown(context.Background()); err != nil {
		t.Errorf("MeterProvider.Shutdown() failed: %v", err)
	}
}

func TestMetricReaderScenarios(t *testing.T) {
	scenarios := []struct {
		name         string
		run          func(h *readerHarness)
		wantCollects []float64
	}{
		{
			name: "baseline_drain",
			run: func(h *readerHarness) {
				h.at(0).start("r1")
				h.at(5).end("r1")
			},
			wantCollects: []float64{5},
		},
		{
			name: "overlap_batched",
			run: func(h *readerHarness) {
				h.at(0).start("r1")
				h.at(1).start("r2")
				h.at(2).start("r3")
				h.at(3).end("r1")
				h.at(4).end("r2")
				h.at(5).end("r3")
			},
			wantCollects: []float64{5},
		},
		{
			name: "guidepost_consumed_by_drain",
			run: func(h *readerHarness) {
				h.at(0).start("r1")
				h.at(12).end("r1")
			},
			wantCollects: []float64{12},
		},
		{
			name: "guidepost_fires_at_start",
			run: func(h *readerHarness) {
				h.at(0).start("r1")
				h.at(2).start("r2")
				h.at(4).start("r3")
				h.at(11).start("r4")
				h.at(12).end("r1")
				h.at(13).end("r2")
				h.at(14).end("r3")
				h.at(16).end("r4")
			},
			wantCollects: []float64{11, 16},
		},
		{
			// Crossing multiple guideposts before a collect advances the grid
			// strictly past now, not just by one period.
			name: "guidepost_grid_skips_missed_periods",
			run: func(h *readerHarness) {
				h.at(0).start("r1")
				h.at(25).end("r1")   // crosses 10 and 20; drain advances nextDue to 30.
				h.at(25).start("r2") // new busy period.
				h.at(29).start("r3") // past floor (29-25>=3) and >20, still <30 -> no collect.
				h.at(31).start("r4") // past 30 and past floor -> guidepost collect at 31.
				h.at(35).end("r2")
				h.at(36).end("r3")
				h.at(37).end("r4")
			},
			wantCollects: []float64{25, 31, 37},
		},
		{
			name: "guidepost_muted",
			run: func(h *readerHarness) {
				h.at(0).start("r1")
				h.at(9).end("r1")
				h.at(9).start("r2")
				h.at(10).start("r3")
				h.at(11).end("r2")
				h.at(12).end("r3")
			},
			wantCollects: []float64{9, 12},
		},
		{
			// A muted guidepost advances the grid by a full period so a later
			// overlapping start past the floor does not fire early.
			name: "guidepost_muted_advances_grid",
			run: func(h *readerHarness) {
				h.at(0).start("r1")
				h.at(9).end("r1")
				h.at(9).start("r2")
				h.at(10).start("r3") // guidepost 10 muted -> nextDue becomes 20.
				h.at(13).start("r4") // past floor, still < 20 -> must not collect.
				h.at(14).end("r2")
				h.at(15).end("r3")
				h.at(16).end("r4")
			},
			wantCollects: []float64{9, 16},
		},
		{
			name: "generate_content_backstop",
			run: func(h *readerHarness) {
				h.at(0).start("r1")
				h.at(5).generateContent()
				h.at(10).generateContent()
				h.at(21).generateContent()
				h.at(30).generateContent()
				h.at(37).generateContent()
				h.at(40).end("r1")
			},
			wantCollects: []float64{21, 37, 40},
		},
		{
			// First inference span of a short request must not preempt the
			// end-of-request drain that carries its metrics.
			name: "short_first_request_not_preempted",
			run: func(h *readerHarness) {
				h.at(0).start("r1")
				h.at(2).generateContent()
				h.at(4).end("r1")
			},
			wantCollects: []float64{4},
		},
		{
			// Regression guard: a collect in a prior busy period followed by a
			// long idle gap must not make a fresh short request look overdue.
			name: "short_request_after_idle_gap_not_preempted",
			run: func(h *readerHarness) {
				h.at(0).start("r1")
				h.at(5).end("r1")
				h.at(100).start("r2")
				h.at(101).generateContent()
				h.at(102).end("r2")
			},
			wantCollects: []float64{5, 102},
		},
		{
			name: "subfloor_skip",
			run: func(h *readerHarness) {
				h.at(0).start("r1")
				h.at(5).end("r1")
				h.at(6).start("r2")
				h.at(6.5).end("r2")
				h.at(9).start("r3")
				h.at(9).end("r3")
			},
			wantCollects: []float64{5, 9},
		},
	}

	for _, tc := range scenarios {
		t.Run(tc.name, func(t *testing.T) {
			h := newReaderHarness(t, testScenarioPeriod, testScenarioFloor)
			defer h.close(t)

			tc.run(h)
			collects := h.collects()
			if !slices.Equal(collects, tc.wantCollects) {
				t.Fatalf("collects = %v, want %v", collects, tc.wantCollects)
			}
			// I2: consecutive collects are >= floor apart.
			floorSec := testScenarioFloor.Seconds()
			for i := 1; i < len(collects); i++ {
				if collects[i]-collects[i-1] < floorSec {
					t.Errorf("I2 violated: collects %v has gap %v < %v", collects, collects[i]-collects[i-1], floorSec)
				}
			}
			// I1: each collect lands inside some [start, end] request window.
			for _, c := range collects {
				inWindow := slices.ContainsFunc(h.windows, func(w requestWindow) bool {
					return w.start <= c && c <= w.end
				})
				if !inWindow {
					t.Errorf("I1 violated: collect at %v outside all windows %v", c, h.windows)
				}
			}
		})
	}
}

func TestMetricReaderDefaults(t *testing.T) {
	t.Setenv(envMetricsFloorMS, "")
	t.Setenv(envOTelMetricExportInterval, "")
	t.Setenv(envOTelMetricExportTimeout, "")

	exp := &clockedExporter{}
	rDefault := NewMetricReader(t.Context(), exp, 0)
	t.Cleanup(func() { _ = rDefault.Shutdown(context.Background()) })
	// Pin literal Cloud Monitoring floor and OTel defaults rather than the constants.
	if rDefault.floor != 5*time.Second {
		t.Errorf("default floor = %v, want 5s", rDefault.floor)
	}
	if rDefault.period != 60*time.Second {
		t.Errorf("default period = %v, want 60s", rDefault.period)
	}
	if rDefault.exportTimeout != 30*time.Second {
		t.Errorf("default exportTimeout = %v, want 30s", rDefault.exportTimeout)
	}

	rCustom := NewMetricReader(t.Context(), exp, 7*time.Second)
	t.Cleanup(func() { _ = rCustom.Shutdown(context.Background()) })
	if rCustom.floor != 7*time.Second {
		t.Errorf("custom minFloor = %v, want 7s", rCustom.floor)
	}
}

func TestMetricReaderEnvDuration(t *testing.T) {
	const envKey = envMetricsFloorMS
	const fallback = 5 * time.Second

	tests := []struct {
		name        string
		set         bool
		value       string
		want        time.Duration
		wantHandled bool
	}{
		{name: "unset uses default", want: fallback},
		{name: "empty uses default", set: true, value: "  ", want: fallback},
		{name: "valid integer ms", set: true, value: "1500", want: 1500 * time.Millisecond},
		{name: "valid float ms", set: true, value: "2500.5", want: 2500500 * time.Microsecond},
		{name: "invalid string falls back", set: true, value: "not-a-number", want: fallback, wantHandled: true},
		{name: "zero falls back", set: true, value: "0", want: fallback, wantHandled: true},
		{name: "negative falls back", set: true, value: "-500", want: fallback, wantHandled: true},
		{name: "NaN falls back", set: true, value: "NaN", want: fallback, wantHandled: true},
		{name: "Inf falls back", set: true, value: "Inf", want: fallback, wantHandled: true},
		{name: "overflow falls back", set: true, value: "1e30", want: fallback, wantHandled: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if tc.set {
				t.Setenv(envKey, tc.value)
			} else {
				// Register restoration via t.Setenv, then unset so LookupEnv returns ok=false.
				t.Setenv(envKey, "")
				_ = os.Unsetenv(envKey)
			}
			var handled atomic.Int32
			orig := otel.GetErrorHandler()
			otel.SetErrorHandler(otel.ErrorHandlerFunc(func(error) { handled.Add(1) }))
			t.Cleanup(func() { otel.SetErrorHandler(orig) })

			if got := envDurationMS(envKey, fallback); got != tc.want {
				t.Errorf("envDurationMS() = %v, want %v", got, tc.want)
			}
			if (handled.Load() > 0) != tc.wantHandled {
				t.Errorf("otel.Handle called %d times, wantHandled=%v", handled.Load(), tc.wantHandled)
			}
		})
	}
}

func TestMetricReaderEmptyCollectionDoesNotStampFloor(t *testing.T) {
	clock := &fakeClock{}
	exp := &clockedExporter{clock: clock}
	reader := newMetricReader(
		t.Context(),
		exp,
		5*time.Second,
		withPeriod(10*time.Second),
		withFloor(5*time.Second),
		withClock(clock.now),
	)
	mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
	t.Cleanup(func() {
		if err := mp.Shutdown(context.Background()); err != nil {
			t.Errorf("Shutdown() failed: %v", err)
		}
	})
	counter, err := mp.Meter("test").Int64Counter("c")
	if err != nil {
		t.Fatalf("Int64Counter() failed: %v", err)
	}

	// Request 1 records nothing (e.g. create_session on cold start).
	clock.set(0)
	reader.noteRequestStart()
	clock.set(1)
	if reader.noteRequestEnd() {
		reader.collectNow()
	}
	if got := exp.exportCount(); got != 0 {
		t.Fatalf("got %d exports for empty collection, want 0", got)
	}

	// Request 2 records a metric and ends < floor after request 1. Because
	// nothing was exported at t=1, request 2's drain must not be muted.
	clock.set(2)
	reader.noteRequestStart()
	counter.Add(t.Context(), 1)
	clock.set(3)
	if !reader.noteRequestEnd() {
		t.Fatal("noteRequestEnd() = false, want true after an empty prior collect")
	}
	reader.collectNow()
	if want := []float64{3}; !slices.Equal(exp.recordedTimes(), want) {
		t.Errorf("collects = %v, want %v", exp.recordedTimes(), want)
	}
}

func TestMetricReaderForceFlushAndShutdown(t *testing.T) {
	ctx := t.Context()
	exp := &clockedExporter{}
	reader := NewMetricReader(ctx, exp, 0)
	mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
	counter, err := mp.Meter("test").Int64Counter("c")
	if err != nil {
		t.Fatalf("Int64Counter() failed: %v", err)
	}

	// ForceFlush before any recording exports nothing, still flushes exporter.
	if err := mp.ForceFlush(ctx); err != nil {
		t.Fatalf("ForceFlush() failed: %v", err)
	}
	if got := exp.exportCount(); got != 0 {
		t.Errorf("got %d exports before recording, want 0", got)
	}

	counter.Add(ctx, 1)
	if err := mp.ForceFlush(ctx); err != nil {
		t.Fatalf("ForceFlush() failed: %v", err)
	}
	if got := exp.exportCount(); got != 1 {
		t.Errorf("got %d exports after ForceFlush, want 1", got)
	}

	// Shutdown skips any extra final export and shuts down exporter once.
	counter.Add(ctx, 1)
	if err := mp.Shutdown(ctx); err != nil {
		t.Fatalf("Shutdown() failed: %v", err)
	}
	if got := exp.exportCount(); got != 1 {
		t.Errorf("got %d exports after Shutdown, want still 1", got)
	}
	if exp.shutdowns != 1 {
		t.Errorf("exporter shutdowns = %d, want 1", exp.shutdowns)
	}
	// Repeated Shutdown and post-Shutdown ForceFlush return ErrReaderShutdown.
	if err := reader.Shutdown(ctx); !errors.Is(err, sdkmetric.ErrReaderShutdown) {
		t.Errorf("second Shutdown() = %v, want ErrReaderShutdown", err)
	}
	if err := reader.ForceFlush(ctx); !errors.Is(err, sdkmetric.ErrReaderShutdown) {
		t.Errorf("ForceFlush() after Shutdown = %v, want ErrReaderShutdown", err)
	}
	// submitCollect after Shutdown clears collecting and returns nil.
	reader.mu.Lock()
	reader.collecting = true
	reader.mu.Unlock()
	if done := reader.submitCollect(); done != nil {
		t.Error("submitCollect() after Shutdown returned non-nil channel")
	}
	reader.mu.Lock()
	stillCollecting := reader.collecting
	reader.mu.Unlock()
	if stillCollecting {
		t.Error("collecting remained true after post-Shutdown submitCollect")
	}
}

func TestMetricReaderShutdownWaitsAndRespectsContext(t *testing.T) {
	t.Run("drains in-flight collect", func(t *testing.T) {
		started := make(chan struct{})
		release := make(chan struct{})
		exp := &clockedExporter{
			exportFn: func(context.Context, *metricdata.ResourceMetrics) error {
				close(started)
				<-release
				return nil
			},
		}
		reader := NewMetricReader(t.Context(), exp, 0)
		mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
		counter, err := mp.Meter("test").Int64Counter("c")
		if err != nil {
			t.Fatalf("Int64Counter() failed: %v", err)
		}
		counter.Add(t.Context(), 1)

		reader.noteRequestStart()
		if !reader.noteRequestEnd() {
			t.Fatal("noteRequestEnd() = false, want true")
		}
		done := reader.submitCollect()
		<-started

		shutdownDone := make(chan error, 1)
		go func() { shutdownDone <- mp.Shutdown(t.Context()) }()

		select {
		case err := <-shutdownDone:
			t.Fatalf("Shutdown returned before in-flight collect finished: %v", err)
		case <-time.After(20 * time.Millisecond):
		}

		close(release)
		<-done
		if err := <-shutdownDone; err != nil {
			t.Errorf("Shutdown() = %v, want nil", err)
		}
		if got := exp.exportCount(); got != 1 {
			t.Errorf("exports = %d, want 1", got)
		}
	})

	t.Run("cancels blocked export on shutdown timeout", func(t *testing.T) {
		started := make(chan struct{})
		exp := &clockedExporter{
			exportFn: func(ctx context.Context, _ *metricdata.ResourceMetrics) error {
				close(started)
				<-ctx.Done()
				return ctx.Err()
			},
		}
		reader := NewMetricReader(t.Context(), exp, 0)
		mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
		counter, err := mp.Meter("test").Int64Counter("c")
		if err != nil {
			t.Fatalf("Int64Counter() failed: %v", err)
		}
		counter.Add(t.Context(), 1)

		reader.noteRequestStart()
		reader.noteRequestEnd()
		done := reader.submitCollect()
		<-started

		shutdownCtx, cancel := context.WithTimeout(t.Context(), 20*time.Millisecond)
		defer cancel()
		start := time.Now()
		err = mp.Shutdown(shutdownCtx)
		if elapsed := time.Since(start); elapsed > time.Second {
			t.Errorf("Shutdown() took %v, want prompt return on timeout", elapsed)
		}
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("Shutdown() = %v, want context.DeadlineExceeded", err)
		}
		// Canceling baseCtx must unblock the collect goroutine.
		select {
		case <-done:
		case <-time.After(time.Second):
			t.Fatal("in-flight collect goroutine did not exit after Shutdown canceled baseCtx")
		}
	})

	t.Run("drains in-flight ForceFlush before shutdown", func(t *testing.T) {
		started := make(chan struct{})
		release := make(chan struct{})
		exp := &clockedExporter{
			exportFn: func(ctx context.Context, _ *metricdata.ResourceMetrics) error {
				close(started)
				select {
				case <-release:
					return nil
				case <-ctx.Done():
					return ctx.Err()
				}
			},
		}
		reader := NewMetricReader(t.Context(), exp, 0)
		mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
		counter, err := mp.Meter("test").Int64Counter("c")
		if err != nil {
			t.Fatalf("Int64Counter() failed: %v", err)
		}
		counter.Add(t.Context(), 1)

		flushErr := make(chan error, 1)
		go func() { flushErr <- mp.ForceFlush(t.Context()) }()
		<-started

		shutdownDone := make(chan error, 1)
		go func() { shutdownDone <- mp.Shutdown(t.Context()) }()

		select {
		case err := <-shutdownDone:
			t.Fatalf("Shutdown returned while ForceFlush was still running: %v", err)
		case <-time.After(20 * time.Millisecond):
		}

		close(release)
		if err := <-flushErr; err != nil {
			t.Errorf("ForceFlush() = %v, want nil", err)
		}
		if err := <-shutdownDone; err != nil {
			t.Errorf("Shutdown() = %v, want nil", err)
		}
	})

	for _, tc := range []struct {
		name     string
		deadline time.Duration
	}{
		{name: "without caller deadline"},
		{name: "with caller deadline", deadline: 2 * time.Second},
	} {
		t.Run("cancels blocked ForceFlush on shutdown timeout/"+tc.name, func(t *testing.T) {
			started := make(chan struct{})
			exp := &clockedExporter{
				exportFn: func(ctx context.Context, _ *metricdata.ResourceMetrics) error {
					close(started)
					<-ctx.Done()
					return ctx.Err()
				},
			}
			reader := NewMetricReader(t.Context(), exp, 0)
			mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
			counter, err := mp.Meter("test").Int64Counter("c")
			if err != nil {
				t.Fatalf("Int64Counter() failed: %v", err)
			}
			counter.Add(t.Context(), 1)

			flushCtx := t.Context()
			if tc.deadline > 0 {
				var flushCancel context.CancelFunc
				flushCtx, flushCancel = context.WithTimeout(flushCtx, tc.deadline)
				defer flushCancel()
			}
			flushErr := make(chan error, 1)
			go func() { flushErr <- mp.ForceFlush(flushCtx) }()
			<-started

			shutdownCtx, cancel := context.WithTimeout(t.Context(), 20*time.Millisecond)
			defer cancel()
			start := time.Now()
			err = mp.Shutdown(shutdownCtx)
			if elapsed := time.Since(start); elapsed > time.Second {
				t.Errorf("Shutdown() took %v, want prompt return on timeout", elapsed)
			}
			if !errors.Is(err, context.DeadlineExceeded) {
				t.Errorf("Shutdown() = %v, want context.DeadlineExceeded", err)
			}
			select {
			case fErr := <-flushErr:
				if !errors.Is(fErr, context.Canceled) {
					t.Errorf("ForceFlush() = %v, want context.Canceled", fErr)
				}
			case <-time.After(time.Second):
				t.Fatal("ForceFlush did not exit after Shutdown canceled baseCtx")
			}
			if err := mp.ForceFlush(t.Context()); !errors.Is(err, sdkmetric.ErrReaderShutdown) {
				t.Errorf("ForceFlush() after Shutdown = %v, want ErrReaderShutdown", err)
			}
		})
	}
}

func TestMetricReaderExporterErrorsAndPanicsRecover(t *testing.T) {
	var failMode atomic.Int32 // 1 = error, 2 = panic, 0 = ok
	clock := &fakeClock{}
	exp := &clockedExporter{
		clock: clock,
		exportFn: func(context.Context, *metricdata.ResourceMetrics) error {
			switch failMode.Load() {
			case 1:
				return errors.New("export failed")
			case 2:
				panic("exporter boom")
			default:
				return nil
			}
		},
	}
	var handled atomic.Int32
	orig := otel.GetErrorHandler()
	otel.SetErrorHandler(otel.ErrorHandlerFunc(func(error) { handled.Add(1) }))
	t.Cleanup(func() { otel.SetErrorHandler(orig) })

	reader := newMetricReader(
		t.Context(),
		exp,
		5*time.Second,
		withFloor(5*time.Second),
		withClock(clock.now),
	)
	mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
	t.Cleanup(func() {
		if err := mp.Shutdown(context.Background()); err != nil {
			t.Errorf("Shutdown() failed: %v", err)
		}
	})
	counter, err := mp.Meter("test").Int64Counter("c")
	if err != nil {
		t.Fatalf("Int64Counter() failed: %v", err)
	}
	counter.Add(t.Context(), 1)

	failMode.Store(1)
	clock.set(0)
	reader.noteRequestStart()
	clock.set(5)
	if !reader.noteRequestEnd() {
		t.Fatal("first drain not armed")
	}
	reader.collectNow()

	failMode.Store(2)
	clock.set(10)
	reader.noteRequestStart()
	clock.set(15)
	if !reader.noteRequestEnd() {
		t.Fatal("second drain not armed: collecting guard wedged after error")
	}
	reader.collectNow()

	failMode.Store(0)
	clock.set(20)
	reader.noteRequestStart()
	clock.set(25)
	if !reader.noteRequestEnd() {
		t.Fatal("third drain not armed: collecting guard wedged after panic")
	}
	reader.collectNow()

	if got := handled.Load(); got != 2 {
		t.Errorf("otel.Handle called %d times, want 2", got)
	}
	if want := []float64{25}; !slices.Equal(exp.recordedTimes(), want) {
		t.Errorf("successful exports = %v, want %v", exp.recordedTimes(), want)
	}
}

func TestSpanProcessor(t *testing.T) {
	clock := &fakeClock{}
	started := make(chan struct{}, 1)
	release := make(chan struct{})
	unblock := sync.OnceFunc(func() { close(release) })
	exp := &clockedExporter{
		clock: clock,
		exportFn: func(context.Context, *metricdata.ResourceMetrics) error {
			select {
			case started <- struct{}{}:
			default:
			}
			<-release
			return nil
		},
	}
	reader := newMetricReader(
		t.Context(),
		exp,
		3*time.Second,
		withPeriod(10*time.Second),
		withFloor(3*time.Second),
		withClock(clock.now),
	)
	mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(reader.SpanProcessor()))
	t.Cleanup(func() {
		unblock()
		if err := tp.Shutdown(context.Background()); err != nil {
			t.Errorf("TracerProvider.Shutdown() failed: %v", err)
		}
		if err := mp.Shutdown(context.Background()); err != nil {
			t.Errorf("MeterProvider.Shutdown() failed: %v", err)
		}
	})
	counter, err := mp.Meter("test").Int64Counter("c")
	if err != nil {
		t.Fatalf("Int64Counter() failed: %v", err)
	}
	counter.Add(t.Context(), 1)

	tracer := tp.Tracer("test")
	clock.set(0)
	reader.noteRequestStart()

	// Non-matching span past 1.5*period must not trigger a collect.
	clock.set(20)
	_, s1 := tracer.Start(t.Context(), "execute_tool my_tool")
	s1.End()
	select {
	case <-started:
		t.Fatal("non-matching span triggered a collect")
	case <-time.After(20 * time.Millisecond):
	}

	// Name prefix match triggers asynchronously (Start returns while export blocks).
	_, s2 := tracer.Start(t.Context(), "generate_content gemini-2.5-flash")
	s2.End()
	select {
	case <-started:
	case <-time.After(time.Second):
		t.Fatal("generate_content name prefix did not trigger collect")
	}
	unblock()
	reader.wg.Wait()

	// Attribute match with a different span name also triggers once overdue again.
	exp.exportFn = nil
	clock.set(40)
	_, s3 := tracer.Start(t.Context(), "custom_llm_call", trace.WithAttributes(semconv.GenAIOperationNameGenerateContent))
	s3.End()
	reader.wg.Wait()

	if want := []float64{20, 40}; !slices.Equal(exp.recordedTimes(), want) {
		t.Errorf("collects = %v, want %v", exp.recordedTimes(), want)
	}
}

func TestHTTPMiddleware(t *testing.T) {
	t.Run("drains after response writes and before middleware returns", func(t *testing.T) {
		clock := &fakeClock{}
		exportStarted := make(chan struct{})
		releaseExport := make(chan struct{})
		unblockExport := sync.OnceFunc(func() { close(releaseExport) })
		exp := &clockedExporter{
			clock: clock,
			exportFn: func(context.Context, *metricdata.ResourceMetrics) error {
				close(exportStarted)
				<-releaseExport
				return nil
			},
		}
		reader := newMetricReader(
			t.Context(),
			exp,
			5*time.Second,
			withFloor(5*time.Second),
			withClock(clock.now),
		)
		mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
		t.Cleanup(func() {
			unblockExport()
			if err := mp.Shutdown(context.Background()); err != nil {
				t.Errorf("Shutdown() failed: %v", err)
			}
		})
		counter, err := mp.Meter("test").Int64Counter("c")
		if err != nil {
			t.Fatalf("Int64Counter() failed: %v", err)
		}

		bodyWritten := make(chan struct{})
		handler := reader.HTTPMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if _, ok := w.(http.Flusher); !ok {
				t.Error("middleware wrapped ResponseWriter and hid http.Flusher")
			}
			counter.Add(r.Context(), 1)
			_, _ = w.Write([]byte("stream-body"))
			clock.set(6)
			close(bodyWritten)
		}))

		rec := httptest.NewRecorder()
		done := make(chan struct{})
		go func() {
			defer close(done)
			handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/stream", nil))
		}()

		<-bodyWritten
		<-exportStarted
		// Middleware must still be waiting on the drain collect before returning.
		select {
		case <-done:
			t.Fatal("middleware returned before drain export completed")
		case <-time.After(20 * time.Millisecond):
		}

		unblockExport()
		<-done
		if rec.Body.String() != "stream-body" {
			t.Errorf("body = %q, want %q", rec.Body.String(), "stream-body")
		}
		if got := exp.exportCount(); got != 1 {
			t.Errorf("exports = %d, want 1", got)
		}
	})

	t.Run("overlapping request start fires async guidepost collect without blocking handler", func(t *testing.T) {
		clock := &fakeClock{}
		exportStarted := make(chan struct{})
		releaseExport := make(chan struct{})
		unblockExport := sync.OnceFunc(func() { close(releaseExport) })
		releaseR1 := make(chan struct{})
		unblockR1 := sync.OnceFunc(func() { close(releaseR1) })
		var exports atomic.Int32
		exp := &clockedExporter{
			clock: clock,
			exportFn: func(context.Context, *metricdata.ResourceMetrics) error {
				if exports.Add(1) == 1 {
					close(exportStarted)
					<-releaseExport
				}
				return nil
			},
		}
		reader := newMetricReader(
			t.Context(),
			exp,
			3*time.Second,
			withPeriod(10*time.Second),
			withFloor(3*time.Second),
			withClock(clock.now),
		)
		mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
		t.Cleanup(func() {
			unblockExport()
			unblockR1()
			if err := mp.Shutdown(context.Background()); err != nil {
				t.Errorf("Shutdown() failed: %v", err)
			}
		})
		counter, err := mp.Meter("test").Int64Counter("c")
		if err != nil {
			t.Fatalf("Int64Counter() failed: %v", err)
		}
		counter.Add(t.Context(), 1)

		// Request 1 stays open across the guidepost at t=10.
		r1Entered := make(chan struct{})
		r2Entered := make(chan struct{})
		handler := reader.HTTPMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Path == "/r1" {
				close(r1Entered)
				<-releaseR1
			} else {
				close(r2Entered)
			}
			w.WriteHeader(http.StatusOK)
		}))

		r1Done := make(chan struct{})
		go func() {
			defer close(r1Done)
			handler.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/r1", nil))
		}()
		<-r1Entered

		// Request 2 arrives past the guidepost while r1 is in flight: start
		// collect fires asynchronously so r2's handler runs while Export blocks.
		clock.set(11)
		r2Done := make(chan struct{})
		go func() {
			defer close(r2Done)
			handler.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/r2", nil))
		}()

		select {
		case <-r2Entered:
		case <-time.After(time.Second):
			t.Fatal("overlapping request handler blocked on start collect")
		}
		<-exportStarted
		<-r2Done

		unblockExport()
		reader.wg.Wait()
		clock.set(15)
		unblockR1()
		<-r1Done

		if want := []float64{11, 15}; !slices.Equal(exp.recordedTimes(), want) {
			t.Errorf("collects = %v, want %v", exp.recordedTimes(), want)
		}
	})

	t.Run("flushes buffered body to client before awaiting drain export", func(t *testing.T) {
		clock := &fakeClock{}
		exportStarted := make(chan struct{})
		releaseExport := make(chan struct{})
		unblockExport := sync.OnceFunc(func() { close(releaseExport) })
		exp := &clockedExporter{
			clock: clock,
			exportFn: func(context.Context, *metricdata.ResourceMetrics) error {
				close(exportStarted)
				<-releaseExport
				return nil
			},
		}
		reader := newMetricReader(
			t.Context(),
			exp,
			5*time.Second,
			withFloor(5*time.Second),
			withClock(clock.now),
		)
		mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
		t.Cleanup(func() {
			unblockExport()
			if err := mp.Shutdown(context.Background()); err != nil {
				t.Errorf("Shutdown() failed: %v", err)
			}
		})
		counter, err := mp.Meter("test").Int64Counter("c")
		if err != nil {
			t.Fatalf("Int64Counter() failed: %v", err)
		}

		// Plain Write without explicit Flush (typical JSON handler).
		const payload = `{"status":"ok"}`
		srv := httptest.NewServer(reader.HTTPMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			counter.Add(r.Context(), 1)
			clock.set(6)
			_, _ = w.Write([]byte(payload))
		})))
		t.Cleanup(func() {
			unblockExport()
			srv.Close()
		})

		client := *srv.Client()
		client.Timeout = 2 * time.Second
		resp, err := client.Get(srv.URL)
		if err != nil {
			t.Fatalf("GET failed: %v", err)
		}
		defer func() { _ = resp.Body.Close() }()

		<-exportStarted
		// Client must receive the full buffered payload while export is still blocked.
		gotBody := make([]byte, len(payload))
		readDone := make(chan error, 1)
		go func() {
			_, err := io.ReadFull(resp.Body, gotBody)
			readDone <- err
		}()
		select {
		case err := <-readDone:
			if err != nil {
				t.Fatalf("ReadFull() failed while export blocked: %v", err)
			}
		case <-time.After(time.Second):
			t.Fatal("client did not receive buffered response body before drain export finished")
		}
		if string(gotBody) != payload {
			t.Errorf("body = %q, want %q", string(gotBody), payload)
		}

		// Response EOF is held until the drain export completes (keeping CPU allocated).
		eofDone := make(chan error, 1)
		go func() {
			_, err := io.ReadAll(resp.Body)
			eofDone <- err
		}()
		select {
		case err := <-eofDone:
			t.Fatalf("response closed before drain export finished (err=%v)", err)
		case <-time.After(20 * time.Millisecond):
		}

		unblockExport()
		if err := <-eofDone; err != nil {
			t.Errorf("ReadAll(EOF) failed: %v", err)
		}
		if got := exp.exportCount(); got != 1 {
			t.Errorf("exports = %d, want 1", got)
		}
	})

	t.Run("hijacked connection skips flush and still drains without panicking", func(t *testing.T) {
		clock := &fakeClock{}
		exp := &clockedExporter{clock: clock}
		reader := newMetricReader(
			t.Context(),
			exp,
			5*time.Second,
			withFloor(5*time.Second),
			withClock(clock.now),
		)
		mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
		t.Cleanup(func() {
			if err := mp.Shutdown(context.Background()); err != nil {
				t.Errorf("Shutdown() failed: %v", err)
			}
		})
		counter, err := mp.Meter("test").Int64Counter("c")
		if err != nil {
			t.Fatalf("Int64Counter() failed: %v", err)
		}

		var errLogMu sync.Mutex
		var errLog bytes.Buffer
		served := make(chan struct{})
		mw := reader.HTTPMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			counter.Add(r.Context(), 1)
			clock.set(6)
			h, ok := w.(http.Hijacker)
			if !ok {
				t.Error("wrapped ResponseWriter does not implement http.Hijacker")
				return
			}
			conn, rw, err := h.Hijack()
			if err != nil {
				t.Errorf("Hijack() failed: %v", err)
				return
			}
			defer func() { _ = conn.Close() }()
			_, _ = rw.WriteString("HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
			_ = rw.Flush()
		}))
		srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			defer close(served)
			mw.ServeHTTP(w, r)
		}))
		srv.Config.ErrorLog = log.New(&lockedWriter{mu: &errLogMu, w: &errLog}, "", 0)
		srv.Start()
		t.Cleanup(srv.Close)

		resp, err := srv.Client().Get(srv.URL)
		if err != nil {
			t.Fatalf("GET failed: %v", err)
		}
		body, err := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		if err != nil || string(body) != "ok" {
			t.Fatalf("body=%q err=%v, want %q nil", string(body), err, "ok")
		}
		// httptest.Server stops tracking hijacked connections on StateHijacked,
		// so wait explicitly for ServeHTTP (including the deferred drain).
		<-served
		srv.Close()
		errLogMu.Lock()
		logged := errLog.String()
		errLogMu.Unlock()
		if logged != "" {
			t.Errorf("unexpected server error log on hijacked connection: %s", logged)
		}
		if got := exp.exportCount(); got != 1 {
			t.Errorf("exports = %d after hijacked request drain, want 1", got)
		}
	})

	t.Run("handler panic still balances in_flight and drains", func(t *testing.T) {
		clock := &fakeClock{}
		exp := &clockedExporter{clock: clock}
		reader := newMetricReader(
			t.Context(),
			exp,
			5*time.Second,
			withFloor(5*time.Second),
			withClock(clock.now),
		)
		mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
		t.Cleanup(func() {
			if err := mp.Shutdown(context.Background()); err != nil {
				t.Errorf("Shutdown() failed: %v", err)
			}
		})
		counter, err := mp.Meter("test").Int64Counter("c")
		if err != nil {
			t.Fatalf("Int64Counter() failed: %v", err)
		}
		counter.Add(t.Context(), 1)

		handler := reader.HTTPMiddleware(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
			clock.set(6)
			panic("handler boom")
		}))

		rec := httptest.NewRecorder()
		var panicked any
		func() {
			defer func() { panicked = recover() }()
			handler.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/", nil))
		}()
		if panicked != "handler boom" {
			t.Fatalf("panic = %v, want %q", panicked, "handler boom")
		}
		if rec.Flushed {
			t.Errorf("rec.Flushed = true after panic, want false")
		}
		reader.mu.Lock()
		inFlight := reader.inFlight
		reader.mu.Unlock()
		if inFlight != 0 {
			t.Errorf("inFlight = %d after panic, want 0", inFlight)
		}
		if got := exp.exportCount(); got != 1 {
			t.Errorf("exports = %d after panic drain, want 1", got)
		}
	})

	t.Run("forwards ResponseController Unwrap, Flush, and FlushError", func(t *testing.T) {
		exp := &clockedExporter{}
		reader := newMetricReader(t.Context(), exp, time.Second, withFloor(time.Second))
		mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
		t.Cleanup(func() {
			if err := mp.Shutdown(context.Background()); err != nil {
				t.Errorf("Shutdown() failed: %v", err)
			}
		})

		wantDeadline := time.Date(2030, 1, 2, 3, 4, 5, 0, time.UTC)
		wantDeadlineErr := errors.New("deadline sentinel")
		wantFlushErr := errors.New("flush sentinel")
		rw := &recordingResponseWriter{
			ResponseRecorder: httptest.NewRecorder(),
			deadlineErr:      wantDeadlineErr,
			flushErr:         wantFlushErr,
		}

		handler := reader.HTTPMiddleware(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			rc := http.NewResponseController(w)
			if err := rc.SetWriteDeadline(wantDeadline); !errors.Is(err, wantDeadlineErr) {
				t.Errorf("SetWriteDeadline() = %v, want %v", err, wantDeadlineErr)
			}
			if !rw.deadline.Equal(wantDeadline) {
				t.Errorf("SetWriteDeadline received %v, want %v", rw.deadline, wantDeadline)
			}
			flusher, ok := w.(http.Flusher)
			if !ok {
				t.Fatal("wrapped ResponseWriter does not implement http.Flusher")
			}
			flusher.Flush()
			if rw.flushCalls != 1 {
				t.Errorf("Flush() calls = %d, want 1", rw.flushCalls)
			}
			if err := rc.Flush(); !errors.Is(err, wantFlushErr) {
				t.Errorf("ResponseController.Flush() = %v, want %v", err, wantFlushErr)
			}
			if rw.flushErrCalls != 1 {
				t.Errorf("FlushError() calls = %d, want 1", rw.flushErrCalls)
			}
			// Clear sentinel errors before the middleware's own drain runs.
			rw.deadlineErr = nil
			rw.flushErr = nil
		}))

		handler.ServeHTTP(rw, httptest.NewRequest(http.MethodGet, "/", nil))

		// The drain path flushes the response and disarms the write deadline.
		if !rw.deadline.IsZero() {
			t.Errorf("post-drain SetWriteDeadline = %v, want zero time", rw.deadline)
		}
		if rw.flushErrCalls != 2 {
			t.Errorf("total FlushError() calls = %d, want 2 (handler + drain)", rw.flushErrCalls)
		}
	})

	t.Run("drain disarms write deadline only when Flush succeeds or is unsupported", func(t *testing.T) {
		for _, tc := range []struct {
			name              string
			flushErr          error
			wantDeadlineCalls int
		}{
			{name: "flush succeeds", flushErr: nil, wantDeadlineCalls: 1},
			{name: "flush unsupported", flushErr: http.ErrNotSupported, wantDeadlineCalls: 1},
			{name: "flush fails", flushErr: os.ErrDeadlineExceeded, wantDeadlineCalls: 0},
		} {
			t.Run(tc.name, func(t *testing.T) {
				exp := &clockedExporter{}
				reader := newMetricReader(t.Context(), exp, time.Second, withFloor(time.Second))
				mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
				t.Cleanup(func() {
					if err := mp.Shutdown(context.Background()); err != nil {
						t.Errorf("Shutdown() failed: %v", err)
					}
				})

				initialDeadline := time.Date(2030, 1, 2, 3, 4, 5, 0, time.UTC)
				rw := &recordingResponseWriter{
					ResponseRecorder: httptest.NewRecorder(),
					deadline:         initialDeadline,
					flushErr:         tc.flushErr,
				}
				handler := reader.HTTPMiddleware(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
					_, _ = w.Write([]byte("ok"))
				}))
				handler.ServeHTTP(rw, httptest.NewRequest(http.MethodGet, "/", nil))

				if rw.deadlineCalls != tc.wantDeadlineCalls {
					t.Fatalf("SetWriteDeadline calls = %d, want %d", rw.deadlineCalls, tc.wantDeadlineCalls)
				}
				if tc.wantDeadlineCalls > 0 && !rw.deadline.IsZero() {
					t.Errorf("SetWriteDeadline = %v, want zero time", rw.deadline)
				}
				if tc.wantDeadlineCalls == 0 && !rw.deadline.Equal(initialDeadline) {
					t.Errorf("SetWriteDeadline changed to %v, want unchanged %v", rw.deadline, initialDeadline)
				}
			})
		}
	})

	t.Run("slow or failing export past WriteTimeout does not truncate HTTP/1.1 response", func(t *testing.T) {
		for _, tc := range []struct {
			name      string
			exportErr error
		}{
			{name: "slow export succeeds"},
			{name: "slow export fails", exportErr: errors.New("backend 503")},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var handledErrs atomic.Int32
				prevHandler := otel.GetErrorHandler()
				otel.SetErrorHandler(otel.ErrorHandlerFunc(func(error) {
					handledErrs.Add(1)
				}))
				t.Cleanup(func() { otel.SetErrorHandler(prevHandler) })

				var exportAttempts atomic.Int32
				exp := &clockedExporter{
					exportFn: func(ctx context.Context, _ *metricdata.ResourceMetrics) error {
						exportAttempts.Add(1)
						select {
						case <-time.After(400 * time.Millisecond):
						case <-ctx.Done():
							return ctx.Err()
						}
						return tc.exportErr
					},
				}
				reader := newMetricReader(t.Context(), exp, time.Second, withFloor(time.Second))
				mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
				t.Cleanup(func() {
					if err := mp.Shutdown(context.Background()); err != nil {
						t.Errorf("Shutdown() failed: %v", err)
					}
				})
				counter, err := mp.Meter("test").Int64Counter("c")
				if err != nil {
					t.Fatalf("Int64Counter() failed: %v", err)
				}

				const wantBody = `{"status":"ok"}`
				srv := httptest.NewUnstartedServer(reader.HTTPMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					counter.Add(r.Context(), 1)
					_, _ = w.Write([]byte(wantBody))
				})))
				srv.Config.WriteTimeout = 250 * time.Millisecond
				srv.Start()
				t.Cleanup(srv.Close)

				resp, err := srv.Client().Get(srv.URL)
				if err != nil {
					t.Fatalf("GET failed: %v", err)
				}
				defer func() { _ = resp.Body.Close() }()

				body, err := io.ReadAll(resp.Body)
				if err != nil {
					t.Fatalf("io.ReadAll failed: %v", err)
				}
				if string(body) != wantBody {
					t.Errorf("body = %q, want %q", body, wantBody)
				}
				if got := exportAttempts.Load(); got != 1 {
					t.Errorf("export attempts = %d, want 1", got)
				}
				if tc.exportErr != nil && handledErrs.Load() != 1 {
					t.Errorf("otel.Handle calls = %d, want 1", handledErrs.Load())
				}
			})
		}
	})

	t.Run("slow export past WriteTimeout does not truncate HTTP/2 response", func(t *testing.T) {
		exp := &clockedExporter{
			exportFn: func(ctx context.Context, _ *metricdata.ResourceMetrics) error {
				select {
				case <-time.After(400 * time.Millisecond):
				case <-ctx.Done():
					return ctx.Err()
				}
				return nil
			},
		}
		reader := newMetricReader(t.Context(), exp, time.Second, withFloor(time.Second))
		mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
		t.Cleanup(func() {
			if err := mp.Shutdown(context.Background()); err != nil {
				t.Errorf("Shutdown() failed: %v", err)
			}
		})
		counter, err := mp.Meter("test").Int64Counter("c")
		if err != nil {
			t.Fatalf("Int64Counter() failed: %v", err)
		}

		const wantBody = `{"status":"ok"}`
		srv := httptest.NewUnstartedServer(reader.HTTPMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			counter.Add(r.Context(), 1)
			_, _ = w.Write([]byte(wantBody))
		})))
		srv.EnableHTTP2 = true
		srv.Config.WriteTimeout = 250 * time.Millisecond
		srv.StartTLS()
		t.Cleanup(srv.Close)

		resp, err := srv.Client().Get(srv.URL)
		if err != nil {
			t.Fatalf("GET failed: %v", err)
		}
		defer func() { _ = resp.Body.Close() }()

		if resp.ProtoMajor != 2 {
			t.Fatalf("ProtoMajor = %d, want 2", resp.ProtoMajor)
		}
		body, err := io.ReadAll(resp.Body)
		if err != nil {
			t.Fatalf("io.ReadAll failed: %v", err)
		}
		if string(body) != wantBody {
			t.Errorf("body = %q, want %q", body, wantBody)
		}
		if got := exp.exportCount(); got != 1 {
			t.Errorf("exports = %d, want 1", got)
		}
	})

	t.Run("handler exceeding WriteTimeout itself is not masked", func(t *testing.T) {
		exp := &clockedExporter{}
		reader := newMetricReader(t.Context(), exp, time.Second, withFloor(time.Second))
		mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
		t.Cleanup(func() {
			if err := mp.Shutdown(context.Background()); err != nil {
				t.Errorf("Shutdown() failed: %v", err)
			}
		})
		counter, err := mp.Meter("test").Int64Counter("c")
		if err != nil {
			t.Fatalf("Int64Counter() failed: %v", err)
		}

		srv := httptest.NewUnstartedServer(reader.HTTPMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			counter.Add(r.Context(), 1)
			// Exceed WriteTimeout before writing; small writes buffer until Flush.
			time.Sleep(200 * time.Millisecond)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		})))
		srv.Config.WriteTimeout = 80 * time.Millisecond
		srv.Start()
		t.Cleanup(srv.Close)

		resp, getErr := srv.Client().Get(srv.URL)
		if getErr == nil {
			defer func() { _ = resp.Body.Close() }()
			_, readErr := io.ReadAll(resp.Body)
			if readErr == nil {
				t.Fatal("client succeeded despite handler exceeding WriteTimeout, want error")
			}
		}
	})
}

type recordingResponseWriter struct {
	*httptest.ResponseRecorder
	deadline      time.Time
	deadlineCalls int
	deadlineErr   error
	flushCalls    int
	flushErrCalls int
	flushErr      error
}

func (w *recordingResponseWriter) SetWriteDeadline(d time.Time) error {
	w.deadlineCalls++
	w.deadline = d
	return w.deadlineErr
}

func (w *recordingResponseWriter) Flush() {
	w.flushCalls++
	w.ResponseRecorder.Flush()
}

func (w *recordingResponseWriter) FlushError() error {
	w.flushErrCalls++
	return w.flushErr
}

func TestMetricReaderConcurrentExportSerialization(t *testing.T) {
	exp := &clockedExporter{
		exportFn: func(context.Context, *metricdata.ResourceMetrics) error {
			time.Sleep(time.Millisecond)
			return nil
		},
	}
	reader := newMetricReader(
		t.Context(),
		exp,
		time.Millisecond,
		withPeriod(5*time.Millisecond),
		withFloor(time.Millisecond),
	)
	mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(reader.SpanProcessor()))
	t.Cleanup(func() {
		if err := tp.Shutdown(context.Background()); err != nil {
			t.Errorf("TracerProvider.Shutdown() failed: %v", err)
		}
		if err := mp.Shutdown(context.Background()); err != nil {
			t.Errorf("MeterProvider.Shutdown() failed: %v", err)
		}
	})
	counter, err := mp.Meter("test").Int64Counter("c")
	if err != nil {
		t.Fatalf("Int64Counter() failed: %v", err)
	}
	tracer := tp.Tracer("test")

	handler := reader.HTTPMiddleware(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, sp := tracer.Start(r.Context(), "generate_content model", trace.WithAttributes(attribute.String("k", "v")))
		counter.Add(r.Context(), 1)
		time.Sleep(3 * time.Millisecond)
		sp.End()
		w.WriteHeader(http.StatusOK)
	}))

	var wg sync.WaitGroup
	for range 12 {
		wg.Go(func() {
			for range 5 {
				handler.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest(http.MethodPost, "/", nil))
			}
		})
	}
	wg.Go(func() {
		for range 5 {
			_ = mp.ForceFlush(t.Context())
			time.Sleep(2 * time.Millisecond)
		}
	})
	wg.Wait()

	if got := exp.maxConc.Load(); got > 1 {
		t.Errorf("max concurrent Export() calls = %d, want <= 1", got)
	}
	if got := exp.exportCount(); got == 0 {
		t.Error("expected at least one metric export")
	}
}

func TestMetricReaderCollectingGuard(t *testing.T) {
	tests := []struct {
		name  string
		drive func(t *testing.T, r *MetricReader, clock *fakeClock) bool
	}{
		{
			name: "noteRequestStart skipped while collecting",
			drive: func(t *testing.T, r *MetricReader, clock *fakeClock) bool {
				clock.set(0)
				r.noteRequestStart()
				clock.set(11)
				if !r.noteRequestStart() { // arms collecting at guidepost
					t.Fatal("setup: expected first overlapping start past guidepost to arm")
				}
				clock.set(25)
				return r.noteRequestStart() // overlap && due && floorOK, but collecting==true
			},
		},
		{
			name: "noteRequestEnd skipped while collecting",
			drive: func(t *testing.T, r *MetricReader, clock *fakeClock) bool {
				clock.set(0)
				r.noteRequestStart()
				clock.set(11)
				if !r.noteRequestStart() { // arms collecting
					t.Fatal("setup: expected start to arm")
				}
				clock.set(12)
				r.noteRequestEnd()
				clock.set(15)
				return r.noteRequestEnd() // inFlight->0 && floorOK, but collecting==true
			},
		},
		{
			name: "noteGenerateContentStart skipped while collecting",
			drive: func(t *testing.T, r *MetricReader, clock *fakeClock) bool {
				clock.set(0)
				r.noteRequestStart()
				clock.set(20)
				if !r.noteGenerateContentStart() { // arms collecting
					t.Fatal("setup: expected first overdue generate_content to arm")
				}
				clock.set(40)
				return r.noteGenerateContentStart() // overdue && floorOK, but collecting==true
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			clock := &fakeClock{}
			exp := &clockedExporter{clock: clock}
			reader := newMetricReader(
				t.Context(),
				exp,
				3*time.Second,
				withPeriod(10*time.Second),
				withFloor(3*time.Second),
				withClock(clock.now),
			)
			mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
			t.Cleanup(func() {
				if err := mp.Shutdown(context.Background()); err != nil {
					t.Errorf("Shutdown() failed: %v", err)
				}
			})
			counter, err := mp.Meter("test").Int64Counter("c")
			if err != nil {
				t.Fatalf("Int64Counter() failed: %v", err)
			}
			counter.Add(t.Context(), 1)

			if tc.drive(t, reader, clock) {
				t.Error("hook returned true while collecting was already true")
			}

			// Running collectNow clears collecting so a subsequent eligible drain arms.
			reader.collectNow()
			clock.set(100)
			reader.mu.Lock()
			reader.inFlight = 1
			reader.mu.Unlock()
			if !reader.noteRequestEnd() {
				t.Error("noteRequestEnd() = false after collectNow cleared collecting, want true")
			}
		})
	}
}

func TestMetricReaderGenerateContentRespectsFloor(t *testing.T) {
	// Misconfigured small period (2s -> 1.5x = 3s) below floor (5s): overdue15
	// triggers at t=6.5 (3.5s after busy start), but floorOK must still block it
	// because only 3.5s (< 5s floor) elapsed since the collect at t=3.
	h := newReaderHarness(t, 2*time.Second, 5*time.Second)
	defer h.close(t)

	h.at(0).start("r1")
	h.at(3).end("r1")           // drain collect at 3.
	h.at(3).start("r2")         // fresh busy period at 3.
	h.at(6.5).generateContent() // overdue (3.5 >= 3), but 3.5 < 5s floor -> skipped.
	h.at(9).end("r2")           // drain collect at 9 (6s >= 5s floor).

	if want := []float64{3, 9}; !slices.Equal(h.collects(), want) {
		t.Errorf("collects = %v, want %v", h.collects(), want)
	}
}

func TestMetricReaderSerializesForceFlushWithAsyncCollect(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	unblock := sync.OnceFunc(func() { close(release) })
	var call atomic.Int32
	exp := &clockedExporter{
		exportFn: func(context.Context, *metricdata.ResourceMetrics) error {
			if call.Add(1) == 1 {
				close(started)
				<-release
			}
			return nil
		},
	}
	reader := NewMetricReader(t.Context(), exp, 0)
	mp := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
	t.Cleanup(func() {
		unblock()
		if err := mp.Shutdown(context.Background()); err != nil {
			t.Errorf("Shutdown() failed: %v", err)
		}
	})
	counter, err := mp.Meter("test").Int64Counter("c")
	if err != nil {
		t.Fatalf("Int64Counter() failed: %v", err)
	}
	counter.Add(t.Context(), 1)

	reader.noteRequestStart()
	if !reader.noteRequestEnd() {
		t.Fatal("noteRequestEnd() = false, want true")
	}
	asyncDone := reader.submitCollect()
	<-started

	// ForceFlush must wait for the in-flight Export rather than running concurrently.
	flushDone := make(chan error, 1)
	go func() { flushDone <- mp.ForceFlush(t.Context()) }()

	select {
	case err := <-flushDone:
		t.Fatalf("ForceFlush returned while async Export was still blocked (err=%v)", err)
	case <-time.After(20 * time.Millisecond):
	}
	if got := exp.maxConc.Load(); got != 1 {
		t.Errorf("max concurrent Export() calls while blocked = %d, want 1", got)
	}

	unblock()
	<-asyncDone
	if err := <-flushDone; err != nil {
		t.Errorf("ForceFlush() = %v, want nil", err)
	}
	if got := exp.maxConc.Load(); got != 1 {
		t.Errorf("max concurrent Export() calls = %d, want 1", got)
	}
	if got := exp.exportCount(); got != 2 {
		t.Errorf("exports = %d, want 2", got)
	}
}
