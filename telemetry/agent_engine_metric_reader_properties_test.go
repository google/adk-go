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

package telemetry

import (
	"cmp"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
	"time"

	"pgregory.net/rapid"
)

// Property-based tests for requestDrivenMetricReader (I1, I2 & I4), ported from
// ADK Python's test_agent_engine_metric_exporter_properties.py.
//
//	I1 -- export only while serving: every collect lands inside some
//	      [request_start, request_end] window.
//	I2 -- never collect more often than the floor: consecutive collects are
//	      >= propFloor apart.
//	I4 -- no lost points on drain: every request end is flushed by a collect at
//	      or before in-flight returns to zero (the end of its busy period).
const (
	propPeriod         = 60.0 // guidepost grid (OTel default export interval).
	propFloor          = 3.0  // hard floor on collect spacing (I2).
	propLenMargin      = 0.01 // margin above floor to absorb float rounding at the I4 boundary.
	propMinLen         = propFloor + propLenMargin
	propMaxLen         = 10_000.0
	propMaxRequests    = 1000
	propMaxConcurrency = 10.0
	propMaxGenerations = 10.0
)

type simEventOrder int

const (
	orderStart simEventOrder = 0
	orderGen   simEventOrder = 1
	orderEnd   simEventOrder = 2
)

type workloadParams struct {
	nRequests       int
	arrivalVariance float64
	meanLength      float64
	lengthVariance  float64
	meanConcurrency float64
	meanGenerations float64
	seed            uint64
}

type simRequest struct {
	rid   string
	start float64
	end   float64
	gens  []float64
}

type simEvent struct {
	t     float64
	order simEventOrder
	rid   string
}

type simCollect struct {
	t     float64
	order simEventOrder
}

type simViolation struct {
	invariant string
	t         float64
	message   string
}

type simResult struct {
	reqs     []simRequest
	windows  []requestWindow
	collects []simCollect
}

func drawWorkloadParams(t *rapid.T) workloadParams {
	return workloadParams{
		nRequests:       rapid.IntRange(0, propMaxRequests).Draw(t, "n_requests"),
		arrivalVariance: rapid.Float64Range(0, 100).Draw(t, "arrival_variance"),
		meanLength:      rapid.Float64Range(propMinLen, propMaxLen).Draw(t, "mean_length"),
		lengthVariance:  rapid.Float64Range(0, 1_000_000).Draw(t, "length_variance"),
		meanConcurrency: rapid.Float64Range(0, propMaxConcurrency).Draw(t, "mean_concurrency"),
		meanGenerations: rapid.Float64Range(math.SmallestNonzeroFloat64, propMaxGenerations).Draw(t, "mean_generations"),
		seed:            rapid.Uint64Range(0, math.MaxUint32).Draw(t, "seed"),
	}
}

func buildRequests(p workloadParams) []simRequest {
	rng := rand.New(rand.NewPCG(p.seed, 0))
	// Little's law: concurrency = arrival_rate * service_time.
	baseGap := p.meanLength / max(p.meanConcurrency, 1e-3)
	arrivalSD := math.Sqrt(p.arrivalVariance)
	lengthSD := math.Sqrt(p.lengthVariance)

	reqs := make([]simRequest, 0, p.nRequests)
	t := 0.0
	for i := range p.nRequests {
		t += max(0.0, baseGap+rng.NormFloat64()*arrivalSD)
		length := min(propMaxLen, max(propMinLen, p.meanLength+rng.NormFloat64()*lengthSD))
		nGen := max(0, int(math.Round(p.meanGenerations+rng.NormFloat64()*math.Sqrt(p.meanGenerations))))
		// Place generations >= floor + margin before request end (I4 precondition).
		genSpan := max(0.0, length-(propFloor+propLenMargin))
		gens := make([]float64, nGen)
		for k := range nGen {
			gens[k] = t + (float64(k)+0.5)/float64(nGen)*genSpan
		}
		reqs = append(reqs, simRequest{
			rid:   fmt.Sprintf("r%d", i),
			start: t,
			end:   t + length,
			gens:  gens,
		})
	}
	return reqs
}

func simulateWorkload(t *rapid.T, p workloadParams) simResult {
	reqs := buildRequests(p)

	events := make([]simEvent, 0, len(reqs)*3)
	for _, r := range reqs {
		events = append(events, simEvent{t: r.start, order: orderStart, rid: r.rid})
		for _, g := range r.gens {
			events = append(events, simEvent{t: g, order: orderGen, rid: r.rid})
		}
		events = append(events, simEvent{t: r.end, order: orderEnd, rid: r.rid})
	}
	slices.SortFunc(events, func(a, b simEvent) int {
		if c := cmp.Compare(a.t, b.t); c != 0 {
			return c
		}
		return cmp.Compare(a.order, b.order)
	})

	h := newRequestDrivenHarness(t, time.Duration(propPeriod)*time.Second, time.Duration(propFloor)*time.Second)
	defer h.close(t)

	var collects []simCollect
	for _, e := range events {
		h.at(e.t)
		before := h.exporter.exportCount()
		switch e.order {
		case orderStart:
			h.start(e.rid)
		case orderGen:
			h.generateContent()
		case orderEnd:
			h.end(e.rid)
		}
		if h.exporter.exportCount() > before {
			collects = append(collects, simCollect{t: e.t, order: e.order})
		}
	}
	return simResult{reqs: reqs, windows: h.windows, collects: collects}
}

// busyPeriods merges overlapping or touching request windows into maximal
// in-flight intervals (touching counts because start runs before end at equal t).
func busyPeriods(windows []requestWindow) []requestWindow {
	if len(windows) == 0 {
		return nil
	}
	ordered := slices.Clone(windows)
	slices.SortFunc(ordered, func(a, b requestWindow) int {
		return cmp.Compare(a.start, b.start)
	})
	merged := []requestWindow{ordered[0]}
	for _, w := range ordered[1:] {
		last := &merged[len(merged)-1]
		if w.start <= last.end {
			last.end = max(last.end, w.end)
		} else {
			merged = append(merged, w)
		}
	}
	return merged
}

func checkWorkloadViolations(sim simResult) []simViolation {
	var out []simViolation

	// I2: consecutive collects are >= floor apart.
	for i := 1; i < len(sim.collects); i++ {
		a, b := sim.collects[i-1].t, sim.collects[i].t
		if b-a < propFloor-1e-9 {
			out = append(out, simViolation{
				invariant: "I2",
				t:         b,
				message:   fmt.Sprintf("collects %.3fs apart (< floor %.1fs)", b-a, propFloor),
			})
		}
	}

	// I1: each collect lands inside some [start, end] request window.
	for _, c := range sim.collects {
		inWindow := slices.ContainsFunc(sim.windows, func(w requestWindow) bool {
			return w.start <= c.t && c.t <= w.end
		})
		if !inWindow {
			out = append(out, simViolation{
				invariant: "I1",
				t:         c.t,
				message:   fmt.Sprintf("collect at t=%.1fs with no request in flight", c.t),
			})
		}
	}

	// I4: every request end is flushed before in-flight returns to zero.
	busy := busyPeriods(sim.windows)
	for _, r := range sim.reqs {
		idx := slices.IndexFunc(busy, func(w requestWindow) bool {
			return w.start <= r.end && r.end <= w.end
		})
		if idx < 0 {
			out = append(out, simViolation{
				invariant: "I4",
				t:         r.end,
				message:   fmt.Sprintf("%s ended at %.1fs outside any busy period", r.rid, r.end),
			})
			continue
		}
		period := busy[idx]
		flushed := slices.ContainsFunc(sim.collects, func(c simCollect) bool {
			return r.end <= c.t && c.t <= period.end
		})
		if !flushed {
			out = append(out, simViolation{
				invariant: "I4",
				t:         r.end,
				message:   fmt.Sprintf("%s ended at %.1fs with no collect before in-flight hit 0 at %.1fs", r.rid, r.end, period.end),
			})
		}
	}
	return out
}

func renderTimeline(sim simResult, focusT float64, msg string, width int) string {
	w0 := max(0.0, focusT-float64(width)/2)
	col := func(x float64) int { return int(math.Round(x - w0)) }

	const labelW = 7
	pad := strings.Repeat(" ", labelW+1)
	lines := []string{
		fmt.Sprintf("VIOLATION [%s]", msg),
		fmt.Sprintf("window [%.0fs .. %.0fs]  1 col = 1s", w0, w0+float64(width)),
	}

	ticks := make([]byte, width)
	labels := make([]byte, width)
	for i := range width {
		ticks[i] = ' '
		labels[i] = ' '
	}
	for c := 0; c <= width; c += 10 {
		if c < width {
			ticks[c] = '|'
		}
		stamp := fmt.Sprintf("%.0f", w0+float64(c))
		for j := range len(stamp) {
			if c+j < width {
				labels[c+j] = stamp[j]
			}
		}
	}
	lines = append(lines, pad+string(ticks), pad+string(labels))

	var shown []simRequest
	for _, r := range sim.reqs {
		if r.end >= w0 && r.start <= w0+float64(width) {
			shown = append(shown, r)
		}
	}
	slices.SortFunc(shown, func(a, b simRequest) int { return cmp.Compare(a.start, b.start) })
	clipped := len(shown) - 30
	if len(shown) > 30 {
		shown = shown[:30]
	}
	for _, r := range shown {
		row := make([]byte, width)
		for i := range row {
			row[i] = ' '
		}
		a, b := col(r.start), col(r.end)
		for c := max(a, 0); c <= min(b, width-1); c++ {
			row[c] = '='
		}
		if 0 <= a && a < width {
			row[a] = '['
		}
		if 0 <= b && b < width {
			row[b] = ']'
		}
		for _, g := range r.gens {
			gc := col(g)
			if 0 <= gc && gc < width && (row[gc] == '=' || row[gc] == '[' || row[gc] == ']') {
				row[gc] = 'o'
			}
		}
		lines = append(lines, fmt.Sprintf("%*s|%s", labelW, r.rid, string(row)))
	}
	if clipped > 0 {
		lines = append(lines, fmt.Sprintf("%*s|(+%d more requests in window)", labelW, "...", clipped))
	}

	crow := make([]byte, width)
	for i := range crow {
		crow[i] = '.'
	}
	for _, c := range sim.collects {
		if ci := col(c.t); 0 <= ci && ci < width {
			crow[ci] = 'C'
		}
	}
	if fc := col(focusT); 0 <= fc && fc < width {
		crow[fc] = 'X'
	}
	lines = append(lines,
		fmt.Sprintf("%*s|%s", labelW, "collect", string(crow)),
		pad+"legend: [====] request  o generation  C collect  X violating export",
	)
	return strings.Join(lines, "\n")
}

// TestRequestDrivenMetricReaderHardInvariants checks I1, I2, and I4 over
// synthetic workloads (pass -rapid.checks=300 to match adk-python's count).
func TestRequestDrivenMetricReaderHardInvariants(t *testing.T) {
	rapid.Check(t, func(rt *rapid.T) {
		p := drawWorkloadParams(rt)
		sim := simulateWorkload(rt, p)
		violations := checkWorkloadViolations(sim)
		if len(violations) > 0 {
			first := violations[0]
			var summary []string
			for _, v := range violations {
				summary = append(summary, fmt.Sprintf("%s: %s", v.invariant, v.message))
			}
			rt.Fatalf("params: %+v\n%s\n%s",
				p,
				renderTimeline(sim, first.t, fmt.Sprintf("%s: %s", first.invariant, first.message), 100),
				strings.Join(summary, "; "),
			)
		}
	})
}
