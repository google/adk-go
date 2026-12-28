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

// Package logtest captures the records ADK writes through log/slog, so a test
// can assert on their level, message and attributes.
//
// It has its own package, apart from internal/testutil, because that package
// imports the runner, and tests of the packages the runner imports could not
// use it without an import cycle.
package logtest

import (
	"context"
	"log/slog"
	"slices"
	"sync"
)

// Record is one captured record.
type Record struct {
	Level   slog.Level
	Message string
	// PC is the program counter the record was written with.
	PC uintptr
	// Attrs holds the logger's attributes, then the record's own, in order,
	// keeping duplicates so a test can catch a key that was added twice.
	Attrs []slog.Attr
}

// Values returns the record's attributes as a map of resolved values. A key
// that appears more than once maps to its last value; use [Record.Count] to
// check for duplicates.
func (r Record) Values() map[string]any {
	m := make(map[string]any, len(r.Attrs))
	for _, a := range r.Attrs {
		m[a.Key] = a.Value.Resolve().Any()
	}
	return m
}

// Count returns how many of the record's attributes have key.
func (r Record) Count(key string) int {
	n := 0
	for _, a := range r.Attrs {
		if a.Key == key {
			n++
		}
	}
	return n
}

// Recorder holds the records written to the logger [New] returned. It is safe
// for concurrent use.
type Recorder struct {
	mu      sync.Mutex
	records []Record
	level   slog.Leveler
}

// New returns a logger that captures every record at level or above, and the
// recorder that holds them. A nil level captures every record.
func New(level slog.Leveler) (*slog.Logger, *Recorder) {
	if level == nil {
		level = slog.Level(-1 << 10)
	}
	rec := &Recorder{level: level}
	return slog.New(&handler{rec: rec}), rec
}

// Records returns a copy of the records captured so far.
func (r *Recorder) Records() []Record {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.records)
}

// Messages returns the message of each record captured so far.
func (r *Recorder) Messages() []string {
	var msgs []string
	for _, rec := range r.Records() {
		msgs = append(msgs, rec.Message)
	}
	return msgs
}

type handler struct {
	rec    *Recorder
	attrs  []slog.Attr
	prefix string
}

func (h *handler) Enabled(_ context.Context, level slog.Level) bool {
	return level >= h.rec.level.Level()
}

func (h *handler) Handle(_ context.Context, r slog.Record) error {
	attrs := slices.Clone(h.attrs)
	r.Attrs(func(a slog.Attr) bool {
		attrs = append(attrs, h.qualify(a))
		return true
	})
	h.rec.mu.Lock()
	defer h.rec.mu.Unlock()
	h.rec.records = append(h.rec.records, Record{Level: r.Level, Message: r.Message, PC: r.PC, Attrs: attrs})
	return nil
}

func (h *handler) WithAttrs(attrs []slog.Attr) slog.Handler {
	next := &handler{rec: h.rec, attrs: slices.Clone(h.attrs), prefix: h.prefix}
	for _, a := range attrs {
		next.attrs = append(next.attrs, h.qualify(a))
	}
	return next
}

// WithGroup qualifies later keys with name, as a dotted prefix.
func (h *handler) WithGroup(name string) slog.Handler {
	if name == "" {
		return h
	}
	return &handler{rec: h.rec, attrs: h.attrs, prefix: h.prefix + name + "."}
}

func (h *handler) qualify(a slog.Attr) slog.Attr {
	a.Key = h.prefix + a.Key
	return a
}
