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

// Package adklogtest records the diagnostics ADK writes, for tests that assert
// on them.
package adklogtest

import (
	"context"
	"log/slog"
	"sync"
)

// Record is one diagnostic, with its attributes resolved to Go values.
type Record struct {
	Level   slog.Level
	Message string
	Attrs   map[string]any
}

// Recorder collects every record written through the logger [New] returns. It
// is safe for concurrent use.
type Recorder struct {
	mu      sync.Mutex
	records []Record
}

// New returns a logger that records at every level, including
// adklog.LevelTrace, and the recorder it writes to.
func New() (*slog.Logger, *Recorder) {
	r := &Recorder{}
	return slog.New(&handler{rec: r}), r
}

// Records returns a copy of the records written so far, in order.
func (r *Recorder) Records() []Record {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]Record(nil), r.records...)
}

// Messages returns the message of every record written so far, in order.
func (r *Recorder) Messages() []string {
	var msgs []string
	for _, rec := range r.Records() {
		msgs = append(msgs, rec.Message)
	}
	return msgs
}

type handler struct {
	rec   *Recorder
	attrs []slog.Attr
}

func (h *handler) Enabled(context.Context, slog.Level) bool { return true }

func (h *handler) Handle(_ context.Context, r slog.Record) error {
	attrs := make(map[string]any, len(h.attrs)+r.NumAttrs())
	for _, a := range h.attrs {
		attrs[a.Key] = a.Value.Resolve().Any()
	}
	r.Attrs(func(a slog.Attr) bool {
		attrs[a.Key] = a.Value.Resolve().Any()
		return true
	})
	h.rec.mu.Lock()
	defer h.rec.mu.Unlock()
	h.rec.records = append(h.rec.records, Record{Level: r.Level, Message: r.Message, Attrs: attrs})
	return nil
}

func (h *handler) WithAttrs(attrs []slog.Attr) slog.Handler {
	return &handler{rec: h.rec, attrs: append(append([]slog.Attr(nil), h.attrs...), attrs...)}
}

// WithGroup is not supported: ADK's diagnostics do not use groups, and
// flattening keeps the assertions simple.
func (h *handler) WithGroup(string) slog.Handler { return h }
