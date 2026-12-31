// Copyright 2025 Google LLC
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

package session_test

import (
	"context"
	"encoding/json"
	"errors"
	"maps"
	"slices"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
)

func fullyPopulatedEvent() *session.Event {
	return &session.Event{
		LLMResponse: model.LLMResponse{
			Content:       genai.NewContentFromText("hello", genai.RoleModel),
			ModelVersion:  "gemini-3-pro",
			Partial:       true,
			TurnComplete:  true,
			Interrupted:   true,
			ErrorCode:     "429",
			ErrorMessage:  "rate limited",
			AvgLogprobs:   -0.25,
			LiveSessionID: "live-sess-1",
		},
		ID:                 "evt-1",
		Timestamp:          time.Unix(1733040000, 0).UTC(),
		InvocationID:       "inv-1",
		Branch:             "root.planner",
		IsolationScope:     "approval_subflow",
		Author:             "planner",
		LongRunningToolIDs: []string{"tool-1", "tool-2"},
		Routes:             []string{"reviewer", "writer"},
		RequestedInput: &session.RequestInput{
			InterruptID: "approval-1",
			Message:     "Approve?",
			Payload:     map[string]any{"doc": "contract.pdf"},
		},
		Output:   map[string]any{"summary": "ok", "risk_items": float64(3)},
		NodeInfo: &session.NodeInfo{Path: "wf/planner", MessageAsOutput: true, OutputFor: []string{"wf"}},
		Actions: session.EventActions{
			StateDelta:        map[string]any{"stage": "drafted"},
			ArtifactDelta:     map[string]int64{"report.pdf": 2},
			SkipSummarization: true,
			TransferToAgent:   "writer",
			Escalate:          true,
		},
	}
}

// TestEventJSONKeys pins the wire format. Event is persisted whole by session
// services (see session/vertexai raw_event) and read back by other ADK
// runtimes, so its key names are an interface, not an implementation detail.
func TestEventJSONKeys(t *testing.T) {
	b, err := json.Marshal(fullyPopulatedEvent())
	if err != nil {
		t.Fatalf("Marshal() failed: %v", err)
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("Unmarshal() failed: %v", err)
	}
	got := slices.Sorted(maps.Keys(m))

	want := []string{
		"actions", "author", "avgLogprobs", "branch", "content", "errorCode",
		"errorMessage", "id", "interrupted", "invocationId", "isolationScope",
		"liveSessionId", "longRunningToolIds", "modelVersion", "nodeInfo", "output", "partial",
		"requestedInput", "routes", "timestamp", "turnComplete",
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Event JSON keys mismatch (-want +got):\n%s", diff)
	}
}

// TestEventJSONOmitsEmpty guards against every event carrying a full set of
// nulls, which bloats every persisted row.
func TestEventJSONOmitsEmpty(t *testing.T) {
	b, err := json.Marshal(&session.Event{})
	if err != nil {
		t.Fatalf("Marshal() failed: %v", err)
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("Unmarshal() failed: %v", err)
	}
	got := slices.Sorted(maps.Keys(m))

	want := []string{"actions", "author", "id", "invocationId", "timestamp"}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("empty Event JSON keys mismatch (-want +got):\n%s", diff)
	}
}

func TestEventJSONRoundTrip(t *testing.T) {
	want := fullyPopulatedEvent()
	b, err := json.Marshal(want)
	if err != nil {
		t.Fatalf("Marshal() failed: %v", err)
	}
	got := &session.Event{}
	if err := json.Unmarshal(b, got); err != nil {
		t.Fatalf("Unmarshal() failed: %v", err)
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Event round trip mismatch (-want +got):\n%s", diff)
	}
}

// TestEventUnmarshalTimestampDialects covers the three timestamp encodings an
// Event can arrive in: RFC 3339 (this package), epoch seconds as a number
// (adk-python, whose Event.timestamp is a float), and absent.
func TestEventUnmarshalTimestampDialects(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want time.Time
	}{
		{
			name: "rfc3339 string",
			in:   `{"id":"e","timestamp":"2024-12-01T08:00:00Z"}`,
			want: time.Unix(1733040000, 0).UTC(),
		},
		{
			name: "epoch seconds number",
			in:   `{"id":"e","timestamp":1733040000}`,
			want: time.Unix(1733040000, 0).UTC(),
		},
		{
			name: "fractional epoch seconds",
			in:   `{"id":"e","timestamp":1733040000.5}`,
			want: time.Unix(1733040000, 500000000).UTC(),
		},
		{
			name: "millisecond precision",
			in:   `{"id":"e","timestamp":1733040000.123}`,
			want: time.Unix(1733040000, 123000000).UTC(),
		},
		{
			name: "exponent notation",
			in:   `{"id":"e","timestamp":1.7330400e9}`,
			want: time.Unix(1733040000, 0).UTC(),
		},
		{
			name: "zero epoch",
			in:   `{"id":"e","timestamp":0}`,
			want: time.Unix(0, 0).UTC(),
		},
		{
			name: "negative epoch",
			in:   `{"id":"e","timestamp":-86400}`,
			want: time.Unix(-86400, 0).UTC(),
		},
		{
			name: "negative fractional epoch",
			in:   `{"id":"e","timestamp":-0.5}`,
			want: time.Unix(0, -500000000).UTC(),
		},
		{
			name: "half a microsecond rounds away from zero",
			in:   `{"id":"e","timestamp":5e-7}`,
			want: time.UnixMicro(1).UTC(),
		},
		{
			name: "negative half a microsecond rounds away from zero",
			in:   `{"id":"e","timestamp":-5e-7}`,
			want: time.UnixMicro(-1).UTC(),
		},
		{
			name: "first second of year 1",
			in:   `{"id":"e","timestamp":-62135596800}`,
			want: time.Date(1, 1, 1, 0, 0, 0, 0, time.UTC),
		},
		{
			name: "last second of year 9999",
			in:   `{"id":"e","timestamp":253402300799}`,
			want: time.Date(9999, 12, 31, 23, 59, 59, 0, time.UTC),
		},
		{
			name: "absent",
			in:   `{"id":"e"}`,
			want: time.Time{},
		},
		{
			name: "null",
			in:   `{"id":"e","timestamp":null}`,
			want: time.Time{},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := &session.Event{}
			if err := json.Unmarshal([]byte(tt.in), got); err != nil {
				t.Fatalf("Unmarshal(%s) failed: %v", tt.in, err)
			}
			if !got.Timestamp.UTC().Equal(tt.want) {
				t.Errorf("Timestamp = %v, want %v", got.Timestamp.UTC(), tt.want)
			}
			if got.ID != "e" {
				t.Errorf("ID = %q, want %q (decoding must not abort early)", got.ID, "e")
			}
		})
	}
}

// TestEventUnmarshalTimestampInvalid covers timestamps that cannot be
// decoded. These must surface an error rather than silently leaving the
// field zero, which would look like a valid epoch.
func TestEventUnmarshalTimestampInvalid(t *testing.T) {
	for _, in := range []string{
		`{"timestamp":"not-a-date"}`,
		`{"timestamp":{"nested":1}}`,
		`{"timestamp":true}`,
		// Out of range for int64 microseconds. Converting these saturates
		// silently, which would yield a plausible-looking instant in the year
		// -290308 and discard the sign, so they must be rejected.
		`{"timestamp":1e300}`,
		`{"timestamp":-1e300}`,
		`{"timestamp":1e19}`,
		`{"timestamp":9223372036854775807}`,
		// Epoch milliseconds read as seconds. Decodes without complaint to the
		// year 56887, which sorts after every real event.
		`{"timestamp":1733040000000}`,
		// One second outside years 1 to 9999, on either side.
		`{"timestamp":-62135596801}`,
		`{"timestamp":253402300800}`,
	} {
		got := &session.Event{}
		if err := json.Unmarshal([]byte(in), got); err == nil {
			t.Errorf("Unmarshal(%s) = nil error, want an error", in)
		}
	}
}

// TestEventUnmarshalLegacyFieldNames covers rows written before Event carried
// json tags, when encoding/json used Go field names verbatim. encoding/json
// matches keys case-insensitively, so these must still bind.
func TestEventUnmarshalLegacyFieldNames(t *testing.T) {
	legacy := `{
	  "ID":"evt-1","InvocationID":"inv-1","Author":"planner","Branch":"root",
	  "Timestamp":"2024-12-01T08:00:00Z","Routes":["reviewer"],
	  "Output":{"summary":"ok"},"LongRunningToolIDs":["tool-1"],
	  "Actions":{"StateDelta":{"stage":"drafted"},"TransferToAgent":"writer"},
	  "Partial":true,"ErrorCode":"429"
	}`
	got := &session.Event{}
	if err := json.Unmarshal([]byte(legacy), got); err != nil {
		t.Fatalf("Unmarshal() failed: %v", err)
	}
	want := &session.Event{
		LLMResponse:        model.LLMResponse{Partial: true, ErrorCode: "429"},
		ID:                 "evt-1",
		Timestamp:          time.Unix(1733040000, 0).UTC(),
		InvocationID:       "inv-1",
		Branch:             "root",
		Author:             "planner",
		LongRunningToolIDs: []string{"tool-1"},
		Routes:             []string{"reviewer"},
		Output:             map[string]any{"summary": "ok"},
		Actions: session.EventActions{
			StateDelta:      map[string]any{"stage": "drafted"},
			TransferToAgent: "writer",
		},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("legacy field names mismatch (-want +got):\n%s", diff)
	}
}

// priorTimestamp is what the tests below put in an Event before decoding into
// it. Its zone is one no decode produces, so a test can tell the timestamp
// was left alone from its having been decoded to the same instant.
var priorTimestamp = time.Date(2020, 1, 2, 3, 4, 5, 0, time.FixedZone("UTC+2", 2*60*60))

// TestEventUnmarshalIntoPopulatedEvent covers decoding into an Event that
// already holds values. encoding/json leaves fields absent from the payload
// alone, and UnmarshalJSON must do the same for the timestamp it decodes
// itself, whether the key is absent or null.
func TestEventUnmarshalIntoPopulatedEvent(t *testing.T) {
	decoded := time.Unix(1733040000, 0).UTC()
	tests := []struct {
		name   string
		in     string
		wantID string
		want   time.Time
	}{
		{"string timestamp", `{"id":"new","timestamp":"2024-12-01T08:00:00Z"}`, "new", decoded},
		{"numeric timestamp", `{"id":"new","timestamp":1733040000}`, "new", decoded},
		{"absent timestamp", `{"id":"new"}`, "new", priorTimestamp},
		{"null timestamp", `{"id":"new","timestamp":null}`, "new", priorTimestamp},
		{"null document", `null`, "", priorTimestamp},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := &session.Event{Timestamp: priorTimestamp, Branch: "preexisting", Author: "keepme"}
			if err := json.Unmarshal([]byte(tt.in), got); err != nil {
				t.Fatalf("Unmarshal() failed: %v", err)
			}
			want := &session.Event{
				ID:        tt.wantID,
				Timestamp: tt.want,
				Branch:    "preexisting",
				Author:    "keepme",
			}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("mismatch (-want +got):\n%s", diff)
			}
			// cmp compares instants, so the zone needs its own check.
			if got, want := got.Timestamp.Format(time.RFC3339), tt.want.Format(time.RFC3339); got != want {
				t.Errorf("Timestamp = %s, want %s", got, want)
			}
		})
	}
}

// TestEventUnmarshalTimestampLocation covers the zone a decoded timestamp
// carries. Epoch seconds name no zone and come back in UTC whatever the local
// zone of the process is, while an RFC 3339 string keeps the offset it was
// written with.
func TestEventUnmarshalTimestampLocation(t *testing.T) {
	t.Run("epoch seconds", func(t *testing.T) {
		got := &session.Event{}
		if err := json.Unmarshal([]byte(`{"timestamp":1733040000}`), got); err != nil {
			t.Fatalf("Unmarshal() failed: %v", err)
		}
		// Compared by identity: time.Local is a different location even on a
		// host whose local zone is UTC.
		if loc := got.Timestamp.Location(); loc != time.UTC {
			t.Errorf("Timestamp.Location() = %v, want %v", loc, time.UTC)
		}
	})
	t.Run("rfc3339 offset", func(t *testing.T) {
		got := &session.Event{}
		if err := json.Unmarshal([]byte(`{"timestamp":"2024-12-01T10:00:00+02:00"}`), got); err != nil {
			t.Fatalf("Unmarshal() failed: %v", err)
		}
		if _, offset := got.Timestamp.Zone(); offset != 2*60*60 {
			t.Errorf("Timestamp zone offset = %d seconds, want %d", offset, 2*60*60)
		}
	})
}

// decodeErrKind names the error type a failed decode wraps, so that a test can
// tell a field's type error from a timestamp's parse error without matching
// on error text.
func decodeErrKind(err error) string {
	if err == nil {
		return "none"
	}
	if _, ok := errors.AsType[*json.UnmarshalTypeError](err); ok {
		return "type"
	}
	if _, ok := errors.AsType[*time.ParseError](err); ok {
		return "parse"
	}
	return "other"
}

// TestEventUnmarshalTimestampErrors covers a timestamp that fails to decode,
// alone and next to another field that also fails. The other field's error is
// the one reported, whichever of the two comes first in the document. Fields
// after a bad timestamp are still decoded, and the Event keeps the timestamp
// it had.
func TestEventUnmarshalTimestampErrors(t *testing.T) {
	tests := []struct {
		name       string
		in         string
		wantErr    string
		wantAuthor string
	}{
		{"malformed string", `{"timestamp":"not-a-date"}`, "parse", "keepme"},
		{"float64 overflow", `{"timestamp":1e400}`, "type", "keepme"},
		{"out of range before another field", `{"timestamp":1e300,"author":"after"}`, "other", "after"},
		{"field error before a malformed timestamp", `{"actions":123,"timestamp":"bad"}`, "type", "keepme"},
		{"field error after a malformed timestamp", `{"timestamp":"bad","author":123}`, "type", "keepme"},
		{"field error after a valid timestamp", `{"timestamp":1733040000,"author":123}`, "type", "keepme"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := &session.Event{Timestamp: priorTimestamp, Author: "keepme"}
			err := json.Unmarshal([]byte(tt.in), got)
			if kind := decodeErrKind(err); kind != tt.wantErr {
				t.Errorf("Unmarshal() error kind = %q, want %q", kind, tt.wantErr)
			}
			if got.Author != tt.wantAuthor {
				t.Errorf("Author = %q, want %q", got.Author, tt.wantAuthor)
			}
			if got, want := got.Timestamp.Format(time.RFC3339), priorTimestamp.Format(time.RFC3339); got != want {
				t.Errorf("Timestamp = %s, want it left at %s", got, want)
			}
		})
	}
}

// TestEventUnmarshalDuplicateTimestampKeys covers a document that repeats the
// timestamp key. The last value that is not null decides the result: a valid
// one wins over an invalid one before it, and an invalid one fails the
// decode. A null changes nothing, so it neither hides an error before it nor
// brings back the timestamp the Event had.
func TestEventUnmarshalDuplicateTimestampKeys(t *testing.T) {
	prior := priorTimestamp.Format(time.RFC3339)
	const decoded = "2024-12-01T08:00:00Z"
	tests := []struct {
		name    string
		in      string
		wantErr string
		want    string
	}{
		{"null then number", `{"timestamp":null,"timestamp":1733040000}`, "none", decoded},
		{"number then null", `{"timestamp":1733040000,"timestamp":null}`, "none", decoded},
		{"malformed string then string", `{"timestamp":"bad","timestamp":"2024-12-01T08:00:00Z"}`, "none", decoded},
		{"out of range then number", `{"timestamp":1e300,"timestamp":1733040000}`, "none", decoded},
		{"malformed string then null", `{"timestamp":"bad","timestamp":null}`, "parse", prior},
		{"malformed string then out of range", `{"timestamp":"bad","timestamp":1e300}`, "other", prior},
		{"number then malformed string", `{"timestamp":1733040000,"timestamp":"bad"}`, "parse", prior},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := &session.Event{Timestamp: priorTimestamp}
			err := json.Unmarshal([]byte(tt.in), got)
			if kind := decodeErrKind(err); kind != tt.wantErr {
				t.Errorf("Unmarshal() error kind = %q, want %q", kind, tt.wantErr)
			}
			if got := got.Timestamp.Format(time.RFC3339); got != tt.want {
				t.Errorf("Timestamp = %s, want %s", got, tt.want)
			}
		})
	}
}

// decodeCounter counts the times encoding/json decodes a value into it.
type decodeCounter struct{ calls int }

func (c *decodeCounter) UnmarshalJSON([]byte) error {
	c.calls++
	return nil
}

// TestEventUnmarshalDecodesFieldsOnce covers the cost of a numeric timestamp:
// the document is decoded in one pass, so each field is decoded once however
// the timestamp is written. Output comes before the timestamp so that a
// decoder which started over on reaching a numeric timestamp would decode it
// twice.
func TestEventUnmarshalDecodesFieldsOnce(t *testing.T) {
	counter := &decodeCounter{}
	got := &session.Event{Output: counter}
	if err := json.Unmarshal([]byte(`{"output":{},"timestamp":1733040000}`), got); err != nil {
		t.Fatalf("Unmarshal() failed: %v", err)
	}
	if counter.calls != 1 {
		t.Errorf("output was decoded %d times, want 1", counter.calls)
	}
}

// TestEventUnmarshalEmptyNodeInfoBecomesNil covers the shape adk-python
// actually emits. Its node_info field is not Optional and it dumps with
// exclude_none, so every event it writes carries a nodeInfo object, including
// events that never came from a workflow. Decoding that to a non-nil pointer
// would contradict the invariant readers rely on, which is that a nil NodeInfo
// means the event is not from a workflow.
func TestEventUnmarshalEmptyNodeInfoBecomesNil(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want *session.NodeInfo
	}{
		{
			name: "absent",
			in:   `{"id":"e"}`,
			want: nil,
		},
		{
			name: "empty object, as adk-python writes for a non-workflow event",
			in:   `{"id":"e","nodeInfo":{}}`,
			want: nil,
		},
		{
			name: "explicitly zero fields",
			in:   `{"id":"e","nodeInfo":{"path":"","messageAsOutput":false,"outputFor":[]}}`,
			want: nil,
		},
		{
			name: "a path alone is real workflow metadata",
			in:   `{"id":"e","nodeInfo":{"path":"wf/planner"}}`,
			want: &session.NodeInfo{Path: "wf/planner"},
		},
		{
			name: "messageAsOutput alone is real workflow metadata",
			in:   `{"id":"e","nodeInfo":{"messageAsOutput":true}}`,
			want: &session.NodeInfo{MessageAsOutput: true},
		},
		{
			name: "outputFor alone is real workflow metadata",
			in:   `{"id":"e","nodeInfo":{"outputFor":["wf"]}}`,
			want: &session.NodeInfo{OutputFor: []string{"wf"}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := &session.Event{}
			if err := json.Unmarshal([]byte(tt.in), got); err != nil {
				t.Fatalf("Unmarshal(%s) failed: %v", tt.in, err)
			}
			if diff := cmp.Diff(tt.want, got.NodeInfo); diff != "" {
				t.Errorf("NodeInfo mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestEventJSONPreservesEmptyActionMaps guards the nil-ness of the two map
// fields on EventActions. NewEvent allocates them, and callers write into them
// without a nil check, so a map that survives the trip out to JSON as an empty
// object has to come back as an empty map rather than nil. Tagging these
// omitempty drops the key entirely, and the map then decodes to nil and panics
// on the first write.
func TestEventJSONPreservesEmptyActionMaps(t *testing.T) {
	want := session.NewEvent(context.Background(), "inv-1")
	if want.Actions.StateDelta == nil || want.Actions.ArtifactDelta == nil {
		t.Fatal("NewEvent no longer allocates the action maps; this test is no longer covering anything")
	}

	b, err := json.Marshal(want)
	if err != nil {
		t.Fatalf("Marshal() failed: %v", err)
	}
	got := &session.Event{}
	if err := json.Unmarshal(b, got); err != nil {
		t.Fatalf("Unmarshal() failed: %v", err)
	}

	if got.Actions.StateDelta == nil {
		t.Error("StateDelta is nil after a round trip; writing to it would panic")
	}
	if got.Actions.ArtifactDelta == nil {
		t.Error("ArtifactDelta is nil after a round trip; writing to it would panic")
	}
}

// TestEventActionsJSONDeltaMapEncoding pins how the two delta maps cross the
// wire. A nil map is omitted and an allocated one is written even when empty,
// which is what keeps the nil/empty distinction intact through a round trip
// while never emitting `null`. adk-python rejects `null` for either field --
// both are non-Optional dicts -- and fills an absent key from its default
// factory, so an omitted key is the one encoding both runtimes accept.
func TestEventActionsJSONDeltaMapEncoding(t *testing.T) {
	tests := []struct {
		name    string
		actions session.EventActions
		want    map[string]string // json key -> raw value, "" means absent
	}{
		{
			name:    "nil maps are omitted",
			actions: session.EventActions{},
			want:    map[string]string{"stateDelta": "", "artifactDelta": ""},
		},
		{
			name: "allocated but empty maps are written",
			actions: session.EventActions{
				StateDelta:    map[string]any{},
				ArtifactDelta: map[string]int64{},
			},
			want: map[string]string{"stateDelta": "{}", "artifactDelta": "{}"},
		},
		{
			name: "populated maps are written",
			actions: session.EventActions{
				StateDelta:    map[string]any{"k": "v"},
				ArtifactDelta: map[string]int64{"f.png": 7},
			},
			want: map[string]string{"stateDelta": `{"k":"v"}`, "artifactDelta": `{"f.png":7}`},
		},
		{
			name:    "one allocated, one nil",
			actions: session.EventActions{StateDelta: map[string]any{}},
			want:    map[string]string{"stateDelta": "{}", "artifactDelta": ""},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, err := json.Marshal(&session.Event{ID: "e", Author: "a", Actions: tt.actions})
			if err != nil {
				t.Fatalf("Marshal() failed: %v", err)
			}

			var wire struct {
				Actions map[string]json.RawMessage `json:"actions"`
			}
			if err := json.Unmarshal(b, &wire); err != nil {
				t.Fatalf("Unmarshal() failed: %v", err)
			}
			for key, want := range tt.want {
				raw, ok := wire.Actions[key]
				if want == "" {
					if ok {
						t.Errorf("actions.%s = %s, want the key to be absent", key, raw)
					}
					continue
				}
				if !ok {
					t.Errorf("actions.%s is absent, want %s", key, want)
					continue
				}
				if string(raw) != want {
					t.Errorf("actions.%s = %s, want %s", key, raw, want)
				}
			}

			// Whatever the shape, `null` must never reach adk-python.
			for _, key := range []string{"stateDelta", "artifactDelta"} {
				if string(wire.Actions[key]) == "null" {
					t.Errorf("actions.%s = null; adk-python rejects that for a non-Optional dict", key)
				}
			}

			// And the round trip preserves nil-ness exactly, so a store that
			// persists as JSON hands back the event it was given.
			got := &session.Event{}
			if err := json.Unmarshal(b, got); err != nil {
				t.Fatalf("Unmarshal() failed: %v", err)
			}
			if (got.Actions.StateDelta == nil) != (tt.actions.StateDelta == nil) {
				t.Errorf("StateDelta nil=%v after round trip, want nil=%v",
					got.Actions.StateDelta == nil, tt.actions.StateDelta == nil)
			}
			if (got.Actions.ArtifactDelta == nil) != (tt.actions.ArtifactDelta == nil) {
				t.Errorf("ArtifactDelta nil=%v after round trip, want nil=%v",
					got.Actions.ArtifactDelta == nil, tt.actions.ArtifactDelta == nil)
			}
		})
	}
}

// TestEventJSONEncodesRequestedAuthConfigsAsGiven pins that encoding an event
// does not check its credential requests, so json.Marshal does not fail on
// such an event for every caller that encodes one. Session services check a
// request when the event is appended instead; sessiontestsuite pins that for
// every backend.
func TestEventJSONEncodesRequestedAuthConfigsAsGiven(t *testing.T) {
	// toolauth.Config.UnmarshalJSON refuses this config: its scheme has no type.
	event := &session.Event{ID: "e", Author: "a", Actions: session.EventActions{
		RequestedAuthConfigs: map[string]toolauth.Config{"call-1": {CredentialKey: "k"}},
	}}

	b, err := json.Marshal(event)
	if err != nil {
		t.Fatalf("Marshal() failed: %v", err)
	}

	var wire struct {
		Actions struct {
			RequestedAuthConfigs map[string]any `json:"requestedAuthConfigs"`
		} `json:"actions"`
	}
	if err := json.Unmarshal(b, &wire); err != nil {
		t.Fatalf("Unmarshal() failed: %v", err)
	}
	want := map[string]any{"call-1": map[string]any{
		"authScheme":    map[string]any{"type": ""},
		"credentialKey": "k",
	}}
	if diff := cmp.Diff(want, wire.Actions.RequestedAuthConfigs); diff != "" {
		t.Errorf("actions.requestedAuthConfigs mismatch (-want +got):\n%s", diff)
	}
}

// BenchmarkEventUnmarshalJSON measures decoding one stored event. The keys
// are in the sorted order json.Marshal gives a map, which is how the Firestore
// and Vertex AI session services hand a stored event to the decoder, so the
// timestamp follows the content. The first_key case moves it to the front.
func BenchmarkEventUnmarshalJSON(b *testing.B) {
	const (
		numeric = `"timestamp":1733040000.123456`
		rfc3339 = `"timestamp":"2024-12-01T08:00:00.123456Z"`
	)
	payload := func(textLen int, timestamp string, timestampFirst bool) []byte {
		before := `"actions":{"stateDelta":{"stage":"drafted"}},"author":"planner",` +
			`"content":{"parts":[{"text":"` + string(slices.Repeat([]byte("a"), textLen)) + `"}],"role":"model"},` +
			`"id":"evt-1","invocationId":"inv-1"`
		after := `"turnComplete":true,"usageMetadata":{"candidatesTokenCount":10,"promptTokenCount":20,"totalTokenCount":30}`
		if timestampFirst {
			return []byte("{" + timestamp + "," + before + "," + after + "}")
		}
		return []byte("{" + before + "," + timestamp + "," + after + "}")
	}
	for _, bm := range []struct {
		name string
		in   []byte
	}{
		{"numeric_1KiB", payload(1<<10, numeric, false)},
		{"numeric_16KiB", payload(16<<10, numeric, false)},
		{"numeric_first_key_1KiB", payload(1<<10, numeric, true)},
		{"rfc3339_1KiB", payload(1<<10, rfc3339, false)},
	} {
		b.Run(bm.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				var event session.Event
				if err := json.Unmarshal(bm.in, &event); err != nil {
					b.Fatalf("Unmarshal() failed: %v", err)
				}
			}
		})
	}
}
