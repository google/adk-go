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

package helper

import (
	"encoding/json"
	"errors"
	"math/big"
	"net/http/httptest"
	"net/netip"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/uuid"

	"google.golang.org/adk/v2/session"
)

// TestStreamedOutputUsesMarshalers checks that values the field walk cannot
// represent are written the way encoding/json writes them, while the event
// and output keys stay snake_case.
func TestStreamedOutputUsesMarshalers(t *testing.T) {
	type order struct {
		OrderID uuid.UUID   `json:"orderID"`
		Ref     *uuid.UUID  `json:"ref"`
		Addr    netip.Addr  `json:"addr"`
		Amount  *big.Int    `json:"amount"`
		Counts  [3]int      `json:"counts"`
		IDs     []uuid.UUID `json:"ids"`
	}
	id := uuid.MustParse("6ba7b810-9dad-11d1-80b4-00c04fd430c8")
	ev := session.Event{
		InvocationID: "inv",
		Output: order{
			OrderID: id,
			Ref:     &id,
			Addr:    netip.MustParseAddr("10.0.0.1"),
			Amount:  big.NewInt(12345),
			Counts:  [3]int{1, 2, 3},
			IDs:     []uuid.UUID{id},
		},
		Actions: session.EventActions{StateDelta: map[string]any{"last_order": id}},
	}
	rw := httptest.NewRecorder()
	if err := EmitJSON(rw, *EventForStream(&ev)); err != nil {
		t.Fatalf("EmitJSON() failed: %v", err)
	}
	var got map[string]any
	if err := json.Unmarshal(rw.Body.Bytes(), &got); err != nil {
		t.Fatalf("json.Unmarshal(%d-byte body) failed: %v", rw.Body.Len(), err)
	}

	wantOutput := map[string]any{
		"order_id": id.String(),
		"ref":      id.String(),
		"addr":     "10.0.0.1",
		"amount":   float64(12345),
		"counts":   []any{float64(1), float64(2), float64(3)},
		"ids":      []any{id.String()},
	}
	if diff := cmp.Diff(wantOutput, got["output"]); diff != "" {
		t.Errorf("output mismatch (-want +got):\n%s", diff)
	}
	actions, ok := got["actions"].(map[string]any)
	if !ok {
		t.Fatalf("actions is %T, want map[string]any", got["actions"])
	}
	// EventActions defines MarshalJSON but has exported fields, so it is still
	// walked and keeps snake_case keys.
	if diff := cmp.Diff(map[string]any{"last_order": id.String()}, actions["state_delta"]); diff != "" {
		t.Errorf("actions.state_delta mismatch (-want +got):\n%s", diff)
	}
}

type lockedCount struct {
	sync.Mutex
	n int
}

func (c *lockedCount) MarshalJSON() ([]byte, error) { return json.Marshal(c.n) }

type hiddenText struct {
	Secret string `json:"-"`
	v      string
}

func (h hiddenText) MarshalText() ([]byte, error) { return []byte(h.v), nil }

type failingJSON struct{ _ int }

func (failingJSON) MarshalJSON() ([]byte, error) { return nil, errors.New("json boom") }

type failingText struct{ _ int }

func (failingText) MarshalText() ([]byte, error) { return nil, errors.New("text boom") }

// TestConvertSnakeOpaqueValues checks the rules for which values are handed
// to their own marshaler, and that the result matches encoding/json.
func TestConvertSnakeOpaqueValues(t *testing.T) {
	for _, tc := range []struct {
		name    string
		value   any
		want    map[string]any
		wantErr string
	}{
		{
			name:  "embedded_mutex_with_unexported_data",
			value: struct{ L *lockedCount }{&lockedCount{n: 7}},
			want:  map[string]any{"l": json.RawMessage("7")},
		},
		{
			name:  "fields_tagged_dash_are_not_walked",
			value: struct{ H hiddenText }{hiddenText{Secret: "s", v: "shown"}},
			want:  map[string]any{"h": "shown"},
		},
		{
			name:  "pointer_receiver_on_addressable_field",
			value: &struct{ Amount big.Int }{Amount: *big.NewInt(5)},
			want:  map[string]any{"amount": json.RawMessage("5")},
		},
		{
			name: "pointer_receiver_on_nested_addressable_field",
			value: &struct {
				Account struct {
					Amount big.Int `json:"amount"`
				} `json:"account"`
			}{Account: struct {
				Amount big.Int `json:"amount"`
			}{Amount: *big.NewInt(7)}},
			want: map[string]any{"account": map[string]any{"amount": json.RawMessage("7")}},
		},
		{
			name: "omitempty_keeps_non_nil_pointer_to_zero_value",
			value: struct {
				A *netip.Addr `json:"a,omitempty"`
				S *string     `json:"s,omitempty"`
				N *netip.Addr `json:"n,omitempty"`
			}{A: &netip.Addr{}, S: new(string)},
			want: map[string]any{"a": "", "s": ""},
		},
		{
			name: "omitempty_keeps_non_nil_interface_to_zero_value",
			value: struct {
				A any `json:"a,omitempty"`
				B any `json:"b,omitempty"`
			}{A: ""},
			want: map[string]any{"a": ""},
		},
		{
			name: "omitempty_omits_interface_holding_nil_map_or_slice",
			value: struct {
				M any `json:"m,omitempty"`
				S any `json:"s,omitempty"`
				K any `json:"k"`
			}{M: map[string]any(nil), S: []int(nil), K: map[string]any(nil)},
			want: map[string]any{"k": map[string]any{}},
		},
		{
			name: "omitempty_keeps_marshaled_struct",
			value: struct {
				A netip.Addr `json:"a,omitempty"` //nolint:modernize // checks that omitempty has no effect, as in encoding/json
			}{},
			want: map[string]any{"a": ""},
		},
		{
			name:    "marshal_json_error",
			value:   struct{ F failingJSON }{},
			wantErr: "json boom",
		},
		{
			name:    "marshal_text_error",
			value:   struct{ F failingText }{},
			wantErr: "text boom",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := convertSnake("", tc.value)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("convertSnake() error = %v, want it to contain %q", err, tc.wantErr)
				}
				// encoding/json fails on the same value too.
				if _, err := json.Marshal(tc.value); err == nil {
					t.Errorf("json.Marshal() succeeded, want an error like convertSnake")
				}
				return
			}
			if err != nil {
				t.Fatalf("convertSnake() failed: %v", err)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("convertSnake() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

type textInner struct{ v string }

func (t textInner) MarshalText() ([]byte, error) { return []byte(t.v), nil }

type embedsTextInner struct{ textInner }

type textInnerWithField struct {
	textInner
	X int `json:"x"`
}

type selfEmbed struct{ *selfEmbed }

type nilEmbedText struct{ *textInner }

type promotedInner struct{ OrderID string }

type promotedOnly struct{ *promotedInner }

func (promotedOnly) MarshalJSON() ([]byte, error) { return []byte(`{"camelCase":true}`), nil }

type anyChain struct {
	Next any `json:"next"`
	V    int `json:"v"`
}

// TestConvertSnakeGuards checks values that would crash the walk without
// its guards.
func TestConvertSnakeGuards(t *testing.T) {
	for _, tc := range []struct {
		name  string
		value any
		want  map[string]any
	}{
		{
			// The marshaler promoted from an unexported embedding is used, as
			// encoding/json does.
			name:  "promoted_value_marshaler_from_unexported_embedding",
			value: struct{ E embedsTextInner }{embedsTextInner{textInner{v: "x"}}},
			want:  map[string]any{"e": "x"},
		},
		{
			// The walk reaches textInner through the unexported embedding, where
			// it is not interfaceable, so its MarshalText cannot be called there.
			// The outer struct has a walkable field, so it keeps snake_case keys
			// where encoding/json would use the promoted MarshalText.
			name:  "unexported_embedded_value_marshaler",
			value: struct{ E textInnerWithField }{textInnerWithField{textInner{v: "x"}, 1}},
			want:  map[string]any{"e": map[string]any{"x": int64(1)}},
		},
		{
			// MarshalText is promoted through a nil embedded pointer and panics
			// when called, so the walk is used, as on main.
			name:  "marshaler_promoted_through_nil_embedded_pointer",
			value: struct{ H nilEmbedText }{},
			want:  map[string]any{"h": map[string]any{}},
		},
		{
			// The struct's own MarshalJSON is not used: its only fields are
			// promoted through an embedded pointer, so it keeps snake_case keys.
			name:  "promoted_fields_through_embedded_pointer_beat_own_marshaler",
			value: struct{ P promotedOnly }{promotedOnly{&promotedInner{OrderID: "o1"}}},
			want:  map[string]any{"p": map[string]any{"order_id": "o1"}},
		},
		{
			name:  "self_embedding_field_type",
			value: struct{ R selfEmbed }{},
			want:  map[string]any{"r": map[string]any{}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := convertSnake("", tc.value)
			if err != nil {
				t.Fatalf("convertSnake() failed: %v", err)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("convertSnake() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestStreamedOutputKeepsDeepValues checks that values nested through
// interfaces deeper than half of maxSnakeDepth still stream their output, on
// the snake_case path and on the encoding/json fallback.
func TestStreamedOutputKeepsDeepValues(t *testing.T) {
	const depth = 200
	chain := func(leaf any, wrap func(any) any) any {
		out := leaf
		for range depth - 1 {
			out = wrap(out)
		}
		return out
	}
	for _, tc := range []struct {
		name   string
		output any
		next   func(any) (any, bool)
	}{
		{
			name:   "struct_any_fields",
			output: chain(anyChain{}, func(n any) any { return anyChain{Next: n} }),
			next: func(n any) (any, bool) {
				m, ok := n.(map[string]any)
				return m["next"], ok
			},
		},
		{
			name:   "map_values",
			output: chain(map[string]any{}, func(n any) any { return map[string]any{"next": n} }),
			next: func(n any) (any, bool) {
				m, ok := n.(map[string]any)
				return m["next"], ok
			},
		},
		{
			name:   "slice_elements",
			output: chain([]any{}, func(n any) any { return []any{n} }),
			next: func(n any) (any, bool) {
				s, ok := n.([]any)
				if !ok || len(s) == 0 {
					return nil, ok
				}
				return s[0], true
			},
		},
		{
			// A netip.Addr map key fails the snake_case conversion, so the
			// output goes through the encoding/json fallback.
			name: "fallback_after_unsupported_key",
			output: chain(anyChain{Next: map[netip.Addr]int{netip.MustParseAddr("10.0.0.1"): 1}},
				func(n any) any { return anyChain{Next: n} }),
			next: func(n any) (any, bool) {
				m, ok := n.(map[string]any)
				if !ok {
					return nil, false
				}
				if v, ok := m["next"]; ok {
					return v, true
				}
				return m["Next"], true
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ev := session.Event{InvocationID: "inv", Output: tc.output}
			rw := httptest.NewRecorder()
			if err := EmitJSON(rw, *EventForStream(&ev)); err != nil {
				t.Fatalf("EmitJSON() failed: %v", err)
			}
			var got map[string]any
			if err := json.Unmarshal(rw.Body.Bytes(), &got); err != nil {
				t.Fatalf("json.Unmarshal(%d-byte body) failed: %v", rw.Body.Len(), err)
			}
			n := 0
			for node, ok := got["output"], got["output"] != nil; ok && node != nil; node, ok = tc.next(node) {
				n++
			}
			if n < depth {
				t.Errorf("streamed output has %d nested levels, want at least %d", n, depth)
			}
		})
	}
}

type textValueJSONPtr struct{ v string }

func (t textValueJSONPtr) MarshalText() ([]byte, error) { return []byte("text:" + t.v), nil }

func (t *textValueJSONPtr) MarshalJSON() ([]byte, error) { return json.Marshal("json-ptr:" + t.v) }

type ptrTextOnly struct{ v string }

func (p *ptrTextOnly) MarshalText() ([]byte, error) { return []byte("ptr-text:" + p.v), nil }

type panickingTextArray [4]byte

func (panickingTextArray) MarshalText() ([]byte, error) { panic("boom text array") }

type panickingJSONArray [4]byte

func (panickingJSONArray) MarshalJSON() ([]byte, error) { panic("boom json array") }

// TestConvertSnakeNoDataRaceOnOpaqueNonMarshalers verifies that opaque structs
// and arrays without marshalers are never copied via reflect.Value.Interface(),
// avoiding unsynchronized reads of unexported synchronization primitives.
func TestConvertSnakeNoDataRaceOnOpaqueNonMarshalers(t *testing.T) {
	type guarded struct {
		mu    sync.Mutex
		state int
	}
	g := &guarded{}
	arr := &[4]struct {
		n atomic.Int64
	}{}

	done := make(chan struct{})
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for {
			select {
			case <-done:
				return
			default:
				g.mu.Lock()
				g.state++
				g.mu.Unlock()
				arr[0].n.Add(1)
			}
		}
	}()

	for range 200 {
		if got, err := convertSnake("", g); err != nil {
			t.Fatalf("convertSnake(guarded) failed: %v", err)
		} else if diff := cmp.Diff(map[string]any{}, got); diff != "" {
			t.Fatalf("convertSnake(guarded) mismatch (-want +got):\n%s", diff)
		}
		if got, err := convertSnake("", arr); err != nil {
			t.Fatalf("convertSnake(arr) failed: %v", err)
		} else if s, ok := got.([]any); !ok || len(s) != 4 {
			t.Fatalf("convertSnake(arr) = %T (%v), want []any of len 4", got, got)
		}
	}
	close(done)
	wg.Wait()
}

// TestConvertSnakeMarshalerPrecedenceMatchesEncodingJSON checks that
// pointer-receiver json.Marshaler takes precedence over value-receiver
// encoding.TextMarshaler when addressable, matching encoding/json.
func TestConvertSnakeMarshalerPrecedenceMatchesEncodingJSON(t *testing.T) {
	addrVal := &struct {
		V textValueJSONPtr `json:"v"`
	}{V: textValueJSONPtr{v: "ok"}}
	gotAddr, err := convertSnake("", addrVal)
	if err != nil {
		t.Fatalf("convertSnake(addressable) failed: %v", err)
	}
	gotAddrJSON, err := json.Marshal(gotAddr)
	if err != nil {
		t.Fatalf("json.Marshal(gotAddr) failed: %v", err)
	}
	wantAddrJSON, err := json.Marshal(addrVal)
	if err != nil {
		t.Fatalf("json.Marshal(addrVal) failed: %v", err)
	}
	if string(gotAddrJSON) != strings.ReplaceAll(string(wantAddrJSON), `"V"`, `"v"`) {
		t.Errorf("addressable precedence mismatch: got %s, encoding/json got %s", gotAddrJSON, wantAddrJSON)
	}
	if diff := cmp.Diff(map[string]any{"v": json.RawMessage(`"json-ptr:ok"`)}, gotAddr); diff != "" {
		t.Errorf("addressable value mismatch (-want +got):\n%s", diff)
	}

	unaddrVal := struct {
		V textValueJSONPtr `json:"v"`
	}{V: textValueJSONPtr{v: "ok"}}
	gotUnaddr, err := convertSnake("", unaddrVal)
	if err != nil {
		t.Fatalf("convertSnake(unaddressable) failed: %v", err)
	}
	if diff := cmp.Diff(map[string]any{"v": "text:ok"}, gotUnaddr); diff != "" {
		t.Errorf("unaddressable fallback mismatch (-want +got):\n%s", diff)
	}

	// Pointer-receiver TextMarshaler: used when addressable, skipped when unaddressable.
	addrText := &struct {
		V ptrTextOnly `json:"v"`
	}{V: ptrTextOnly{v: "ok"}}
	gotAddrText, err := convertSnake("", addrText)
	if err != nil {
		t.Fatalf("convertSnake(addrText) failed: %v", err)
	}
	if diff := cmp.Diff(map[string]any{"v": "ptr-text:ok"}, gotAddrText); diff != "" {
		t.Errorf("addressable TextMarshaler mismatch (-want +got):\n%s", diff)
	}

	unaddrText := struct {
		V ptrTextOnly `json:"v"`
	}{V: ptrTextOnly{v: "ok"}}
	gotUnaddrText, err := convertSnake("", unaddrText)
	if err != nil {
		t.Fatalf("convertSnake(unaddrText) failed: %v", err)
	}
	if diff := cmp.Diff(map[string]any{"v": map[string]any{}}, gotUnaddrText); diff != "" {
		t.Errorf("unaddressable pointer-TextMarshaler mismatch (-want +got):\n%s", diff)
	}
}

// TestConvertSnakeArrayMarshalerPanicDoesNotLeakElements ensures that a
// panicking marshaler on an array fails conversion rather than falling back to
// walking raw array elements.
func TestConvertSnakeArrayMarshalerPanicDoesNotLeakElements(t *testing.T) {
	for _, tc := range []struct {
		name  string
		value any
	}{
		{
			name:  "panicking_text_array",
			value: struct{ K panickingTextArray }{K: panickingTextArray{10, 20, 30, 40}},
		},
		{
			name:  "panicking_json_array",
			value: struct{ K panickingJSONArray }{K: panickingJSONArray{10, 20, 30, 40}},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got, err := convertSnake("", tc.value); err == nil {
				t.Fatalf("convertSnake() succeeded with %v, want error", got)
			} else if !errors.Is(err, errOpaqueMarshaler) {
				t.Fatalf("convertSnake() error = %v, want errOpaqueMarshaler", err)
			}
			rw := httptest.NewRecorder()
			if err := EmitJSON(rw, tc.value); !errors.Is(err, ErrEventEncoding) {
				t.Fatalf("EmitJSON() error = %v, want ErrEventEncoding", err)
			}
			ev := &session.Event{Output: tc.value}
			if got := EventForStream(ev); got.Output != nil || ev.Output == nil {
				t.Fatalf("EventForStream() should omit failed output without mutating input")
			}
		})
	}
}

// TestEmitJSONAndEventForStreamSkipFallbackOnOpaqueErrorsAndPanics verifies
// that EmitJSON and EventForStream do not invoke unguarded encoding/json on a
// value whose opaque marshaler errored or panicked earlier in the walk.
func TestEmitJSONAndEventForStreamSkipFallbackOnOpaqueErrorsAndPanics(t *testing.T) {
	for _, tc := range []struct {
		name     string
		value    any
		wantWrap error
	}{
		{
			name: "recovered_nil_embed_panic_then_failing_json",
			value: struct {
				H nilEmbedText
				F failingJSON
			}{},
			wantWrap: errRecoveredPanic,
		},
		{
			name: "recovered_nil_embed_panic_then_unsupported_map_key",
			value: struct {
				H nilEmbedText
				M map[netip.Addr]int
			}{M: map[netip.Addr]int{netip.MustParseAddr("10.0.0.1"): 1}},
			wantWrap: errRecoveredPanic,
		},
		{
			name: "unsupported_map_key_before_nil_embed_panic",
			value: struct {
				M map[netip.Addr]int
				H nilEmbedText
			}{M: map[netip.Addr]int{netip.MustParseAddr("10.0.0.1"): 1}},
			wantWrap: ErrEventEncoding,
		},
		{
			name: "unsupported_map_key_before_panicking_text_array",
			value: struct {
				M map[netip.Addr]int
				K panickingTextArray
			}{M: map[netip.Addr]int{netip.MustParseAddr("10.0.0.1"): 1}},
			wantWrap: ErrEventEncoding,
		},
		{
			name:     "failing_json_marshaler",
			value:    struct{ F failingJSON }{},
			wantWrap: errOpaqueMarshaler,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rw := httptest.NewRecorder()
			err := EmitJSON(rw, tc.value)
			if !errors.Is(err, ErrEventEncoding) || !errors.Is(err, tc.wantWrap) {
				t.Fatalf("EmitJSON() error = %v, want ErrEventEncoding wrapping %v", err, tc.wantWrap)
			}
			ev := &session.Event{Output: tc.value}
			if got := EventForStream(ev); got.Output != nil || ev.Output == nil {
				t.Fatalf("EventForStream() should omit output without mutating original event")
			}
		})
	}
}
