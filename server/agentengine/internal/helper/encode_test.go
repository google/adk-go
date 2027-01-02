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
	"net/http/httptest"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

func TestNames(t *testing.T) {
	tests := []struct {
		name string
		want string
	}{
		{
			name: "a",
			want: "a",
		},
		{
			name: "A",
			want: "a",
		},
		{
			name: "aa",
			want: "aa",
		},
		{
			name: "Aa",
			want: "aa",
		},
		{
			name: "AaAa",
			want: "aa_aa",
		},
		{
			name: "ArtifactDelta",
			want: "artifact_delta",
		},
		{
			name: "RequestedToolConfirmations",
			want: "requested_tool_confirmations",
		},
		{
			name: "ID",
			want: "id",
		},
		{
			name: "InvocationID",
			want: "invocation_id",
		},
		{
			name: "LongRunningToolIDs",
			want: "long_running_tool_i_ds", // special case, handled by exception - see pathName
		},
		{
			name: "город",
			want: "город",
		},
		{
			name: "größe",
			want: "größe",
		},
		{
			name: "名前",
			want: "名前",
		},
		{
			name: "ИмяКлиента",
			want: "имя_клиента",
		},
		{
			name: "НомерID",
			want: "номер_id",
		},
		{
			name: "Ⱥbc",
			want: "ⱥbc", // lowercase form is longer in bytes
		},
		{
			name: "İstanbul",
			want: "istanbul", // lowercase form is shorter in bytes
		},
	}
	for _, tt := range tests {
		snake := convertName("", tt.name)
		if snake != tt.want {
			t.Errorf("convertName(%q) = %q, want %q", tt.name, snake, tt.want)
		}
	}
}

// TestStreamedNonASCIIFieldNames checks that non-ASCII JSON field names are
// converted to snake_case with their letters intact.
func TestStreamedNonASCIIFieldNames(t *testing.T) {
	type address struct {
		City string `json:"город"`
	}
	type client struct {
		Name string `json:"имяКлиента"`
	}
	ev := session.Event{
		Output:  address{City: "Москва"},
		Actions: session.EventActions{StateDelta: map[string]any{"client": client{Name: "Анна"}}},
	}
	rw := httptest.NewRecorder()
	if err := EmitJSON(rw, *EventForStream(&ev)); err != nil {
		t.Fatalf("EmitJSON() failed: %v", err)
	}
	var got map[string]any
	if err := json.Unmarshal(rw.Body.Bytes(), &got); err != nil {
		t.Fatalf("json.Unmarshal(%d-byte body) failed: %v", rw.Body.Len(), err)
	}
	if diff := cmp.Diff(map[string]any{"город": "Москва"}, got["output"]); diff != "" {
		t.Errorf("output mismatch (-want +got):\n%s", diff)
	}
	actions, ok := got["actions"].(map[string]any)
	if !ok {
		t.Fatalf("actions is %T, want map[string]any", got["actions"])
	}
	want := map[string]any{"client": map[string]any{"имя_клиента": "Анна"}}
	if diff := cmp.Diff(want, actions["state_delta"]); diff != "" {
		t.Errorf("actions.state_delta mismatch (-want +got):\n%s", diff)
	}
}

func TestEvent(t *testing.T) {
	event := session.Event{
		ID: "1",
		LongRunningToolIDs: []string{
			"1",
			"2",
		},
	}
	o, err := convertSnake("", event)
	if err != nil {
		t.Errorf("convertSnake() failed: %v", err)
	}
	if m, ok := o.(map[string]any); ok {
		if arr, ok := m["long_running_tool_ids"]; ok {
			t.Logf("long_running_tool_ids: %v %T", arr, arr)
			if arr, ok := arr.([]any); ok {
				if len(arr) == 2 {
					if arr[0] != "1" {
						t.Errorf("long_running_tool_ids[0] is not 1")
					}
					if arr[1] != "2" {
						t.Errorf("long_running_tool_ids[1] is not 2")
					}
				} else {
					t.Errorf("long_running_tool_ids is not an array of length 2")
				}
			} else {
				t.Errorf("long_running_tool_ids is not an array")
			}
		} else {
			t.Errorf("long_running_tool_ids not found")
		}
	} else {
		t.Errorf("o is not a map")
	}
}

func TestEventLogProbs(t *testing.T) {
	event := session.Event{
		ID: "1",
		LongRunningToolIDs: []string{
			"1",
			"2",
		},
		LLMResponse: model.LLMResponse{
			Content: &genai.Content{
				Parts: []*genai.Part{
					{
						Text: "Hello",
					},
				},
			},
		},
	}
	o, err := convertSnake("", event)
	if err != nil {
		t.Errorf("convertSnake() failed: %v", err)
	}
	if m, ok := o.(map[string]any); ok {
		if arr, ok := m["long_running_tool_ids"]; ok {
			t.Logf("long_running_tool_ids: %v %T", arr, arr)
			if arr, ok := arr.([]any); ok {
				if len(arr) == 2 {
					if arr[0] != "1" {
						t.Errorf("long_running_tool_ids[0] is not 1")
					}
					if arr[1] != "2" {
						t.Errorf("long_running_tool_ids[1] is not 2")
					}
				} else {
					t.Errorf("long_running_tool_ids is not an array of length 2")
				}
			} else {
				t.Errorf("long_running_tool_ids is not an array")
			}
		} else {
			t.Errorf("long_running_tool_ids not found")
		}
	} else {
		t.Errorf("o is not a map")
	}
}

func TestByteSlice(t *testing.T) {
	event := session.Event{
		ID: "1",
		LLMResponse: model.LLMResponse{
			Content: &genai.Content{
				Parts: []*genai.Part{
					{
						Text:             "hi",
						ThoughtSignature: []byte{0xDE, 0xAD, 0xBE, 0xEF},
					},
				},
			},
		},
	}
	o, err := convertSnake("", event)
	if err != nil {
		t.Fatalf("convertSnake() failed: %v", err)
	}
	m, ok := o.(map[string]any)
	if !ok {
		t.Fatalf("o is not a map: %T", o)
	}
	content, ok := m["content"].(map[string]any)
	if !ok {
		t.Fatalf("content is not a map: %T", m["content"])
	}
	parts, ok := content["parts"].([]any)
	if !ok || len(parts) != 1 {
		t.Fatalf("parts is not a 1-element slice: %v", content["parts"])
	}
	part, ok := parts[0].(map[string]any)
	if !ok {
		t.Fatalf("part is not a map: %T", parts[0])
	}
	want := "3q2+7w=="
	if got, _ := part["thought_signature"].(string); got != want {
		t.Errorf("thought_signature = %q, want %q", got, want)
	}
}

func TestByteSliceOmitEmpty(t *testing.T) {
	type A struct {
		Sig []byte `json:"sig,omitempty"`
	}
	got, err := convertSnake("", A{})
	if err != nil {
		t.Fatalf("convertSnake() failed: %v", err)
	}
	m, ok := got.(map[string]any)
	if !ok {
		t.Fatalf("got is not a map: %T", got)
	}
	if _, present := m["sig"]; present {
		t.Errorf("sig should be omitted for an empty []byte, got: %v", m["sig"])
	}
}

func TestRawMessage(t *testing.T) {
	type A struct {
		Default json.RawMessage `json:"default,omitempty"`
	}
	a := A{Default: json.RawMessage(`{"approved":false}`)}
	got, err := convertSnake("", a)
	if err != nil {
		t.Fatalf("convertSnake() failed: %v", err)
	}
	b, err := json.Marshal(got)
	if err != nil {
		t.Fatalf("json.Marshal() failed: %v", err)
	}
	want := `{"default":{"approved":false}}`
	if string(b) != want {
		t.Errorf("marshaled output = %s, want %s", b, want)
	}
}

func TestRawMessageOmitEmpty(t *testing.T) {
	type A struct {
		Default json.RawMessage `json:"default,omitempty"`
	}
	got, err := convertSnake("", A{})
	if err != nil {
		t.Fatalf("convertSnake() failed: %v", err)
	}
	m, ok := got.(map[string]any)
	if !ok {
		t.Fatalf("got is not a map: %T", got)
	}
	if _, present := m["default"]; present {
		t.Errorf("default should be omitted for an empty json.RawMessage, got: %v", m["default"])
	}
}

// TestEmitJSONSchemaSnakeCase drives public EmitJSON with a real session.Event
// carrying a jsonschema.Schema, so a json.RawMessage field can no longer make
// ConvertSnake fall back to its camelCase input unnoticed.
func TestEmitJSONSchemaSnakeCase(t *testing.T) {
	event := session.Event{
		ID: "1",
		RequestedInput: &session.RequestInput{
			InterruptID: "abc",
			ResponseSchema: &jsonschema.Schema{
				Default: json.RawMessage(`{"approved":false}`),
				Properties: map[string]*jsonschema.Schema{
					"approved": {
						Default: json.RawMessage(`true`),
					},
				},
			},
		},
	}

	rw := httptest.NewRecorder()
	if err := EmitJSON(rw, event); err != nil {
		t.Fatalf("EmitJSON() failed: %v", err)
	}

	var got map[string]any
	if err := json.Unmarshal(rw.Body.Bytes(), &got); err != nil {
		t.Fatalf("json.Unmarshal(%s) failed: %v", rw.Body.String(), err)
	}

	if _, present := got["requestedInput"]; present {
		t.Errorf("output fell back to camelCase key requestedInput: %v", got)
	}
	requestedInput, ok := got["requested_input"].(map[string]any)
	if !ok {
		t.Fatalf("requested_input missing or not an object: %v", got)
	}
	responseSchema, ok := requestedInput["response_schema"].(map[string]any)
	if !ok {
		t.Fatalf("response_schema missing or not an object: %v", requestedInput)
	}
	if diff := cmp.Diff(responseSchema["default"], map[string]any{"approved": false}); diff != "" {
		t.Errorf("response_schema.default mismatch (-got +want):\n%s", diff)
	}
	properties, ok := responseSchema["properties"].(map[string]any)
	if !ok {
		t.Fatalf("properties missing or not an object: %v", responseSchema)
	}
	approved, ok := properties["approved"].(map[string]any)
	if !ok {
		t.Fatalf("properties.approved missing or not an object: %v", properties)
	}
	if approved["default"] != true {
		t.Errorf("properties.approved.default = %v, want true", approved["default"])
	}
}

func TestEmbedded(t *testing.T) {
	type A struct {
		PublicName  string
		privateName string
	}
	input := struct{ A }{A{PublicName: "visible", privateName: "hidden"}}
	want := map[string]any{"public_name": "visible"}
	if got, err := convertSnake("", input); err != nil || !cmp.Equal(got, want) {
		t.Fatal("embedded fields should expose only exported values")
	}
}

func TestEmbeddedValues(t *testing.T) {
	type details struct{ DisplayName string }
	type Details struct{ DisplayName string }
	type Label string
	type label string
	type hiddenTime = time.Time
	type Unsupported chan int
	for _, tc := range []struct {
		name    string
		value   any
		want    map[string]any
		wantErr bool
	}{
		{
			name:  "time",
			value: struct{ time.Time }{time.UnixMicro(1_234_567)},
			want:  map[string]any{"time": 1.234567},
		},
		{
			name:  "unexported_struct",
			value: struct{ details }{details{"synthetic"}},
			want:  map[string]any{"display_name": "synthetic"},
		},
		{
			name:  "unexported_pointer",
			value: struct{ *details }{&details{"synthetic"}},
			want:  map[string]any{"display_name": "synthetic"},
		},
		{
			name:  "exported_pointer",
			value: struct{ *Details }{&Details{"synthetic"}},
			want:  map[string]any{"display_name": "synthetic"},
		},
		{
			name:  "nil_pointer",
			value: struct{ *Details }{},
			want:  map[string]any{},
		},
		{
			name:  "nested_interfaces",
			value: map[string]any{"values": []any{nil, struct{ details }{details{"synthetic"}}}},
			want:  map[string]any{"values": []any{nil, map[string]any{"display_name": "synthetic"}}},
		},
		{
			name:  "exported_scalar",
			value: struct{ Label }{"synthetic"},
			want:  map[string]any{"label": Label("synthetic")},
		},
		{
			name:  "unexported_scalar",
			value: struct{ label }{"synthetic"},
			want:  map[string]any{},
		},
		{
			name:    "unexported_time_alias",
			value:   struct{ hiddenTime }{time.Unix(1, 0)},
			wantErr: true,
		},
		{
			name:    "unsupported_embedded_type",
			value:   struct{ Unsupported }{},
			wantErr: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := convertSnake("", tc.value)
			if (err != nil) != tc.wantErr {
				t.Fatalf("conversion error present = %t, want %t", err != nil, tc.wantErr)
			}
			if tc.wantErr {
				return
			}
			if !cmp.Equal(got, tc.want) {
				t.Error("embedded fields were not preserved")
			}
		})
	}
}

func TestConvertSnakeCycles(t *testing.T) {
	type item struct{ Next *item }
	type embedded = item
	p := &struct{ *embedded }{&item{}}
	p.Next = p.embedded
	m := map[string]any{}
	m["self"] = m
	list := make([]any, 1)
	list[0] = list
	for _, tc := range []struct {
		name  string
		input any
	}{
		{"embedded_pointer", p},
		{"map", m},
		{"slice", list},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := convertSnake("", tc.input); !errors.Is(err, errSnakeCycle) {
				t.Fatal("conversion did not report a cycle")
			}
		})
	}
}

func TestConvertSnakeSharedReferences(t *testing.T) {
	shared := &struct{ Ready bool }{true}
	list := make([]any, 2)
	list[0] = shared
	list[1] = list[:1] // Same starting address as list, but a different view.
	input := []any{shared, list}
	value := map[string]any{"ready": true}
	want := []any{value, []any{value, []any{value}}}
	if got, err := convertSnake("", input); err != nil || !cmp.Equal(got, want) {
		t.Fatal("conversion did not preserve shared references")
	}
}

func TestConvertSnakeDepth(t *testing.T) {
	var input any = true
	for range 500 {
		input = []any{input}
	}
	if _, err := convertSnake("", input); !errors.Is(err, errSnakeDepth) {
		t.Fatal("conversion did not report the nesting limit")
	}
	if err := EmitJSON(httptest.NewRecorder(), input); !errors.Is(err, errSnakeDepth) {
		t.Fatal("encoding bypassed the nesting limit")
	}
}

func TestEventForStreamBoundsFallback(t *testing.T) {
	var nested any = true
	for range 500 {
		nested = []any{nested}
	}
	output := struct {
		Value  int `json:"value,string"`
		Nested any
	}{Value: 7, Nested: nested}
	if err := EmitJSON(httptest.NewRecorder(), output); !errors.Is(err, ErrEventEncoding) {
		t.Fatal("encoding accepted a too-deep fallback value")
	}
	event := &session.Event{Output: output}
	if got := EventForStream(event); got.Output != nil || event.Output == nil {
		t.Fatal("stream should omit too-deep output without changing the stored event")
	}
}

func TestOmitEmpty(t *testing.T) {
	type A struct {
		OmittableArr         []int       `json:"optional_array,omitempty"`
		MandatoryArr         []int       `json:"must_array"`
		OmmitableIntToIntMap map[int]int `json:"optional_map,omitempty"`
		MandatoryIntToIntMap map[int]int `json:"must_map"`
	}
	tests := []struct {
		name string
		a    A
		want map[string]any
	}{
		{
			name: "nil, nil, nil, nil",
			a:    A{},
			want: map[string]any{
				"must_array": []any{},
				"must_map":   map[string]any{},
			},
		},
		{
			name: "empty, nil, nil, nil",
			a: A{
				OmittableArr: []int{},
			},
			want: map[string]any{
				"must_array": []any{},
				"must_map":   map[string]any{},
			},
		},
		{
			name: "nil, [1], nil, nil",
			a: A{
				OmittableArr: []int{1},
			}, want: map[string]any{
				"must_array": []any{},
				"must_map":   map[string]any{},
				"optional_array": []any{
					int64(1),
				},
			},
		},
	}
	for _, tc := range tests {
		got, err := convertSnake("", tc.a)
		if err != nil {
			t.Errorf("convertSnake() failed: %v", err)
		}
		diff := cmp.Diff(got, tc.want)
		if diff != "" {
			t.Errorf("convertSnake() = %v, want %v, diff: \n%v", got, tc.want, diff)
		}
	}
}

func TestTimeFractionalSeconds(t *testing.T) {
	// Verify microsecond resolution is preserved (e.g., matching adkrest UnixMicro / 1e6)
	tm := time.UnixMicro(1733040000123456) // 1733040000.123456
	got, err := convertSnake("", tm)
	if err != nil {
		t.Fatalf("convertSnake() failed: %v", err)
	}

	gotFloat, ok := got.(float64)
	if !ok {
		t.Fatalf("convertSnake(time.Time) returned %T (%v), want float64", got, got)
	}

	want := 1733040000.123456
	if gotFloat != want {
		t.Errorf("convertSnake(time.Time) = %v, want %v", gotFloat, want)
	}

	// Verify whole-second timestamps
	tmWhole := time.Unix(1700000000, 0)
	gotWhole, err := convertSnake("", tmWhole)
	if err != nil {
		t.Fatalf("convertSnake() failed for whole second: %v", err)
	}
	if gotFloatWhole, ok := gotWhole.(float64); !ok || gotFloatWhole != 1700000000.0 {
		t.Errorf("convertSnake(whole second) = %v, want 1700000000.0", gotWhole)
	}

	// Verify EmitJSON serialization output
	event := session.Event{
		ID:        "event-1",
		Timestamp: time.UnixMicro(1733040000123456),
	}
	rw := httptest.NewRecorder()
	if err := EmitJSON(rw, event); err != nil {
		t.Fatalf("EmitJSON() failed: %v", err)
	}

	var jsonMap map[string]any
	if err := json.Unmarshal(rw.Body.Bytes(), &jsonMap); err != nil {
		t.Fatalf("json.Unmarshal(%s) failed: %v", rw.Body.String(), err)
	}

	ts, ok := jsonMap["timestamp"].(float64)
	if !ok {
		t.Fatalf("timestamp missing or not float64 in JSON: %v", jsonMap)
	}
	if ts != want {
		t.Errorf("EmitJSON timestamp = %v, want %v", ts, want)
	}
}
