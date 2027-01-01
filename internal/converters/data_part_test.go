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

package converters

import (
	"testing"

	"google.golang.org/genai"
)

func TestDataPartJSON(t *testing.T) {
	for _, tc := range []struct {
		name   string
		blob   *genai.Blob
		want   string
		wantOK bool
	}{
		{name: "a data part", blob: DataPartBlob([]byte(`{"available":7}`)), want: `{"available":7}`, wantOK: true},
		{name: "no blob"},
		{name: "a text file", blob: &genai.Blob{MIMEType: "text/plain", Data: []byte("blue mugs")}},
		{name: "the start tag alone", blob: &genai.Blob{MIMEType: "text/plain", Data: []byte("<a2a_datapart_json>{}")}},
		{name: "the end tag alone", blob: &genai.Blob{MIMEType: "text/plain", Data: []byte("{}</a2a_datapart_json>")}},
		{name: "another type", blob: &genai.Blob{MIMEType: "text/html", Data: []byte("<a2a_datapart_json>{}</a2a_datapart_json>")}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := DataPartJSON(tc.blob)
			if ok != tc.wantOK {
				t.Fatalf("DataPartJSON() ok = %v, want %v", ok, tc.wantOK)
			}
			if ok && string(got) != tc.want {
				t.Errorf("DataPartJSON() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestDataPartsText(t *testing.T) {
	data := func(jsons ...string) []*genai.Part {
		var parts []*genai.Part
		for _, j := range jsons {
			parts = append(parts, &genai.Part{InlineData: DataPartBlob([]byte(j))})
		}
		return parts
	}
	for _, tc := range []struct {
		name  string
		parts []*genai.Part
		want  string
	}{
		{name: "no parts"},
		{name: "one", parts: data(`{"available":7}`), want: `{"available":7}`},
		{name: "several", parts: data(`{"available":7}`, `["blue","green"]`, `false`), want: "{\"available\":7}\n[\"blue\",\"green\"]\nfalse"},
		{name: "a thought", parts: []*genai.Part{{InlineData: DataPartBlob([]byte(`{"draft":true}`)), Thought: true}}},
		{name: "a text file", parts: []*genai.Part{nil, {InlineData: &genai.Blob{MIMEType: "text/plain", Data: []byte("blue mugs")}}}},
		{name: "no answer", parts: data(`{}`, `null`, `{"thoughtSignature":"c2ln"}`, `not json`)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := DataPartsText(tc.parts); got != tc.want {
				t.Errorf("DataPartsText() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestHasAnswer(t *testing.T) {
	for _, tc := range []struct {
		data string
		want bool
	}{
		// Nothing but fields of a part that carry no answer.
		{data: `{}`},
		{data: `{"thought":true}`},
		{data: `{"thought": true, "thoughtSignature": "c2ln"}`},
		{data: `{"thought":true,"thoughtSignature":"c2ln","partMetadata":{"k":"v"}}`},
		{data: `{"toolCall":{"id":"1"}}`},
		{data: `{"toolResponse":{"id":"1"}}`},
		{data: `{"thought":true,"toolCall":{"id":"1"}}`},
		// Another field next to them.
		{data: `{"thought":true,"answer":1}`, want: true},
		{data: `{"toolCall":{"id":"1"},"answer":1}`, want: true},
		// The same names, but not the values a part has.
		{data: `{"thought":false}`, want: true},
		{data: `{"thought":"true"}`, want: true},
		{data: `{"thoughtSignature":7}`, want: true},
		{data: `{"thoughtSignature":null}`, want: true},
		{data: `{"partMetadata":[]}`, want: true},
		{data: `{"toolCall":"555-0100"}`, want: true},
		{data: `{"toolResponse":true}`, want: true},
	} {
		t.Run(tc.data, func(t *testing.T) {
			if got := hasAnswer([]byte(tc.data)); got != tc.want {
				t.Errorf("hasAnswer(%s) = %v, want %v", tc.data, got, tc.want)
			}
		})
	}
}
