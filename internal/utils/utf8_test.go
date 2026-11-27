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

package utils

import "testing"

func TestDecodeUTF8(t *testing.T) {
	tests := []struct {
		name string
		in   []byte
		want string
	}{
		{
			name: "nil_slice",
			in:   nil,
			want: "",
		},
		{
			name: "empty_slice",
			in:   []byte{},
			want: "",
		},
		{
			name: "valid_utf8_ascii_and_multibyte",
			in:   []byte("hello 世界 🌍"),
			want: "hello 世界 🌍",
		},
		{
			name: "preserves_utf8_bom",
			in:   []byte("\xef\xbb\xbfhello"),
			want: "\uFEFFhello",
		},
		{
			name: "preserves_crlf_and_lone_cr",
			in:   []byte("line1\r\nline2\rline3\n"),
			want: "line1\r\nline2\rline3\n",
		},
		{
			name: "single_invalid_byte",
			in:   []byte("out\r\n\xff"),
			want: "out\r\n\uFFFD",
		},
		{
			name: "truncated_three_byte_maximal_subpart_single_replacement",
			in:   []byte("err\r\xe4\xbdA"),
			want: "err\r\uFFFDA",
		},
		{
			name: "truncated_four_byte_maximal_subpart_single_replacement",
			in:   []byte("\xf0\x9f\x98!"),
			want: "\uFFFD!",
		},
		{
			name: "two_distinct_invalid_lead_bytes",
			in:   []byte{0xff, 0xfe},
			want: "\uFFFD\uFFFD",
		},
		{
			name: "overlong_two_byte_sequence_two_subparts",
			in:   []byte{0xc0, 0xaf},
			want: "\uFFFD\uFFFD",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := DecodeUTF8(tc.in); got != tc.want {
				t.Errorf("DecodeUTF8(%x) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}
}
