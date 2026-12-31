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

package fileuriinternal

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"
)

func TestFilter(t *testing.T) {
	const uri = "gs://bucket/a.pdf"
	file := &genai.Part{FileData: &genai.FileData{FileURI: uri, MIMEType: "application/pdf", DisplayName: "a.pdf"}}
	denied := genai.NewPartFromText(`[File reference not loaded: name="a.pdf", mime="application/pdf"]`)
	for _, tc := range []struct {
		name  string
		admit func(Request) bool
		want  *genai.Part
	}{
		{name: "admitted", admit: func(Request) bool { return true }, want: file},
		{name: "denied", admit: func(Request) bool { return false }, want: denied},
		{name: "nil admit denies", admit: nil, want: denied},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got *genai.Part
			func() {
				defer func() {
					if r := recover(); r != nil {
						t.Fatalf("Filter() panicked: %v", r)
					}
				}()
				got = Filter(file, tc.admit, nil)
			}()
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("Filter() (-want +got):\n%s", diff)
			}
		})
	}
}

func TestFilter_NilPart(t *testing.T) {
	if got := Filter(nil, func(Request) bool { return false }, nil); got != nil {
		t.Errorf("Filter(nil) = %+v, want nil", got)
	}
}
