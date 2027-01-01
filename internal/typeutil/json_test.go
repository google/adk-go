// Copyright 2027 Google LLC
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

package typeutil_test

import (
	"math"
	"testing"

	"google.golang.org/adk/v2/internal/typeutil"
)

func TestMarshalJSONNoHTMLEscape(t *testing.T) {
	got, err := typeutil.MarshalJSONNoHTMLEscape(map[string]any{"a": "<b>&\n"})
	if err != nil {
		t.Fatalf("MarshalJSONNoHTMLEscape() error = %v", err)
	}
	if want := `{"a":"<b>&\n"}`; string(got) != want {
		t.Errorf("MarshalJSONNoHTMLEscape() = %q, want %q", got, want)
	}

	if _, err := typeutil.MarshalJSONNoHTMLEscape(math.NaN()); err == nil {
		t.Error("MarshalJSONNoHTMLEscape(NaN) error = nil, want an error")
	}
}
