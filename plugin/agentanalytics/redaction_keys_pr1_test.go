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

package agentanalytics

import (
	"strings"
	"testing"
)

func TestRedactionP1PercentEncodedJSONKeys(t *testing.T) {
	runInParallel(t)
	t.Run("encoded sensitive keys fail closed", func(t *testing.T) {
		checkRedaction(t, []redactionCase{
			{
				"percent-encoded password JSON key fails closed",
				`{"note":"password=\"x\"","pass%77ord":"S3CR3T","request_id":"r17"}`,
				redactedSensitiveTextPlaceholder,
			},
			{
				"percent-encoded api key JSON key fails closed",
				`{"note":"password=\"x\"","api%5fkey":"S3CR3T","request_id":"r17"}`,
				redactedSensitiveTextPlaceholder,
			},
		})
	})
}

func TestRedactionP1ValidJSONPreserved(t *testing.T) {
	runInParallel(t)
	// These valid documents are preserved by main; object-key settlement must
	// not turn harmless key text into a whole-document placeholder.
	for _, in := range []string{
		`{"error":"invalid_token","bearer token":"expired"}`,
		`{"error":{"password: must be 8 chars":["x"]}}`,
	} {
		if got := redactErrorMessage(in); got != in {
			t.Errorf("redactErrorMessage(%q) = %q, want it preserved", in, got)
		}
	}
	// A primitive leaf at depth 50 is not itself a container. The deepest leaf
	// keeps main's redaction output instead of rejecting the whole document.
	in := strings.Repeat(`{"a":`, 49) + `"ok"` + strings.Repeat(`}`, 49)
	want := strings.Repeat(`{"a":`, 49) + `"` + maxDepthPlaceholder + `"` + strings.Repeat(`}`, 49)
	if got := redactErrorMessage(in); got != want {
		t.Errorf("redactErrorMessage(49-level JSON) = %q, want %q", got, want)
	}
}

func TestRedactionP1LibpqBackslashValues(t *testing.T) {
	runInParallel(t)
	t.Run("libpq backslash-quoted values", func(t *testing.T) {
		checkRedaction(t, []redactionCase{
			{
				"escaped apostrophe in password",
				`connect failed: host=db password='it\'s x' dbname=catalog`,
				`connect failed: host=db password=[REDACTED] dbname=catalog`,
			},
			{
				"escaped apostrophe keeps DSN parameter",
				`host=db password='it\'s x' dbname=catalog`,
				`host=db password=[REDACTED] dbname=catalog`,
			},
			{
				"escaped apostrophe then tab in libpq value",
				"password='it\\'s\tx' dbname=catalog",
				"password=[REDACTED] dbname=catalog",
			},
			{
				"escaped apostrophe then comma in libpq value",
				"password='it\\'s,x' dbname=catalog",
				"password=[REDACTED] dbname=catalog",
			},
		})
	})
}

func TestRedactionP1MetricKeysStayReadable(t *testing.T) {
	runInParallel(t)
	kept := []redactionCase{
		{"usage counters", "prompt_token_count=10 candidates_token_count=5 total_token_count=15 thoughts_token_count=4 cached_content_token_count=3 tool_use_prompt_token_count=2", ""},
		{"usage counters in JSON", `{"prompt_token_count":10,"candidates_token_count":5,"total_token_count":15,"thoughts_token_count":4,"cached_content_token_count":3,"tool_use_prompt_token_count":2}`, ""},
		{"usage metadata JSON", `{"usage_metadata":{"prompt_token_count":10,"candidates_token_count":5,"total_token_count":15}}`, ""},
	}
	for i := range kept {
		kept[i].want = kept[i].in
	}
	checkRedaction(t, kept)
}

// TestTextKeyPrefixSpansMetricAllocs checks that dense non-sensitive metric
// assignments do not allocate a span per candidate.
func TestTextKeyPrefixSpansMetricAllocs(t *testing.T) {
	if raceEnabled {
		t.Skip("allocation count is inflated under -race")
	}
	diag := "password=SECRET " + strings.Repeat("metric_one=1 ", 1<<13)
	if allocs := testing.AllocsPerRun(5, func() { _ = textKeyPrefixSpans(diag) }); allocs > 2 {
		t.Errorf("textKeyPrefixSpans allocs = %.0f, want <= 2", allocs)
	}
}
