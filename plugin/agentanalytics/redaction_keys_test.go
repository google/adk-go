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

func TestRedactionEncodedJSONKeys(t *testing.T) {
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
			{
				"standalone percent-encoded password key fails closed",
				`{"pass%77ord":"S3CR3T","request_id":"r17"}`,
				redactedSensitiveTextPlaceholder,
			},
			{
				"standalone percent-encoded api key fails closed",
				`{"api%5fkey":"S3CR3T","request_id":"r17"}`,
				redactedSensitiveTextPlaceholder,
			},
			{
				"nested object encoded key fails closed",
				`{"a":{"pass%77ord":"S3CR3T"}}`,
				redactedSensitiveTextPlaceholder,
			},
			{
				"array object encoded key fails closed",
				`[{"pass%77ord":"S3CR3T"}]`,
				redactedSensitiveTextPlaceholder,
			},
			{
				"temp-prefixed encoded assignment key fails closed",
				`{"temp:pass%77ord=SECRET123":1}`,
				redactedSensitiveTextPlaceholder,
			},
		})
	})
	t.Run("benign encoded key stays readable", func(t *testing.T) {
		checkRedaction(t, []redactionCase{
			{
				"encoded page token key with a benign value",
				`{"next%5fpage%5ftoken":"abc"}`,
				`{"next%5fpage%5ftoken":"abc"}`,
			},
		})
	})
	t.Run("encoded temp JSON key stays fail-closed in redactErrorMessage", func(t *testing.T) {
		in := `{"temp:cache%20item":"x","request_id":"r17"}`
		if got := redactErrorMessage(in); got != redactedSensitiveTextPlaceholder {
			t.Errorf("redactErrorMessage(%q) = %q, want %q", in, got, redactedSensitiveTextPlaceholder)
		}
	})
}

func TestRedactionValidJSONPreserved(t *testing.T) {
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

func TestRedactionLibpqBackslashValues(t *testing.T) {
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
			{
				"escaped apostrophe then semicolon keeps sibling fields",
				`password='it\'s;x' dbname=catalog`,
				`password=[REDACTED] dbname=catalog`,
			},
			{
				"escaped apostrophe then ampersand keeps sibling fields",
				`password='it\'s&x' dbname=catalog`,
				`password=[REDACTED] dbname=catalog`,
			},
			{
				"psql subject stays readable around dropped quotes",
				`psql "host=db user=u password='a\' b'" failed: exit 1`,
				`psql "host=db user=u password='[REDACTED]'" failed: exit 1`,
			},
			{
				"escaped apostrophe with vertical tab keeps quote",
				"password='it\\'s\vx' dbname=catalog",
				"password='[REDACTED]' dbname=catalog",
			},
			{
				"escaped apostrophe with NUL keeps quote",
				"password='it\\'s\x00x' dbname=catalog",
				"password='[REDACTED]' dbname=catalog",
			},
			{
				"double-quoted value with escaped apostrophe control",
				`password="it\'s x" dbname=catalog`,
				`password="[REDACTED]" dbname=catalog`,
			},
		})
	})
}

func TestRedactionMetricKeysStayReadable(t *testing.T) {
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

func TestRedactionStackedTempValues(t *testing.T) {
	runInParallel(t)
	checkRedaction(t, []redactionCase{
		{
			"stacked temp slash segment is classified",
			`password=temp:a:b/c: S3CR3T`,
			`password=[REDACTED]`,
		},
		{
			"stacked temp at-sign segment is classified",
			"credentials:\n  temp:session:user@host: S3CR3T",
			`credentials:[REDACTED]`,
		},
		{
			"stacked temp space segment is classified",
			`password="temp:a b": S3CR3T`,
			`password="[REDACTED]"`,
		},
		{
			"folded non-ASCII prefix still reaches the temp branch",
			`password=İtemp:a/b: SECRET`,
			`password=[REDACTED]`,
		},
	})
}

// TestTextKeyPrefixSpansMetricAllocs checks that dense non-sensitive metric
// assignments and timestamp/colon-metric logs do not allocate a span per
// candidate, and that an early temp: prefix only creates a bounded window.
func TestTextKeyPrefixSpansMetricAllocs(t *testing.T) {
	if raceEnabled {
		t.Skip("allocation count is inflated under -race")
	}
	t.Run("dense metric assignments", func(t *testing.T) {
		diag := "password=SECRET " + strings.Repeat("metric_one=1 ", 1<<13)
		if spans := textKeyPrefixSpans(diag); len(spans) != 1 {
			t.Fatalf("textKeyPrefixSpans(metric log) created %d spans, want 1", len(spans))
		}
		if allocs := testing.AllocsPerRun(5, func() { _ = textKeyPrefixSpans(diag) }); allocs > 2 {
			t.Errorf("textKeyPrefixSpans allocs = %.0f, want <= 2", allocs)
		}
	})
	t.Run("timestamps and colon scoped metrics", func(t *testing.T) {
		diag := strings.Repeat("2026-12-28T12:34:56Z gcp:bq:slot_ms=10 ", 1<<12)
		if spans := textKeyPrefixSpans(diag); len(spans) != 0 {
			t.Fatalf("textKeyPrefixSpans(timestamp/colon metric log) created %d spans, want 0", len(spans))
		}
		if allocs := testing.AllocsPerRun(5, func() { _ = textKeyPrefixSpans(diag) }); allocs > 2 {
			t.Errorf("textKeyPrefixSpans allocs = %.0f, want <= 2", allocs)
		}
	})
	t.Run("early temp prefix has a bounded window", func(t *testing.T) {
		token := "2026-12-28T12:34:56Z gcp:bq:slot_ms=10 "
		small := "temp:a:b: " + strings.Repeat(token, 8)
		large := "temp:a:b: " + strings.Repeat(token, 1<<12)
		if smallSpans, largeSpans := len(textKeyPrefixSpans(small)), len(textKeyPrefixSpans(large)); largeSpans != smallSpans || largeSpans > 32 {
			t.Errorf("textKeyPrefixSpans spans after early temp: small=%d large=%d, want equal and <= 32", smallSpans, largeSpans)
		}
		if allocs := testing.AllocsPerRun(5, func() { _ = textKeyPrefixSpans(large) }); allocs > 8 {
			t.Errorf("textKeyPrefixSpans allocs after early temp = %.0f, want <= 8", allocs)
		}
	})
}
