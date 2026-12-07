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

package adka2a

import (
	"bytes"
	"log/slog"
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/log"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"
)

func TestToGenAIPartWithPolicy_LogsDenials(t *testing.T) {
	t.Setenv(allowAllEnv, "")
	var buf bytes.Buffer
	ctx := log.AttachLogger(t.Context(), slog.New(slog.NewTextHandler(&buf, nil)))
	if _, err := ToGenAIPartWithPolicy(ctx, a2a.NewFileURLPart("gs://secret-bucket/a.pdf", "application/pdf"), nil); err != nil {
		t.Fatal(err)
	}
	if _, err := ToGenAIPartWithPolicy(ctx, a2a.NewTextPart("no file"), nil); err != nil {
		t.Fatal(err)
	}
	got := buf.String()
	if strings.Count(got, "\n") != 1 || !strings.Contains(got, "level=WARN") || !strings.Contains(got, "uri_scheme=gs") {
		t.Errorf("log = %q, want one WARN line with uri_scheme=gs", got)
	}
	if strings.Contains(got, "secret") {
		t.Errorf("log %q reveals the URI", got)
	}
}

func TestToGenAIParts_DefaultPolicy(t *testing.T) {
	t.Setenv(allowAllEnv, "")
	got, err := ToGenAIParts([]*a2a.Part{
		a2a.NewTextPart("before"),
		a2a.NewFileURLPart("gs://bucket/a.pdf", "application/pdf"),
		{Content: a2a.Raw("bytes"), MediaType: "text/plain"},
		a2a.NewTextPart("after"),
	})
	if err != nil {
		t.Fatalf("ToGenAIParts() error = %v", err)
	}
	want := []*genai.Part{
		{Text: "before"},
		{Text: `[A2A file reference not loaded: name="", mime="application/pdf"]`},
		{InlineData: &genai.Blob{Data: []byte("bytes"), MIMEType: "text/plain"}},
		{Text: "after"},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("ToGenAIParts() (-want +got):\n%s", diff)
	}
}
