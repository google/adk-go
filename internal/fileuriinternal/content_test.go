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
	"context"
	"testing"

	"github.com/google/go-cmp/cmp"
	"go.opentelemetry.io/otel/attribute"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"
)

func TestCheckContent_SkipsWarn(t *testing.T) {
	var warned, noted int
	old := Warn
	Warn = func(context.Context, string) { warned++ }
	t.Cleanup(func() { Warn = old })
	check := func(ctx context.Context, p *genai.Part) *genai.Part {
		noted++
		ReportDenied(ctx, p.FileData.FileURI)
		return genai.NewPartFromText("denied")
	}
	recorder := tracetest.NewSpanRecorder()
	ctx, span := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder)).Tracer("test").Start(t.Context(), "check")
	in := &genai.Content{Parts: []*genai.Part{{FileData: &genai.FileData{FileURI: "gs://secret-bucket/x.pdf"}}}}
	CheckContent(ctx, in, check)
	span.End()
	if noted != 1 || warned != 0 {
		t.Errorf("CheckContent: %d denials reported, Warn called %d times, want 1 and 0", noted, warned)
	}
	// Skipping Warn must not skip the span event.
	var events []string
	for _, ev := range recorder.Ended()[0].Events() {
		if diff := cmp.Diff([]attribute.KeyValue{attribute.String("uri_scheme", "gs")}, ev.Attributes, cmp.Comparer(func(a, b attribute.Value) bool { return a.Emit() == b.Emit() })); diff != "" {
			t.Errorf("event %s attributes (-want +got):\n%s", ev.Name, diff)
		}
		events = append(events, ev.Name)
	}
	if diff := cmp.Diff([]string{DeniedEvent}, events); diff != "" {
		t.Errorf("span events under CheckContent (-want +got):\n%s", diff)
	}
	ReportDenied(t.Context(), "gs://b/x.pdf")
	if warned != 1 {
		t.Errorf("ReportDenied outside CheckContent: Warn called %d times, want 1", warned)
	}
}

func TestCheckContent(t *testing.T) {
	deny := func(_ context.Context, p *genai.Part) *genai.Part {
		if p.FileData == nil {
			return p
		}
		return genai.NewPartFromText("denied")
	}
	ctx := t.Context()

	if got := CheckContent(ctx, nil, deny); got != nil {
		t.Errorf("CheckContent(nil) = %+v, want nil", got)
	}

	textOnly := genai.NewContentFromText("hello", genai.RoleUser)
	if got := CheckContent(ctx, textOnly, deny); got != textOnly {
		t.Error("CheckContent() copied content it did not change")
	}

	text := &genai.Part{Text: "Summarize"}
	file := &genai.Part{FileData: &genai.FileData{FileURI: "gs://b/x.pdf"}}
	tail := &genai.Part{Text: "thanks"}
	in := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{text, file, tail}}
	got := CheckContent(ctx, in, deny)
	if got == in || in.Parts[1] != file || file.FileData == nil {
		t.Fatal("CheckContent() modified its input")
	}
	if got.Role != genai.RoleUser || len(got.Parts) != 3 || got.Parts[0] != text || got.Parts[2] != tail || got.Parts[1].Text != "denied" {
		t.Errorf("CheckContent() = %+v, want the file part replaced and the others kept", got.Parts)
	}
}
