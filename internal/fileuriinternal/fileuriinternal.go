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

// Package fileuriinternal holds what server/fileuri shares with the A2A
// packages that apply its policies, without exporting it from server/fileuri.
//
// The init function in server/fileuri sets [Admit] and [AdmitDefault], so
// they are nil in a program that does not import it. The init function in
// server/adka2a/v2 sets [Warn], because server/fileuri does not depend on
// a2a-go and so cannot reach the logger an A2A server attaches to a context.
package fileuriinternal

import (
	"context"
	"fmt"
	"regexp"
	"strings"
	"unicode"

	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genai"
)

// Request has the fields of fileuri.Request, so the two convert into each
// other.
type Request struct {
	URI      string
	MIMEType string
	Name     string
}

// Admit reports whether policy, a *fileuri.Policy (nil for the default),
// admits req. ctx is passed to the policy's predicate, if it has one.
var Admit func(ctx context.Context, policy any, req Request) bool

// AdmitDefault is the default policy's decision. That policy never calls a
// predicate, so it needs no context.
var AdmitDefault func(Request) bool

// Warn logs that a file URI with the given scheme class was denied. Nil logs
// nothing.
var Warn func(ctx context.Context, scheme string)

// DeniedEvent is the span event recorded for each denied file URI.
const DeniedEvent = "a2a.file_uri_denied"

// FilesAPIName matches a Gemini Files API name, the other form a FileData URI
// takes besides a URL.
var FilesAPIName = regexp.MustCompile(`^files/[a-z0-9-]{1,64}$`)

// Filter returns part, or a copy of it with each file admit rejects replaced:
// file data becomes the placeholder text, and a file in a function response
// is dropped from it. part itself is never modified. denied, if not nil, is
// called with the URI of each file admit rejects.
func Filter(part *genai.Part, admit func(Request) bool, denied func(uri string)) *genai.Part {
	if part == nil || (part.FileData == nil && (part.FunctionResponse == nil || len(part.FunctionResponse.Parts) == 0)) {
		return part
	}
	if fd := part.FileData; fd != nil && !admit(Request{URI: fd.FileURI, MIMEType: fd.MIMEType, Name: fd.DisplayName}) {
		if denied != nil {
			denied(fd.FileURI)
		}
		return Placeholder(fd.DisplayName, fd.MIMEType)
	}
	fr := part.FunctionResponse
	if fr == nil || len(fr.Parts) == 0 {
		return part
	}
	var kept []*genai.FunctionResponsePart
	for i, frp := range fr.Parts {
		if frp == nil || frp.FileData == nil ||
			admit(Request{URI: frp.FileData.FileURI, MIMEType: frp.FileData.MIMEType, Name: frp.FileData.DisplayName}) {
			if kept != nil {
				kept = append(kept, frp)
			}
			continue
		}
		if denied != nil {
			denied(frp.FileData.FileURI)
		}
		if kept == nil {
			kept = make([]*genai.FunctionResponsePart, i, len(fr.Parts))
			copy(kept, fr.Parts[:i])
		}
	}
	if kept == nil {
		return part
	}
	frCopy := *fr
	frCopy.Parts = kept
	partCopy := *part
	partCopy.FunctionResponse = &frCopy
	return &partCopy
}

// ReportDenied records a denied file URI: a warning through [Warn] and an
// event on the span in ctx, if there is one. Both carry the URI's scheme
// class, never the URI.
func ReportDenied(ctx context.Context, uri string) {
	scheme := SchemeClass(uri)
	if Warn != nil {
		Warn(ctx, scheme)
	}
	trace.SpanFromContext(ctx).AddEvent(DeniedEvent, trace.WithAttributes(attribute.String("uri_scheme", scheme)))
}

// SchemeClass names a URI's scheme for telemetry without revealing the URI:
// gs, http, https, files_api or other.
func SchemeClass(uri string) string {
	if FilesAPIName.MatchString(uri) {
		return "files_api"
	}
	scheme, _, ok := strings.Cut(uri, "://")
	switch strings.ToLower(scheme) {
	case "gs", "http", "https":
		if ok {
			return strings.ToLower(scheme)
		}
	}
	return "other"
}

// Placeholder is the text part that replaces a denied file part. It matches
// ADK Java's, so agents written in either see the same text.
func Placeholder(name, mimeType string) *genai.Part {
	return genai.NewPartFromText(fmt.Sprintf(`[A2A file reference not loaded: name="%s", mime="%s"]`,
		sanitizePlaceholderValue(name), sanitizePlaceholderValue(mimeType)))
}

// sanitizePlaceholderValue keeps a caller-chosen value from breaking out of
// its quotes or adding lines: quotes and backslashes are removed, control and
// line separator characters become spaces, and the result is cut to 128
// characters.
func sanitizePlaceholderValue(s string) string {
	var b strings.Builder
	n := 0
	for _, r := range s {
		if n == 128 {
			break
		}
		switch {
		case r == '"' || r == '\\':
			continue
		case unicode.IsControl(r) || r == '\u2028' || r == '\u2029':
			r = ' '
		}
		b.WriteRune(r)
		n++
	}
	return b.String()
}
