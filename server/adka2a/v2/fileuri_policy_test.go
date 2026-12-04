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
	"context"
	"log/slog"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"unicode/utf8"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/log"
	"github.com/google/go-cmp/cmp"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"golang.org/x/text/unicode/norm"
	"google.golang.org/genai"
)

func fileDataPart(uri string) *genai.Part {
	return &genai.Part{FileData: &genai.FileData{FileURI: uri, MIMEType: "application/pdf", DisplayName: "report.pdf"}}
}

const reportPlaceholder = `[A2A file reference not loaded: name="report.pdf", mime="application/pdf"]`

// admitted reports whether policy lets uri through CheckPart unchanged.
func admitted(t *testing.T, policy *FileURIPolicy, uri string) bool {
	t.Helper()
	in := fileDataPart(uri)
	got := policy.CheckPart(t.Context(), in)
	switch {
	case got == in:
		return true
	case got.Text == reportPlaceholder && got.FileData == nil:
		return false
	default:
		t.Fatalf("CheckPart(%q) = %+v, want the part or the placeholder", uri, got)
		return false
	}
}

// neverSafe are URIs every policy denies, AllowAllFileURIs included.
var neverSafe = []string{
	"",
	// Each denied scheme with a host, so only the scheme list denies it.
	"file://fileserver/share/a.pdf",
	"data://x.example.com/a",
	"javascript://x.example.com/a",
	"jar://x.example.com/a",
	"blob://x.example.com/a",
	"about://x.example.com/a",
	"http://metadata.goog/computeMetadata/v1/",
	"gs://bu cket/a.pdf",
	"gs://bücket/a.pdf",
	"gs://bucket/a\tb.pdf",
	"gs://bucket/a\x7fb.pdf",
	"gs://bucket/a\xffb.pdf",
	"gs://bucket/50%.pdf",
	"gs://bucket/my report/../secret.pdf",
	"gs://bucket/a b%2Fc.pdf",
	"gs://bucket/a b%2e%2e/c.pdf",
	"gs://bucket/a b/%2E%2E/c.pdf",
	"gs://bucket/a\u202eb.pdf",
	"gs://bucket/a\u200bb.pdf",
	"gs://bucket/a\u0085b.pdf",
	"gs://bucket/caf\xc3%A9.pdf",
	"gs://bucket/caf%C3\xa9.pdf",
	"https://example.com/a.pdf?50%",
	"https://example.com/a.pdf?x=%ZZ",
	"https://example.com/a%C2%85b.pdf",
	"https://example.com/a%C2%9Fb.pdf",
	"s3://localhost:80:80/a.pdf",
	"s3://127.0.0.1:80:80/a.pdf",
	"s3://::1/a.pdf",
	"http://localhost.localdomain/a.pdf",
	"http://ip6-localhost/a.pdf",
	"http://ip6-loopback/a.pdf",
	"http://metadata.google/computeMetadata/v1/",
	"http://instance-data/latest/",
	"http://instance-data.ec2.internal/latest/",
	"file:///etc/passwd",
	"data:text/plain;base64,aGk=",
	"javascript:alert(1)",
	"ftp://files.example.com/a.pdf",
	"jar:https://example.com/a.jar!/x",
	"gs:///no-bucket/a.pdf",
	"https://user:pass@example.com/a.pdf",
	"https://localhost/a.pdf",
	"https://api.localhost/a.pdf",
	"http://metadata.google.internal/computeMetadata/v1/",
	"http://metadata/computeMetadata/v1/",
	"http://169.254.169.254/latest/",
	"http://[::1]/a.pdf",
	"http://[fe80::1%25en0]/a.pdf",
	"https://ex%61mple.com/a.pdf",
	"http://2130706433/a.pdf",
	"http://0x7f000001/a.pdf",
	"http://127.1/a.pdf",
	"https://example.com./a.pdf",
	"https://exämple.com/a.pdf",
	"https://example.com/a b.pdf",
	"https://example.com/a\\b.pdf",
	"https://example.com/a\n.pdf",
	"gs://bucket/../other/a.pdf",
	"gs://bucket/./a.pdf",
	"gs://bucket/%2e%2e/a.pdf",
	"gs://bucket/a%2fb.pdf",
	"gs://bucket/a%5cb.pdf",
	"gs://bucket/a%252e.pdf",
	"gs://bucket/a%00.pdf",
	"https://example.com/..;/a.pdf",
	"https://example.com/public/..%2Fprivate/a.pdf",
	"https://example.com/public/%2F../private/a.pdf",
	"https://example.com/public/..%2f",
	"https://example.com/..%3B/a.pdf",
	"https://example.com/.%3b/a.pdf",
	"https://ex%25ample.com/a.pdf",
	"//example.com/a.pdf",
	"ws://127.0.0.1/x",
	"s3://2130706433/x",
	"https://files.example.com/public%2fsecret{",
	"https://example.com/a|b.pdf",
	"https://example.com/a^b.pdf",
	"https://example.com/a`b.pdf",
	`https://example.com/a"b.pdf`,
	"https://example.com/a<b>.pdf",
	"https://example.com/a{b}.pdf",
	"https://example.com/public/%c0%ae%c0%ae/a.pdf",
	"https://example.com/public/%EF%BC%8E%EF%BC%8E/a.pdf",
	"https://example.com/a%ff.pdf",
	"https://example.com/a>b.pdf",
	"https://example.com/a}b.pdf",
	"https://example.com/public/%E2%80%A4%E2%80%A4/a.pdf",
	"https://example.com/public/%EF%B9%92%EF%B9%92/a.pdf",
	"https://example.com/public/%E2%80%A5/a.pdf",
	"https://example.com/public/%E2%80%A6/a.pdf",
	"https://example.com/public/%EF%B8%99/a.pdf",
	"https://example.com/public/%EF%B8%B0/a.pdf",
	"https://example.com/public/..%EF%BC%8Fprivate/a.pdf",
	"https://example.com/public/..%EF%B9%A8private/a.pdf",
	"https://example.com/public/..%EF%BC%BCprivate/a.pdf",
	"https://ex%C3%A4mple.com/a.pdf",
	"http://%EF%BC%91%EF%BC%92%EF%BC%97%EF%BC%8E0%EF%BC%8E0%EF%BC%8E1/a.pdf",
	"https://example.com/public/..%CD%BE/a.pdf",
	"https://example.com/public/..%EF%B8%94/a.pdf",
	"https://example.com/public/..%EF%B9%94/a.pdf",
	"https://example.com/public/..%EF%BC%9B/a.pdf",
	"https://example.com/public/%EF%B9%AA2e%EF%B9%AA2e/a.pdf",
	"https://example.com/public/%EF%BC%852e%EF%BC%852e/a.pdf",
	"https://example.com/public/..%EF%B8%96/a.pdf",
	"https://example.com/public/..%EF%B9%96/a.pdf",
	"https://example.com/public/..%EF%BC%9F/a.pdf",
	"https://example.com/public/..%EF%B9%9F/a.pdf",
	"https://example.com/public/..%EF%BC%83/a.pdf",
	"https://example.com/public/..%E2%81%87/a.pdf",
	"http://metadata.google.interna%C5%82/x",
	"http://local%C4%A5ost/a.pdf",
	"gs://Bucket/a.pdf",
	"gs://bucket:443/a.pdf",
	"gs://bucket/a.pdf?generation=1",
	"gs://bucket/a.pdf#x",
	"gs://bucket/a.pdf?",
	"gs://bucket/a.pdf#",
	"gs://b/a.pdf",
	"mailto:a@example.com",
	"/relative/a.pdf",
	"https://example.com/" + strings.Repeat("a", 2100),
}

func TestFileURIPolicy_DefaultDenies(t *testing.T) {
	t.Setenv(fileURIAllowAllEnv, "")
	var policy *FileURIPolicy
	for _, uri := range []string{
		"gs://other-bucket/sessions/s1/report.pdf",
		"https://files.example.com/report.pdf",
		"http://files.example.com/report.pdf",
		"files/abc123",
		"artifact://apps/app/users/u/artifacts/f/versions/1",
	} {
		if admitted(t, policy, uri) {
			t.Errorf("default policy admitted %q, want denied", uri)
		}
	}
}

func TestFileURIPolicy_EnvVar(t *testing.T) {
	for _, value := range []string{"1", "true", "TRUE", "True"} {
		t.Run(value, func(t *testing.T) {
			t.Setenv(fileURIAllowAllEnv, value)
			var policy *FileURIPolicy
			for _, uri := range []string{"gs://bucket/a.pdf", "https://example.com/a.pdf", "files/abc123"} {
				if !admitted(t, policy, uri) {
					t.Errorf("default policy with %s=%s denied %q, want admitted", fileURIAllowAllEnv, value, uri)
				}
			}
			for _, uri := range neverSafe {
				if admitted(t, policy, uri) {
					t.Errorf("default policy with %s=%s admitted never-safe %q", fileURIAllowAllEnv, value, uri)
				}
			}
		})
	}
	// Values are not trimmed: an operator who quotes one with a space gets the
	// deny default.
	for _, value := range []string{"", "0", "false", "yes", " true", "true ", " 1", "01"} {
		t.Run("off/"+value, func(t *testing.T) {
			t.Setenv(fileURIAllowAllEnv, value)
			var policy *FileURIPolicy
			if admitted(t, policy, "gs://bucket/a.pdf") {
				t.Errorf("default policy with %s=%q admitted a URI", fileURIAllowAllEnv, value)
			}
		})
	}
	t.Run("loses to a policy in code", func(t *testing.T) {
		t.Setenv(fileURIAllowAllEnv, "true")
		policy, err := AllowFileURIPrefixes("gs://docs/")
		if err != nil {
			t.Fatal(err)
		}
		if admitted(t, policy, "gs://uploads/a.pdf") {
			t.Error("the env var widened a policy set in code")
		}
		if admitted(t, FileURIPredicate(nil), "gs://uploads/a.pdf") {
			t.Error("the env var widened a nil predicate")
		}
		if admitted(t, &FileURIPolicy{}, "gs://uploads/a.pdf") {
			t.Error("the env var widened the zero-value policy")
		}
	})
}

func TestFileURIPolicy_LengthLimit(t *testing.T) {
	policy := AllowAllFileURIs()
	for _, base := range []string{"https://example.com/", "gs://bucket/"} {
		for _, tc := range []struct {
			n    int
			want bool
		}{{2047, true}, {2048, true}, {2049, false}} {
			uri := base + strings.Repeat("a", tc.n-len(base))
			if got := admitted(t, policy, uri); got != tc.want {
				t.Errorf("AllowAllFileURIs admitted a %d-byte %s URI = %v, want %v", tc.n, base, got, tc.want)
			}
		}
	}
}

func TestAllowAllFileURIs(t *testing.T) {
	policy := AllowAllFileURIs()
	for _, uri := range []string{
		"gs://my-bucket/a/b.pdf",
		"gs://my.bucket_1/a.pdf",
		"https://files.example.com/a.pdf?sig=x",
		"http://files.example.com:8080/a.pdf",
		"HTTPS://Files.Example.com/a.pdf",
		"https://example.com/a%20b.pdf",
		"https://example.com/a%2Fb.pdf",
		"https://example.com/a%2F.b/v1..2.pdf",
		"gs://123456789/a.pdf",
		"gs://bucket/app/u/s/my report.pdf/0",
		"gs://bucket/app/u/s/résumé.txt/0",
		"gs://bucket/app/u/s/資料．pdf/0",
		"gs://0x-shared/a.pdf",
		"https://example.com/%E5%A0%B1%E5%91%8A.pdf",
		"gs://bucket/%E8%B3%87%E6%96%99%EF%BC%8Epdf",
		"files/abc-123",
	} {
		if !admitted(t, policy, uri) {
			t.Errorf("AllowAllFileURIs denied %q, want admitted", uri)
		}
	}
	for _, uri := range append(neverSafe, "s3://bucket/a.pdf", "artifact://apps/app/users/u/artifacts/f/versions/1", "files/ABC") {
		if admitted(t, policy, uri) {
			t.Errorf("AllowAllFileURIs admitted %q, want denied", uri)
		}
	}
}

func TestAllowFileURIPrefixes(t *testing.T) {
	policy, err := AllowFileURIPrefixes("gs://my-bucket/uploads/", "https://files.example.com/public/", "s3://bucket/x/")
	if err != nil {
		t.Fatalf("AllowFileURIPrefixes() error = %v", err)
	}
	for _, uri := range []string{
		"gs://my-bucket/uploads/a.pdf",
		"gs://my-bucket/uploads/sub/dir/a.pdf",
		"https://files.example.com/public/a.pdf",
		"https://FILES.example.com/public/a.pdf?sig=1",
		"HTTPS://files.example.com/public/a.pdf",
		"GS://my-bucket/uploads/a.pdf",
		"Gs://my-bucket/uploads/a.pdf",
		"s3://bucket/x/a.pdf",
	} {
		if !admitted(t, policy, uri) {
			t.Errorf("prefix policy denied %q, want admitted", uri)
		}
	}
	for _, uri := range append(neverSafe,
		"gs://my-bucket/uploads",
		"gs://my-bucket/uploads-old/a.pdf",
		"gs://my-bucket-2/uploads/a.pdf",
		"gs://my-bucket/other/a.pdf",
		"gs://my-bucket/Uploads/a.pdf",
		"GS://my-bucket/other/a.pdf",
		"GS://my-bucket-2/uploads/a.pdf",
		"gs://my-bucket/uploads/../secrets/a.pdf",
		"gs://my-bucket/uploads/%2e%2e/secrets/a.pdf",
		"s3://bucket/x/%EF%BC%8E%EF%BC%8E/a.pdf",
		"s3://bucket/x/a%2Fb.pdf",
		"https://files.example.com/public/../private/a.pdf",
		"https://files.example.com.evil.com/public/a.pdf",
		"https://evil.com/files.example.com/public/a.pdf",
		"https://files.example.com:8443/public/a.pdf",
		"http://files.example.com/public/a.pdf",
		"https://user@files.example.com/public/a.pdf",
		"files/abc123",
	) {
		if admitted(t, policy, uri) {
			t.Errorf("prefix policy admitted %q, want denied", uri)
		}
	}
}

func TestAllowFileURIPrefixes_Invalid(t *testing.T) {
	for _, prefixes := range [][]string{
		nil,
		{"gs://my-bucket/uploads"},
		{"gs://my-bucket/uploads/", "https://example.com/a?x=1/"},
		{"https://example.com/a/#frag"},
		{"file:///tmp/"},
		{"https://localhost/"},
		{"files/abc123"},
		{"gs://my-bucket/../x/"},
		{"https://example.com/a/..%2F/"},
		{"gs://my-bucket/a/?"},
		{"gs://my-bucket/a/#"},
		{"https://example.com/a/#"},
		{"https://example.com/a/?"},
		{"ws://10.0.0.1/x/"},
		{"gs://my-bucket/a/", ""},
		{"not a url/"},
	} {
		policy, err := AllowFileURIPrefixes(prefixes...)
		if err == nil {
			t.Errorf("AllowFileURIPrefixes(%q) = %v, want an error", prefixes, policy)
			continue
		}
		for _, prefix := range prefixes {
			if prefix != "" && strings.Contains(err.Error(), prefix) {
				t.Errorf("AllowFileURIPrefixes(%q) error %q echoes the prefix", prefixes, err)
			}
		}
	}
}

func TestAllowFileURIPrefixes_UnicodeHost(t *testing.T) {
	policy, err := AllowFileURIPrefixes("https://files.example.com/public/", "https://files.example.co.uk/public/")
	if err != nil {
		t.Fatalf("AllowFileURIPrefixes() error = %v", err)
	}
	// U+017F folds to "s" and U+212A to "k" under Unicode case folding.
	for _, uri := range []string{"https://file%C5%BF.example.com/public/a.pdf", "https://files.example.co.u%E2%84%AA/public/a.pdf"} {
		if admitted(t, policy, uri) {
			t.Errorf("prefix policy admitted %q, want denied", uri)
		}
	}
}

func TestAllowFileURIPrefixes_NumericBucket(t *testing.T) {
	policy, err := AllowFileURIPrefixes("gs://123456789/")
	if err != nil {
		t.Fatalf("AllowFileURIPrefixes() error = %v", err)
	}
	if !admitted(t, policy, "gs://123456789/a.pdf") {
		t.Error("prefix policy denied a file in a numeric bucket")
	}
}

func TestAllowFileURIPrefixes_GCSArtifactNames(t *testing.T) {
	// ADK's GCS artifact service builds gs://bucket/app/user/session/name/version
	// with the name kept literal.
	policy, err := AllowFileURIPrefixes("gs://bucket/app/u/", "gs://bucket/my docs/")
	if err != nil {
		t.Fatalf("AllowFileURIPrefixes() error = %v", err)
	}
	for uri, want := range map[string]bool{
		"gs://bucket/app/u/s/my report.pdf/0": true,
		"gs://bucket/app/u/s/résumé.txt/0":    true,
		"gs://bucket/my docs/a.pdf":           true,
		"gs://bucket/my docs2/a.pdf":          false,
		"gs://bucket/my%20docs/a.pdf":         false,
		"gs://bucket/app/u/s/x%20y.pdf/0":     true,
		"gs://bucket/app/%75/s/x y.pdf/0":     false,
		"gs://bucket/app/u%2Fs/x y.pdf/0":     false,
		"GS://bucket/app/u/s/x y.pdf/0":       true,
		"gs://bucket/app/other/s/a.pdf/0":     false,
	} {
		if got := admitted(t, policy, uri); got != want {
			t.Errorf("prefix policy admitted %q = %v, want %v", uri, got, want)
		}
	}
}

func TestFileURIPolicy_LogsDenials(t *testing.T) {
	t.Setenv(fileURIAllowAllEnv, "")
	var buf bytes.Buffer
	ctx := log.AttachLogger(t.Context(), slog.New(slog.NewTextHandler(&buf, nil)))
	var policy *FileURIPolicy
	policy.CheckPart(ctx, fileDataPart("gs://secret-bucket/a.pdf"))
	policy.CheckPart(ctx, &genai.Part{Text: "no file"})
	got := buf.String()
	if strings.Count(got, "\n") != 1 || !strings.Contains(got, "level=WARN") || !strings.Contains(got, "uri_scheme=gs") {
		t.Errorf("log = %q, want one WARN line with uri_scheme=gs", got)
	}
	if strings.Contains(got, "secret") {
		t.Errorf("log %q reveals the URI", got)
	}
}

func TestPathLookalikes_MatchesNFKC(t *testing.T) {
	var want []rune
	for r := rune(utf8.RuneSelf); r <= utf8.MaxRune; r++ {
		if !utf8.ValidRune(r) {
			continue
		}
		n := norm.NFKC.String(string(r))
		if n != string(r) && n != "" && strings.Trim(n, `./\;%?#`) == "" {
			want = append(want, r)
		}
	}
	got := []rune(pathLookalikes)
	slices.Sort(got)
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("pathLookalikes differs from the runes whose NFKC form is only path delimiters (-want +got):\n%s", diff)
	}
}

func TestFileURIPredicate(t *testing.T) {
	var allow atomic.Bool
	var asked []FileURIRequest
	var mu sync.Mutex
	type ctxKey struct{}
	policy := FileURIPredicate(func(ctx context.Context, req FileURIRequest) bool {
		if ctx.Value(ctxKey{}) != "caller" {
			t.Errorf("predicate got a context without the caller's value")
		}
		mu.Lock()
		asked = append(asked, req)
		mu.Unlock()
		return allow.Load()
	})
	admitted := func(t *testing.T, policy *FileURIPolicy, uri string) bool {
		t.Helper()
		in := fileDataPart(uri)
		return policy.CheckPart(context.WithValue(t.Context(), ctxKey{}, "caller"), in) == in
	}
	if admitted(t, policy, "gs://bucket/a.pdf") {
		t.Error("predicate policy admitted a URI while the predicate returns false")
	}
	allow.Store(true)
	if !admitted(t, policy, "gs://bucket/a.pdf") {
		t.Error("predicate policy denied a URI after the predicate started returning true")
	}
	for _, uri := range neverSafe {
		if admitted(t, policy, uri) {
			t.Errorf("predicate policy admitted never-safe %q", uri)
		}
	}
	want := []FileURIRequest{
		{URI: "gs://bucket/a.pdf", MIMEType: "application/pdf", Name: "report.pdf"},
		{URI: "gs://bucket/a.pdf", MIMEType: "application/pdf", Name: "report.pdf"},
	}
	if diff := cmp.Diff(want, asked); diff != "" {
		t.Errorf("predicate calls (-want +got):\n%s", diff)
	}
	if admitted(t, FileURIPredicate(nil), "gs://bucket/a.pdf") {
		t.Error("FileURIPredicate(nil) admitted a URI")
	}
}

func TestFileURIPolicy_Placeholder(t *testing.T) {
	t.Setenv(fileURIAllowAllEnv, "")
	var policy *FileURIPolicy
	tests := []struct {
		name, fileName, mimeType, want string
	}{
		{"plain", "report.pdf", "application/pdf", reportPlaceholder},
		{"empty", "", "", `[A2A file reference not loaded: name="", mime=""]`},
		{"quotes and backslashes", `a"b\c.pdf`, `text/"x"`, `[A2A file reference not loaded: name="abc.pdf", mime="text/x"]`},
		{"line breaks", "a\nb\u2028c\td.pdf", "text/plain\r", `[A2A file reference not loaded: name="a b c d.pdf", mime="text/plain "]`},
		{"long", strings.Repeat("é", 200), "text/plain", `[A2A file reference not loaded: name="` + strings.Repeat("é", 128) + `", mime="text/plain"]`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			const uri = "gs://secret-bucket/secret/path.pdf"
			got, err := policy.ToGenAIPart(t.Context(), &a2a.Part{Content: a2a.URL(uri), MediaType: tc.mimeType, Filename: tc.fileName})
			if err != nil {
				t.Fatalf("ToGenAIPart() error = %v", err)
			}
			if got.Text != tc.want || got.FileData != nil {
				t.Errorf("ToGenAIPart() = %+v, want text %q", got, tc.want)
			}
			if strings.Contains(got.Text, "secret") {
				t.Errorf("placeholder %q echoes the URI", got.Text)
			}
		})
	}
}

func TestFileURIPolicy_KeepsOtherParts(t *testing.T) {
	t.Setenv(fileURIAllowAllEnv, "")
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

func TestFileURIPolicy_FunctionResponseFiles(t *testing.T) {
	policy, err := AllowFileURIPrefixes("gs://ok-bucket/")
	if err != nil {
		t.Fatal(err)
	}
	in := &genai.Part{FunctionResponse: &genai.FunctionResponse{
		ID:   "call-1",
		Name: "fetch",
		Parts: []*genai.FunctionResponsePart{
			{FileData: &genai.FunctionResponseFileData{FileURI: "gs://ok-bucket/a.png", MIMEType: "image/png"}},
			{FileData: &genai.FunctionResponseFileData{FileURI: "gs://other-bucket/b.png", MIMEType: "image/png"}},
			{InlineData: &genai.FunctionResponseBlob{Data: []byte("x"), MIMEType: "image/png"}},
		},
	}}
	before := cmp.Diff(nil, in)
	got := policy.CheckPart(t.Context(), in)
	want := &genai.Part{FunctionResponse: &genai.FunctionResponse{
		ID:   "call-1",
		Name: "fetch",
		Parts: []*genai.FunctionResponsePart{
			{FileData: &genai.FunctionResponseFileData{FileURI: "gs://ok-bucket/a.png", MIMEType: "image/png"}},
			{InlineData: &genai.FunctionResponseBlob{Data: []byte("x"), MIMEType: "image/png"}},
		},
	}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("CheckPart() (-want +got):\n%s", diff)
	}
	if after := cmp.Diff(nil, in); after != before || len(in.FunctionResponse.Parts) != 3 ||
		in.FunctionResponse.Parts[1].FileData.FileURI != "gs://other-bucket/b.png" {
		t.Error("CheckPart() modified its input")
	}

	allowed := &genai.Part{FunctionResponse: &genai.FunctionResponse{Name: "fetch", Parts: []*genai.FunctionResponsePart{
		{FileData: &genai.FunctionResponseFileData{FileURI: "gs://ok-bucket/a.png"}},
	}}}
	if got := policy.CheckPart(t.Context(), allowed); got != allowed {
		t.Error("CheckPart() copied a function response it had nothing to remove from")
	}

	withNil := &genai.Part{FunctionResponse: &genai.FunctionResponse{Name: "fetch", Parts: []*genai.FunctionResponsePart{
		nil,
		{FileData: &genai.FunctionResponseFileData{FileURI: "gs://other-bucket/b.png"}},
	}}}
	if got := policy.CheckPart(t.Context(), withNil); len(got.FunctionResponse.Parts) != 1 || got.FunctionResponse.Parts[0] != nil {
		t.Errorf("CheckPart() with a nil function response part = %+v, want only the nil part kept", got.FunctionResponse.Parts)
	}

	// A part carrying both an admitted file and a function response still has
	// the function response checked.
	both := &genai.Part{
		FileData: &genai.FileData{FileURI: "gs://ok-bucket/a.png"},
		FunctionResponse: &genai.FunctionResponse{Name: "fetch", Parts: []*genai.FunctionResponsePart{
			{FileData: &genai.FunctionResponseFileData{FileURI: "gs://other-bucket/b.png"}},
		}},
	}
	got = policy.CheckPart(t.Context(), both)
	if got.FileData == nil || got.FileData.FileURI != "gs://ok-bucket/a.png" || len(got.FunctionResponse.Parts) != 0 {
		t.Errorf("CheckPart() with file data and a function response = %+v, want the denied file dropped", got)
	}
}

func TestFileURIPolicy_SpanEvent(t *testing.T) {
	t.Setenv(fileURIAllowAllEnv, "")
	recorder := tracetest.NewSpanRecorder()
	ctx, span := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder)).Tracer("test").Start(t.Context(), "request")
	var policy *FileURIPolicy
	for _, uri := range []string{
		"gs://secret-bucket/a.pdf", "files/abc123", "s3://secret/a.pdf",
		"http://secret.example.com/a.pdf", "https://secret.example.com/a.pdf", "https:secret.example.com",
	} {
		policy.CheckPart(ctx, fileDataPart(uri))
	}
	policy.CheckPart(ctx, &genai.Part{Text: "no file"})
	span.End()

	spans := recorder.Ended()
	if len(spans) != 1 {
		t.Fatalf("got %d spans, want 1", len(spans))
	}
	var got []string
	for _, ev := range spans[0].Events() {
		if ev.Name != fileURIDeniedEvent {
			t.Errorf("unexpected event %q", ev.Name)
		}
		for _, attr := range ev.Attributes {
			if strings.Contains(attr.Value.Emit(), "secret") || strings.Contains(attr.Value.Emit(), "abc123") {
				t.Errorf("event attribute %s = %q reveals the URI", attr.Key, attr.Value.Emit())
			}
			got = append(got, string(attr.Key)+"="+attr.Value.Emit())
		}
	}
	want := []string{
		"uri_scheme=gs", "uri_scheme=files_api", "uri_scheme=other",
		"uri_scheme=http", "uri_scheme=https", "uri_scheme=other",
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("event attributes (-want +got):\n%s", diff)
	}
}

func TestFileURIPolicy_ConcurrentUse(t *testing.T) {
	policy, err := AllowFileURIPrefixes("gs://ok-bucket/")
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for i := range 16 {
		wg.Go(func() {
			for range 100 {
				uri := "gs://ok-bucket/a.pdf"
				if i%2 == 1 {
					uri = "gs://other-bucket/a.pdf"
				}
				got := policy.CheckPart(t.Context(), fileDataPart(uri))
				if (got.FileData != nil) != (i%2 == 0) {
					t.Errorf("CheckPart(%q) = %+v", uri, got)
					return
				}
			}
		})
	}
	wg.Wait()
}
