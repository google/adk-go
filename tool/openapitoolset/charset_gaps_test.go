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

package openapitoolset_test

import (
	"net/http"
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/tool/openapitoolset"
	"google.golang.org/adk/v2/tool/toolauth"
)

// The Content-Type forms that name a charset, and the charset names that
// need a rewrite, each decode a non-2xx body the way the charset says.
func TestRun_ErrorBodyCharsetHeaderFormsAndNames(t *testing.T) {
	tests := []struct {
		name        string
		contentType string
		body        string
		wantText    string
	}{
		{name: "upper-case parameter name", contentType: "text/plain; Charset=iso-8859-1", body: "\xe9", wantText: "é"},
		{name: "spaces around the equals sign", contentType: "text/plain; charset = iso-8859-1", body: "\xe9", wantText: "é"},
		{name: "escaped quote does not close the quoted parameter", contentType: `text/plain; x="a\"; charset=utf-8"; charset=iso-8859-1`, body: "\xe9", wantText: "é"},
		{name: "unterminated quote hides the charset", contentType: `text/plain; x="a; charset=iso-8859-1`, body: "\xe9", wantText: "\uFFFD"},
		{name: "trailing dot keeps the name unknown", contentType: "text/plain; charset=iso-8859-1.", body: "\xe9", wantText: "\uFFFD"},
		{name: "cp1250", contentType: "text/plain; charset=cp1250", body: "\xe8", wantText: "č"},
		{name: "cp1251", contentType: "text/plain; charset=cp1251", body: "\xcf\xf0\xe8", wantText: "При"},
		{name: "cp1253", contentType: "text/plain; charset=cp1253", body: "\xe1", wantText: "α"},
		{name: "cp1254", contentType: "text/plain; charset=cp1254", body: "\xfd", wantText: "ı"},
		{name: "cp1255", contentType: "text/plain; charset=cp1255", body: "\xe0", wantText: "א"},
		{name: "cp1256", contentType: "text/plain; charset=cp1256", body: "\xc7", wantText: "ا"},
		{name: "cp1257", contentType: "text/plain; charset=cp1257", body: "\xe0", wantText: "ą"},
		{name: "cp1258", contentType: "text/plain; charset=cp1258", body: "\xe0", wantText: "à"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := replyServer(t, http.StatusNotFound, tc.contentType, tc.body)
			got, err := opTool(t, srv.URL, "/r", "get", map[string]any{}).Run(toolContext(t), map[string]any{})
			wantResult(t, got, err, execErr("x", "Status Code: 404, "+tc.wantText))
		})
	}
}

// More 2xx bodies in UTF-16 and UTF-32: each byte order with and without a
// mark, the two-byte forms, a character outside the basic plane, and bodies
// that are not valid in the encoding their first bytes name.
func TestRun_SuccessBodyJSONEncodingsAndInvalidSequences(t *testing.T) {
	const (
		utf16BEBody   = "\x00{\x00\"\x00a\x00\"\x00:\x00\"\x00\xe9\x00\"\x00}"
		utf32LEBody   = "{\x00\x00\x00\"\x00\x00\x00a\x00\x00\x00\"\x00\x00\x00:\x00\x00\x00\"\x00\x00\x00\xe9\x00\x00\x00\"\x00\x00\x00}\x00\x00\x00"
		utf16LEEmoji  = "{\x00\"\x00a\x00\"\x00:\x00\"\x00=\xd8\x00\xde\"\x00}\x00"
		utf16BEEmoji  = "\xfe\xff\x00{\x00\"\x00a\x00\"\x00:\x00\"\xd8=\xde\x00\x00\"\x00}"
		utf32BEEmoji  = "\x00\x00\x00{\x00\x00\x00\"\x00\x00\x00a\x00\x00\x00\"\x00\x00\x00:\x00\x00\x00\"\x00\x01\xf6\x00\x00\x00\x00\"\x00\x00\x00}"
		utf16Odd      = "{\x00\"\x00a"
		utf16CutPair  = "{\x00\x00\xd8"
		utf32Truncate = "{\x00\x00\x00\""
		utf32Surr     = "{\x00\x00\x00\x00\xd8\x00\x00"
		utf16OddJSON  = "{\x00\"\x00a\x00\"\x00:\x001\x00}\x00X"
		utf16Lone     = "{\x00\"\x00a\x00\"\x00:\x00\"\x00\x00\xd8x\x00\"\x00}\x00"
		utf32SurrJSON = "{\x00\x00\x00\"\x00\x00\x00a\x00\x00\x00\"\x00\x00\x00:\x00\x00\x00\"\x00\x00\x00" +
			"\x00\xd8\x00\x00" + "\"\x00\x00\x00}\x00\x00\x00"
	)
	tests := []struct {
		name string
		body string
		want map[string]any
	}{
		{name: "UTF-16BE without a mark", body: utf16BEBody, want: map[string]any{"a": "é"}},
		{name: "UTF-16BE with a mark", body: "\xfe\xff" + utf16BEBody, want: map[string]any{"a": "é"}},
		{name: "UTF-32LE without a mark", body: utf32LEBody, want: map[string]any{"a": "é"}},
		{name: "UTF-32BE with a mark", body: "\x00\x00\xfe\xff\x00\x00\x00{\x00\x00\x00\"\x00\x00\x00a\x00\x00\x00\"\x00\x00\x00:\x00\x00\x00\"\x00\x00\x00\xe9\x00\x00\x00\"\x00\x00\x00}", want: map[string]any{"a": "é"}},
		{name: "two-byte UTF-16LE", body: "1\x00", want: map[string]any{"result": 1.0}},
		{name: "two-byte UTF-16BE", body: "\x001", want: map[string]any{"result": 1.0}},
		{name: "UTF-16LE surrogate pair", body: utf16LEEmoji, want: map[string]any{"a": "😀"}},
		{name: "UTF-16BE surrogate pair with a mark", body: utf16BEEmoji, want: map[string]any{"a": "😀"}},
		{name: "UTF-32BE character above the basic plane", body: utf32BEEmoji, want: map[string]any{"a": "😀"}},
		{name: "UTF-16 odd length", body: utf16Odd, want: map[string]any{"text": utf16Odd}},
		{name: "UTF-16 high surrogate at the end", body: utf16CutPair, want: map[string]any{"text": "{\x00\x00\uFFFD"}},
		{name: "UTF-32 length not a multiple of four", body: utf32Truncate, want: map[string]any{"text": utf32Truncate}},
		{name: "UTF-16 odd length after a complete document", body: utf16OddJSON, want: map[string]any{"text": utf16OddJSON}},
		{name: "UTF-16 high surrogate followed by a letter", body: utf16Lone, want: map[string]any{"text": "{\x00\"\x00a\x00\"\x00:\x00\"\x00\x00\uFFFDx\x00\"\x00}\x00"}},
		{name: "UTF-32 surrogate value inside a string", body: utf32SurrJSON, want: map[string]any{"text": "{\x00\x00\x00\"\x00\x00\x00a\x00\x00\x00\"\x00\x00\x00:\x00\x00\x00\"\x00\x00\x00\x00\uFFFD\x00\x00\"\x00\x00\x00}\x00\x00\x00"}},
		{name: "UTF-32 surrogate value", body: utf32Surr, want: map[string]any{"text": "{\x00\x00\x00\x00\uFFFD\x00\x00"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := replyServer(t, http.StatusOK, "application/json", tc.body)
			got, err := opTool(t, srv.URL, "/r", "get", map[string]any{}).Run(toolContext(t), map[string]any{})
			wantResult(t, got, err, tc.want)
		})
	}
}

// A cookie value that holds one bare control character is refused with the
// error map, as a value that holds several is.
func TestRun_CookieValueRefusedForSingleControlCharacter(t *testing.T) {
	for name, value := range map[string]string{"CR": "a\rb", "LF": "a\nb", "unit separator": "a\x1fb"} {
		t.Run(name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			got, err := opTool(t, srv.URL, "/p", "get", cookieOp("c")).Run(toolContext(t), map[string]any{"c": value})
			wantResult(t, got, err, execErr("x", "Cookie parameter 'c' must not contain ';', spaces, non-ASCII characters or control characters."))
			srv.wantNoRequests(t)
		})
	}
}

// A declared cookie parameter that shares the credential's name is replaced
// by the credential in its own position, and the credential's value is not
// checked even then.
func TestRun_CredentialCookieReplacesSameNamedParameterInPlace(t *testing.T) {
	tests := []struct {
		name     string
		declared []string
		args     map[string]any
		key      string
		want     []string
	}{
		{name: "parameter declared last", declared: []string{"pref", "session"}, args: map[string]any{"pref": "p", "session": "mine"}, key: "KEY", want: []string{"pref=p; session=KEY"}},
		{name: "credential value with a semicolon", declared: []string{"session"}, args: map[string]any{"session": "mine"}, key: "a;b", want: []string{"session=a;b"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			got, err := cookieKeyTool(t, srv.URL, cookieOp(tc.declared...), "session", tc.key).Run(toolContext(t), tc.args)
			wantResult(t, got, err, okResult)
			if diff := cmp.Diff(tc.want, srv.only(t).header.Values("Cookie")); diff != "" {
				t.Errorf("Cookie header mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Only an API key credential sent in a cookie makes the tool drop a Cookie
// header parameter: a key in the query or in a header leaves it alone.
func TestRun_CookieHeaderParameterKeptBesideNonCookieCredential(t *testing.T) {
	for _, in := range []string{"query", "header"} {
		t.Run(in, func(t *testing.T) {
			srv := newAPIServer(t, nil)
			rt := newTool(t, openapitoolset.ToolConfig{
				Name: "x", Endpoint: openapitoolset.Endpoint{BaseURL: srv.URL, Path: "/p", Method: "get"}, Operation: cookieAndHeaderOp("a"),
				AuthScheme:                &toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: in, Name: "key"},
				AuthCredential:            &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "KEY"},
				AllowPrivateNetworkAccess: true,
			})
			got, err := rt.Run(toolContext(t), map[string]any{"a": "1", "cookie": "z=9"})
			wantResult(t, got, err, okResult)
			if diff := cmp.Diff([]string{"z=9"}, srv.only(t).header.Values("Cookie")); diff != "" {
				t.Errorf("Cookie header mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
