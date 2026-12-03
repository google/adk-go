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
	"context"
	"errors"
	"fmt"
	"net/url"
	"os"
	"regexp"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/log"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genai"
)

// fileURIAllowAllEnv names the environment variable that makes the default
// (nil) policy behave as AllowAllFileURIs.
const fileURIAllowAllEnv = "ADK_A2A_ALLOW_ALL_FILE_URIS"

// fileURIDeniedEvent is the span event recorded for each denied file URI.
const fileURIDeniedEvent = "a2a.file_uri_denied"

// filesAPIName matches a Gemini Files API name, the other form a FileData URI
// takes besides a URL.
var filesAPIName = regexp.MustCompile(`^files/[a-z0-9-]{1,64}$`)

// gcsBucket matches a Cloud Storage bucket name.
var gcsBucket = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]$`)

// FileURIPolicy decides which file URIs in incoming A2A parts reach the model.
//
// A model backend fetches a file URI with the agent's own credentials: on
// Vertex AI, the project's service agent reads gs:// objects. A URI chosen by
// an A2A caller, or by a remote agent the agent talks to, would otherwise let
// that party have the model read anything the agent can read. A policy applies
// to file parts with a URI, and to the file data inside a function response.
// Parts with inline bytes are not affected.
//
// A file part whose URI the policy denies reaches the model as a text
// placeholder that names the file's name and MIME type, never its URI:
//
//	[A2A file reference not loaded: name="report.pdf", mime="application/pdf"]
//
// A denied file inside a function response is dropped from it. Denying never
// fails the request. Each denial logs a warning through the a2a-go log package
// (the logger attached to the context, or slog's default) and adds an event
// named "a2a.file_uri_denied" to the span in the context, if there is one.
// Both carry the URI's scheme (gs, http, https, files_api or other) and never
// the URI itself.
//
// A nil *FileURIPolicy is the default. It denies every URI, unless the
// ADK_A2A_ALLOW_ALL_FILE_URIS environment variable is "1" or "true" when a part
// is converted, in which case it behaves as [AllowAllFileURIs]. The variable is
// a rollback switch for operators: it never affects a policy set in code. The
// zero value, &FileURIPolicy{}, is a policy set in code that denies every URI.
//
// Every policy denies a URI that cannot be checked safely, even under
// [AllowAllFileURIs] or [FileURIPredicate]: one with a scheme such as file or
// data, no host, user info, a port on a gs:// URI, a query or fragment on a
// gs:// URI, a localhost or cloud metadata host name (the same list as ADK
// Java), an IP address as host (gs:// bucket names excepted), a host with more
// than one colon, a host that is not plain ASCII, also when percent-encoded, a
// space or a non-ASCII character (except in the path
// of a gs:// URI, where Cloud Storage object names keep them literally, as
// long as they are not control or invisible formatting characters), a
// control character, a backslash, one of the characters "<>^`{|}, a literal
// "%" that does not start an escape, or a dot segment, also when an
// encoded "/" or ";" delimits it. In its path, it denies an encoded dot,
// backslash, percent sign or control character, an encoded "/" on a scheme
// other than http and https, escapes that do not decode to UTF-8, and, except
// on gs:// URIs, characters whose Unicode compatibility form is made only of
// dots, slashes, backslashes, semicolons, percent signs, question marks or
// number signs, such as the fullwidth full stop. Host names are not
// resolved, so a DNS name that points at a denied address is not caught.
//
// A FileURIPolicy is immutable and safe for concurrent use.
type FileURIPolicy struct {
	allowAll bool
	prefixes []fileURIPrefix
	allow    func(context.Context, FileURIRequest) bool
}

// FileURIRequest describes a file URI a [FileURIPolicy] is asked about. Its
// fields come from the A2A part, so they are untrusted input.
type FileURIRequest struct {
	// URI is the file URI as the part carries it.
	URI string
	// MIMEType is the media type the part declares, if any.
	MIMEType string
	// Name is the file name the part declares, if any.
	Name string
}

type fileURIPrefix struct {
	scheme, host, path string
}

// AllowFileURIPrefixes returns a policy that admits the URIs under one of the
// given prefixes and denies the rest. A prefix is a URL with a scheme, a host
// and a path that ends in "/", and no query or fragment, such as
// "gs://my-bucket/uploads/" or "https://files.example.com/public/". A URI is
// under a prefix when its scheme and host are the same, ignoring case, and its
// path starts with the prefix's path: as written for gs://, whose object names
// are literal, and percent-encoded for other schemes. So
// "gs://my-bucket/uploads/" admits neither "gs://my-bucket/uploads-old/x" nor
// "gs://my-bucket-2/uploads/x".
//
// Admit only locations whose every file any caller may read: a caller can name
// any file under a prefix. It returns an error naming the index of the
// first prefix that is not valid, or when there is none.
func AllowFileURIPrefixes(prefixes ...string) (*FileURIPolicy, error) {
	if len(prefixes) == 0 {
		return nil, errors.New("AllowFileURIPrefixes: no prefix given")
	}
	p := &FileURIPolicy{prefixes: make([]fileURIPrefix, 0, len(prefixes))}
	for i, prefix := range prefixes {
		u, path, kind, ok := parseFileURI(prefix)
		switch {
		case !ok || kind != fileURIKindURL:
			return nil, fmt.Errorf("AllowFileURIPrefixes: prefix at index %d is not a URL that can be checked safely", i)
		case strings.ContainsAny(prefix, "?#"):
			return nil, fmt.Errorf("AllowFileURIPrefixes: prefix at index %d has a query or fragment", i)
		case !strings.HasSuffix(path, "/"):
			return nil, fmt.Errorf("AllowFileURIPrefixes: prefix at index %d has a path that does not end in /", i)
		}
		p.prefixes = append(p.prefixes, fileURIPrefix{scheme: u.Scheme, host: u.Host, path: path})
	}
	return p, nil
}

// AllowAllFileURIs returns a policy that admits every gs, http and https URI
// and every Gemini Files API name ("files/abc123"), which is how file parts
// were converted before policies existed. URIs that cannot be checked safely
// stay denied (see [FileURIPolicy]), and so do other schemes: admit those with
// [AllowFileURIPrefixes] or [FileURIPredicate].
func AllowAllFileURIs() *FileURIPolicy {
	return &FileURIPolicy{allowAll: true}
}

// FileURIPredicate returns a policy that admits a URI when allow returns true.
// allow is called for each file URI that can be checked safely, possibly from
// many goroutines at once, so it must be safe for concurrent use. It receives
// the context of the conversion: on the A2A server path, the request's
// context, which carries the a2asrv call context and so the caller. It can
// read state the application updates, which lets the allowed set change while
// the agent runs. A nil allow denies every URI.
func FileURIPredicate(allow func(context.Context, FileURIRequest) bool) *FileURIPolicy {
	return &FileURIPolicy{allow: allow}
}

// ToGenAIPart converts part like the package-level [ToGenAIPart], with p
// deciding which file URIs reach the model. A custom [A2APartConverter] can
// call it for the parts it does not convert itself.
func (p *FileURIPolicy) ToGenAIPart(ctx context.Context, part *a2a.Part) (*genai.Part, error) {
	parts, err := toGenAIPartsUnchecked([]*a2a.Part{part})
	if err != nil {
		return nil, err
	}
	return p.CheckPart(ctx, parts[0]), nil
}

// CheckPart returns part, or part with each file URI p denies replaced: a
// file data part becomes the placeholder text, and a denied file in a function
// response is dropped from a copy of it. part itself is never modified. Use it
// on parts that code other than [FileURIPolicy.ToGenAIPart] produced from A2A
// input.
func (p *FileURIPolicy) CheckPart(ctx context.Context, part *genai.Part) *genai.Part {
	return p.checkPart(ctx, part, func(uri string) {
		scheme := fileURISchemeClass(uri)
		log.Warn(ctx, "A2A file URI denied by policy", "uri_scheme", scheme)
		trace.SpanFromContext(ctx).AddEvent(fileURIDeniedEvent,
			trace.WithAttributes(attribute.String("uri_scheme", scheme)))
	})
}

// checkPart is CheckPart with denials reported to denied, which may be nil.
func (p *FileURIPolicy) checkPart(ctx context.Context, part *genai.Part, denied func(uri string)) *genai.Part {
	if part == nil || (part.FileData == nil && (part.FunctionResponse == nil || len(part.FunctionResponse.Parts) == 0)) {
		return part
	}
	eff := p.effective()
	if fd := part.FileData; fd != nil && !eff.admits(ctx, FileURIRequest{URI: fd.FileURI, MIMEType: fd.MIMEType, Name: fd.DisplayName}) {
		if denied != nil {
			denied(fd.FileURI)
		}
		return fileURIPlaceholder(fd.DisplayName, fd.MIMEType)
	}
	fr := part.FunctionResponse
	if fr == nil || len(fr.Parts) == 0 {
		return part
	}
	var kept []*genai.FunctionResponsePart
	for i, frp := range fr.Parts {
		if frp == nil || frp.FileData == nil ||
			eff.admits(ctx, FileURIRequest{URI: frp.FileData.FileURI, MIMEType: frp.FileData.MIMEType, Name: frp.FileData.DisplayName}) {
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

// effective resolves the nil default policy against the environment.
func (p *FileURIPolicy) effective() *FileURIPolicy {
	if p != nil {
		return p
	}
	if v := os.Getenv(fileURIAllowAllEnv); v == "1" || strings.EqualFold(v, "true") {
		return &FileURIPolicy{allowAll: true}
	}
	return &FileURIPolicy{}
}

// admits reports whether p, which is not nil, admits the request's URI.
func (p *FileURIPolicy) admits(ctx context.Context, req FileURIRequest) bool {
	u, path, kind, ok := parseFileURI(req.URI)
	if !ok {
		return false
	}
	switch {
	case p.allow != nil:
		return p.allow(ctx, req)
	case p.allowAll:
		return kind == fileURIKindFilesAPI || u.Scheme == "gs" || u.Scheme == "http" || u.Scheme == "https"
	case kind != fileURIKindURL:
		return false
	}
	for _, prefix := range p.prefixes {
		if u.Scheme == prefix.scheme && strings.EqualFold(u.Host, prefix.host) && strings.HasPrefix(path, prefix.path) {
			return true
		}
	}
	return false
}

type fileURIKind int

const (
	fileURIKindURL fileURIKind = iota
	fileURIKindFilesAPI
)

// deniedFileURISchemes lists schemes that never name a remote file the policy
// can reason about.
var deniedFileURISchemes = map[string]bool{
	"file": true, "data": true, "javascript": true, "ftp": true, "jar": true, "blob": true, "about": true,
}

// deniedFileURIHosts lists hosts that serve the machine's own credentials or
// services.
var deniedFileURIHosts = map[string]bool{
	"localhost": true, "localhost.localdomain": true, "ip6-localhost": true, "ip6-loopback": true,
	"metadata": true, "metadata.goog": true, "metadata.google": true, "metadata.google.internal": true,
	"instance-data": true, "instance-data.ec2.internal": true,
}

// parseFileURI parses s and reports whether it is a URI a policy may admit.
// It also returns the path it checked, which prefixes are matched against: the
// path as sent for gs://, and the escaped path for other schemes. It returns a
// nil URL and an empty path for a Files API name.
func parseFileURI(s string) (*url.URL, string, fileURIKind, bool) {
	if s == "" || len(s) > 2048 {
		return nil, "", 0, false
	}
	// Cloud Storage object names are literal, and ADK's GCS artifact service
	// keeps spaces and non-ASCII characters in the gs:// URIs it builds, so the
	// path of a gs:// URI may carry them as they are, as long as the path is
	// valid UTF-8 as sent.
	gsPath := -1
	if len(s) > 5 && strings.EqualFold(s[:5], "gs://") {
		if j := strings.IndexByte(s[5:], '/'); j >= 0 {
			gsPath = 5 + j
		}
	}
	if gsPath >= 0 && !utf8.ValidString(s[gsPath:]) {
		return nil, "", 0, false
	}
	for i := range len(s) {
		c := s[i]
		if gsPath >= 0 && i > gsPath && (c == ' ' || c >= utf8.RuneSelf) {
			continue
		}
		if c <= ' ' || c >= 0x7f || strings.IndexByte(`"<>\^`+"`"+`{|}`, c) >= 0 {
			return nil, "", 0, false
		}
	}
	if filesAPIName.MatchString(s) {
		return nil, "", fileURIKindFilesAPI, true
	}
	u, err := url.Parse(s)
	if err != nil || u.Scheme == "" || deniedFileURISchemes[u.Scheme] || u.Opaque != "" || u.User != nil {
		return nil, "", 0, false
	}
	// url.Parse does not check the escapes in a query.
	if _, err := url.QueryUnescape(u.RawQuery); err != nil {
		return nil, "", 0, false
	}
	// url.Parse decodes escapes in the host, so a host that is not plain
	// ASCII here was percent-encoded, and could spell a denied host.
	if strings.ContainsFunc(u.Host, func(r rune) bool { return r == '%' || r >= utf8.RuneSelf }) || strings.HasPrefix(u.Host, "[") {
		return nil, "", 0, false
	}
	host := strings.ToLower(u.Hostname())
	labels := strings.Split(host, ".")
	last := labels[len(labels)-1]
	// Outside http and https, url.Parse accepts a host with several colons, and
	// Hostname strips only the last ":port", as in "localhost:80:80".
	if host == "" || last == "" || strings.Contains(host, ":") || deniedFileURIHosts[host] || strings.HasSuffix(host, ".localhost") {
		return nil, "", 0, false
	}
	web := u.Scheme == "http" || u.Scheme == "https"
	// IPv6 literals were refused above for their bracket. A numeric or hex
	// last label refuses IPv4 literals in every spelling ("127.1",
	// "2130706433", "0x7f000001"), and no public domain ends in one. A gs://
	// host is a bucket name, which is never resolved, so it is exempt.
	if u.Scheme != "gs" && (strings.HasPrefix(last, "0x") || isDigits(last)) {
		return nil, "", 0, false
	}
	if u.Scheme == "gs" && (!gcsBucket.MatchString(u.Host) || strings.ContainsAny(s, "?#")) {
		return nil, "", 0, false
	}
	path := u.EscapedPath()
	if u.Scheme == "gs" {
		// EscapedPath encodes a path with a literal space or non-ASCII
		// character again from its decoded form, which would hide an
		// encoded "/" or "." and let a prefix match a different object.
		// Cloud Storage reads the name as sent, so check that.
		path = ""
		if gsPath >= 0 {
			path = s[gsPath:]
		}
	}
	for i := range len(path) {
		if path[i] != '%' {
			continue
		}
		if i+2 >= len(path) {
			return nil, "", 0, false
		}
		v, err := strconv.ParseUint(path[i+1:i+3], 16, 8)
		if err != nil || v < 0x20 || v == 0x7f || v == '.' || v == '\\' || v == '%' || (v == '/' && !web) {
			return nil, "", 0, false
		}
	}
	// Escapes that decode to invalid UTF-8 (an overlong "." such as %C0%AE),
	// or to a character that Unicode normalization turns into characters that
	// delimit or encode a path, are read as those by some web servers. Cloud
	// Storage does not normalize object names. The loop above validated every
	// escape, so PathUnescape cannot fail.
	decoded, _ := url.PathUnescape(path)
	if !utf8.ValidString(decoded) || (u.Scheme != "gs" && strings.ContainsAny(decoded, pathLookalikes)) {
		return nil, "", 0, false
	}
	// No path may hold a control character, encoded or not, C1 controls
	// included. The gs:// exemption for literal non-ASCII characters does not
	// extend to invisible formatting characters such as bidi overrides and
	// zero-width spaces either.
	if strings.ContainsFunc(decoded, func(r rune) bool { return unicode.IsControl(r) || (u.Scheme == "gs" && unicode.Is(unicode.Cf, r)) }) {
		return nil, "", 0, false
	}
	// A server that decodes %2F or %3B before it resolves dot segments reads
	// "a/..%2Fb" as "a/../b", so the check splits on their encoded forms too.
	for seg := range strings.SplitSeq(encodedDelimiters.Replace(path), "/") {
		if seg == "." || seg == ".." || strings.HasPrefix(seg, "..;") || strings.HasPrefix(seg, ".;") {
			return nil, "", 0, false
		}
	}
	return u, path, fileURIKindURL, true
}

// pathLookalikes are the characters whose NFKC form is made only of
// characters that delimit or encode a path: ".", "..", "...", "/", "\\", ";",
// "%", "?", "??" or "#". They are one and two dot leader, ellipsis, vertical
// ellipsis, presentation form for vertical two dot leader, small full stop,
// fullwidth full stop, fullwidth solidus, small reverse solidus, fullwidth
// reverse solidus, Greek question mark, presentation form for vertical
// semicolon, small semicolon, fullwidth semicolon, small percent sign,
// fullwidth percent sign, double question mark, presentation form for
// vertical question mark, small question mark, fullwidth question mark, small
// number sign and fullwidth number sign.
const pathLookalikes = "\u2024\u2025\u2026\uFE19\uFE30\uFE52\uFF0E\uFF0F\uFE68\uFF3C" +
	"\u037E\uFE14\uFE54\uFF1B\uFE6A\uFF05" +
	"\u2047\uFE16\uFE56\uFF1F\uFE5F\uFF03"

// encodedDelimiters decodes the escapes of "/" and ";" for the dot-segment
// check.
var encodedDelimiters = strings.NewReplacer("%2F", "/", "%2f", "/", "%3B", ";", "%3b", ";")

func isDigits(s string) bool {
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return s != ""
}

// fileURISchemeClass names a URI's scheme for telemetry without revealing the
// URI.
func fileURISchemeClass(uri string) string {
	if filesAPIName.MatchString(uri) {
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

// fileURIPlaceholder is the text part that replaces a denied file part. It
// matches ADK Java's, so agents written in either see the same text.
func fileURIPlaceholder(name, mimeType string) *genai.Part {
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
