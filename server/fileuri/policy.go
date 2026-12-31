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

// Package fileuri decides which caller-supplied file URIs reach the model.
//
// A model backend fetches a file URI with the agent's own credentials: on
// Vertex AI, the project's service agent reads gs:// objects. A URI chosen by
// a caller, or by a remote agent the agent talks to, would otherwise let that
// party have the model read anything the agent can read. A server applies a
// [Policy] to the file references it accepts from callers: the A2A server in
// server/adka2a/v2 applies it to the caller's messages, the REST server in
// server/adkrest to the messages and new-session events callers send it, and
// the Agent Engine server in server/agentengine to the messages of its stream
// methods. The A2A remote agent in agent/remoteagent/v2 applies one to the
// replies it receives.
//
// A policy checks file references as they arrive. A session stored before a
// server applied one keeps the file references it already holds, and the
// model receives them again on later turns.
package fileuri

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

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/fileuriinternal"
)

// allowAllEnv names the environment variable that makes the default (nil)
// policy behave as AllowAll.
const allowAllEnv = "ADK_ALLOW_ALL_FILE_URIS"

// gcsBucket matches a Cloud Storage bucket name.
var gcsBucket = regexp.MustCompile(`^[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]$`)

func init() {
	fileuriinternal.AdmitDefault = func(req fileuriinternal.Request) bool {
		var p *Policy
		return p.effective().admitsWithoutPredicate(Request(req))
	}
}

// Policy decides which file URIs in caller-supplied parts reach the model. A
// policy applies to file parts with a URI, and to the file data inside a
// function response. Parts with inline bytes are not affected.
//
// A file part whose URI the policy denies reaches the model as a text
// placeholder that names the file's name and MIME type, never its URI:
//
//	[File reference not loaded: name="report.pdf", mime="application/pdf"]
//
// A denied file inside a function response is dropped from it. Denying never
// fails the request. Each denial adds an event named "file_uri_denied" to
// the span in the context, if there is one. In a program that imports
// server/adka2a/v2, as the A2A server and remote agent do, it also logs a
// warning through the a2a-go log package (the logger attached to the context,
// or slog's default), except for the checks the REST and Agent Engine servers
// make, which do not log. Both carry the URI's scheme (gs, http, https,
// files_api or other) and never the URI itself.
//
// A nil *Policy is the default. It denies every URI, unless the
// ADK_ALLOW_ALL_FILE_URIS environment variable is "1" or "true" (any
// letter case) when a part is checked. Then it behaves as [AllowAll]. The
// variable is a rollback switch for operators: it never affects a policy set
// in code. The zero value, &Policy{}, is a policy set in code that denies
// every URI.
//
// Every policy denies a URI that cannot be checked safely, even under
// [AllowAll] or [Predicate]: one with a scheme such as file or data, no host,
// user info, a port on a gs:// URI, a query or fragment on a gs:// URI, a
// localhost or cloud metadata host name (the same list as ADK Java), an IP
// address as host (gs:// bucket names excepted), a host with more than one
// colon, a host that is not plain ASCII, also when percent-encoded, a space or
// a non-ASCII character (except in the path of a gs:// URI, where Cloud
// Storage object names keep them literally, as long as they are not control
// characters, line or paragraph separators, or invisible formatting
// characters), a control character, a backslash, one of the characters
// "<>^`{|}, a literal "%" that does not start an escape, or a dot segment,
// also when an encoded "/", ";", "?" or "#" delimits it or Unicode white
// space or a zero-width no-break space (U+FEFF) pads it, literal or encoded.
// In its path, it denies an encoded dot, backslash, percent sign, control
// character or line or paragraph separator, an encoded "/" on a scheme other
// than http and https, escapes that do not decode to UTF-8, and, except on
// gs:// URIs, characters whose Unicode compatibility form holds a slash,
// backslash, semicolon, percent sign, question mark or number sign, or is
// made only of dots, such as the fullwidth full stop or the account-of sign.
// Host names are not resolved, so a DNS name that points at a denied address
// is not caught.
//
// A Policy is immutable and safe for concurrent use.
type Policy struct {
	allowAll bool
	prefixes []prefix
	allow    func(context.Context, Request) bool
}

// Request describes a file URI a [Policy] is asked about. Its fields come
// from the caller's part, so they are untrusted input.
type Request struct {
	// URI is the file URI as the part carries it.
	URI string
	// MIMEType is the media type the part declares, if any.
	MIMEType string
	// Name is the file name the part declares, if any.
	Name string
}

type prefix struct {
	scheme, host, path string
}

// AllowPrefixes returns a policy that admits the URIs under one of the given
// prefixes and denies the rest. A prefix is a URL with a scheme, a host and a
// path that ends in "/", and no query or fragment, such as
// "gs://my-bucket/uploads/" or "https://files.example.com/public/". A URI is
// under a prefix when its scheme and host are the same, ignoring case, and its
// path starts with the prefix's path: as written for gs://, whose object names
// are literal, and percent-encoded for other schemes. So
// "gs://my-bucket/uploads/" admits neither "gs://my-bucket/uploads-old/x" nor
// "gs://my-bucket-2/uploads/x".
//
// Object names written by the gcsartifact service's New and NewService escape
// each path segment by replacing "~" with "~0" and then "/" with "~1", so a
// prefix for one of those must use the escaped form:
// "gs://my-bucket/app/sales~1john/", not "gs://my-bucket/app/sales/john/",
// which matches none of them. During migration, NewWithLegacyReadWrite still
// writes unescaped names, and a legacy hit in NewService returns the raw
// legacy gs:// URI as its CanonicalURI, which an escaped-form prefix will not
// admit.
//
// Admit only locations whose every file any caller may read: a caller can name
// any file under a prefix. It returns an error naming the index of the first
// prefix that is not valid, or when there is none.
func AllowPrefixes(prefixes ...string) (*Policy, error) {
	if len(prefixes) == 0 {
		return nil, errors.New("AllowPrefixes: no prefix given")
	}
	p := &Policy{prefixes: make([]prefix, 0, len(prefixes))}
	for i, pre := range prefixes {
		u, path, kind, ok := parseFileURI(pre)
		switch {
		case !ok || kind != uriKindURL:
			return nil, fmt.Errorf("AllowPrefixes: prefix at index %d is not a URL that can be checked safely", i)
		case strings.ContainsAny(pre, "?#"):
			return nil, fmt.Errorf("AllowPrefixes: prefix at index %d has a query or fragment", i)
		case !strings.HasSuffix(path, "/"):
			return nil, fmt.Errorf("AllowPrefixes: prefix at index %d has a path that does not end in /", i)
		}
		p.prefixes = append(p.prefixes, prefix{scheme: u.Scheme, host: u.Host, path: path})
	}
	return p, nil
}

// AllowAll returns a policy that admits every gs, http and https URI and
// every Gemini Files API name ("files/abc123"), which is how file parts were
// converted before policies existed. URIs that cannot be checked safely stay
// denied (see [Policy]), and so do other schemes: admit those with
// [AllowPrefixes] or [Predicate].
func AllowAll() *Policy {
	return &Policy{allowAll: true}
}

// Predicate returns a policy that admits a URI when allow returns true. allow
// is called for each file URI that can be checked safely, possibly from many
// goroutines at once, so it must be safe for concurrent use. It receives the
// context of the check. In the A2A server's own check, that is the request's
// context after the executor's BeforeExecuteCallback, which carries the
// a2asrv call context and so the caller. A custom A2APartConverter runs before
// the callback, so a call to ToGenAIPartWithPolicy inside it passes the
// request's context without the values the callback adds. On the REST server,
// it is the request's context: with an Authenticator it carries the
// authenticated caller, and without one a caller with an empty UserID. The
// Agent Engine server sets no caller. So a predicate keyed on the caller must
// deny when the caller is missing or its UserID is empty. allow can read
// state the application updates, which lets the allowed set change while the
// agent runs. allow may be called more than once for the same file, for
// example when a custom converter calls ToGenAIPartWithPolicy and the
// executor's policy then checks the converter's output, so it should be fast
// and give the same answer for the same request and context.
// A nil allow denies every URI.
func Predicate(allow func(context.Context, Request) bool) *Policy {
	return &Policy{allow: allow}
}

// CheckPart returns part, or part with each file URI p denies replaced: a
// file data part becomes the placeholder text, and a denied file in a function
// response is dropped from a copy of it. part itself is never modified. Use it
// on parts produced from caller input before they reach a model. A part that
// passes through more than one check, such as a custom converter's output,
// asks a predicate again each time.
func (p *Policy) CheckPart(ctx context.Context, part *genai.Part) *genai.Part {
	// Resolved on the first file, so a part without one, such as a streamed
	// text chunk, reads no environment and allocates nothing.
	var eff *Policy
	return fileuriinternal.Filter(part,
		func(req fileuriinternal.Request) bool {
			if eff == nil {
				eff = p.effective()
			}
			return eff.admits(ctx, Request(req))
		},
		func(uri string) { fileuriinternal.ReportDenied(ctx, uri) })
}

// effective resolves the nil default policy against the environment.
func (p *Policy) effective() *Policy {
	if p != nil {
		return p
	}
	if v := os.Getenv(allowAllEnv); v == "1" || strings.EqualFold(v, "true") {
		return &Policy{allowAll: true}
	}
	return &Policy{}
}

// admits reports whether p, which is not nil, admits the request's URI. ctx
// is passed to the predicate, if p has one.
func (p *Policy) admits(ctx context.Context, req Request) bool {
	if p.allow == nil {
		return p.admitsWithoutPredicate(req)
	}
	_, _, _, ok := parseFileURI(req.URI)
	return ok && p.allow(ctx, req)
}

// admitsWithoutPredicate is admits for a policy, not nil, that has no
// predicate.
func (p *Policy) admitsWithoutPredicate(req Request) bool {
	u, path, kind, ok := parseFileURI(req.URI)
	switch {
	case !ok:
		return false
	case p.allowAll:
		return kind == uriKindFilesAPI || u.Scheme == "gs" || u.Scheme == "http" || u.Scheme == "https"
	case kind != uriKindURL:
		return false
	}
	for _, pre := range p.prefixes {
		if u.Scheme == pre.scheme && strings.EqualFold(u.Host, pre.host) && strings.HasPrefix(path, pre.path) {
			return true
		}
	}
	return false
}

type uriKind int

const (
	uriKindURL uriKind = iota
	uriKindFilesAPI
)

// deniedSchemes lists schemes that never name a remote file the policy
// can reason about.
var deniedSchemes = map[string]bool{
	"file": true, "data": true, "javascript": true, "ftp": true, "jar": true, "blob": true, "about": true,
}

// deniedHosts lists hosts that serve the machine's own credentials or
// services.
var deniedHosts = map[string]bool{
	"localhost": true, "localhost.localdomain": true, "ip6-localhost": true, "ip6-loopback": true,
	"metadata": true, "metadata.goog": true, "metadata.google": true, "metadata.google.internal": true,
	"instance-data": true, "instance-data.ec2.internal": true,
}

// parseFileURI parses s and reports whether it is a URI a policy may admit.
// It also returns the path it checked, which prefixes are matched against: the
// path as sent for gs://, and the escaped path for other schemes. It returns a
// nil URL and an empty path for a Files API name.
func parseFileURI(s string) (*url.URL, string, uriKind, bool) {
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
	if fileuriinternal.FilesAPIName.MatchString(s) {
		return nil, "", uriKindFilesAPI, true
	}
	u, err := url.Parse(s)
	if err != nil || u.Scheme == "" || deniedSchemes[u.Scheme] || u.Opaque != "" || u.User != nil {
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
	if host == "" || last == "" || strings.Contains(host, ":") || deniedHosts[host] || strings.HasSuffix(host, ".localhost") {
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
	// No path may hold a control character or a line or paragraph separator
	// (U+2028, U+2029), encoded or not, C1 controls included. The gs://
	// exemption for literal non-ASCII characters does not extend to invisible
	// formatting characters such as bidi overrides and zero-width spaces
	// either.
	if strings.ContainsFunc(decoded, func(r rune) bool {
		return unicode.IsControl(r) || r == '\u2028' || r == '\u2029' || (u.Scheme == "gs" && unicode.Is(unicode.Cf, r))
	}) {
		return nil, "", 0, false
	}
	// A server that decodes %2F or %3B before it resolves dot segments reads
	// "a/..%2Fb" as "a/../b", and one that decodes %3F or %23 before it splits
	// off the query or fragment reads "a/..%3F" as "a/..", so the check splits
	// on their encoded forms too. Some servers also trim spaces from a
	// segment, so ".." padded with spaces is a dot segment as well.
	for seg := range strings.SplitSeq(encodedDelimiters.Replace(path), "/") {
		head, _, _ := strings.Cut(seg, ";")
		if decoded, err := url.PathUnescape(head); err == nil {
			head = decoded
		}
		if head = strings.TrimFunc(head, isSegmentPadding); head == "." || head == ".." {
			return nil, "", 0, false
		}
	}
	return u, path, uriKindURL, true
}

// pathLookalikes are the characters whose NFKC form holds a character that
// delimits or encodes a path ("/", "\\", ";", "%", "?" or "#"), or is made
// only of dots. A form that mixes dots with other characters, such as "1."
// for U+2488, is not a dot segment and stays allowed. They are one and two
// dot leader, ellipsis, vertical ellipsis, presentation form for vertical
// two dot leader, small full stop, fullwidth full stop, fullwidth solidus,
// small reverse solidus, fullwidth reverse solidus, Greek question mark,
// presentation form for vertical semicolon, small semicolon, fullwidth
// semicolon, small percent sign, fullwidth percent sign, double question
// mark, question exclamation mark, exclamation question mark, presentation
// form for vertical question mark, small question mark, fullwidth question
// mark, small number sign, fullwidth number sign, account of, addressed to
// the subject, care of and cada una.
const pathLookalikes = "\u2024\u2025\u2026\uFE19\uFE30\uFE52\uFF0E\uFF0F\uFE68\uFF3C" +
	"\u037E\uFE14\uFE54\uFF1B\uFE6A\uFF05" +
	"\u2047\u2048\u2049\uFE16\uFE56\uFF1F\uFE5F\uFF03" +
	"\u2100\u2101\u2105\u2106"

// encodedDelimiters prepares a path for the dot-segment check: it turns the
// escapes of "/", "?" and "#" into segment breaks, and decodes the escape of
// ";".
var encodedDelimiters = strings.NewReplacer(
	"%2F", "/", "%2f", "/", "%3F", "/", "%3f", "/", "%23", "/",
	"%3B", ";", "%3b", ";")

// isSegmentPadding reports whether the dot-segment check trims r from a
// decoded segment: Unicode white space, which takes in every character whose
// NFKC form is a space, and the zero-width no-break space (U+FEFF).
func isSegmentPadding(r rune) bool {
	return unicode.IsSpace(r) || r == '\ufeff'
}

func isDigits(s string) bool {
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return s != ""
}
