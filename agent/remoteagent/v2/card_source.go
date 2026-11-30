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

package remoteagent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"net"
	"net/url"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"unicode"
	"unicode/utf8"

	"github.com/a2aproject/a2a-go/v2/a2a"

	iremoteagent "google.golang.org/adk/v2/internal/agent/remoteagent"
)

// AgentCardFetcher returns the agent card published at cardURL, an http(s) URL
// that has already passed the provider's source check. It must return a
// non-nil card when it returns a nil error, and may be called concurrently.
// [NewAgentCardProviderWithFetcher] takes one, so a caller can fetch cards
// with a transport, a signature check or a card format of its own.
//
// EXPERIMENTAL: AgentCardFetcher is experimental; its API and behavior may change or be removed in a later version.
type AgentCardFetcher func(ctx context.Context, cardURL string) (*a2a.AgentCard, error)

// ErrInvalidAgentCard is returned, wrapped, when a card source or the card it
// names is unusable and resolving the same source again will not help: a blank
// source, a URL without a host, a card file that is not valid JSON, a fetcher
// that returns no card, and a card a source resolved to that names no RPC URL
// or one without a scheme and host. A card refused for its RPC URL and for
// where it points wraps both ErrInvalidAgentCard and
// [ErrUntrustedCardInterface]. A failed fetch or file read does not wrap it;
// it wraps the cause, which may be transient.
//
// EXPERIMENTAL: ErrInvalidAgentCard is experimental; its API and behavior may change or be removed in a later version.
var ErrInvalidAgentCard = errors.New("invalid agent card")

// NewAgentCardProviderWithFetcher creates an [AgentCardProvider] that resolves
// the card named by source, fetching an http(s) source with fetch and reading
// any other source as a local file. fetch must be non-nil. source is checked
// at resolution, not here.
//
// The provider is safe for concurrent use and may be shared by several
// agents. Each call:
//
//  1. Trims source. A blank source returns an error wrapping
//     ErrInvalidAgentCard.
//  2. Refuses a source with a scheme other than http(s) with
//     [ErrUnsupportedCardSource].
//  3. Returns the card it keeps, when it keeps one and the call is not per
//     invocation (below).
//  4. For a URL source: refuses, before any request, a URL that is neither
//     https nor http on a loopback host, with [ErrUntrustedCardInterface], and
//     a URL without a host, with ErrInvalidAgentCard. Then it calls fetch with
//     the trimmed source. A fetch failure is returned wrapping its cause; a
//     nil card wraps ErrInvalidAgentCard.
//  5. For a file source: reads and parses the file as an A2A agent card. A
//     read failure wraps the operating system's error, so errors.Is(err,
//     fs.ErrNotExist) works; invalid JSON wraps ErrInvalidAgentCard.
//  6. For a URL source: refuses a card any of whose interface URLs is not
//     https or loopback http, or not on the source's origin, with
//     ErrUntrustedCardInterface. When the card's RPC URL is also unusable,
//     the error wraps ErrInvalidAgentCard too and carries the RPC URL
//     sentence first, because the RPC URL is checked first.
//  7. Keeps the card when the call is not per invocation and the card names
//     a usable RPC URL: the first JSONRPC interface, else the first interface,
//     whose URL has a scheme and a host (or a host:port target for a GRPC
//     interface). When concurrent first calls race, all of them return copies
//     of the one card kept. It returns a card without a usable RPC URL without
//     keeping it: the remote agent built with [NewA2A] refuses such a card
//     before it sends anything, and a caller that builds a client from the
//     card itself must check it the same way.
//
// A call is per invocation when the source is a URL and the agent calling the
// provider has Auth set, so the fetch carries the invocation's credential.
// Such a call neither reads nor fills the kept card. A file card is kept even
// then.
//
// A failed call keeps nothing, so the next call resolves again. The kept card
// is never refreshed, and each call returns an independent copy of it.
//
// No error the provider returns shows the userinfo, query or fragment of the
// source or of a card URL, in its own text or in the text of a cause it wraps;
// errors.Is and errors.As still reach the cause, such as a *url.Error.
//
// After the sentinel's own text, the error texts are the ones the other ADK
// languages return for the same failures.
//
// EXPERIMENTAL: NewAgentCardProviderWithFetcher is experimental; its API and behavior may change or be removed in a later version.
func NewAgentCardProviderWithFetcher(source string, fetch AgentCardFetcher) AgentCardProvider {
	p := &cardProvider{source: source, fetch: fetch}
	return p.resolve
}

// cardProvider is the state behind a built-in [AgentCardProvider].
type cardProvider struct {
	source string
	fetch  AgentCardFetcher
	// stored is nil or a card that passed every check the provider and the
	// agent apply. It is written once, by compare-and-swap.
	stored atomic.Pointer[a2a.AgentCard]
}

func (p *cardProvider) resolve(ctx context.Context) (*a2a.AgentCard, error) {
	source := strings.TrimSpace(p.source)
	if source == "" {
		return nil, fmt.Errorf("%w: Agent card source must not be empty", ErrInvalidAgentCard)
	}
	isFile, err := classifyCardSource(source)
	if err != nil {
		return nil, err
	}
	shared := !perInvocation(ctx, isFile)
	if card := p.stored.Load(); shared && card != nil {
		iremoteagent.ReportCardResolution(ctx, iremoteagent.CardResolution{FromSource: true, Shared: true, FromNetwork: !isFile})
		return cloneAgentCard(card), nil
	}

	var card *a2a.AgentCard
	if isFile {
		card, err = readCardFile(source)
	} else {
		card, err = p.fetchCard(ctx, source)
	}
	if err != nil {
		return nil, err
	}

	stored := false
	if shared && validateCardRPCURL(card) == nil {
		snapshot := cloneAgentCard(card)
		if !p.stored.CompareAndSwap(nil, snapshot) {
			snapshot = p.stored.Load()
		}
		card = cloneAgentCard(snapshot)
		stored = true
	}
	iremoteagent.ReportCardResolution(ctx, iremoteagent.CardResolution{FromSource: true, Shared: stored, FromNetwork: !isFile})
	return card, nil
}

// fetchCard checks a URL source, fetches its card and checks where the card
// points.
func (p *cardProvider) fetchCard(ctx context.Context, source string) (*a2a.AgentCard, error) {
	if err := requireSecureCardSource(source); err != nil {
		return nil, err
	}
	// requireSecureCardSource has parsed source already.
	if u, _ := url.Parse(source); u.Host == "" {
		return nil, fmt.Errorf("%w: Failed to resolve AgentCard from URL %s: Invalid URL format: %s", ErrInvalidAgentCard, describeURL(source), describeURL(source))
	}
	card, err := p.fetch(ctx, source)
	if err != nil {
		return nil, fmt.Errorf("Failed to resolve AgentCard from URL %s: %w", describeURL(source), redactCause(err, source)) //nolint:staticcheck // ST1005: the text other ADK languages return
	}
	if card == nil {
		return nil, fmt.Errorf("%w: Failed to resolve AgentCard from URL %s: the fetcher returned no card", ErrInvalidAgentCard, describeURL(source))
	}
	if err := validateCardInterfaceOrigins(card, source); err != nil {
		// The RPC URL is checked before the interfaces' origins, so its
		// verdict comes first.
		if rpcErr := validateCardRPCURL(card); rpcErr != nil {
			return nil, fmt.Errorf("%w: %w", ErrUntrustedCardInterface, rpcErr)
		}
		return nil, err
	}
	return card, nil
}

// readCardFile reads and parses the agent card in the file at path.
func readCardFile(path string) (*a2a.AgentCard, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("Failed to resolve AgentCard from file %s: %w", path, describeReadError(path, err)) //nolint:staticcheck // ST1005: the text other ADK languages return
	}
	var card a2a.AgentCard
	if err := json.Unmarshal(data, &card); err != nil {
		return nil, fmt.Errorf("%w: Invalid JSON in agent card file %s: %w", ErrInvalidAgentCard, path, err)
	}
	return &card, nil
}

// describeReadError returns err, the error of reading the card file at path,
// with a fixed text for a missing file and for a path that is not a regular
// file, and err's own text otherwise.
// errors.Is and errors.As still reach err.
func describeReadError(path string, err error) error {
	if errors.Is(err, fs.ErrNotExist) {
		return &redactedError{msg: "Agent card file not found: " + path, cause: err}
	}
	if info, statErr := os.Stat(path); statErr == nil && !info.Mode().IsRegular() {
		return &redactedError{msg: "Path is not a file: " + path, cause: err}
	}
	return err
}

// perInvocation reports whether a resolution carries the calling invocation's
// credential, so its card must be neither read from nor written to the store.
// Only URL sources are fetched with a credential.
func perInvocation(ctx context.Context, isFile bool) bool {
	return !isFile && iremoteagent.CardFetchClientFrom(ctx) != nil
}

// validateCardRPCURL checks that card names an RPC URL with a scheme and a
// host, or a valid host:port target when the chosen interface uses GRPC. A nil
// card names no RPC URL. Its errors wrap ErrInvalidAgentCard.
func validateCardRPCURL(card *a2a.AgentCard) error {
	iface := rpcInterface(card)
	if iface == nil || iface.URL == "" {
		return fmt.Errorf("%w: Agent card must have a valid URL for RPC communication", ErrInvalidAgentCard)
	}
	raw := iface.URL
	if iface.ProtocolBinding == a2a.TransportProtocolGRPC && isHostPort(raw) {
		return nil
	}
	u, err := url.Parse(raw)
	if err != nil {
		return fmt.Errorf("%w: Invalid RPC URL in agent card: %s, error: %w", ErrInvalidAgentCard, describeURL(raw), redactCause(err, raw))
	}
	if u.Scheme == "" || u.Host == "" {
		return fmt.Errorf("%w: Invalid RPC URL in agent card: %s, error: Invalid RPC URL format", ErrInvalidAgentCard, describeURL(raw))
	}
	return nil
}

// isHostPort reports whether raw is a scheme-less host:port endpoint with a
// non-empty host and a numeric TCP/UDP port in 1..65535.
func isHostPort(raw string) bool {
	host, portStr, err := net.SplitHostPort(raw)
	if err != nil || host == "" || portStr == "" {
		return false
	}
	if strings.ContainsAny(host, "/?#@ \t\r\n") {
		return false
	}
	for _, r := range portStr {
		if r < '0' || r > '9' {
			return false
		}
	}
	port, err := strconv.Atoi(portStr)
	return err == nil && port >= 1 && port <= 65535
}

// rpcInterface returns card's first JSONRPC interface, even when its URL is
// empty, else its first non-nil interface, else nil.
func rpcInterface(card *a2a.AgentCard) *a2a.AgentInterface {
	if card == nil {
		return nil
	}
	for _, iface := range card.SupportedInterfaces {
		if iface != nil && iface.ProtocolBinding == a2a.TransportProtocolJSONRPC {
			return iface
		}
	}
	for _, iface := range card.SupportedInterfaces {
		if iface != nil {
			return iface
		}
	}
	return nil
}

// unparsableURL stands in for a URL net/url cannot parse, whose parts cannot
// be told apart and so cannot be shown safely.
const unparsableURL = "(unparsable URL)"

// describeURL returns raw for an error message without the parts that may
// carry a credential: "scheme://host/path", without userinfo, query and
// fragment. A URL with no scheme and no host is shown as its path alone, one
// with a host and no scheme as "//host/path", and one with a scheme and an
// empty host keeps its three slashes ("http:///agent.json").
func describeURL(raw string) string {
	u, err := url.Parse(raw)
	if err != nil {
		return unparsableURL
	}
	switch {
	case u.Opaque != "":
		return u.Scheme + ":" + u.Opaque
	case u.Scheme == "" && u.Host == "":
		return u.EscapedPath()
	case u.Scheme == "":
		return "//" + u.Host + u.EscapedPath()
	default:
		return u.Scheme + "://" + u.Host + u.EscapedPath()
	}
}

// redactCause returns cause as a *redactedError (auth.go) whose text is the
// cause's text with three rules applied to the URLs it knows: every string in
// known, and every *url.Error in the cause's chain.
//
//  1. A parse *url.Error whose URL cannot be parsed is replaced with a fixed
//     message so net/url's detail text cannot quote substrings of unparsed
//     userinfo or query components.
//  2. Each known URL, as is or quoted, is shown as describeURL shows it.
//  3. The userinfo, raw query, individual query parameters and values, and
//     fragment of those URLs are then removed where they stand alone: where
//     neither the character before nor the character after is a letter or a
//     digit. An occurrence inside a longer word stays, so a short secret such
//     as "e" does not cut letters out of the rest of the text. Longer secrets
//     are removed before shorter ones, so a secret inside a longer one (a
//     password "a" in a query "a=SECRET") cannot break the longer one's match.
//
// Its Unwrap returns cause, so errors.Is and errors.As reach it. It returns
// nil for a nil cause.
func redactCause(cause error, known ...string) error {
	if cause == nil {
		return nil
	}
	urlErrs := chainURLErrors(cause)
	urls := slices.Clone(known)
	msg := cause.Error()
	for _, ue := range urlErrs {
		urls = append(urls, ue.URL)
		if ue.Op == "parse" {
			if _, err := url.Parse(ue.URL); err != nil {
				fixed := fmt.Sprintf("parse %q: invalid URL", unparsableURL)
				msg = strings.ReplaceAll(msg, ue.Error(), fixed)
			}
		}
	}
	var secrets []string
	for _, raw := range urls {
		if raw == "" {
			continue
		}
		safe := describeURL(raw)
		msg = strings.ReplaceAll(msg, strconv.Quote(raw), strconv.Quote(safe))
		msg = strings.ReplaceAll(msg, raw, safe)
		secrets = append(secrets, urlSecrets(raw)...)
	}
	slices.SortStableFunc(secrets, func(a, b string) int { return len(b) - len(a) })
	for _, secret := range secrets {
		msg = removeStandalone(msg, secret)
	}
	return &redactedError{msg: msg, cause: cause}
}

// removeStandalone returns s without each occurrence of word whose
// neighboring characters in s are absent or neither a letter nor a digit.
// Occurrences are found left to right without overlap, as strings.ReplaceAll
// finds them. word must not be empty.
func removeStandalone(s, word string) string {
	var b strings.Builder
	copied := 0
	for from := 0; ; {
		i := strings.Index(s[from:], word)
		if i < 0 {
			break
		}
		start, end := from+i, from+i+len(word)
		before, _ := utf8.DecodeLastRuneInString(s[:start])
		after, _ := utf8.DecodeRuneInString(s[end:])
		if !isAlphanumeric(before) && !isAlphanumeric(after) {
			b.WriteString(s[copied:start])
			copied = end
		}
		from = end
	}
	b.WriteString(s[copied:])
	return b.String()
}

// isAlphanumeric reports whether r is a letter or a digit. It is false for
// utf8.RuneError, which utf8 returns at either end of a string.
func isAlphanumeric(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsDigit(r)
}

// chainURLErrors returns every *url.Error in err's unwrap chain.
func chainURLErrors(err error) []*url.Error {
	var errs []*url.Error
	var walk func(error)
	walk = func(err error) {
		if err == nil {
			return
		}
		if urlErr, ok := err.(*url.Error); ok {
			errs = append(errs, urlErr)
		}
		switch u := err.(type) {
		case interface{ Unwrap() error }:
			walk(u.Unwrap())
		case interface{ Unwrap() []error }:
			for _, e := range u.Unwrap() {
				walk(e)
			}
		}
	}
	walk(err)
	return errs
}

// urlSecrets returns the non-empty userinfo, raw query, individual query
// parameters and values, and fragment of raw, or nothing when raw does not
// parse.
func urlSecrets(raw string) []string {
	u, err := url.Parse(raw)
	if err != nil {
		return nil
	}
	var secrets []string
	if u.User != nil {
		if userinfo := u.User.String(); userinfo != "" {
			secrets = append(secrets, userinfo)
		}
		if password, ok := u.User.Password(); ok && password != "" {
			secrets = append(secrets, password)
		}
		if username := u.User.Username(); username != "" {
			secrets = append(secrets, username)
		}
	}
	for _, s := range []string{u.RawQuery, u.Fragment, u.EscapedFragment()} {
		if s != "" {
			secrets = append(secrets, s)
		}
	}
	if u.RawQuery != "" {
		for pair := range strings.SplitSeq(u.RawQuery, "&") {
			if pair == "" {
				continue
			}
			secrets = append(secrets, pair)
			if _, val, ok := strings.Cut(pair, "="); ok && val != "" {
				secrets = append(secrets, val)
				if decoded, err := url.QueryUnescape(val); err == nil && decoded != "" && decoded != val {
					secrets = append(secrets, decoded)
				}
			}
		}
	}
	return secrets
}

// cloneAgentCard returns a deep copy of src so callers sharing a cached card
// provider receive independent values and cannot race on or corrupt the cache.
func cloneAgentCard(src *a2a.AgentCard) *a2a.AgentCard {
	if src == nil {
		return nil
	}
	dst := *src
	if src.SupportedInterfaces != nil {
		dst.SupportedInterfaces = make([]*a2a.AgentInterface, len(src.SupportedInterfaces))
		for i, iface := range src.SupportedInterfaces {
			if iface != nil {
				cp := *iface
				dst.SupportedInterfaces[i] = &cp
			}
		}
	}
	if src.Capabilities.Extensions != nil {
		dst.Capabilities.Extensions = make([]a2a.AgentExtension, len(src.Capabilities.Extensions))
		for i, ext := range src.Capabilities.Extensions {
			ext.Params = cloneAnyMap(ext.Params)
			dst.Capabilities.Extensions[i] = ext
		}
	}
	dst.DefaultInputModes = slices.Clone(src.DefaultInputModes)
	dst.DefaultOutputModes = slices.Clone(src.DefaultOutputModes)
	if src.Provider != nil {
		cp := *src.Provider
		dst.Provider = &cp
	}
	dst.SecurityRequirements = cloneSecurityRequirements(src.SecurityRequirements)
	dst.SecuritySchemes = cloneSecuritySchemes(src.SecuritySchemes)
	if src.Signatures != nil {
		dst.Signatures = make([]a2a.AgentCardSignature, len(src.Signatures))
		for i, sig := range src.Signatures {
			sig.Header = cloneAnyMap(sig.Header)
			dst.Signatures[i] = sig
		}
	}
	if src.Skills != nil {
		dst.Skills = make([]a2a.AgentSkill, len(src.Skills))
		for i, skill := range src.Skills {
			skill.Examples = slices.Clone(skill.Examples)
			skill.InputModes = slices.Clone(skill.InputModes)
			skill.OutputModes = slices.Clone(skill.OutputModes)
			skill.SecurityRequirements = cloneSecurityRequirements(skill.SecurityRequirements)
			skill.Tags = slices.Clone(skill.Tags)
			dst.Skills[i] = skill
		}
	}
	return &dst
}

func cloneSecurityRequirements(src a2a.SecurityRequirementsOptions) a2a.SecurityRequirementsOptions {
	if src == nil {
		return nil
	}
	dst := make(a2a.SecurityRequirementsOptions, len(src))
	for i, req := range src {
		if req == nil {
			continue
		}
		cp := make(a2a.SecurityRequirements, len(req))
		for name, scopes := range req {
			cp[name] = slices.Clone(scopes)
		}
		dst[i] = cp
	}
	return dst
}

func cloneSecuritySchemes(src a2a.NamedSecuritySchemes) a2a.NamedSecuritySchemes {
	if src == nil {
		return nil
	}
	dst := make(a2a.NamedSecuritySchemes, len(src))
	for name, scheme := range src {
		if oauth, ok := scheme.(a2a.OAuth2SecurityScheme); ok {
			switch flow := oauth.Flows.(type) {
			case a2a.AuthorizationCodeOAuthFlow:
				flow.Scopes = maps.Clone(flow.Scopes)
				oauth.Flows = flow
			case a2a.ClientCredentialsOAuthFlow:
				flow.Scopes = maps.Clone(flow.Scopes)
				oauth.Flows = flow
			case a2a.ImplicitOAuthFlow:
				flow.Scopes = maps.Clone(flow.Scopes)
				oauth.Flows = flow
			case a2a.PasswordOAuthFlow:
				flow.Scopes = maps.Clone(flow.Scopes)
				oauth.Flows = flow
			case a2a.DeviceCodeOAuthFlow:
				flow.Scopes = maps.Clone(flow.Scopes)
				oauth.Flows = flow
			}
			scheme = oauth
		}
		dst[name] = scheme
	}
	return dst
}

func cloneAnyMap(src map[string]any) map[string]any {
	if src == nil {
		return nil
	}
	dst := make(map[string]any, len(src))
	for k, v := range src {
		dst[k] = cloneAny(v)
	}
	return dst
}

func cloneAny(v any) any {
	switch x := v.(type) {
	case map[string]any:
		return cloneAnyMap(x)
	case []any:
		if x == nil {
			return nil
		}
		out := make([]any, len(x))
		for i, elem := range x {
			out[i] = cloneAny(elem)
		}
		return out
	default:
		return v
	}
}
