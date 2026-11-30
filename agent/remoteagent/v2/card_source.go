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
//     whose URL has a scheme and a host. When concurrent first calls race, all
//     of them return the one card kept. It returns a card without a usable
//     RPC URL without keeping it: the remote agent built with [NewA2A] refuses
//     such a card before it sends anything, and a caller that builds a client
//     from the card itself must check it the same way.
//
// A call is per invocation when the source is a URL and the agent calling the
// provider has Auth set, so the fetch carries the invocation's credential.
// Such a call neither reads nor fills the kept card. A file card is kept even
// then.
//
// A failed call keeps nothing, so the next call resolves again. The kept card
// is never refreshed, and it is shared: callers must not modify it.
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
		return card, nil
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
		if !p.stored.CompareAndSwap(nil, card) {
			card = p.stored.Load()
		}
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
// host. A nil card names no RPC URL. Its errors
// wrap ErrInvalidAgentCard.
func validateCardRPCURL(card *a2a.AgentCard) error {
	raw := rpcURL(card)
	if raw == "" {
		return fmt.Errorf("%w: Agent card must have a valid URL for RPC communication", ErrInvalidAgentCard)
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

// rpcURL returns the URL of card's first JSONRPC interface, even when that URL
// is empty, else the URL of its first interface, else "". A nil interface is
// skipped.
func rpcURL(card *a2a.AgentCard) string {
	if card == nil {
		return ""
	}
	for _, iface := range card.SupportedInterfaces {
		if iface != nil && iface.ProtocolBinding == a2a.TransportProtocolJSONRPC {
			return iface.URL
		}
	}
	for _, iface := range card.SupportedInterfaces {
		if iface != nil {
			return iface.URL
		}
	}
	return ""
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
// cause's text with two rules applied to the URLs it knows: every string in
// known, and the URL of every *url.Error in the cause's chain.
//
//  1. Each of those URLs, as is or quoted, is shown as describeURL shows it.
//  2. The password, raw query and fragment of those URLs are then removed
//     where they stand alone: where neither the character before nor the
//     character after is a letter or a digit. An occurrence inside a longer
//     word stays, so a short secret such as "e" does not cut letters out of
//     the rest of the text. Every rendering of a URL bounds these parts with
//     punctuation, so rule 2 still removes them from a rendering rule 1 does
//     not match. Longer secrets are removed before shorter ones, so a
//     secret inside a longer one (a password "a" in a query "a=SECRET")
//     cannot break the longer one's match.
//
// Its Unwrap returns cause, so errors.Is and errors.As reach it. It returns
// nil for a nil cause.
func redactCause(cause error, known ...string) error {
	if cause == nil {
		return nil
	}
	urls := append(slices.Clone(known), chainURLs(cause)...)
	msg := cause.Error()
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

// chainURLs returns the URL of every *url.Error in err's chain.
func chainURLs(err error) []string {
	var urls []string
	var walk func(error)
	walk = func(err error) {
		if err == nil {
			return
		}
		if urlErr, ok := err.(*url.Error); ok {
			urls = append(urls, urlErr.URL)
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
	return urls
}

// urlSecrets returns the non-empty password, raw query and fragment of raw,
// or nothing when raw does not parse.
func urlSecrets(raw string) []string {
	u, err := url.Parse(raw)
	if err != nil {
		return nil
	}
	var secrets []string
	if password, ok := u.User.Password(); ok && password != "" {
		secrets = append(secrets, password)
	}
	for _, s := range []string{u.RawQuery, u.Fragment, u.EscapedFragment()} {
		if s != "" {
			secrets = append(secrets, s)
		}
	}
	return secrets
}
