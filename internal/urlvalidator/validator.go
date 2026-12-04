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

// Package urlvalidator implements the URL and address checks shared by ADK
// tools that open URLs chosen by a model.
package urlvalidator

import (
	"context"
	"errors"
	"fmt"
	"net/netip"
	"net/url"
	"slices"
	"strconv"
	"strings"

	"golang.org/x/net/idna"
	"golang.org/x/text/unicode/norm"
)

// Sentinel errors. Their text and every error this package returns contain
// no URL, host name or address, so callers can log them without leaking what
// the model asked for.
var (
	ErrInvalidURL    = errors.New("urlvalidator: invalid url")
	ErrBlockedHost   = errors.New("urlvalidator: blocked host")
	ErrResolveFailed = errors.New("urlvalidator: cannot resolve host")
)

// LookupFunc resolves an ASCII host name to its addresses in preference order.
type LookupFunc func(ctx context.Context, host string) ([]netip.Addr, error)

// RequestTarget is a URL that passed ParseRequestTarget. Immutable.
type RequestTarget struct {
	ParsedURL  *url.URL // parsed from the sanitized text; never nil
	Scheme     string   // "http" or "https"
	Hostname   string   // lower-case, unbracketed, never empty; Unicode kept; an IPv6 zone stays in the text
	HostHeader string   // Hostname, bracketed if it contains ':', plus ":<Port>" when HasPort and Port is not the scheme's default
	Port       uint16   // the explicit port's value when HasPort, else 0
	HasPort    bool     // the URL has a non-empty port
}

var defaultPorts = map[string]uint16{"http": 80, "https": 443}

// unsafeURLBytes are the characters removed from anywhere in a URL before it
// is parsed.
var unsafeURLBytes = strings.NewReplacer("\t", "", "\r", "", "\n", "")

// ParseRequestTarget sanitizes rawURL (leading C0 controls and spaces
// removed, every tab, CR and LF removed), parses it with url.Parse and
// requires an http or https scheme, a host, a well-formed authority and a
// port from 0 to 65535. A zoned IPv6 literal (written %25 in the URL)
// parses; refusing it is the caller's decision. Errors wrap ErrInvalidURL. Pure.
func ParseRequestTarget(rawURL string) (RequestTarget, error) {
	sanitized := unsafeURLBytes.Replace(strings.TrimLeftFunc(rawURL, func(r rune) bool { return r <= ' ' }))
	u, err := url.Parse(sanitized)
	if err != nil {
		// url.Parse errors quote the URL, so only the sentinel is returned.
		return RequestTarget{}, fmt.Errorf("%w: malformed url", ErrInvalidURL)
	}
	defaultPort, ok := defaultPorts[u.Scheme]
	if !ok {
		return RequestTarget{}, fmt.Errorf("%w: scheme is not http or https", ErrInvalidURL)
	}
	hostname := lowerHostname(u.Hostname())
	if hostname == "" {
		return RequestTarget{}, fmt.Errorf("%w: missing host", ErrInvalidURL)
	}
	if !validAuthority(netloc(sanitized), u) {
		return RequestTarget{}, fmt.Errorf("%w: invalid characters in the authority", ErrInvalidURL)
	}
	if strings.HasPrefix(u.Host, "[") {
		if _, ok := ParseIPLiteral(hostname); !ok {
			return RequestTarget{}, fmt.Errorf("%w: bracketed host is not an IPv6 address", ErrInvalidURL)
		}
	}

	target := RequestTarget{ParsedURL: u, Scheme: u.Scheme, Hostname: hostname, HostHeader: FormatHost(hostname)}
	if p := u.Port(); p != "" {
		// url.Parse has checked that the port is ASCII digits; any such value
		// from 0 to 65535 is accepted, leading zeros included.
		port, err := strconv.ParseUint(p, 10, 16)
		if err != nil {
			return RequestTarget{}, fmt.Errorf("%w: port out of range", ErrInvalidURL)
		}
		target.Port, target.HasPort = uint16(port), true
		if target.Port != defaultPort {
			target.HostHeader += ":" + strconv.FormatUint(port, 10)
		}
	}
	return target, nil
}

// lowerHostname lower-cases a host name but keeps the case of an IPv6 zone.
func lowerHostname(hostname string) string {
	addr, zone, found := strings.Cut(hostname, "%")
	if !found {
		return strings.ToLower(hostname)
	}
	return strings.ToLower(addr) + "%" + zone
}

// netloc returns the authority of a URL that url.Parse accepted with a
// scheme and a host: the text after "://" up to the
// next '/', '?' or '#', userinfo included.
func netloc(sanitized string) string {
	_, rest, _ := strings.Cut(sanitized, "//")
	if i := strings.IndexAny(rest, "/?#"); i >= 0 {
		return rest[:i]
	}
	return rest
}

// validAuthority checks bracket balance on the raw authority and NFKC
// stability on the raw authority, the percent-decoded host and any
// percent-decoded userinfo.
func validAuthority(rawNetloc string, u *url.URL) bool {
	if !validNetloc(rawNetloc) || !validNetloc(u.Host) {
		return false
	}
	if u.User == nil {
		return true
	}
	if !nfkcSafe(u.User.Username()) {
		return false
	}
	if pw, ok := u.User.Password(); ok && !nfkcSafe(pw) {
		return false
	}
	return true
}

// validNetloc checks bracket balance, backslash exclusion and NFKC stability:
// an authority with '\', '[' without ']', or ']' without '[' is refused, and a
// non-ASCII netloc must not gain '/', '?', '#', '@' or ':' under NFKC
// normalization, as "℀" (to "a/c") would, since a server or proxy that
// normalizes it would see another host.
func validNetloc(netloc string) bool {
	if strings.Contains(netloc, `\`) || strings.Contains(netloc, "[") != strings.Contains(netloc, "]") {
		return false
	}
	return nfkcSafe(netloc)
}

var netlocDelimiters = strings.NewReplacer("/", "", "@", "", ":", "", "#", "", "?", "")

// nfkcSafe reports whether s contains no non-ASCII characters that normalize
// under NFKC to an authority delimiter ('/', '?', '#', '@' or ':').
func nfkcSafe(s string) bool {
	if isASCII(s) {
		return true
	}
	n := netlocDelimiters.Replace(s)
	normalized := norm.NFKC.String(n)
	return n == normalized || !strings.ContainsAny(normalized, "/?#@:")
}

// FormatHost brackets hostname when it contains ':'. Pure, total.
func FormatHost(hostname string) string {
	if strings.Contains(hostname, ":") {
		return "[" + hostname + "]"
	}
	return hostname
}

// ParseIPLiteral parses hostname as an IP address literal: dotted-quad IPv4
// (no leading zeros, four parts) or IPv6. A zoned IPv6 address is a literal
// and keeps its zone. Pure.
func ParseIPLiteral(hostname string) (netip.Addr, bool) {
	// A literal holds no '/' anywhere and no '%' inside its zone;
	// netip.ParseAddr accepts both inside a zone.
	if strings.Contains(hostname, "/") {
		return netip.Addr{}, false
	}
	addr, err := netip.ParseAddr(hostname)
	if err != nil || strings.Contains(addr.Zone(), "%") {
		return netip.Addr{}, false
	}
	return addr, true
}

var (
	blockedHostnames        = map[string]bool{"localhost": true, "metadata": true, "metadata.goog": true}
	blockedHostnameSuffixes = []string{".localhost", ".local", ".internal", ".metadata.goog"}
)

// IsBlockedHostname reports whether hostname is refused by name alone:
// localhost, metadata and metadata.goog, and names under .localhost, .local,
// .internal and .metadata.goog, ignoring case, trailing dots and IDNA
// equivalent forms (such as fullwidth characters and Unicode label
// separators). Pure, total.
func IsBlockedHostname(hostname string) bool {
	name := strings.TrimRight(labelSeparators.Replace(hostname), ".")
	if isBlockedASCIIName(strings.ToLower(name)) {
		return true
	}
	if isASCII(name) {
		return false
	}
	labels := strings.Split(name, ".")
	for i, label := range labels {
		if !isASCII(label) {
			if converted, err := lookupProfile.ToASCII(label); err == nil {
				labels[i] = converted
			}
		}
	}
	mapped := strings.TrimRight(strings.Join(labels, "."), ".")
	return isBlockedASCIIName(strings.ToLower(mapped))
}

func isBlockedASCIIName(name string) bool {
	if blockedHostnames[name] {
		return true
	}
	for _, suffix := range blockedHostnameSuffixes {
		if strings.HasSuffix(name, suffix) {
			return true
		}
	}
	return false
}

var nat64WellKnownPrefix = netip.MustParsePrefix("64:ff9b::/96")

// EmbeddedIPv4 returns the IPv4 address embedded in a mapped, 6to4, NAT64
// (64:ff9b::/96) or compatible (::a.b.c.d, low 32 bits not 0 or 1) IPv6
// address, ignoring the zone. Pure, total.
func EmbeddedIPv4(addr netip.Addr) (netip.Addr, bool) {
	if !addr.Is6() {
		return netip.Addr{}, false
	}
	addr = addr.WithZone("")
	b := addr.As16()
	low := netip.AddrFrom4([4]byte(b[12:16]))
	switch {
	case addr.Is4In6():
		return low, true
	case b[0] == 0x20 && b[1] == 0x02:
		return netip.AddrFrom4([4]byte(b[2:6])), true
	case nat64WellKnownPrefix.Contains(addr):
		return low, true
	case isCompatible(b):
		return low, true
	}
	return netip.Addr{}, false
}

// isCompatible reports whether b is an IPv4-compatible address ::a.b.c.d:
// the top 96 bits are zero and the low 32 bits are neither 0 nor 1, which
// are :: and ::1.
func isCompatible(b [16]byte) bool {
	if [12]byte(b[:12]) != [12]byte{} {
		return false
	}
	return b[12] != 0 || b[13] != 0 || b[14] != 0 || b[15] > 1
}

// IsBlockedAddress reports whether addr is refused: invalid, not globally
// reachable under the IANA special-purpose registries, or embedding a
// non-global IPv4 address.
// The zone is ignored. Pure, total.
func IsBlockedAddress(addr netip.Addr) bool {
	if !addr.IsValid() || !isGlobal(addr) {
		return true
	}
	embedded, ok := EmbeddedIPv4(addr)
	return ok && !isGlobal(embedded)
}

// lookupProfile converts a non-ASCII label as closely to IDNA 2003 as UTS 46
// allows: transitional mapping (ß to ss), and no STD3 or hyphen rules.
var lookupProfile = idna.New(idna.MapForLookup(), idna.Transitional(true), idna.StrictDomainName(false), idna.CheckHyphens(false))

// idna2008Profile converts a non-ASCII label using UTS 46 non-transitional
// mapping (IDNA 2008, preserving ß as xn--strae-oqa) without STD3 or hyphen
// rules.
var idna2008Profile = idna.New(idna.MapForLookup(), idna.Transitional(false), idna.StrictDomainName(false), idna.CheckHyphens(false))

// labelSeparators maps the IDNA label separators to '.'.
var labelSeparators = strings.NewReplacer("\u3002", ".", "\uff0e", ".", "\uff61", ".")

// errBadLabel is returned for a name whose labels cannot be converted. The
// idna package's own error text names the label, so it is not wrapped.
var errBadLabel = fmt.Errorf("%w: invalid host name label", ErrResolveFailed)

// ToASCIIHostname converts a host name to its IDNA ASCII form: an
// all-ASCII name is returned unchanged after the label checks (no empty
// label except a final one, no label of 64 bytes or more); otherwise each
// label (split at '.', U+3002, U+FF0E, U+FF61) that is not ASCII is
// converted with UTS 46 transitional mapping and Punycode, without the STD3
// and hyphen rules. Errors wrap ErrResolveFailed. Pure.
func ToASCIIHostname(hostname string) (string, error) {
	return toASCIIHostnameWith(hostname, lookupProfile)
}

// ToASCIIHostnameIDNA2008 converts hostname to ASCII using IDNA 2008
// non-transitional mapping. Errors wrap ErrResolveFailed. Pure.
func ToASCIIHostnameIDNA2008(hostname string) (string, error) {
	return toASCIIHostnameWith(hostname, idna2008Profile)
}

func toASCIIHostnameWith(hostname string, profile *idna.Profile) (string, error) {
	if isASCII(hostname) {
		labels := strings.Split(hostname, ".")
		for i, label := range labels {
			if (label == "" && i < len(labels)-1) || len(label) >= 64 {
				return "", errBadLabel
			}
		}
		return hostname, nil
	}
	labels := strings.Split(labelSeparators.Replace(hostname), ".")
	trailingDot := ""
	if labels[len(labels)-1] == "" {
		trailingDot = "."
		labels = labels[:len(labels)-1]
	}
	for i, label := range labels {
		converted, err := toASCIILabel(label, profile)
		if err != nil {
			return "", err
		}
		labels[i] = converted
	}
	return strings.Join(labels, ".") + trailingDot, nil
}

// toASCIILabel is the ToASCII operation for one label: an ASCII label is kept
// as it is, and every label must end up 1 to 63 bytes long.
func toASCIILabel(label string, profile *idna.Profile) (string, error) {
	if !isASCII(label) {
		converted, err := profile.ToASCII(label)
		if err != nil {
			return "", errBadLabel
		}
		label = converted
	}
	if label == "" || len(label) >= 64 {
		return "", errBadLabel
	}
	return label, nil
}

func isASCII(s string) bool {
	for i := range len(s) {
		if s[i] >= 0x80 {
			return false
		}
	}
	return true
}

// lookupError reports a failed LookupFunc call. It wraps both
// ErrResolveFailed and the lookup's own error, but its text includes neither
// the lookup's error nor the host: a resolver's error, such as a
// *net.DNSError, names the host it looked up.
type lookupError struct {
	err error
}

func (e *lookupError) Error() string {
	return ErrResolveFailed.Error() + ": lookup failed"
}

func (e *lookupError) Unwrap() []error {
	return []error{ErrResolveFailed, e.err}
}

// ResolveHostAddresses returns the addresses of hostname: an IP literal
// itself; a numeric IPv4 form (inet_aton rules: one to four parts, each
// decimal, octal with a leading 0 or hex with 0x, the last part filling the
// remaining bytes) as that address, including after IDNA mapping of a
// non-ASCII hostname; otherwise the answer of lookup, called once, with
// invalid addresses dropped. The lookup receives an ASCII hostname as given
// and a non-ASCII hostname as ToASCIIHostname converts it. A nil lookup
// returns an error wrapping ErrResolveFailed when a lookup is needed.
// Errors wrap ErrResolveFailed (conversion failure of a non-ASCII name, with
// no lookup call; lookup error; no valid address); the lookup's own error is
// kept with %w and never formatted with the host.
func ResolveHostAddresses(ctx context.Context, hostname string, lookup LookupFunc) ([]netip.Addr, error) {
	if addr, ok := parseNumericHost(hostname); ok {
		return []netip.Addr{addr}, nil
	}
	name := hostname
	if !isASCII(hostname) {
		if mapped, err := lookupProfile.ToASCII(labelSeparators.Replace(hostname)); err == nil {
			if addr, ok := parseNumericHost(mapped); ok {
				return []netip.Addr{addr}, nil
			}
		}
		converted, err := ToASCIIHostname(hostname)
		if err != nil {
			return nil, err
		}
		name = converted
	}
	if lookup == nil {
		return nil, fmt.Errorf("%w: no lookup function", ErrResolveFailed)
	}
	answer, err := lookup(ctx, name)
	if err != nil {
		return nil, &lookupError{err: err}
	}
	valid := make([]netip.Addr, 0, len(answer))
	for _, addr := range answer {
		if addr.IsValid() {
			valid = append(valid, addr)
		}
	}
	if len(valid) == 0 {
		return nil, fmt.Errorf("%w: no addresses", ErrResolveFailed)
	}
	return valid, nil
}

func parseNumericHost(host string) (netip.Addr, bool) {
	if addr, ok := ParseIPLiteral(host); ok {
		return addr, true
	}
	return parseInetAton(host)
}

// maxLastPart is the largest value of the last part of an inet_aton address
// with 1, 2, 3 or 4 parts.
var maxLastPart = [4]uint64{0xffffffff, 0xffffff, 0xffff, 0xff}

// parseInetAton parses s as glibc's __inet_aton_exact does, which is how
// getaddrinfo reads a numeric IPv4 host such as 2130706433, 127.1 or
// 0x7f.0.0.1 without DNS.
func parseInetAton(s string) (netip.Addr, bool) {
	parts := strings.Split(s, ".")
	if len(parts) > 4 {
		return netip.Addr{}, false
	}
	var word uint64
	for i, part := range parts {
		v, ok := parseInetAtonPart(part)
		if !ok {
			return netip.Addr{}, false
		}
		if i < len(parts)-1 {
			if v > 0xff {
				return netip.Addr{}, false
			}
			word |= v << (24 - 8*i)
			continue
		}
		if v > maxLastPart[len(parts)-1] {
			return netip.Addr{}, false
		}
		word |= v
	}
	return netip.AddrFrom4([4]byte{byte(word >> 24), byte(word >> 16), byte(word >> 8), byte(word)}), true
}

// parseInetAtonPart parses one part as strtoul with base 0 does when the
// whole part must be consumed: decimal, octal after a leading 0, hex after
// 0x or 0X. A value above 32 bits fails, as inet_aton fails it.
func parseInetAtonPart(part string) (uint64, bool) {
	if part == "" || part[0] < '0' || part[0] > '9' {
		return 0, false
	}
	base, digits := uint64(10), part
	if len(part) > 1 && part[0] == '0' {
		base, digits = 8, part[1:]
		if part[1] == 'x' || part[1] == 'X' {
			base, digits = 16, part[2:]
		}
	}
	if digits == "" {
		return 0, false
	}
	var v uint64
	for i := range len(digits) {
		d, ok := digitValue(digits[i])
		if !ok || d >= base {
			return 0, false
		}
		v = v*base + d
		if v > 0xffffffff {
			return 0, false
		}
	}
	return v, true
}

func digitValue(c byte) (uint64, bool) {
	switch {
	case '0' <= c && c <= '9':
		return uint64(c - '0'), true
	case 'a' <= c && c <= 'f':
		return uint64(c-'a') + 10, true
	case 'A' <= c && c <= 'F':
		return uint64(c-'A') + 10, true
	}
	return 0, false
}

var errBlockedAddress = fmt.Errorf("%w: address is not globally routable", ErrBlockedHost)

// ResolveDirectAddresses resolves hostname, removes duplicate addresses in
// order and returns an error wrapping ErrBlockedHost when any address is
// blocked.
func ResolveDirectAddresses(ctx context.Context, hostname string, lookup LookupFunc) ([]netip.Addr, error) {
	resolved, err := ResolveHostAddresses(ctx, hostname, lookup)
	if err != nil {
		return nil, err
	}
	unique := make([]netip.Addr, 0, len(resolved))
	seen := make(map[netip.Addr]bool, len(resolved))
	for _, addr := range resolved {
		if !seen[addr] {
			seen[addr] = true
			unique = append(unique, addr)
		}
	}
	if slices.ContainsFunc(unique, IsBlockedAddress) {
		return nil, errBlockedAddress
	}
	return unique, nil
}

// RejectBlockedProxiedHostname is the best-effort check for a host the proxy
// will resolve: nil when resolution fails (including a non-ASCII name
// that ToASCIIHostname refuses), an error wrapping ErrBlockedHost when any
// resolved address is blocked, nil otherwise.
func RejectBlockedProxiedHostname(ctx context.Context, hostname string, lookup LookupFunc) error {
	resolved, err := ResolveHostAddresses(ctx, hostname, lookup)
	if err != nil {
		// The proxy is the authoritative resolver; a local failure is not a
		// refusal (split-horizon DNS, egress-only networks).
		return nil
	}
	if slices.ContainsFunc(resolved, IsBlockedAddress) {
		return errBlockedAddress
	}
	return nil
}
