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

package urlvalidator_test

import (
	"context"
	"errors"
	"net/netip"
	"slices"
	"strings"
	"testing"

	"google.golang.org/adk/v2/internal/urlvalidator"
)

// Expected values in this file follow the IANA special-purpose address
// registries, IDNA 2003 label conversion and the numeric IPv4 forms glibc's
// getaddrinfo reads with AI_NUMERICHOST.

// lookupStub is a LookupFunc that records the names it is asked for.
type lookupStub struct {
	addrs []netip.Addr
	err   error
	calls []string
}

func (s *lookupStub) lookup(_ context.Context, host string) ([]netip.Addr, error) {
	s.calls = append(s.calls, host)
	return s.addrs, s.err
}

func addrs(texts ...string) []netip.Addr {
	out := make([]netip.Addr, 0, len(texts))
	for _, t := range texts {
		out = append(out, netip.MustParseAddr(t))
	}
	return out
}

func addrStrings(as []netip.Addr) []string {
	out := make([]string, 0, len(as))
	for _, a := range as {
		out = append(out, a.String())
	}
	return out
}

var errLookup = errors.New("lookup failed")

func TestParseRequestTarget(t *testing.T) {
	valid := []struct {
		in         string
		scheme     string
		hostname   string
		hostHeader string
		port       uint16
		hasPort    bool
	}{
		{"HTTP://Example.COM./a", "http", "example.com.", "example.com.", 0, false},
		{"https://example.com:443/", "https", "example.com", "example.com", 443, true},
		{"http://example.com:8080", "http", "example.com", "example.com:8080", 8080, true},
		{"http://example.com:0080/", "http", "example.com", "example.com", 80, true},
		{"https://example.com:0080/", "https", "example.com", "example.com:80", 80, true},
		{"http://example.com:/", "http", "example.com", "example.com", 0, false},
		{"http://example.com:0/", "http", "example.com", "example.com:0", 0, true},
		{"http://example.com:65535/", "http", "example.com", "example.com:65535", 65535, true},
		{"http://[64:FF9B::8.8.8.8]:81/x", "http", "64:ff9b::8.8.8.8", "[64:ff9b::8.8.8.8]:81", 81, true},
		{"http://user:pw@example.com/", "http", "example.com", "example.com", 0, false},
		{"http://user%5B:pw%2F@example.com/", "http", "example.com", "example.com", 0, false},
		{"http://%EF%BD%82%C3%BC%2F@example.com/", "http", "example.com", "example.com", 0, false},
		{`http://example.com?x=\@evil/`, "http", "example.com", "example.com", 0, false},
		{`http://example.com/dir\file`, "http", "example.com", "example.com", 0, false},
		{"http://example.com/\n", "http", "example.com", "example.com", 0, false},
		{"  http://example.com/", "http", "example.com", "example.com", 0, false},
		{"\x00\x1fhttp://example.com/", "http", "example.com", "example.com", 0, false},
		{"http://exam\nple.com/x", "http", "example.com", "example.com", 0, false},
		{"http://example.com\t/x", "http", "example.com", "example.com", 0, false},
		{"http://ex\r\nample.com/x", "http", "example.com", "example.com", 0, false},
		{"http://Bücher.example/", "http", "bücher.example", "bücher.example", 0, false},
		// A zone is kept as url.Parse decodes it, and its case is kept.
		{"http://[fe80::1%25eth0]/", "http", "fe80::1%eth0", "[fe80::1%eth0]", 0, false},
		{"http://[2001:4860:4860::8888%25lo]/", "http", "2001:4860:4860::8888%lo", "[2001:4860:4860::8888%lo]", 0, false},
		{"http://[FE80::1%25ETH0]/", "http", "fe80::1%ETH0", "[fe80::1%ETH0]", 0, false},
		{"http://A%25B.example/", "http", "a%B.example", "a%B.example", 0, false},
	}
	for _, tc := range valid {
		t.Run(tc.in, func(t *testing.T) {
			got, err := urlvalidator.ParseRequestTarget(tc.in)
			if err != nil {
				t.Fatalf("ParseRequestTarget() error = %v, want nil", err)
			}
			if got.ParsedURL == nil {
				t.Fatal("ParsedURL is nil")
			}
			if got.Scheme != tc.scheme || got.Hostname != tc.hostname || got.HostHeader != tc.hostHeader || got.Port != tc.port || got.HasPort != tc.hasPort {
				t.Errorf("ParseRequestTarget() = {Scheme:%q Hostname:%q HostHeader:%q Port:%d HasPort:%v}, want {Scheme:%q Hostname:%q HostHeader:%q Port:%d HasPort:%v}",
					got.Scheme, got.Hostname, got.HostHeader, got.Port, got.HasPort,
					tc.scheme, tc.hostname, tc.hostHeader, tc.port, tc.hasPort)
			}
		})
	}

	invalid := []string{
		"file:///etc/passwd",
		"ftp://example.com/",
		"example.com",
		"//example.com",
		"http:///x",
		"http:example.com",
		"http://example.com:99999/",
		"http://example.com:65536/",
		"http://example.com:+80/",
		"http://example.com:８０/",
		"http://[::1/",
		`http://169.254.169.254\@example.com/x`,
		`http://169.254.169.254\.example.com/x`,
		"http://[1.2.3.4]/",
		// Unbalanced brackets in the authority.
		"http://a]b/",
		"http://[fe80::1%25a%25b]/",
		"http://[fe80::1%25]/",
		// The authority gains '/' or '@' under NFKC normalization, raw or percent-encoded.
		"http://evil\u2100.com/",
		"http://evil%E2%84%80.com/",
		"http://u\u2100@example.com/",
		"http://u%E2%84%80@example.com/",
		"http://u:p%E2%84%80@example.com/",
		"http://ex\uff0fample.com/",
		"http://ex%EF%BC%8Fample.com/",
		"https://169.254.169.254%EF%BC%8F%EF%BC%A0evil.example/",
		"http://169.254.169.254%EF%BC%A0x.com/",
		"",
	}
	for _, in := range invalid {
		t.Run("invalid "+in, func(t *testing.T) {
			_, err := urlvalidator.ParseRequestTarget(in)
			if !errors.Is(err, urlvalidator.ErrInvalidURL) {
				t.Fatalf("ParseRequestTarget() error = %v, want ErrInvalidURL", err)
			}
		})
	}
}

func TestErrorsDoNotContainURL(t *testing.T) {
	const secret = "SECRET"
	for _, in := range []string{
		"ftp://x.example/?token=SECRET",
		"http://x.example:99999/?token=SECRET",
		"http://x.example:+80/?token=SECRET",
	} {
		_, err := urlvalidator.ParseRequestTarget(in)
		if err == nil {
			t.Fatalf("ParseRequestTarget(%d bytes) error = nil, want an error", len(in))
		}
		if strings.Contains(err.Error(), secret) || strings.Contains(err.Error(), "x.example") {
			t.Errorf("ParseRequestTarget() error text holds the url: %v", err)
		}
	}

	ctx := context.Background()
	if _, err := urlvalidator.ResolveDirectAddresses(ctx, "127.0.0.1", nil); err == nil || strings.Contains(err.Error(), "127.0.0.1") {
		t.Errorf("ResolveDirectAddresses(literal) error = %v, want an error without the address", err)
	}

	hostErr := errors.New("lookup x.example: no such host")
	failing := &lookupStub{err: hostErr}
	_, err := urlvalidator.ResolveDirectAddresses(ctx, "x.example", failing.lookup)
	if err == nil || strings.Contains(err.Error(), "x.example") {
		t.Errorf("ResolveDirectAddresses(failing lookup) error = %v, want an error without the host", err)
	}
	if !errors.Is(err, hostErr) {
		t.Errorf("ResolveDirectAddresses(failing lookup) error does not wrap the lookup's error")
	}

	blocked := &lookupStub{addrs: addrs("10.0.0.1")}
	err = urlvalidator.RejectBlockedProxiedHostname(ctx, "x.example", blocked.lookup)
	if err == nil || strings.Contains(err.Error(), "x.example") || strings.Contains(err.Error(), "10.0.0.1") {
		t.Errorf("RejectBlockedProxiedHostname() error = %v, want an error without the host or address", err)
	}
}

func TestIsBlockedHostname(t *testing.T) {
	blocked := []string{
		"localhost", "LOCALHOST.", "localhost..", "metadata", "metadata.goog",
		"a.metadata.goog", "a.localhost", "x.local", "metadata.google.internal", "X.INTERNAL.",
		"localhost\u3002", "localhost\u3002\u3002", "metadata\uff0egoogle\uff0einternal",
		"metadata\uff61google\uff61internal", "\uff4d\uff45\uff54\uff41\uff44\uff41\uff54\uff41",
		"\uff2c\uff2f\uff23\uff21\uff2c\uff28\uff2f\uff33\uff34\u3002",
		"local\u00adhost", "a.b\u00fccher\uff0einternal",
		"localhost.\u00ad", "metadata.google.internal.\u00ad", "metadata.google.internal.\u200b",
		"x.local\u3002\u00ad", "a..\uff4c\uff4f\uff43\uff41\uff4c\uff48\uff4f\uff53\uff54",
		strings.Repeat("a", 64) + ".\uff49\uff4e\uff54\uff45\uff52\uff4e\uff41\uff4c",
		"xn---.\uff4d\uff45\uff54\uff41\uff44\uff41\uff54\uff41\uff0e\uff47\uff4f\uff4f\uff47",
		"xn---.\uff4c\uff4f\uff43\uff41\uff4c\uff48\uff4f\uff53\uff54",
		"xn---.metadata.google.\uff49\uff4e\uff54\uff45\uff52\uff4e\uff41\uff4c",
		"a\ufe52b.\uff4c\uff4f\uff43\uff41\uff4c\uff48\uff4f\uff53\uff54",
	}
	for _, h := range blocked {
		if !urlvalidator.IsBlockedHostname(h) {
			t.Errorf("IsBlockedHostname(%q) = false, want true", h)
		}
	}
	allowed := []string{
		"localhost.example.com", "example.com", "notlocal", "mylocalhost",
		"metadata.example", "internal", "local", ".", "", "\u3002",
		"\uff4c\uff4f\uff43\uff41\uff4c\uff48\uff4f\uff53\uff54.example.com", "b\u00fccher.example",
	}
	for _, h := range allowed {
		if urlvalidator.IsBlockedHostname(h) {
			t.Errorf("IsBlockedHostname(%q) = true, want false", h)
		}
	}
}

func TestParseIPLiteral(t *testing.T) {
	literals := []struct {
		in, want, zone string
		is4In6         bool
	}{
		{"1.2.3.4", "1.2.3.4", "", false},
		{"::1", "::1", "", false},
		{"::ffff:1.2.3.4", "::ffff:1.2.3.4", "", true},
		{"64:ff9b::8.8.8.8", "64:ff9b::808:808", "", false},
		{"1:2:3:4:5:6:7:8", "1:2:3:4:5:6:7:8", "", false},
		{"1:2:3:4:5:6:7::", "1:2:3:4:5:6:7:0", "", false},
		{"fe80::1%eth0", "fe80::1%eth0", "eth0", false},
		{"2001:4860:4860::8888%lo", "2001:4860:4860::8888%lo", "lo", false},
		{"::ffff:1.2.3.4%x", "::ffff:1.2.3.4%x", "x", true},
	}
	for _, tc := range literals {
		got, ok := urlvalidator.ParseIPLiteral(tc.in)
		if !ok {
			t.Errorf("ParseIPLiteral(%q) ok = false, want true", tc.in)
			continue
		}
		if got.String() != tc.want || got.Zone() != tc.zone || got.Is4In6() != tc.is4In6 {
			t.Errorf("ParseIPLiteral(%q) = %v (zone %q, Is4In6 %v), want %v (zone %q, Is4In6 %v)",
				tc.in, got, got.Zone(), got.Is4In6(), tc.want, tc.zone, tc.is4In6)
		}
	}
	notLiterals := []string{
		"01.2.3.4", "1.2.3", "1.2.3.256", "127.1", "0x7f.0.0.1", "2130706433",
		"0177.0.0.1", "+1.2.3.4", "1.2.3.4 ", "1.2.3.4/24", "::g", "1::2::3",
		"12345::", "", "1::2:3:4:5:6:7:8", "::1.2.3.04",
		"fe80::1%", "fe80::1%a/b", "fe80::1%a%b", "fe80::1%eth0/x", "1.2.3.4%eth0",
	}
	for _, in := range notLiterals {
		if got, ok := urlvalidator.ParseIPLiteral(in); ok {
			t.Errorf("ParseIPLiteral(%q) = %v, true; want false", in, got)
		}
	}
}

func TestEmbeddedIPv4(t *testing.T) {
	embedding := []struct{ in, want string }{
		{"::ffff:10.0.0.1", "10.0.0.1"},
		{"2002:a9fe:a9fe::", "169.254.169.254"},
		{"64:ff9b::169.254.169.254", "169.254.169.254"},
		{"::169.254.169.254", "169.254.169.254"},
		{"::2", "0.0.0.2"},
		{"::ffff:10.0.0.1%x", "10.0.0.1"},
		{"64:ff9b::169.254.169.254%x", "169.254.169.254"},
	}
	for _, tc := range embedding {
		got, ok := urlvalidator.EmbeddedIPv4(netip.MustParseAddr(tc.in))
		if !ok || got.String() != tc.want {
			t.Errorf("EmbeddedIPv4(%s) = %v, %v; want %s, true", tc.in, got, ok, tc.want)
		}
	}
	for _, in := range []string{
		"::", "::1", "64:ff9b:1::808:808", "64:ff9b:0:1::1", "64:ff9b::1:0:0:1", "2001::1",
		"8.8.8.8", "2001:4860:4860::8888", "fe80::1%eth0",
	} {
		if got, ok := urlvalidator.EmbeddedIPv4(netip.MustParseAddr(in)); ok {
			t.Errorf("EmbeddedIPv4(%s) = %v, true; want false", in, got)
		}
	}
	if got, ok := urlvalidator.EmbeddedIPv4(netip.Addr{}); ok {
		t.Errorf("EmbeddedIPv4(zero) = %v, true; want false", got)
	}
}

func TestIsBlockedAddress(t *testing.T) {
	// B is blocked, A is allowed, under the IANA special-purpose registries.
	verdicts := map[string]byte{
		"9.255.255.255": 'A', "10.0.0.0": 'B', "10.255.255.255": 'B', "11.0.0.0": 'A',
		"100.63.255.255": 'A', "100.64.0.0": 'B', "100.127.255.255": 'B', "100.128.0.0": 'A',
		"126.255.255.255": 'A', "127.0.0.1": 'B', "128.0.0.0": 'A',
		"172.15.255.255": 'A', "172.16.0.0": 'B', "172.31.255.255": 'B', "172.32.0.0": 'A',
		"192.0.0.0": 'B', "192.0.0.8": 'B', "192.0.0.9": 'A', "192.0.0.10": 'A', "192.0.0.11": 'B',
		"192.0.0.170": 'B', "192.0.0.171": 'B', "192.0.0.172": 'B', "192.0.2.255": 'B', "192.0.3.0": 'A',
		"192.167.255.255": 'A', "192.168.0.0": 'B', "192.168.0.1": 'B', "192.168.255.255": 'B', "192.169.0.0": 'A',
		"198.17.255.255": 'A', "198.18.0.0": 'B', "198.19.255.255": 'B', "198.20.0.0": 'A',
		"198.51.99.255": 'A', "198.51.100.0": 'B', "198.51.100.1": 'B', "198.51.100.255": 'B', "198.51.101.0": 'A',
		"203.0.112.255": 'A', "203.0.113.0": 'B', "203.0.113.1": 'B', "203.0.113.255": 'B', "203.0.114.0": 'A',
		"224.0.0.1": 'A', "239.255.255.250": 'A', "240.0.0.0": 'B', "255.255.255.254": 'B',
		"255.255.255.255": 'B', "0.255.255.255": 'B', "1.0.0.0": 'A', "169.254.169.254": 'B',
		"169.255.0.0": 'A',
		"::1":         'B', "::": 'B', "::2": 'B', "::8.8.8.8": 'A', "::ffff:8.8.8.8": 'A',
		"::ffff:10.0.0.1": 'B', "::ffff:192.0.0.9": 'A', "::ffff:100.64.0.1": 'B',
		"64:ff9b::8.8.8.8": 'A', "64:ff9b::10.0.0.1": 'B', "64:ff9b::100.64.0.1": 'B',
		"64:ff9b:1::808:808": 'B', "64:ff9b::1:a9fe:a9fe": 'A', "64:ff9b:2::": 'A', "2001:1ff::": 'B', "2001:200::": 'A',
		"2001:1::": 'B', "2001:1::1": 'A', "2001:1::2": 'A', "2001:1::3": 'B', "2001:3::1": 'A',
		"2001:4:112::1": 'A', "2001:4:113::": 'B', "2001:20::1": 'A', "2001:2f::": 'A',
		"2001:30::1": 'A', "2001:3f::": 'A', "2001:40::": 'B', "2001:db8::1": 'B',
		"2002:808:808::": 'B', "3fff::1": 'B', "3fff:1000::": 'A', "100::1": 'B',
		"100:0:0:1::": 'A', "5f00::1": 'A', "fc00::1": 'B', "fe00::": 'A', "fe80::1": 'B',
		"fec0::": 'A', "ff02::1": 'A', "ff0e::1": 'A', "2001:4860:4860::8888": 'A',
		"fe80::1%eth0": 'B', "2001:4860:4860::8888%x": 'A', "64:ff9b::169.254.169.254%x": 'B',
	}
	for text, verdict := range verdicts {
		want := verdict == 'B'
		if got := urlvalidator.IsBlockedAddress(netip.MustParseAddr(text)); got != want {
			t.Errorf("IsBlockedAddress(%s) = %v, want %v", text, got, want)
		}
	}
	if !urlvalidator.IsBlockedAddress(netip.Addr{}) {
		t.Error("IsBlockedAddress(zero) = false, want true")
	}
}

func TestResolveDirectAddresses(t *testing.T) {
	ctx := context.Background()

	dup := &lookupStub{addrs: addrs("8.8.8.8", "8.8.8.8", "1.1.1.1")}
	got, err := urlvalidator.ResolveDirectAddresses(ctx, "example.com", dup.lookup)
	if err != nil || !slices.Equal(addrStrings(got), []string{"8.8.8.8", "1.1.1.1"}) || len(dup.calls) != 1 {
		t.Errorf("duplicates: got %v, %v with %d lookups; want [8.8.8.8 1.1.1.1], nil with 1", got, err, len(dup.calls))
	}

	zoned := &lookupStub{addrs: addrs("2001:4860:4860::8888%a", "2001:4860:4860::8888%b", "2001:4860:4860::8888%a")}
	got, err = urlvalidator.ResolveDirectAddresses(ctx, "example.com", zoned.lookup)
	if err != nil || !slices.Equal(addrStrings(got), []string{"2001:4860:4860::8888%a", "2001:4860:4860::8888%b"}) {
		t.Errorf("zoned duplicates: got %v, %v; want the two zones in order", got, err)
	}

	oneBlocked := &lookupStub{addrs: addrs("8.8.8.8", "169.254.169.254")}
	if _, err := urlvalidator.ResolveDirectAddresses(ctx, "example.com", oneBlocked.lookup); !errors.Is(err, urlvalidator.ErrBlockedHost) {
		t.Errorf("one blocked answer: error = %v, want ErrBlockedHost", err)
	}

	failing := &lookupStub{err: errLookup}
	if _, err := urlvalidator.ResolveDirectAddresses(ctx, "example.com", failing.lookup); !errors.Is(err, urlvalidator.ErrResolveFailed) {
		t.Errorf("lookup error: error = %v, want ErrResolveFailed", err)
	}

	empty := &lookupStub{}
	if _, err := urlvalidator.ResolveDirectAddresses(ctx, "example.com", empty.lookup); !errors.Is(err, urlvalidator.ErrResolveFailed) {
		t.Errorf("empty answer: error = %v, want ErrResolveFailed", err)
	}

	literal := &lookupStub{err: errLookup}
	got, err = urlvalidator.ResolveDirectAddresses(ctx, "8.8.8.8", literal.lookup)
	if err != nil || !slices.Equal(addrStrings(got), []string{"8.8.8.8"}) || len(literal.calls) != 0 {
		t.Errorf("allowed literal: got %v, %v with %d lookups; want [8.8.8.8], nil with 0", got, err, len(literal.calls))
	}

	blockedLiteral := &lookupStub{addrs: addrs("8.8.8.8")}
	_, err = urlvalidator.ResolveDirectAddresses(ctx, "10.0.0.1", blockedLiteral.lookup)
	if !errors.Is(err, urlvalidator.ErrBlockedHost) || len(blockedLiteral.calls) != 0 {
		t.Errorf("blocked literal: error = %v with %d lookups, want ErrBlockedHost with 0", err, len(blockedLiteral.calls))
	}
}

func TestResolveHostAddresses_HostNames(t *testing.T) {
	ctx := context.Background()
	long := strings.Repeat("a", 64) + ".example"

	// Names the lookup receives, each with one call.
	for _, tc := range []struct{ in, want string }{
		{"bücher.example", "xn--bcher-kva.example"},
		{"my_host.example.com", "my_host.example.com"},
		{"_dmarc.example.com", "_dmarc.example.com"},
		{"a..b.example", "a..b.example"},
		{long, long},
	} {
		s := &lookupStub{addrs: addrs("93.184.216.34")}
		got, err := urlvalidator.ResolveHostAddresses(ctx, tc.in, s.lookup)
		if err != nil || !slices.Equal(addrStrings(got), []string{"93.184.216.34"}) {
			t.Errorf("ResolveHostAddresses(%q) = %v, %v; want [93.184.216.34], nil", tc.in, got, err)
		}
		if !slices.Equal(s.calls, []string{tc.want}) {
			t.Errorf("ResolveHostAddresses(%q) looked up %q, want [%q]", tc.in, s.calls, tc.want)
		}
	}

	// ASCII names that IDNA conversion refuses still go to the lookup.
	for _, in := range []string{"a..b.example", long} {
		s := &lookupStub{err: errLookup}
		_, err := urlvalidator.ResolveHostAddresses(ctx, in, s.lookup)
		if !errors.Is(err, urlvalidator.ErrResolveFailed) || !errors.Is(err, errLookup) || len(s.calls) != 1 {
			t.Errorf("ResolveHostAddresses(%q) with a failing lookup: error = %v with %d lookups, want ErrResolveFailed wrapping the lookup error with 1", in, err, len(s.calls))
		}
	}

	refused := &lookupStub{addrs: addrs("93.184.216.34")}
	if _, err := urlvalidator.ResolveHostAddresses(ctx, "bücher..example", refused.lookup); !errors.Is(err, urlvalidator.ErrResolveFailed) || len(refused.calls) != 0 {
		t.Errorf("non-ASCII name with an empty label: error = %v with %d lookups, want ErrResolveFailed with 0", err, len(refused.calls))
	}

	// Numeric IPv4 forms glibc's getaddrinfo parses without DNS.
	for _, tc := range []struct{ in, want string }{
		{"2130706433", "127.0.0.1"},
		{"127.1", "127.0.0.1"},
		{"0x7f.1", "127.0.0.1"},
		{"0X7F.1", "127.0.0.1"},
		{"0177.0.0.1", "127.0.0.1"},
		{"169.254.43518", "169.254.169.254"},
		{"01.01.01.01", "1.1.1.1"},
		{"1.65536", "1.1.0.0"},
		{"0xffffffff", "255.255.255.255"},
		{"0", "0.0.0.0"},
		{"00000000000000000000001.1", "1.0.0.1"},
		{"１２７．１", "127.0.0.1"},
		{"２１３０７０６４３３", "127.0.0.1"},
		{"１６９．２５４．１６９．２５４", "169.254.169.254"},
		{"０ｘ７ｆ．１", "127.0.0.1"},
		{"８．８．８．８", "8.8.8.8"},
		{strings.Repeat("０", 70) + "１７７．１", "127.0.0.1"},
		{"０ｘ" + strings.Repeat("０", 62) + "ａ９．２５４．１６９．２５４", "169.254.169.254"},
		{"１２７．\u00ad１", "127.0.0.1"},
	} {
		s := &lookupStub{err: errLookup}
		got, err := urlvalidator.ResolveHostAddresses(ctx, tc.in, s.lookup)
		if err != nil || !slices.Equal(addrStrings(got), []string{tc.want}) || len(s.calls) != 0 {
			t.Errorf("ResolveHostAddresses(%q) = %v, %v with %d lookups; want [%s], nil with 0", tc.in, got, err, len(s.calls), tc.want)
		}
	}

	// Forms glibc does not read as numbers go to the lookup.
	for _, in := range []string{
		"08.1.1.1", "09", "4294967296", "18446744073709551617", "0x100000000", "127.0.0.1.", "0x", "1.0x",
		"1..2", ".1", "1.2.3.0x100", "1.2.0x10000", "1.2.3.4.5",
	} {
		s := &lookupStub{err: errLookup}
		_, err := urlvalidator.ResolveHostAddresses(ctx, in, s.lookup)
		if !errors.Is(err, urlvalidator.ErrResolveFailed) || !slices.Equal(s.calls, []string{in}) {
			t.Errorf("ResolveHostAddresses(%q): error = %v, lookups %q; want ErrResolveFailed after one lookup of the name", in, err, s.calls)
		}
	}

	withInvalid := &lookupStub{addrs: []netip.Addr{{}, netip.MustParseAddr("93.184.216.34")}}
	got, err := urlvalidator.ResolveHostAddresses(ctx, "example.com", withInvalid.lookup)
	if err != nil || !slices.Equal(addrStrings(got), []string{"93.184.216.34"}) {
		t.Errorf("answer with an invalid address: got %v, %v; want [93.184.216.34], nil", got, err)
	}
	onlyInvalid := &lookupStub{addrs: []netip.Addr{{}}}
	if _, err := urlvalidator.ResolveHostAddresses(ctx, "example.com", onlyInvalid.lookup); !errors.Is(err, urlvalidator.ErrResolveFailed) {
		t.Errorf("answer with only invalid addresses: error = %v, want ErrResolveFailed", err)
	}

	if _, err := urlvalidator.ResolveHostAddresses(ctx, "example.com", nil); !errors.Is(err, urlvalidator.ErrResolveFailed) {
		t.Errorf("nil lookup for a name: error = %v, want ErrResolveFailed", err)
	}
	got, err = urlvalidator.ResolveHostAddresses(ctx, "::1", nil)
	if err != nil || !slices.Equal(addrStrings(got), []string{"::1"}) {
		t.Errorf("nil lookup for a literal: got %v, %v; want [::1], nil", got, err)
	}
	got, err = urlvalidator.ResolveHostAddresses(ctx, "127.1", nil)
	if err != nil || !slices.Equal(addrStrings(got), []string{"127.0.0.1"}) {
		t.Errorf("nil lookup for a numeric form: got %v, %v; want [127.0.0.1], nil", got, err)
	}
}

func TestRejectBlockedProxiedHostname(t *testing.T) {
	ctx := context.Background()
	for _, tc := range []struct {
		name    string
		host    string
		lookup  *lookupStub
		blocked bool
		calls   int
	}{
		{"lookup error", "example.com", &lookupStub{err: errLookup}, false, 1},
		{"global answer", "example.com", &lookupStub{addrs: addrs("93.184.216.34")}, false, 1},
		{"one blocked answer", "example.com", &lookupStub{addrs: addrs("93.184.216.34", "169.254.169.254")}, true, 1},
		{"NAT64 metadata answer", "example.com", &lookupStub{addrs: addrs("64:ff9b::169.254.169.254")}, true, 1},
		{"zoned loopback answer", "example.com", &lookupStub{addrs: addrs("::1%lo")}, true, 1},
		{"allowed literal", "8.8.8.8", &lookupStub{addrs: addrs("10.0.0.1")}, false, 0},
		{"blocked literal", "10.0.0.1", &lookupStub{addrs: addrs("8.8.8.8")}, true, 0},
		{"decimal loopback", "2130706433", &lookupStub{addrs: addrs("8.8.8.8")}, true, 0},
		{"short loopback", "127.1", &lookupStub{addrs: addrs("8.8.8.8")}, true, 0},
		{"hex loopback", "0x7f.1", &lookupStub{addrs: addrs("8.8.8.8")}, true, 0},
		{"octal loopback", "0177.0.0.1", &lookupStub{addrs: addrs("8.8.8.8")}, true, 0},
		{"short metadata", "169.254.43518", &lookupStub{addrs: addrs("8.8.8.8")}, true, 0},
		{"fullwidth loopback", "１２７．１", &lookupStub{err: errLookup}, true, 0},
		{"fullwidth decimal loopback", "２１３０７０６４３３", &lookupStub{err: errLookup}, true, 0},
		{"fullwidth metadata", "１６９．２５４．１６９．２５４", &lookupStub{err: errLookup}, true, 0},
		{"fullwidth long octal loopback", strings.Repeat("０", 70) + "１７７．１", &lookupStub{err: errLookup}, true, 0},
		{"fullwidth long hex metadata", "０ｘ" + strings.Repeat("０", 62) + "ａ９．２５４．１６９．２５４", &lookupStub{err: errLookup}, true, 0},
		{"fullwidth allowed ipv4", "８．８．８．８", &lookupStub{addrs: addrs("10.0.0.1")}, false, 0},
		{"empty label, failing lookup", "a..b.example", &lookupStub{err: errLookup}, false, 1},
		{"empty label, global answer", "a..b.example", &lookupStub{addrs: addrs("93.184.216.34")}, false, 1},
		{"empty label, blocked answer", "a..b.example", &lookupStub{addrs: addrs("10.0.0.1")}, true, 1},
		{"non-ASCII empty label", "bücher..example", &lookupStub{addrs: addrs("10.0.0.1")}, false, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := urlvalidator.RejectBlockedProxiedHostname(ctx, tc.host, tc.lookup.lookup)
			if tc.blocked && !errors.Is(err, urlvalidator.ErrBlockedHost) {
				t.Errorf("RejectBlockedProxiedHostname() = %v, want ErrBlockedHost", err)
			}
			if !tc.blocked && err != nil {
				t.Errorf("RejectBlockedProxiedHostname() = %v, want nil", err)
			}
			if len(tc.lookup.calls) != tc.calls {
				t.Errorf("lookup calls = %d, want %d", len(tc.lookup.calls), tc.calls)
			}
		})
	}
}

func TestToASCIIHostname(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"bücher.example", "xn--bcher-kva.example"},
		{"BÜCHER.example", "xn--bcher-kva.example"},
		{"faß.example", "fass.example"},
		{"ＡＢＣ.example", "abc.example"},
		{"-bü.example", "xn---b-yka.example"},
		{"bücher.example.", "xn--bcher-kva.example."},
		{"bücher.example\u3002", "xn--bcher-kva.example."},
		{"bücher\uff0eexample", "xn--bcher-kva.example"},
		{"bücher\uff61example", "xn--bcher-kva.example"},
		{"my_host.example.com", "my_host.example.com"},
		{"_dmarc.example.com", "_dmarc.example.com"},
		{"EXAMPLE.com", "EXAMPLE.com"},
		{"a.", "a."},
		{"", ""},
		{strings.Repeat("a", 63) + ".example", strings.Repeat("a", 63) + ".example"},
	} {
		got, err := urlvalidator.ToASCIIHostname(tc.in)
		if err != nil || got != tc.want {
			t.Errorf("ToASCIIHostname(%q) = %q, %v; want %q, nil", tc.in, got, err, tc.want)
		}
	}
	for _, in := range []string{
		"a..b.example",
		strings.Repeat("a", 64) + ".example",
		".",
		"bücher..example",
		strings.Repeat("bü", 30) + ".example",
		strings.Repeat("a", 64) + ".bücher",
		"\u00ad.example",
		"\u3002",
	} {
		if got, err := urlvalidator.ToASCIIHostname(in); !errors.Is(err, urlvalidator.ErrResolveFailed) {
			t.Errorf("ToASCIIHostname(%q) = %q, %v; want ErrResolveFailed", in, got, err)
		}
	}
}

func TestFormatHost(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"example.com", "example.com"},
		{"8.8.8.8", "8.8.8.8"},
		{"::1", "[::1]"},
		{"fe80::1%eth0", "[fe80::1%eth0]"},
	} {
		if got := urlvalidator.FormatHost(tc.in); got != tc.want {
			t.Errorf("FormatHost(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestToASCIIHostnameIDNA2008(t *testing.T) {
	for _, tc := range []struct{ in, want string }{
		{"straße.example", "xn--strae-oqa.example"},
		{"bücher.example", "xn--bcher-kva.example"},
		{"bücher\u3002example.", "xn--bcher-kva.example."},
		{"example.com", "example.com"},
	} {
		got, err := urlvalidator.ToASCIIHostnameIDNA2008(tc.in)
		if err != nil || got != tc.want {
			t.Errorf("ToASCIIHostnameIDNA2008(%q) = %q, %v; want %q, nil", tc.in, got, err, tc.want)
		}
	}
	if got, err := urlvalidator.ToASCIIHostname("straße.example"); err != nil || got != "strasse.example" {
		t.Errorf("ToASCIIHostname(straße.example) = %q, %v; want strasse.example, nil", got, err)
	}
	for _, in := range []string{"a..b", strings.Repeat("a", 64) + ".example", "bücher..example"} {
		if got, err := urlvalidator.ToASCIIHostnameIDNA2008(in); !errors.Is(err, urlvalidator.ErrResolveFailed) {
			t.Errorf("ToASCIIHostnameIDNA2008(%q) = %q, %v; want ErrResolveFailed", in, got, err)
		}
	}
}

func TestParseRequestTarget_BackslashInAuthority(t *testing.T) {
	for _, in := range []string{
		`http://169.254.169.254\@example.com/x`,
		`http://u\a@example.com/x`,
		`http://example.com\foo/x`,
	} {
		_, err := urlvalidator.ParseRequestTarget(in)
		if !errors.Is(err, urlvalidator.ErrInvalidURL) {
			t.Errorf("ParseRequestTarget(%q) error = %v, want ErrInvalidURL", in, err)
		}
		if err != nil && strings.Contains(err.Error(), "example.com") {
			t.Errorf("ParseRequestTarget(%q) error leaked URL: %v", in, err)
		}
	}
}
