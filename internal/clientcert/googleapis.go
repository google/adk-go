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

package clientcert

import (
	"net"
	"net/url"
	"os"
	"runtime"
	"strings"
	"time"
)

// EndpointMode is the mTLS endpoint selection mode from GOOGLE_API_USE_MTLS_ENDPOINT.
type EndpointMode string

const (
	// EndpointAuto selects mTLS endpoints when client certificates are active.
	EndpointAuto EndpointMode = "auto"
	// EndpointAlways selects mTLS endpoints for supported Google API hosts.
	EndpointAlways EndpointMode = "always"
	// EndpointNever disables rewriting Google API hosts to mTLS endpoints.
	EndpointNever EndpointMode = "never"
)

// DefaultCacheTTL is how long a loaded default client certificate (or fallback)
// is reused before reloading to pick up rotated certificates.
const DefaultCacheTTL = 5 * time.Minute

const (
	envUseMTLSEndpoint   = "GOOGLE_API_USE_MTLS_ENDPOINT"
	googleAPIsSuffix     = ".googleapis.com"
	mtlsGoogleAPIsSuffix = ".mtls.googleapis.com"
)

var noMTLSGoogleAPIsSuffixes = []string{
	".us.rep.googleapis.com",
	".eu.rep.googleapis.com",
}

// EffectiveEndpointMode reads GOOGLE_API_USE_MTLS_ENDPOINT case-insensitively,
// returning EndpointAlways for "always", EndpointNever for "never", and
// EndpointAuto for empty, "auto", or any unrecognized value. Safe for concurrent use.
func EffectiveEndpointMode() EndpointMode {
	switch strings.ToLower(os.Getenv(envUseMTLSEndpoint)) {
	case string(EndpointAlways):
		return EndpointAlways
	case string(EndpointNever):
		return EndpointNever
	default:
		return EndpointAuto
	}
}

// UseClientCertEffective reports whether default Google client certificates are
// enabled by GOOGLE_API_USE_CLIENT_CERTIFICATE (case-insensitive "true"), else
// CLOUDSDK_CONTEXT_AWARE_USE_CLIENT_CERTIFICATE (non-empty, case-insensitive
// "true"), else presence of a valid workload section with non-empty cert_path
// and key_path in the certificate config file (when GOOGLE_CLOUD_UNIVERSE_DOMAIN
// is empty or "googleapis.com"). Safe for concurrent use.
func UseClientCertEffective() bool {
	if on, decided := switched(); decided {
		return on
	}
	if u := os.Getenv(envUniverseDomain); u != "" && u != "googleapis.com" {
		return false
	}
	path := os.Getenv(envCertConfig)
	if path == "" {
		path = defaultConfigPath(runtime.GOOS)
	}
	return path != "" && hasWorkloadSection(path)
}

// HasDefaultClientCertSource reports whether a usable default Google client
// certificate source is configured in the current environment, independently of
// GOOGLE_API_USE_CLIENT_CERTIFICATE and CLOUDSDK_CONTEXT_AWARE_USE_CLIENT_CERTIFICATE.
//
// It inspects GOOGLE_API_CERTIFICATE_CONFIG (if set, never falling back to the
// default gcloud config or host SecureConnect helpers when missing or empty),
// else gcloud's default certificate_config.json, else the auth library's default
// provider. For workload configs it returns true only when the file parses as
// valid JSON with non-empty cert_path and key_path (without reading PEM data).
// Safe for concurrent use.
func HasDefaultClientCertSource() bool {
	_, hasUsableSource, _, _ := certSourceDiscoverer()
	return hasUsableSource
}

// IsGoogleAPIsURL reports whether rawURL is an https:// URL on a valid subdomain
// of googleapis.com (mTLS or not), with no '@' or '\' in the authority, a
// non-empty dot-bounded service prefix, and not bare mtls.googleapis.com.
// Safe for concurrent use.
func IsGoogleAPIsURL(rawURL string) bool {
	_, _, ok := parseGoogleAPIsURL(rawURL)
	return ok
}

// AllGoogleAPIsURLs reports whether urls is non-empty and every element satisfies
// [IsGoogleAPIsURL]. Safe for concurrent use.
func AllGoogleAPIsURLs(urls []string) bool {
	if len(urls) == 0 {
		return false
	}
	for _, u := range urls {
		if !IsGoogleAPIsURL(u) {
			return false
		}
	}
	return true
}

// IsNonMTLSGoogleAPIsEndpoint reports whether rawURL satisfies [IsGoogleAPIsURL],
// does not already contain ".mtls.googleapis.com", and is not a multi-region REP
// endpoint (".us.rep.googleapis.com" or ".eu.rep.googleapis.com").
// Safe for concurrent use.
func IsNonMTLSGoogleAPIsEndpoint(rawURL string) bool {
	_, host, ok := parseGoogleAPIsURL(rawURL)
	if !ok {
		return false
	}
	if strings.Contains(host, mtlsGoogleAPIsSuffix) {
		return false
	}
	if isMultiRegionHost(host) {
		return false
	}
	return true
}

// EffectiveGoogleAPIsEndpoint rewrites a non-mTLS Google API URL to its
// ".mtls.googleapis.com" host, preserving port, path, query, and fragment, unless
// [EffectiveEndpointMode] is [EndpointNever] or [IsNonMTLSGoogleAPIsEndpoint] is
// false (in which case rawURL is returned unchanged). Safe for concurrent use.
func EffectiveGoogleAPIsEndpoint(rawURL string) string {
	if EffectiveEndpointMode() == EndpointNever || !IsNonMTLSGoogleAPIsEndpoint(rawURL) {
		return rawURL
	}
	u, host, ok := parseGoogleAPIsURL(rawURL)
	if !ok {
		return rawURL
	}
	newHost := strings.TrimSuffix(host, googleAPIsSuffix) + mtlsGoogleAPIsSuffix
	if port := u.Port(); port != "" {
		u.Host = net.JoinHostPort(newHost, port)
	} else {
		u.Host = newHost
	}
	u.Scheme = "https"
	return u.String()
}

// PlainGoogleAPIsURL rewrites an "https://*.mtls.googleapis.com" URL back to its
// "https://*.googleapis.com" host, preserving port, path, query, and fragment;
// all other URLs are returned unchanged. Safe for concurrent use.
func PlainGoogleAPIsURL(rawURL string) string {
	u, host, ok := parseGoogleAPIsURL(rawURL)
	if !ok || !strings.HasSuffix(host, mtlsGoogleAPIsSuffix) {
		return rawURL
	}
	newHost := strings.TrimSuffix(host, mtlsGoogleAPIsSuffix) + googleAPIsSuffix
	if port := u.Port(); port != "" {
		u.Host = net.JoinHostPort(newHost, port)
	} else {
		u.Host = newHost
	}
	u.Scheme = "https"
	return u.String()
}

// GetAPIEndpoint selects defaultTemplate or mtlsTemplate (substituting
// "{location}" with location) based on [EffectiveEndpointMode],
// [UseClientCertEffective], and [HasDefaultClientCertSource]. Multi-region REP
// endpoints (".us.rep.googleapis.com", ".eu.rep.googleapis.com") always return
// defaultTemplate, even when [EndpointAlways] is set. Safe for concurrent use.
func GetAPIEndpoint(location, defaultTemplate, mtlsTemplate string) string {
	defaultEP := strings.ReplaceAll(defaultTemplate, "{location}", location)
	if isMultiRegionHost(hostFromEndpoint(defaultEP)) {
		return defaultEP
	}
	mtlsEP := strings.ReplaceAll(mtlsTemplate, "{location}", location)
	switch EffectiveEndpointMode() {
	case EndpointAlways:
		return mtlsEP
	case EndpointNever:
		return defaultEP
	default:
		if UseClientCertEffective() && HasDefaultClientCertSource() {
			return mtlsEP
		}
		return defaultEP
	}
}

func parseGoogleAPIsURL(rawURL string) (*url.URL, string, bool) {
	if len(rawURL) < len("https://") || !strings.EqualFold(rawURL[:len("https://")], "https://") {
		return nil, "", false
	}
	rest := rawURL[len("https://"):]
	authority := rest
	if i := strings.IndexAny(rest, "/?#"); i >= 0 {
		authority = rest[:i]
	}
	if strings.ContainsAny(authority, `@\`) {
		return nil, "", false
	}
	u, err := url.Parse(rawURL)
	if err != nil || !strings.EqualFold(u.Scheme, "https") {
		return nil, "", false
	}
	host := strings.ToLower(u.Hostname())
	if !strings.HasSuffix(host, googleAPIsSuffix) {
		return nil, "", false
	}
	prefix := strings.TrimSuffix(host, googleAPIsSuffix)
	if prefix == "" || prefix == "mtls" || strings.HasPrefix(prefix, ".") || strings.HasSuffix(prefix, ".") || strings.Contains(prefix, "..") {
		return nil, "", false
	}
	return u, host, true
}

func isMultiRegionHost(host string) bool {
	h := strings.ToLower(host)
	for _, suffix := range noMTLSGoogleAPIsSuffixes {
		if strings.HasSuffix(h, suffix) {
			return true
		}
	}
	return false
}

func hostFromEndpoint(endpoint string) string {
	if strings.Contains(endpoint, "://") {
		if u, err := url.Parse(endpoint); err == nil {
			return strings.ToLower(u.Hostname())
		}
	}
	h := endpoint
	if i := strings.IndexAny(h, "/?#"); i >= 0 {
		h = h[:i]
	}
	if host, _, err := net.SplitHostPort(h); err == nil {
		h = host
	}
	return strings.ToLower(h)
}
