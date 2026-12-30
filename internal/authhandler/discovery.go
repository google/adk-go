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

package authhandler

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"

	"golang.org/x/oauth2"

	"google.golang.org/adk/v2/internal/googlemtls"
	"google.golang.org/adk/v2/tool/toolauth"
)

// DiscoveryTimeout bounds each GET request to an OAuth2 well-known metadata URL.
const DiscoveryTimeout = 5 * time.Second

const (
	maxDiscoveryBodyBytes = 1 << 20
	maxDrainBytes         = 4 << 10
	googleAPIsSuffix      = ".googleapis.com"
	mtlsGoogleAPIsSuffix  = ".mtls.googleapis.com"
)

// ErrDiscoveryFailed reports that no well-known endpoint returned an accepted
// OAuth2 authorization server metadata document for the configured issuer URL.
var ErrDiscoveryFailed = errors.New("authhandler: OAuth2 metadata discovery failed")

// AuthServerMetadata holds the validated OAuth2 authorization server metadata
// fields used to populate missing flow URLs, with *.mtls.googleapis.com hosts
// normalized to plain *.googleapis.com hosts.
type AuthServerMetadata struct {
	Issuer                string
	AuthorizationEndpoint string
	TokenEndpoint         string
	ScopesSupported       []string
	RegistrationEndpoint  string
}

var discoveryTimeout = DiscoveryTimeout

// DiscoverAuthServerMetadata fetches and validates OAuth2 authorization server
// metadata from the issuer's well-known URLs. It returns (meta, nil) on the
// first accepted document, (nil, ErrDiscoveryFailed) when issuerURL is invalid
// or no well-known endpoint returns an accepted document, or (nil, wrapped
// ctx.Err()) when ctx is canceled or its deadline expires.
func DiscoverAuthServerMetadata(ctx context.Context, issuerURL string) (*AuthServerMetadata, error) {
	endpoints, ok := wellKnownEndpoints(issuerURL)
	if !ok {
		return nil, ErrDiscoveryFailed
	}
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("authhandler: OAuth2 metadata discovery: %w", err)
	}

	baseClient, _ := ctx.Value(oauth2.HTTPClient).(*http.Client)
	if baseClient == nil {
		baseClient = http.DefaultClient
	}
	client := *baseClient
	client.Timeout = 0
	client.CheckRedirect = func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}
	if !hasUserinfo(issuerURL) {
		client.Transport = googlemtls.NewTransport(baseClient.Transport)
		defer client.CloseIdleConnections()
	}

	expectedIssuer := strings.TrimRight(plainGoogleAPIsURL(issuerURL), "/")
	timeout := discoveryTimeout
	for _, endpoint := range endpoints {
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("authhandler: OAuth2 metadata discovery: %w", err)
		}
		meta, err := fetchMetadataEndpoint(ctx, &client, endpoint, expectedIssuer, timeout)
		if err != nil {
			return nil, err
		}
		if meta != nil {
			return meta, nil
		}
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("authhandler: OAuth2 metadata discovery: %w", err)
		}
	}
	return nil, ErrDiscoveryFailed
}

// hasUserinfo reports whether issuerURL carries userinfo. The well-known URLs
// drop it, so they are not the URL the issuer names, and discovery for such an
// issuer never presents the client certificate.
func hasUserinfo(issuerURL string) bool {
	u, err := url.Parse(issuerURL)
	return err == nil && u.User != nil
}

func wellKnownEndpoints(issuerURL string) ([]string, bool) {
	if issuerURL == "" {
		return nil, false
	}
	u, err := url.Parse(issuerURL)
	if err != nil {
		return nil, false
	}
	if (u.Scheme != "http" && u.Scheme != "https") || u.Host == "" || u.Hostname() == "" {
		return nil, false
	}
	if u.Scheme == "http" && !isLoopbackHost(u.Hostname()) {
		return nil, false
	}
	baseURL := u.Scheme + "://" + u.Host
	path := u.EscapedPath()
	if path != "" && path != "/" {
		return []string{
			baseURL + "/.well-known/oauth-authorization-server" + path,
			baseURL + "/.well-known/openid-configuration" + path,
			baseURL + path + "/.well-known/openid-configuration",
		}, true
	}
	return []string{
		baseURL + "/.well-known/oauth-authorization-server",
		baseURL + "/.well-known/openid-configuration",
	}, true
}

func isLoopbackHost(host string) bool {
	if strings.EqualFold(host, "localhost") {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

func fetchMetadataEndpoint(ctx context.Context, client *http.Client, endpoint, expectedIssuer string, timeout time.Duration) (*AuthServerMetadata, error) {
	reqCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, nil
	}
	resp, err := client.Do(req)
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, fmt.Errorf("authhandler: OAuth2 metadata discovery: %w", ctxErr)
		}
		return nil, nil
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode < http.StatusOK || resp.StatusCode >= http.StatusMultipleChoices {
		// Read the rejected body, up to a cap, so the next well-known URL can
		// reuse this connection rather than dialing, and for an mTLS host
		// handshaking, again.
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, maxDrainBytes))
		return nil, nil
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxDiscoveryBodyBytes+1))
	if err != nil {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return nil, fmt.Errorf("authhandler: OAuth2 metadata discovery: %w", ctxErr)
		}
		return nil, nil
	}
	if len(body) > maxDiscoveryBodyBytes {
		return nil, nil
	}

	var raw struct {
		Issuer                *string  `json:"issuer"`
		AuthorizationEndpoint *string  `json:"authorization_endpoint"`
		TokenEndpoint         *string  `json:"token_endpoint"`
		ScopesSupported       []string `json:"scopes_supported"`
		RegistrationEndpoint  *string  `json:"registration_endpoint"`
	}
	if err := json.Unmarshal(body, &raw); err != nil {
		return nil, nil
	}
	if raw.Issuer == nil || raw.AuthorizationEndpoint == nil || raw.TokenEndpoint == nil {
		return nil, nil
	}

	meta := &AuthServerMetadata{
		Issuer:                plainGoogleAPIsURL(*raw.Issuer),
		AuthorizationEndpoint: plainGoogleAPIsURL(*raw.AuthorizationEndpoint),
		TokenEndpoint:         plainGoogleAPIsURL(*raw.TokenEndpoint),
		ScopesSupported:       raw.ScopesSupported,
	}
	if raw.RegistrationEndpoint != nil && *raw.RegistrationEndpoint != "" {
		meta.RegistrationEndpoint = plainGoogleAPIsURL(*raw.RegistrationEndpoint)
	}
	if strings.TrimRight(meta.Issuer, "/") != expectedIssuer {
		return nil, nil
	}
	return meta, nil
}

// WithDiscoveredEndpoints returns an immutable copy of cfg whose CredentialKey
// is pinned to key and whose missing OAuth2 flow URLs are filled from meta.
// Developer-set flow URLs are preserved, and cfg and meta are never mutated.
func WithDiscoveredEndpoints(cfg *toolauth.Config, key string, meta *AuthServerMetadata) *toolauth.Config {
	out := *cfg
	out.CredentialKey = key
	if cfg.AuthScheme.Flows == nil || meta == nil {
		return &out
	}
	flows := *cfg.AuthScheme.Flows
	if flows.Implicit != nil {
		f := *flows.Implicit
		if f.AuthorizationURL == "" {
			f.AuthorizationURL = meta.AuthorizationEndpoint
		}
		flows.Implicit = &f
	}
	if flows.Password != nil {
		f := *flows.Password
		if f.TokenURL == "" {
			f.TokenURL = meta.TokenEndpoint
		}
		flows.Password = &f
	}
	if flows.ClientCredentials != nil {
		f := *flows.ClientCredentials
		if f.TokenURL == "" {
			f.TokenURL = meta.TokenEndpoint
		}
		flows.ClientCredentials = &f
	}
	if flows.AuthorizationCode != nil {
		f := *flows.AuthorizationCode
		if f.AuthorizationURL == "" {
			f.AuthorizationURL = meta.AuthorizationEndpoint
		}
		if f.TokenURL == "" {
			f.TokenURL = meta.TokenEndpoint
		}
		flows.AuthorizationCode = &f
	}
	out.AuthScheme.Flows = &flows
	return &out
}

// plainGoogleAPIsURL returns rawURL with a *.mtls.googleapis.com host replaced
// by the *.googleapis.com host of the same name, keeping the port. Only ASCII
// host names are replaced (see googlemtls.ASCIIName); every other URL is
// returned unchanged.
func plainGoogleAPIsURL(rawURL string) string {
	u, err := url.Parse(rawURL)
	if err != nil || !googlemtls.ASCIIName(u.Hostname()) {
		return rawURL
	}
	host := strings.ToLower(u.Hostname())
	if len(host) <= len(mtlsGoogleAPIsSuffix) || !strings.HasSuffix(host, mtlsGoogleAPIsSuffix) {
		return rawURL
	}
	newHost := host[:len(host)-len(mtlsGoogleAPIsSuffix)] + googleAPIsSuffix
	if port := u.Port(); port != "" {
		u.Host = net.JoinHostPort(newHost, port)
	} else {
		u.Host = newHost
	}
	return u.String()
}
