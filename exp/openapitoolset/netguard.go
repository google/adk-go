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

package openapitoolset

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"strings"

	"google.golang.org/adk/v2/internal/version"
)

// userAgent is the User-Agent a tool sends, naming ADK, its version and the
// tool, as adk-python's RestApiTool does.
func userAgent(toolName string) string {
	return fmt.Sprintf("%s (tool: %s)", version.TrackingHeader(nil), toolName)
}

// withoutRedirects returns a shallow copy of c that does not follow redirects:
// a 3xx response is returned as it is, and the tool reports it as an error
// status. adk-python sends with follow_redirects=False for the same reasons: a
// redirect would carry credential headers (an API key header,
// AdditionalHeaders, HeaderProvider headers) to another origin, and its target
// would not pass the URL checks. The copy shares c's transport, so connection
// reuse is unchanged, and c itself is not modified.
func withoutRedirects(c *http.Client) *http.Client {
	cc := *c
	cc.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }
	return &cc
}

// isGlobalUnicast reports whether ip is a globally routable unicast address,
// excluding loopback, private, link-local (including the cloud metadata range)
// and other non-global ranges.
func isGlobalUnicast(ip net.IP) bool {
	if !ip.IsGlobalUnicast() {
		return false
	}
	if ip.IsPrivate() || ip.IsLoopback() || ip.IsLinkLocalUnicast() ||
		ip.IsLinkLocalMulticast() || ip.IsInterfaceLocalMulticast() {
		return false
	}
	// Carrier-grade NAT (100.64.0.0/10): routable but not a public address.
	if ip4 := ip.To4(); ip4 != nil && ip4[0] == 100 && ip4[1]&0xc0 == 0x40 {
		return false
	}
	return true
}

// allowedSchemes are the URL schemes a tool may call.
var allowedSchemes = map[string]bool{"http": true, "https": true}

// blockedHostnames always designate the local machine or a metadata endpoint.
var blockedHostnames = map[string]bool{
	"localhost":     true,
	"metadata":      true,
	"metadata.goog": true,
}

// blockedHostnameSuffixes are reserved for loopback, link-local and internal
// networks.
var blockedHostnameSuffixes = []string{".localhost", ".local", ".internal", ".metadata.goog"}

// checkURL applies the lexical SSRF checks that do not need DNS: the scheme
// must be http or https, a hostname must be present, and the hostname must not
// name the local machine or internal infrastructure. It is the part of
// adk-python's _validate_url that holds whoever resolves DNS, so it applies
// whatever client the caller supplies. It returns an *inputValidationError so
// the message reaches the model.
func checkURL(rawURL string) error {
	parsed, err := url.Parse(rawURL)
	if err != nil {
		return &inputValidationError{fmt.Sprintf("Invalid url: %s", rawURL)}
	}
	if !allowedSchemes[strings.ToLower(parsed.Scheme)] {
		return &inputValidationError{fmt.Sprintf("Unsupported url scheme: %s", rawURL)}
	}
	host := parsed.Hostname()
	if host == "" {
		return &inputValidationError{fmt.Sprintf("URL is missing a hostname: %s", rawURL)}
	}
	if isBlockedHostname(host) {
		return &inputValidationError{"Blocked host: " + host}
	}
	if ip := net.ParseIP(host); ip != nil && !isGlobalUnicast(ip) {
		return &inputValidationError{"Blocked host: " + host}
	}
	return nil
}

func isBlockedHostname(host string) bool {
	h := strings.ToLower(strings.TrimRight(host, "."))
	if blockedHostnames[h] {
		return true
	}
	for _, suffix := range blockedHostnameSuffixes {
		if strings.HasSuffix(h, suffix) {
			return true
		}
	}
	return false
}

// requestErrorMessage turns a transport error into a message for the model
// without leaking the full request URL. A timeout is named; any other error
// is reduced to its cause, which carries the dialed address but not the URL's
// query.
func requestErrorMessage(err error) string {
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return "Request timed out."
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return "Request timed out."
	}
	// Strip the *url.Error wrapper, whose Error() prints the full request URL.
	if urlErr, ok := errors.AsType[*url.Error](err); ok {
		return fmt.Sprintf("the request could not be completed: %v", urlErr.Err)
	}
	return fmt.Sprintf("the request could not be completed: %v", err)
}
