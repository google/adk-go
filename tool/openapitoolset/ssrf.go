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
	"bytes"
	"context"
	"crypto/tls"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"reflect"
	"strconv"
	"strings"
	"unicode/utf8"

	"golang.org/x/net/http/httpproxy"

	"google.golang.org/adk/v2/internal/urlvalidator"
)

// RequestInfo holds the outbound security constraints enforced by a [RESTAPITool]
// for one HTTP request when AllowPrivateNetworkAccess is false. The tool attaches
// it to the request's context before calling the transport; on a real
// *http.Transport the tool's cloned transport enforces the same values.
//
// The zero value indicates no security metadata was attached (for example, a
// request sent with AllowPrivateNetworkAccess set to true, or not sent by this
// package). RequestInfo is safe to read concurrently after retrieval.
type RequestInfo struct {
	// Proxy is the outbound proxy selected for this request, or nil for a direct
	// request (all IP-pinned requests are direct). Returned as a defensive copy;
	// mutating it does not affect the tool.
	Proxy *url.URL

	// ServerName is the ASCII (IDNA 2008) hostname to use for TLS SNI and
	// certificate verification on a direct pinned HTTPS request to a domain name.
	// It is empty for HTTP requests, IP literals, and proxied requests.
	ServerName string

	// CheckRedirect is the redirect policy enforced on the request's http.Client
	// when AllowPrivateNetworkAccess is false. It always returns
	// http.ErrUseLastResponse so redirects are never followed automatically.
	CheckRedirect func(req *http.Request, via []*http.Request) error

	// TLSConfig is a defensive clone of the *tls.Config configured by the tool's
	// default HTTP client for this request (carrying any loaded default Google
	// client certificate via GetClientCertificate, InsecureSkipVerify,
	// CABundlePath RootCAs, caller TLSConfig, and pinned ServerName), or nil
	// when a caller-supplied HTTPClient was used. Safe to read and mutate after
	// retrieval without affecting the tool.
	TLSConfig *tls.Config
}

type requestInfoKey struct{}

// RequestInfoFromContext returns a defensive copy of the [RequestInfo] attached
// to ctx (cloning Proxy and TLSConfig when non-nil) and reports whether one was
// present. Safe for concurrent use.
func RequestInfoFromContext(ctx context.Context) (RequestInfo, bool) {
	if ctx == nil {
		return RequestInfo{}, false
	}
	info, ok := ctx.Value(requestInfoKey{}).(RequestInfo)
	if !ok {
		return RequestInfo{}, false
	}
	if info.Proxy != nil {
		info.Proxy = cloneURL(info.Proxy)
	}
	if info.TLSConfig != nil {
		info.TLSConfig = info.TLSConfig.Clone()
	}
	return info, true
}

func withRequestInfo(req *http.Request, info RequestInfo) *http.Request {
	return req.WithContext(context.WithValue(req.Context(), requestInfoKey{}, info))
}

type validatedTarget struct {
	scheme     string
	asciiHost  string
	isLiteral  bool
	hostHeader string
	serverName string
	hasPort    bool
	port       uint16
	proxyURL   *url.URL
	addrs      []netip.Addr
}

func (t *RESTAPITool) validateTarget(ctx context.Context, target urlvalidator.RequestTarget) (validatedTarget, error) {
	literal, isLiteral := urlvalidator.ParseIPLiteral(target.Hostname)
	var asciiHost string
	if isLiteral {
		if literal.Zone() != "" {
			return validatedTarget{}, &inputValidationError{msg: "Blocked host."}
		}
		if urlvalidator.IsBlockedAddress(literal) {
			return validatedTarget{}, &inputValidationError{msg: "Blocked host."}
		}
		asciiHost = literal.String()
	} else {
		asciiHost = target.Hostname
		if !isASCII(asciiHost) {
			var err error
			asciiHost, err = urlvalidator.ToASCIIHostnameIDNA2008(target.Hostname)
			if err != nil {
				return validatedTarget{}, &inputValidationError{msg: err.Error()}
			}
		}
		if urlvalidator.IsBlockedHostname(target.Hostname) || urlvalidator.IsBlockedHostname(asciiHost) {
			return validatedTarget{}, &inputValidationError{msg: "Blocked host."}
		}
		if ip, ok := urlvalidator.ParseIPLiteral(asciiHost); ok && (ip.Zone() != "" || urlvalidator.IsBlockedAddress(ip)) {
			return validatedTarget{}, &inputValidationError{msg: "Blocked host."}
		}
	}

	hostHeader := urlvalidator.FormatHost(asciiHost)
	if target.HasPort && target.Port != defaultSchemePort(target.Scheme) {
		hostHeader += ":" + strconv.Itoa(int(target.Port))
	}

	proxyFn := t.effectiveProxyFunc()
	probeURL := cloneURL(target.ParsedURL)
	probeURL.User = nil
	probeURL.Host = formatHostWithOriginalPort(asciiHost, target.HasPort, target.Port)
	probeReq := &http.Request{
		Method: strings.ToUpper(t.endpoint.Method),
		URL:    probeURL,
		Host:   hostHeader,
	}
	proxyURL, err := proxyFn(probeReq)
	if err != nil {
		return validatedTarget{}, &inputValidationError{msg: "Proxy resolution failed."}
	}

	lookup := t.lookupHost
	if lookup == nil {
		lookup = defaultLookupHost
	}

	if proxyURL != nil {
		if !isLiteral {
			err := urlvalidator.RejectBlockedProxiedHostname(ctx, asciiHost, lookup)
			if ctx.Err() != nil {
				return validatedTarget{}, sanitizeTransportError(ctx.Err())
			}
			if err != nil {
				return validatedTarget{}, &inputValidationError{msg: err.Error()}
			}
		}
		return validatedTarget{
			scheme:     target.Scheme,
			asciiHost:  asciiHost,
			isLiteral:  isLiteral,
			hostHeader: hostHeader,
			serverName: "",
			hasPort:    target.HasPort,
			port:       target.Port,
			proxyURL:   proxyURL,
		}, nil
	}

	var addrs []netip.Addr
	if isLiteral {
		addrs = []netip.Addr{literal}
	} else {
		addrs, err = urlvalidator.ResolveDirectAddresses(ctx, asciiHost, lookup)
		if ctx.Err() != nil {
			return validatedTarget{}, sanitizeTransportError(ctx.Err())
		}
		if err != nil {
			return validatedTarget{}, &inputValidationError{msg: err.Error()}
		}
	}

	serverName := ""
	if target.Scheme == "https" && !isLiteral {
		serverName = asciiHost
	}
	return validatedTarget{
		scheme:     target.Scheme,
		asciiHost:  asciiHost,
		isLiteral:  isLiteral,
		hostHeader: hostHeader,
		serverName: serverName,
		hasPort:    target.HasPort,
		port:       target.Port,
		addrs:      addrs,
	}, nil
}

func (t *RESTAPITool) effectiveProxyFunc() func(*http.Request) (*url.URL, error) {
	if t.proxy != nil {
		return t.proxy
	}
	if t.httpClient != nil {
		if tr, ok := t.httpClient.Transport.(*http.Transport); ok && tr != nil {
			if tr.Proxy == nil {
				return func(*http.Request) (*url.URL, error) { return nil, nil }
			}
			if reflect.ValueOf(tr.Proxy).Pointer() == reflect.ValueOf(http.ProxyFromEnvironment).Pointer() {
				return proxyFromEnvironment
			}
			return tr.Proxy
		}
	}
	return proxyFromEnvironment
}

func proxyFromEnvironment(req *http.Request) (*url.URL, error) {
	cfg := httpproxy.FromEnvironment()
	allProxy := os.Getenv("all_proxy")
	if allProxy == "" {
		allProxy = os.Getenv("ALL_PROXY")
	}
	if allProxy != "" {
		if cfg.HTTPProxy == "" {
			cfg.HTTPProxy = allProxy
		}
		if cfg.HTTPSProxy == "" {
			cfg.HTTPSProxy = allProxy
		}
	}
	return cfg.ProxyFunc()(req.URL)
}

func cloneBaseTransport(rt http.RoundTripper) (*http.Transport, bool) {
	switch tr := rt.(type) {
	case nil:
		return baseTransport(), true
	case *http.Transport:
		if tr == nil {
			return baseTransport(), true
		}
		return tr.Clone(), true
	default:
		return nil, false
	}
}

func clonePinnedTransport(rt http.RoundTripper, target validatedTarget) (*http.Transport, bool) {
	tr, ok := cloneBaseTransport(rt)
	if !ok {
		return nil, false
	}
	tr.Proxy = nil
	tr.DialTLS = nil
	tr.DialTLSContext = nil
	if target.scheme == "https" {
		if target.serverName != "" {
			if tr.TLSClientConfig == nil {
				tr.TLSClientConfig = &tls.Config{}
			}
			tr.TLSClientConfig.ServerName = target.serverName
		} else if tr.TLSClientConfig != nil {
			tr.TLSClientConfig.ServerName = ""
		}
	}
	return tr, true
}

func (t *RESTAPITool) sendProtected(baseClient *http.Client, req *http.Request, body []byte, target validatedTarget, defaultTLS *tls.Config) (*httpResponse, any, error) {
	if target.proxyURL != nil {
		attemptClient := *baseClient
		attemptClient.CheckRedirect = refuseRedirect
		attemptReq := req.Clone(req.Context())
		u := cloneURL(req.URL)
		u.Host = formatHostWithOriginalPort(target.asciiHost, target.hasPort, target.port)
		attemptReq.URL = u
		clearHostHeaders(attemptReq.Header)
		attemptReq.Host = target.hostHeader
		if body != nil {
			attemptReq.Body = io.NopCloser(bytes.NewReader(body))
			attemptReq.ContentLength = int64(len(body))
			attemptReq.GetBody = func() (io.ReadCloser, error) {
				return io.NopCloser(bytes.NewReader(body)), nil
			}
		}
		info := RequestInfo{
			Proxy:         cloneURL(target.proxyURL),
			ServerName:    "",
			CheckRedirect: refuseRedirect,
			TLSConfig:     cloneTLSConfig(defaultTLS),
		}
		attemptReq = withRequestInfo(attemptReq, info)
		if tr, ok := cloneBaseTransport(baseClient.Transport); ok {
			tr.Proxy = http.ProxyURL(target.proxyURL)
			defer tr.CloseIdleConnections()
			attemptClient.Transport = tr
		}
		return executeHTTP(&attemptClient, attemptReq, t.name)
	}
	return t.sendPinned(baseClient, req, body, target, defaultTLS)
}

func (t *RESTAPITool) sendPinned(baseClient *http.Client, req *http.Request, body []byte, target validatedTarget, defaultTLS *tls.Config) (*httpResponse, any, error) {
	reqTLS := cloneTLSConfig(defaultTLS)
	if reqTLS != nil && target.scheme == "https" {
		reqTLS.ServerName = target.serverName
	}
	info := RequestInfo{
		Proxy:         nil,
		ServerName:    target.serverName,
		CheckRedirect: refuseRedirect,
		TLSConfig:     reqTLS,
	}
	for i, addr := range target.addrs {
		if err := req.Context().Err(); err != nil {
			return nil, nil, sanitizeTransportError(err)
		}
		resp, failure, retry, err := t.sendPinnedAttempt(baseClient, req, body, target, addr, info, i+1 < len(target.addrs))
		if retry {
			continue
		}
		return resp, failure, err
	}
	return nil, nil, fmt.Errorf("openapitoolset: no resolved address available")
}

func (t *RESTAPITool) sendPinnedAttempt(
	baseClient *http.Client,
	req *http.Request,
	body []byte,
	target validatedTarget,
	addr netip.Addr,
	info RequestInfo,
	canRetry bool,
) (*httpResponse, any, bool, error) {
	attemptClient := *baseClient
	attemptClient.CheckRedirect = refuseRedirect
	attemptReq := req.Clone(req.Context())
	u := cloneURL(req.URL)
	u.Host = formatHostWithOriginalPort(addr.String(), target.hasPort, target.port)
	attemptReq.URL = u
	clearHostHeaders(attemptReq.Header)
	attemptReq.Host = target.hostHeader
	if body != nil {
		attemptReq.Body = io.NopCloser(bytes.NewReader(body))
		attemptReq.ContentLength = int64(len(body))
		attemptReq.GetBody = func() (io.ReadCloser, error) {
			return io.NopCloser(bytes.NewReader(body)), nil
		}
	}
	attemptReq = attemptReq.WithContext(context.WithValue(attemptReq.Context(), requestInfoKey{}, info))
	if tr, ok := clonePinnedTransport(baseClient.Transport, target); ok {
		defer tr.CloseIdleConnections()
		attemptClient.Transport = tr
	}

	resp, err := attemptClient.Do(attemptReq)
	if err != nil {
		if canRetry && isConnectFailure(req.Context(), err) {
			return nil, nil, true, nil
		}
		failure, cerr := classifyTransportError(attemptReq, err, t.name)
		return nil, failure, false, cerr
	}
	respBody, err := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if err != nil {
		failure, cerr := classifyTransportError(attemptReq, err, t.name)
		return nil, failure, false, cerr
	}
	return &httpResponse{status: resp.StatusCode, header: resp.Header, body: respBody}, nil, false, nil
}

func clearHostHeaders(h http.Header) {
	for k := range h {
		if strings.EqualFold(k, "Host") {
			delete(h, k)
		}
	}
}

func isConnectFailure(reqCtx context.Context, err error) bool {
	if reqCtx.Err() != nil {
		return false
	}
	if class, ok := timeoutClass(err); ok && class == "ConnectTimeout" {
		return true
	}
	oe, ok := errors.AsType[*net.OpError](err)
	return ok && oe.Op == "dial"
}

func refuseRedirect(*http.Request, []*http.Request) error {
	return http.ErrUseLastResponse
}

func defaultLookupHost(ctx context.Context, host string) ([]netip.Addr, error) {
	addrs, err := net.DefaultResolver.LookupNetIP(ctx, "ip", host)
	if err != nil {
		return nil, err
	}
	for i := range addrs {
		addrs[i] = addrs[i].Unmap()
	}
	return addrs, nil
}

func formatHostWithOriginalPort(host string, hasPort bool, port uint16) string {
	h := urlvalidator.FormatHost(host)
	if hasPort {
		return h + ":" + strconv.Itoa(int(port))
	}
	return h
}

func defaultSchemePort(scheme string) uint16 {
	switch scheme {
	case "http":
		return 80
	case "https":
		return 443
	default:
		return 0
	}
}

func isASCII(s string) bool {
	for i := range len(s) {
		if s[i] >= utf8.RuneSelf {
			return false
		}
	}
	return true
}

func cloneURL(u *url.URL) *url.URL {
	if u == nil {
		return nil
	}
	cp := *u
	if u.User != nil {
		userCopy := *u.User
		cp.User = &userCopy
	}
	return &cp
}
