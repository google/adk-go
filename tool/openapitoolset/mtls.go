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
	"crypto/tls"
	"fmt"
	"net"
	"net/http"
	"sync"
	"time"

	"google.golang.org/adk/v2/internal/clientcert"
	"google.golang.org/adk/v2/internal/urlvalidator"
)

// stdDefaultTransport captures the process's initial http.DefaultTransport so
// cloneTransportWithTimeouts distinguishes an untouched standard transport from
// a custom *http.Transport whose DialContext must be preserved.
var stdDefaultTransport = http.DefaultTransport

var (
	pooledDefaultMu     sync.Mutex
	pooledDefaultKey    *http.Transport
	pooledDefaultClient *http.Client
)

func validateTLSConfig(insecureSkipVerify bool, caBundlePath string, tlsCfg *tls.Config) error {
	count := 0
	if insecureSkipVerify {
		count++
	}
	if caBundlePath != "" {
		count++
	}
	if tlsCfg != nil {
		count++
	}
	if count > 1 {
		return fmt.Errorf("%w: InsecureSkipVerify, CABundlePath, and TLSConfig are mutually exclusive", ErrInvalidToolConfig)
	}
	return nil
}

func cloneTLSConfig(cfg *tls.Config) *tls.Config {
	if cfg == nil {
		return nil
	}
	return cfg.Clone()
}

func (t *RESTAPITool) resolveDefaultTLS(rawBase string) (effectiveTLS *tls.Config, mtlsActive bool, err error) {
	if t.tlsConfig != nil {
		return t.tlsConfig.Clone(), false, nil
	}
	if clientcert.IsGoogleAPIsURL(rawBase) {
		opts := clientcert.VerifyOptions{
			InsecureSkipVerify: t.insecureSkipVerify,
			CABundlePath:       t.caBundlePath,
		}
		tlsCfg, ok, err := clientcert.DefaultTLSConfig(opts)
		if err != nil {
			return nil, false, fmt.Errorf("openapitoolset: configure TLS: %w", err)
		}
		if ok {
			return tlsCfg, true, nil
		}
	}
	if t.insecureSkipVerify {
		return &tls.Config{InsecureSkipVerify: true}, false, nil
	}
	if t.caBundlePath != "" {
		pool, err := clientcert.LoadCABundle(t.caBundlePath)
		if err != nil {
			return nil, false, fmt.Errorf("openapitoolset: configure TLS: %w", err)
		}
		return &tls.Config{RootCAs: pool}, false, nil
	}
	return &tls.Config{}, false, nil
}

// rewritePreparedToMTLS rewrites p to its .mtls.googleapis.com host before
// SSRF DNS validation and IP pinning. It is a no-op when
// clientcert.EffectiveGoogleAPIsEndpoint returns p.rawBase unchanged.
func rewritePreparedToMTLS(p *preparedRequest) error {
	rewritten := clientcert.EffectiveGoogleAPIsEndpoint(p.rawBase)
	if rewritten == p.rawBase {
		return nil
	}
	target, err := urlvalidator.ParseRequestTarget(rewritten)
	if err != nil {
		return &inputValidationError{msg: err.Error()}
	}
	p.rawBase = rewritten
	p.target = target
	// Update host only so substituted path and merged query parameters on
	// p.req.URL remain intact.
	p.req.URL.Host = target.ParsedURL.Host
	p.req.Host = target.HostHeader
	clearHostHeaders(p.req.Header)
	return nil
}

func cloneTransportWithTimeouts(tr *http.Transport) *http.Transport {
	cloned := tr.Clone()
	if tr.DialContext != nil && tr != stdDefaultTransport {
		baseDial := tr.DialContext
		cloned.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
			c, err := baseDial(ctx, network, addr)
			if err != nil {
				return nil, err
			}
			return &deadlineConn{Conn: c}, nil
		}
	} else {
		dialer := &net.Dialer{Timeout: connectTimeout, KeepAlive: 30 * time.Second}
		cloned.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
			c, err := dialer.DialContext(ctx, network, addr)
			if err != nil {
				return nil, err
			}
			return &deadlineConn{Conn: c}, nil
		}
	}
	cloned.TLSHandshakeTimeout = connectTimeout
	cloned.ResponseHeaderTimeout = ioTimeout
	cloned.MaxConnsPerHost = 0
	return cloned
}

func newTimeoutBaseTransport() *http.Transport {
	tr := &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		ForceAttemptHTTP2:     true,
		MaxIdleConns:          100,
		IdleConnTimeout:       90 * time.Second,
		ExpectContinueTimeout: time.Second,
	}
	dialer := &net.Dialer{Timeout: connectTimeout, KeepAlive: 30 * time.Second}
	tr.DialContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		c, err := dialer.DialContext(ctx, network, addr)
		if err != nil {
			return nil, err
		}
		return &deadlineConn{Conn: c}, nil
	}
	tr.TLSHandshakeTimeout = connectTimeout
	tr.ResponseHeaderTimeout = ioTimeout
	tr.MaxConnsPerHost = 0
	return tr
}

func getPooledDefaultClient(tr *http.Transport) *http.Client {
	pooledDefaultMu.Lock()
	defer pooledDefaultMu.Unlock()
	if pooledDefaultKey == tr && pooledDefaultClient != nil {
		return pooledDefaultClient
	}
	c := &http.Client{
		Transport:     cloneTransportWithTimeouts(tr),
		CheckRedirect: refuseRedirect,
	}
	pooledDefaultKey = tr
	pooledDefaultClient = c
	return c
}

func (t *RESTAPITool) defaultClient(effectiveTLS *tls.Config, mtlsActive, rewriteHost bool) (*http.Client, func()) {
	plainDefault := !mtlsActive && t.tlsConfig == nil && !t.insecureSkipVerify && t.caBundlePath == ""
	dt := http.DefaultTransport
	switch tr := dt.(type) {
	case *http.Transport:
		if tr == nil {
			cloned := newTimeoutBaseTransport()
			if !plainDefault {
				cloned.TLSClientConfig = cloneTLSConfig(effectiveTLS)
			}
			var rt http.RoundTripper = cloned
			if rewriteHost {
				rt = clientcert.NewMTLSRewritingTransport(rt)
			}
			return &http.Client{Transport: rt, CheckRedirect: refuseRedirect}, cloned.CloseIdleConnections
		}
		if plainDefault {
			return getPooledDefaultClient(tr), func() {}
		}
		cloned := cloneTransportWithTimeouts(tr)
		cloned.TLSClientConfig = cloneTLSConfig(effectiveTLS)
		var rt http.RoundTripper = cloned
		if rewriteHost {
			rt = clientcert.NewMTLSRewritingTransport(rt)
		}
		return &http.Client{Transport: rt, CheckRedirect: refuseRedirect}, cloned.CloseIdleConnections
	case nil:
		cloned := newTimeoutBaseTransport()
		if !plainDefault {
			cloned.TLSClientConfig = cloneTLSConfig(effectiveTLS)
		}
		var rt http.RoundTripper = cloned
		if rewriteHost {
			rt = clientcert.NewMTLSRewritingTransport(rt)
		}
		return &http.Client{Transport: rt, CheckRedirect: refuseRedirect}, cloned.CloseIdleConnections
	default:
		rt := dt
		if rewriteHost {
			rt = clientcert.NewMTLSRewritingTransport(rt)
		}
		return &http.Client{Transport: rt, CheckRedirect: refuseRedirect}, func() {}
	}
}
