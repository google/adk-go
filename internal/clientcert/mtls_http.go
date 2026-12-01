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
	"bytes"
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
)

// VerifyOptions configures server TLS verification for [DefaultTLSConfig].
// Zero value uses system root certificates. If both InsecureSkipVerify and
// CABundlePath are set, InsecureSkipVerify takes precedence.
type VerifyOptions struct {
	InsecureSkipVerify bool
	CABundlePath       string
}

// LoadCABundle reads PEM-encoded root certificates from path, which may name a
// single PEM file or a directory of PEM files, and returns an *x509.CertPool
// containing them. For a directory, top-level non-directory entries (following
// symlinks) are read and subdirectories are skipped. Returns an error if path
// or any regular file within it cannot be read, or if no valid PEM certificate
// blocks are found. Safe for concurrent use.
func LoadCABundle(path string) (*x509.CertPool, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, fmt.Errorf("clientcert: stat CA bundle %q: %w", path, err)
	}
	pool := x509.NewCertPool()
	if !info.IsDir() {
		data, err := os.ReadFile(path)
		if err != nil {
			return nil, fmt.Errorf("clientcert: read CA bundle %q: %w", path, err)
		}
		if !pool.AppendCertsFromPEM(data) {
			return nil, fmt.Errorf("clientcert: CA bundle %q contains no valid PEM certificates", path)
		}
		return pool, nil
	}
	entries, err := os.ReadDir(path)
	if err != nil {
		return nil, fmt.Errorf("clientcert: read CA bundle directory %q: %w", path, err)
	}
	loaded := false
	for _, entry := range entries {
		entryPath := filepath.Join(path, entry.Name())
		fi, err := os.Stat(entryPath)
		if err != nil {
			return nil, fmt.Errorf("clientcert: stat CA bundle entry %q: %w", entryPath, err)
		}
		if fi.IsDir() {
			continue
		}
		data, err := os.ReadFile(entryPath)
		if err != nil {
			return nil, fmt.Errorf("clientcert: read CA bundle entry %q: %w", entryPath, err)
		}
		if pool.AppendCertsFromPEM(data) {
			loaded = true
		}
	}
	if !loaded {
		return nil, fmt.Errorf("clientcert: CA bundle directory %q contains no valid PEM certificates", path)
	}
	return pool, nil
}

const maxCacheEntries = 64

type cacheKey struct {
	insecureSkipVerify bool
	caBundlePath       string
	certConfigPath     string
}

type cacheEntry struct {
	tlsConfig   *tls.Config
	expiresAt   time.Time
	insertedSeq uint64
}

type certCacheStore struct {
	mu      sync.Mutex
	entries map[cacheKey]cacheEntry
	seq     uint64
}

func (c *certCacheStore) getLocked(key cacheKey, now time.Time) (*tls.Config, bool) {
	if c.entries == nil {
		return nil, false
	}
	entry, ok := c.entries[key]
	if !ok || !now.Before(entry.expiresAt) {
		return nil, false
	}
	if entry.tlsConfig == nil {
		return nil, true
	}
	return entry.tlsConfig.Clone(), true
}

func (c *certCacheStore) setLocked(key cacheKey, cfg *tls.Config, now time.Time) {
	if c.entries == nil {
		c.entries = make(map[cacheKey]cacheEntry)
	}
	for k, e := range c.entries {
		if !now.Before(e.expiresAt) {
			delete(c.entries, k)
		}
	}
	if _, exists := c.entries[key]; !exists && len(c.entries) >= maxCacheEntries {
		var (
			evictKey cacheKey
			evictSet bool
			evictExp time.Time
			evictSeq uint64
		)
		for k, e := range c.entries {
			if !evictSet || e.expiresAt.Before(evictExp) || (e.expiresAt.Equal(evictExp) && e.insertedSeq < evictSeq) {
				evictKey = k
				evictSet = true
				evictExp = e.expiresAt
				evictSeq = e.insertedSeq
			}
		}
		if evictSet {
			delete(c.entries, evictKey)
		}
	}
	c.seq++
	c.entries[key] = cacheEntry{
		tlsConfig:   cfg,
		expiresAt:   now.Add(DefaultCacheTTL),
		insertedSeq: c.seq,
	}
}

func (c *certCacheStore) clear() {
	c.mu.Lock()
	c.entries = nil
	c.mu.Unlock()
}

var (
	defaultCertCache     certCacheStore
	nowFunc              = time.Now
	certSourceDiscoverer = discoverCertSource
)

type certLoadError struct{ err error }

func (e *certLoadError) Error() string { return e.err.Error() }
func (e *certLoadError) Unwrap() error { return e.err }

func warnLog(msg string, err error) {
	slog.Default().Warn(msg, "error", err) //nolint:forbidigo // certificate load error falls back to plain TLS rather than failing the request, and library code has no injected logger
}

type certConfigFile struct {
	CertConfigs struct {
		Workload *struct {
			CertPath string `json:"cert_path"`
			KeyPath  string `json:"key_path"`
		} `json:"workload"`
		ECPClient     json.RawMessage `json:"ecp_client"`
		PKCS11        json.RawMessage `json:"pkcs11"`
		MacOSKeychain json.RawMessage `json:"macos_keychain"`
		MyStore       json.RawMessage `json:"mystore"`
	} `json:"cert_configs"`
}

func hasWorkloadSection(path string) bool {
	data, err := os.ReadFile(path)
	if err != nil {
		return false
	}
	var cfg certConfigFile
	if err := json.Unmarshal(data, &cfg); err != nil {
		return false
	}
	w := cfg.CertConfigs.Workload
	return w != nil && w.CertPath != "" && w.KeyPath != ""
}

func isNonNullJSON(raw json.RawMessage) bool {
	s := bytes.TrimSpace(raw)
	return len(s) > 0 && !bytes.Equal(s, []byte("null"))
}

func discoverCertSource() (cfgPath string, hasUsableSource, shouldLoad bool, load func() (*tls.Certificate, error)) {
	if explicitPath := os.Getenv(envCertConfig); explicitPath != "" {
		return inspectConfigFile(explicitPath)
	}
	defPath := defaultConfigPath(runtime.GOOS)
	if defPath != "" {
		if p, usable, should, fn := inspectConfigFile(defPath); usable || should {
			return p, usable, should, fn
		}
	}
	return discoverAuthLibrarySource(defPath)
}

func inspectConfigFile(path string) (cfgPath string, hasUsableSource, shouldLoad bool, load func() (*tls.Certificate, error)) {
	data, err := os.ReadFile(path)
	if err != nil {
		return "", false, false, nil
	}
	var cfg certConfigFile
	if err := json.Unmarshal(data, &cfg); err != nil {
		parseErr := fmt.Errorf("clientcert: parse certificate config %s: %w", path, err)
		return path, false, true, func() (*tls.Certificate, error) {
			return nil, &certLoadError{err: parseErr}
		}
	}
	if w := cfg.CertConfigs.Workload; w != nil {
		if w.CertPath == "" || w.KeyPath == "" {
			missingErr := fmt.Errorf("clientcert: certificate config %s: workload section requires cert_path and key_path", path)
			return path, false, true, func() (*tls.Certificate, error) {
				return nil, &certLoadError{err: missingErr}
			}
		}
		certPath, keyPath := w.CertPath, w.KeyPath
		return path, true, true, func() (*tls.Certificate, error) {
			cert, err := tls.LoadX509KeyPair(certPath, keyPath)
			if err != nil {
				return nil, &certLoadError{err: fmt.Errorf("clientcert: load workload certificate: %w", err)}
			}
			return &cert, nil
		}
	}
	cc := cfg.CertConfigs
	if isNonNullJSON(cc.ECPClient) || isNonNullJSON(cc.PKCS11) || isNonNullJSON(cc.MacOSKeychain) || isNonNullJSON(cc.MyStore) {
		return discoverAuthLibrarySource(path)
	}
	return "", false, false, nil
}

func discoverAuthLibrarySource(cfgPath string) (string, bool, bool, func() (*tls.Certificate, error)) {
	src, err := authLibrary(nil)
	if err != nil {
		return cfgPath, false, true, func() (*tls.Certificate, error) {
			return nil, &certLoadError{err: err}
		}
	}
	if src == nil {
		return "", false, false, nil
	}
	return cfgPath, true, true, func() (*tls.Certificate, error) {
		cert, err := src(&tls.CertificateRequestInfo{})
		if err != nil {
			return nil, &certLoadError{err: err}
		}
		return cert, nil
	}
}

func buildVerifyTLSConfig(opts VerifyOptions) (*tls.Config, error) {
	if opts.InsecureSkipVerify {
		return &tls.Config{InsecureSkipVerify: true}, nil
	}
	if opts.CABundlePath != "" {
		pool, err := LoadCABundle(opts.CABundlePath)
		if err != nil {
			return nil, err
		}
		return &tls.Config{RootCAs: pool}, nil
	}
	return &tls.Config{}, nil
}

// DefaultTLSConfig returns a freshly cloned *tls.Config configured with opts and
// the eagerly loaded default Google client certificate via GetClientCertificate
// (leaving Certificates unset), and reports whether a client certificate is
// active (ok == true).
//
// It returns (nil, false, nil) immediately before consulting the cache when
// client certificates are disabled or no certificate source is configured.
// Loaded certificates and fallback nil results are cached for [DefaultCacheTTL]
// keyed by (opts, resolved certificate config path) up to 64 entries.
// Certificate-loading errors log one WARN diagnostic, cache nil for
// [DefaultCacheTTL], and return (nil, false, nil). Server verification errors
// (such as an invalid CABundlePath) and unexpected non-certificate errors are
// returned without caching. Safe for concurrent use.
func DefaultTLSConfig(opts VerifyOptions) (tlsCfg *tls.Config, ok bool, err error) {
	if !UseClientCertEffective() {
		return nil, false, nil
	}
	cfgPath, _, shouldLoad, load := certSourceDiscoverer()
	if !shouldLoad || load == nil {
		return nil, false, nil
	}
	key := cacheKey{
		insecureSkipVerify: opts.InsecureSkipVerify,
		caBundlePath:       opts.CABundlePath,
		certConfigPath:     cfgPath,
	}
	defaultCertCache.mu.Lock()
	defer defaultCertCache.mu.Unlock()
	if cached, hit := defaultCertCache.getLocked(key, nowFunc()); hit {
		if cached == nil {
			return nil, false, nil
		}
		return cached, true, nil
	}
	baseCfg, err := buildVerifyTLSConfig(opts)
	if err != nil {
		return nil, false, err
	}
	cert, err := load()
	if err != nil {
		if _, isCertErr := errors.AsType[*certLoadError](err); isCertErr {
			warnLog("failed to load default client certificate; falling back to plain TLS", err)
			defaultCertCache.setLocked(key, nil, nowFunc())
			return nil, false, nil
		}
		return nil, false, err
	}
	if cert == nil || len(cert.Certificate) == 0 {
		defaultCertCache.setLocked(key, nil, nowFunc())
		return nil, false, nil
	}
	loadedCert := cert
	baseCfg.GetClientCertificate = func(*tls.CertificateRequestInfo) (*tls.Certificate, error) {
		return loadedCert, nil
	}
	defaultCertCache.setLocked(key, baseCfg, nowFunc())
	return baseCfg.Clone(), true, nil
}

// ClearCache removes all cached entries from the default client-certificate
// cache. Safe for concurrent use.
func ClearCache() {
	defaultCertCache.clear()
}

type mtlsRewritingTransport struct {
	base http.RoundTripper
}

// NewMTLSRewritingTransport wraps base (defaulting to http.DefaultTransport when
// nil) with an http.RoundTripper that rewrites outbound *.googleapis.com requests
// via [EffectiveGoogleAPIsEndpoint] without mutating the caller's *http.Request.
// When the URL is rewritten, it clones req, updates out.URL to the rewritten URL,
// sets out.Host to the rewritten host (omitting default port :443 on https), and
// deletes every case-insensitive "Host" key from out.Header. Safe for concurrent
// use when base is safe for concurrent use.
func NewMTLSRewritingTransport(base http.RoundTripper) http.RoundTripper {
	return &mtlsRewritingTransport{base: base}
}

func (t *mtlsRewritingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	base := t.base
	if base == nil {
		base = http.DefaultTransport
	}
	if req == nil || req.URL == nil {
		return base.RoundTrip(req)
	}
	rawURL := req.URL.String()
	rewritten := EffectiveGoogleAPIsEndpoint(rawURL)
	if rewritten == rawURL {
		return base.RoundTrip(req)
	}
	newURL, err := url.Parse(rewritten)
	if err != nil {
		return nil, err
	}
	out := req.Clone(req.Context())
	out.URL = newURL
	if newURL.Scheme == "https" && newURL.Port() == "443" {
		out.Host = newURL.Hostname()
	} else {
		out.Host = newURL.Host
	}
	for k := range out.Header {
		if strings.EqualFold(k, "Host") {
			delete(out.Header, k)
		}
	}
	return base.RoundTrip(out)
}
