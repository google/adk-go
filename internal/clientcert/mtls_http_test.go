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
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"errors"
	"fmt"
	"log/slog"
	"math/big"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"google.golang.org/adk/v2/internal/clientcert/clientcerttest"
)

func extractClientCertDER(t *testing.T, cfg *tls.Config) []byte {
	t.Helper()
	if cfg == nil {
		t.Fatal("tls.Config is nil")
	}
	if len(cfg.Certificates) != 0 {
		t.Errorf("len(tls.Config.Certificates) = %d, want 0 (expected GetClientCertificate only)", len(cfg.Certificates))
	}
	if cfg.GetClientCertificate == nil {
		t.Fatal("tls.Config.GetClientCertificate is nil")
	}
	cert, err := cfg.GetClientCertificate(&tls.CertificateRequestInfo{})
	if err != nil {
		t.Fatalf("GetClientCertificate() error = %v", err)
	}
	if cert == nil || len(cert.Certificate) == 0 {
		t.Fatal("GetClientCertificate() returned empty certificate")
	}
	return cert.Certificate[0]
}

type recordLogHandler struct {
	mu      sync.Mutex
	records []slog.Record
}

func (h *recordLogHandler) Enabled(context.Context, slog.Level) bool { return true }
func (h *recordLogHandler) Handle(_ context.Context, r slog.Record) error {
	h.mu.Lock()
	h.records = append(h.records, r.Clone())
	h.mu.Unlock()
	return nil
}
func (h *recordLogHandler) WithAttrs([]slog.Attr) slog.Handler { return h }
func (h *recordLogHandler) WithGroup(string) slog.Handler      { return h }

func (h *recordLogHandler) countLevel(lvl slog.Level) int {
	h.mu.Lock()
	defer h.mu.Unlock()
	n := 0
	for _, r := range h.records {
		if r.Level == lvl {
			n++
		}
	}
	return n
}

func (h *recordLogHandler) allText() string {
	h.mu.Lock()
	defer h.mu.Unlock()
	var b strings.Builder
	for _, r := range h.records {
		b.WriteString(r.Message)
		r.Attrs(func(a slog.Attr) bool {
			b.WriteByte(' ')
			b.WriteString(a.String())
			return true
		})
		b.WriteByte('\n')
	}
	return b.String()
}

func writeTestCAFile(t *testing.T, path string) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: "test-ca"},
		NotBefore:             time.Now().Add(-time.Hour),
		NotAfter:              time.Now().Add(time.Hour),
		IsCA:                  true,
		BasicConstraintsValid: true,
		KeyUsage:              x509.KeyUsageCertSign,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		t.Fatal(err)
	}
	clientcerttest.WriteFile(t, path, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}))
}

func TestDefaultTLSConfig_CacheTTLRotationDisableAndCloneIsolation(t *testing.T) {
	ClearCache()
	t.Cleanup(ClearCache)

	baseTime := time.Date(2026, 11, 28, 12, 0, 0, 0, time.UTC)
	var curTime time.Time
	curTime = baseTime
	origNow := nowFunc
	nowFunc = func() time.Time { return curTime }
	t.Cleanup(func() { nowFunc = origNow })

	cfgPath, cert1DER := clientcerttest.Workload(t)
	clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgPath)

	// t = 0: initial load.
	tlsCfg, ok, err := DefaultTLSConfig(VerifyOptions{})
	if err != nil || !ok {
		t.Fatalf("DefaultTLSConfig(t=0) = (%v, %v, %v), want (non-nil, true, nil)", tlsCfg, ok, err)
	}
	if got := extractClientCertDER(t, tlsCfg); !bytes.Equal(got, cert1DER) {
		t.Fatalf("cert DER at t=0 mismatch")
	}
	if tlsCfg.InsecureSkipVerify {
		t.Fatalf("InsecureSkipVerify = true, want false")
	}

	// Mutate returned clone and rotate on disk.
	tlsCfg.InsecureSkipVerify = true
	tlsCfg.GetClientCertificate = nil
	cert2DER := clientcerttest.Rotate(t, cfgPath)

	// t = 299s: cache hit returns isolated clone with cert1DER.
	curTime = baseTime.Add(299 * time.Second)
	tlsCfg2, ok, err := DefaultTLSConfig(VerifyOptions{})
	if err != nil || !ok {
		t.Fatalf("DefaultTLSConfig(t=299s) = (%v, %v, %v), want (non-nil, true, nil)", tlsCfg2, ok, err)
	}
	if tlsCfg2.InsecureSkipVerify {
		t.Fatalf("cache clone leaked mutation: InsecureSkipVerify = true, want false")
	}
	if got := extractClientCertDER(t, tlsCfg2); !bytes.Equal(got, cert1DER) {
		t.Fatalf("cert DER at t=299s did not hit cache (got rotated cert)")
	}

	// Mutate the cache-hit result and verify a subsequent cache hit is unaffected.
	tlsCfg2.InsecureSkipVerify = true
	tlsCfg2.GetClientCertificate = nil
	tlsCfg2b, ok, err := DefaultTLSConfig(VerifyOptions{})
	if err != nil || !ok {
		t.Fatalf("DefaultTLSConfig(t=299s second hit) = (%v, %v, %v), want (non-nil, true, nil)", tlsCfg2b, ok, err)
	}
	if tlsCfg2b.InsecureSkipVerify {
		t.Fatalf("cache hit clone leaked mutation: InsecureSkipVerify = true, want false")
	}
	if got := extractClientCertDER(t, tlsCfg2b); !bytes.Equal(got, cert1DER) {
		t.Fatalf("cert DER at t=299s second hit mismatch")
	}

	// t = 299s: different VerifyOptions misses cache and picks up cert2DER.
	tlsCfgSkip, ok, err := DefaultTLSConfig(VerifyOptions{InsecureSkipVerify: true})
	if err != nil || !ok {
		t.Fatalf("DefaultTLSConfig(InsecureSkipVerify) = (%v, %v, %v), want (non-nil, true, nil)", tlsCfgSkip, ok, err)
	}
	if !tlsCfgSkip.InsecureSkipVerify {
		t.Fatalf("InsecureSkipVerify = false, want true")
	}
	if got := extractClientCertDER(t, tlsCfgSkip); !bytes.Equal(got, cert2DER) {
		t.Fatalf("cert DER for InsecureSkipVerify did not load cert2DER")
	}

	// t = 300s: TTL expired, reloads cert2DER.
	curTime = baseTime.Add(300 * time.Second)
	tlsCfg3, ok, err := DefaultTLSConfig(VerifyOptions{})
	if err != nil || !ok {
		t.Fatalf("DefaultTLSConfig(t=300s) = (%v, %v, %v), want (non-nil, true, nil)", tlsCfg3, ok, err)
	}
	if got := extractClientCertDER(t, tlsCfg3); !bytes.Equal(got, cert2DER) {
		t.Fatalf("cert DER at t=300s did not reload cert2DER")
	}

	// t = 301s: disabling client cert bypasses cache immediately.
	curTime = baseTime.Add(301 * time.Second)
	clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "false")
	if got, ok, err := DefaultTLSConfig(VerifyOptions{}); got != nil || ok || err != nil {
		t.Fatalf("DefaultTLSConfig(disabled) = (%v, %v, %v), want (nil, false, nil)", got, ok, err)
	}

	// Re-enabled but config file deleted -> bypasses cache immediately.
	clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
	origCfgBytes, err := os.ReadFile(cfgPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(cfgPath); err != nil {
		t.Fatal(err)
	}
	if got, ok, err := DefaultTLSConfig(VerifyOptions{}); got != nil || ok || err != nil {
		t.Fatalf("DefaultTLSConfig(removed config) = (%v, %v, %v), want (nil, false, nil)", got, ok, err)
	}

	// Restore config with cert3DER and call ClearCache at t = 302s.
	curTime = baseTime.Add(302 * time.Second)
	clientcerttest.WriteFile(t, cfgPath, origCfgBytes)
	cert3DER := clientcerttest.Rotate(t, cfgPath)
	ClearCache()
	tlsCfg4, ok, err := DefaultTLSConfig(VerifyOptions{})
	if err != nil || !ok {
		t.Fatalf("DefaultTLSConfig(after ClearCache) = (%v, %v, %v), want (non-nil, true, nil)", tlsCfg4, ok, err)
	}
	if got := extractClientCertDER(t, tlsCfg4); !bytes.Equal(got, cert3DER) {
		t.Fatalf("cert DER after ClearCache did not match cert3DER")
	}
}

func TestDefaultTLSConfig_ErrorFallbackLoggingAndNonCertPropagation(t *testing.T) {
	ClearCache()
	t.Cleanup(ClearCache)

	baseTime := time.Date(2026, 11, 28, 13, 0, 0, 0, time.UTC)
	curTime := baseTime
	origNow := nowFunc
	nowFunc = func() time.Time { return curTime }
	t.Cleanup(func() { nowFunc = origNow })

	clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")

	// Prepare three broken workload configs.
	malformedJSON := filepath.Join(t.TempDir(), "malformed.json")
	clientcerttest.WriteFile(t, malformedJSON, []byte(`{`))

	missingKeyPath := clientcerttest.BrokenWorkload(t)

	badPEMDir := t.TempDir()
	badCertPath := filepath.Join(badPEMDir, "cert.pem")
	badKeyPath := filepath.Join(badPEMDir, "key.pem")
	clientcerttest.WriteFile(t, badCertPath, []byte("-----BEGIN CERTIFICATE-----\nNOT_VALID_PEM\n"))
	clientcerttest.WriteFile(t, badKeyPath, []byte("-----BEGIN PRIVATE KEY-----\nSECRET_KEY_MATERIAL\n"))
	badPEMCfg := filepath.Join(badPEMDir, "certificate_config.json")
	clientcerttest.WriteFile(t, badPEMCfg, fmt.Appendf(nil, `{"cert_configs":{"workload":{"cert_path":%q,"key_path":%q}}}`, badCertPath, badKeyPath))

	for _, tc := range []struct {
		name string
		path string
	}{
		{"malformed_json", malformedJSON},
		{"missing_key_path", missingKeyPath},
		{"malformed_pem", badPEMCfg},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ClearCache()
			curTime = baseTime
			rec := &recordLogHandler{}
			origLogger := slog.Default()
			slog.SetDefault(slog.New(rec))
			t.Cleanup(func() { slog.SetDefault(origLogger) })

			clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", tc.path)
			cfg, ok, err := DefaultTLSConfig(VerifyOptions{})
			if cfg != nil || ok || err != nil {
				t.Fatalf("call 1 = (%v, %v, %v), want (nil, false, nil)", cfg, ok, err)
			}
			if got := rec.countLevel(slog.LevelWarn); got != 1 {
				t.Fatalf("call 1 WARN count = %d, want 1", got)
			}
			logText := rec.allText()
			if strings.Contains(logText, "SECRET_KEY_MATERIAL") || strings.Contains(logText, "BEGIN PRIVATE KEY") {
				t.Errorf("WARN log leaked PEM/key material: %q", logText)
			}

			curTime = baseTime.Add(10 * time.Second)
			cfg, ok, err = DefaultTLSConfig(VerifyOptions{})
			if cfg != nil || ok || err != nil {
				t.Fatalf("call 2 = (%v, %v, %v), want (nil, false, nil)", cfg, ok, err)
			}
			if got := rec.countLevel(slog.LevelWarn); got != 1 {
				t.Fatalf("call 2 WARN count = %d, want 1 (cached fallback)", got)
			}
		})
	}

	// Empty (nil, nil) loader caches nil silently for 300 s.
	t.Run("empty_loader_caches_silently", func(t *testing.T) {
		ClearCache()
		curTime = baseTime
		rec := &recordLogHandler{}
		origLogger := slog.Default()
		slog.SetDefault(slog.New(rec))
		t.Cleanup(func() { slog.SetDefault(origLogger) })

		var calls int
		origDisc := certSourceDiscoverer
		certSourceDiscoverer = func() (string, bool, bool, func() (*tls.Certificate, error)) {
			return "/virtual/empty", true, true, func() (*tls.Certificate, error) {
				calls++
				return nil, nil
			}
		}
		t.Cleanup(func() { certSourceDiscoverer = origDisc })

		for i := range 2 {
			cfg, ok, err := DefaultTLSConfig(VerifyOptions{})
			if cfg != nil || ok || err != nil {
				t.Fatalf("call %d = (%v, %v, %v), want (nil, false, nil)", i+1, cfg, ok, err)
			}
			curTime = curTime.Add(10 * time.Second)
		}
		if calls != 1 {
			t.Errorf("loader calls = %d, want 1", calls)
		}
		if got := rec.countLevel(slog.LevelWarn); got != 0 {
			t.Errorf("WARN count = %d, want 0", got)
		}
	})

	// CABundlePath errors propagate without caching (missing file, non-PEM file, empty dir).
	t.Run("ca_bundle_errors_propagate_and_valid_dir_succeeds", func(t *testing.T) {
		ClearCache()
		curTime = baseTime
		validWorkload, _ := clientcerttest.Workload(t)
		clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", validWorkload)

		if cfg, ok, err := DefaultTLSConfig(VerifyOptions{CABundlePath: filepath.Join(t.TempDir(), "nonexistent.pem")}); cfg != nil || ok || err == nil {
			t.Fatalf("missing CABundlePath = (%v, %v, %v), want error", cfg, ok, err)
		}

		badFile := filepath.Join(t.TempDir(), "ca.pem")
		clientcerttest.WriteFile(t, badFile, []byte("not a pem"))
		if cfg, ok, err := DefaultTLSConfig(VerifyOptions{CABundlePath: badFile}); cfg != nil || ok || err == nil {
			t.Fatalf("non-PEM CABundlePath = (%v, %v, %v), want error", cfg, ok, err)
		}

		// Replacing badFile with valid PEM immediately succeeds (error was not cached).
		writeTestCAFile(t, badFile)
		if cfg, ok, err := DefaultTLSConfig(VerifyOptions{CABundlePath: badFile}); cfg == nil || !ok || err != nil {
			t.Fatalf("valid CABundlePath after error = (%v, %v, %v), want (non-nil, true, nil)", cfg, ok, err)
		}

		// Empty directory fails.
		emptyCADir := t.TempDir()
		if cfg, ok, err := DefaultTLSConfig(VerifyOptions{CABundlePath: emptyCADir}); cfg != nil || ok || err == nil {
			t.Fatalf("empty CA dir = (%v, %v, %v), want error", cfg, ok, err)
		}

		// Directory with valid PEM + ignored subdir succeeds.
		if err := os.Mkdir(filepath.Join(emptyCADir, "subdir"), 0o700); err != nil {
			t.Fatal(err)
		}
		writeTestCAFile(t, filepath.Join(emptyCADir, "root.pem"))
		if cfg, ok, err := DefaultTLSConfig(VerifyOptions{CABundlePath: emptyCADir}); cfg == nil || !ok || err != nil || cfg.RootCAs == nil {
			t.Fatalf("valid CA dir = (%v, %v, %v), want (non-nil with RootCAs, true, nil)", cfg, ok, err)
		}
	})

	// Unexpected non-certificate error propagates and is not cached.
	t.Run("unexpected_non_cert_error_propagates", func(t *testing.T) {
		ClearCache()
		curTime = baseTime
		sentinel := errors.New("unexpected loader failure")
		var calls int
		origDisc := certSourceDiscoverer
		certSourceDiscoverer = func() (string, bool, bool, func() (*tls.Certificate, error)) {
			return "/virtual/boom", true, true, func() (*tls.Certificate, error) {
				calls++
				return nil, sentinel
			}
		}
		t.Cleanup(func() { certSourceDiscoverer = origDisc })

		for i := range 2 {
			cfg, ok, err := DefaultTLSConfig(VerifyOptions{})
			if cfg != nil || ok || !errors.Is(err, sentinel) {
				t.Fatalf("call %d = (%v, %v, %v), want sentinel error", i+1, cfg, ok, err)
			}
		}
		if calls != 2 {
			t.Errorf("loader calls = %d, want 2 (unexpected errors must not be cached)", calls)
		}
	})

	// Concurrent cold-cache callers on a failing cert loader must load and WARN once.
	t.Run("concurrent_cold_cache_single_load_and_warn", func(t *testing.T) {
		ClearCache()
		curTime = baseTime
		rec := &recordLogHandler{}
		origLogger := slog.Default()
		slog.SetDefault(slog.New(rec))
		t.Cleanup(func() { slog.SetDefault(origLogger) })

		var loadCalls atomic.Int64
		origDisc := certSourceDiscoverer
		certSourceDiscoverer = func() (string, bool, bool, func() (*tls.Certificate, error)) {
			return "/virtual/broken-concurrent", false, true, func() (*tls.Certificate, error) {
				loadCalls.Add(1)
				time.Sleep(15 * time.Millisecond)
				return nil, &certLoadError{err: errors.New("broken workload cert")}
			}
		}
		t.Cleanup(func() { certSourceDiscoverer = origDisc })

		const workers = 16
		var (
			ready  sync.WaitGroup
			done   sync.WaitGroup
			start  = make(chan struct{})
			badRes atomic.Int64
		)
		ready.Add(workers)
		done.Add(workers)
		for range workers {
			go func() {
				defer done.Done()
				ready.Done()
				<-start
				cfg, ok, err := DefaultTLSConfig(VerifyOptions{})
				if cfg != nil || ok || err != nil {
					badRes.Add(1)
				}
			}()
		}
		ready.Wait()
		close(start)
		done.Wait()

		if badRes.Load() != 0 {
			t.Fatalf("unexpected non-fallback results: %d", badRes.Load())
		}
		if got := loadCalls.Load(); got != 1 {
			t.Errorf("loader calls = %d, want 1", got)
		}
		if got := rec.countLevel(slog.LevelWarn); got != 1 {
			t.Errorf("WARN count = %d, want 1", got)
		}
	})
}

func TestNewMTLSRewritingTransport_AndConcurrentDefaultTLSConfig(t *testing.T) {
	ClearCache()
	t.Cleanup(ClearCache)
	clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)

	var seenReq *http.Request
	rt := NewMTLSRewritingTransport(roundTripperFunc(func(req *http.Request) (*http.Response, error) {
		seenReq = req
		return &http.Response{StatusCode: http.StatusOK, Body: http.NoBody}, nil
	}))

	// Explicit non-default port + query + fragment + case-insensitive Host header.
	req, err := http.NewRequest(http.MethodPost, "https://aiplatform.googleapis.com:8443/v1/x?a=1#f", nil)
	if err != nil {
		t.Fatal(err)
	}
	nonCanonicalHost := "host"
	req.Header[nonCanonicalHost] = []string{"stale.example.com"}

	if _, err := rt.RoundTrip(req); err != nil {
		t.Fatalf("RoundTrip() error = %v", err)
	}
	if seenReq == nil {
		t.Fatal("downstream transport was not called")
	}
	if got, want := seenReq.URL.String(), "https://aiplatform.mtls.googleapis.com:8443/v1/x?a=1#f"; got != want {
		t.Errorf("downstream URL = %q, want %q", got, want)
	}
	if got, want := seenReq.Host, "aiplatform.mtls.googleapis.com:8443"; got != want {
		t.Errorf("downstream Host = %q, want %q", got, want)
	}
	if vals := seenReq.Header.Values("Host"); len(vals) != 0 {
		t.Errorf("downstream Host headers = %v, want empty", vals)
	}
	for k := range seenReq.Header {
		if strings.EqualFold(k, "Host") {
			t.Errorf("downstream header still contains %q", k)
		}
	}
	// Original caller request must not be mutated.
	if got, want := req.URL.Host, "aiplatform.googleapis.com:8443"; got != want {
		t.Errorf("original req.URL.Host mutated to %q, want %q", got, want)
	}
	if got := req.Header[nonCanonicalHost]; len(got) != 1 || got[0] != "stale.example.com" {
		t.Errorf("original req.Header[host] mutated to %v", got)
	}

	// Default :443 omits :443 from out.Host while preserving URL string.
	req443, err := http.NewRequest(http.MethodGet, "https://aiplatform.googleapis.com:443/v1", nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := rt.RoundTrip(req443); err != nil {
		t.Fatalf("RoundTrip(:443) error = %v", err)
	}
	if got, want := seenReq.URL.String(), "https://aiplatform.mtls.googleapis.com:443/v1"; got != want {
		t.Errorf("downstream :443 URL = %q, want %q", got, want)
	}
	if got, want := seenReq.Host, "aiplatform.mtls.googleapis.com"; got != want {
		t.Errorf("downstream :443 Host = %q, want %q", got, want)
	}

	// No-op on non-Google URL and on GOOGLE_API_USE_MTLS_ENDPOINT=never.
	nonGoogleReq, _ := http.NewRequest(http.MethodGet, "https://api.example.com/v1", nil)
	if _, err := rt.RoundTrip(nonGoogleReq); err != nil {
		t.Fatalf("RoundTrip(non-Google) error = %v", err)
	}
	if seenReq.URL.Host != "api.example.com" || seenReq.Host != "api.example.com" {
		t.Errorf("non-Google request modified: URL.Host=%q Host=%q", seenReq.URL.Host, seenReq.Host)
	}

	clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", "never")
	googleReq, _ := http.NewRequest(http.MethodGet, "https://aiplatform.googleapis.com/v1", nil)
	if _, err := rt.RoundTrip(googleReq); err != nil {
		t.Fatalf("RoundTrip(never) error = %v", err)
	}
	if seenReq.URL.Host != "aiplatform.googleapis.com" || seenReq.Host != "aiplatform.googleapis.com" {
		t.Errorf("never mode modified request: URL.Host=%q Host=%q", seenReq.URL.Host, seenReq.Host)
	}
	clientcerttest.Setenv(t, "GOOGLE_API_USE_MTLS_ENDPOINT", clientcerttest.Unset)

	// nil base falls back to http.DefaultTransport.
	origDT := http.DefaultTransport
	var nilBaseCalled bool
	http.DefaultTransport = roundTripperFunc(func(req *http.Request) (*http.Response, error) {
		nilBaseCalled = true
		return &http.Response{StatusCode: http.StatusOK, Body: http.NoBody}, nil
	})
	t.Cleanup(func() { http.DefaultTransport = origDT })
	nilBaseRT := NewMTLSRewritingTransport(nil)
	if _, err := nilBaseRT.RoundTrip(googleReq); err != nil {
		t.Fatalf("nil base RoundTrip error = %v", err)
	}
	if !nilBaseCalled {
		t.Errorf("nil base did not delegate to http.DefaultTransport")
	}
	http.DefaultTransport = origDT

	// Concurrency safety under -race.
	cfgPath, certDER := clientcerttest.Workload(t)
	clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgPath)

	var (
		wg       sync.WaitGroup
		errCount atomic.Int64
	)
	concRT := NewMTLSRewritingTransport(roundTripperFunc(func(req *http.Request) (*http.Response, error) {
		if req.Host != "aiplatform.mtls.googleapis.com" {
			errCount.Add(1)
		}
		return &http.Response{StatusCode: http.StatusOK, Body: http.NoBody}, nil
	}))
	for i := range 16 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for j := range 20 {
				if j%7 == 0 && id%4 == 0 {
					ClearCache()
				}
				cfg, ok, err := DefaultTLSConfig(VerifyOptions{})
				if err != nil || !ok || cfg == nil || cfg.GetClientCertificate == nil {
					errCount.Add(1)
					return
				}
				cert, cerr := cfg.GetClientCertificate(&tls.CertificateRequestInfo{})
				if cerr != nil || cert == nil || len(cert.Certificate) == 0 || !bytes.Equal(cert.Certificate[0], certDER) {
					errCount.Add(1)
					return
				}
				cfg.InsecureSkipVerify = true
				cfg.GetClientCertificate = nil

				r, _ := http.NewRequest(http.MethodGet, "https://aiplatform.googleapis.com/v1", nil)
				if _, rerr := concRT.RoundTrip(r); rerr != nil {
					errCount.Add(1)
					return
				}
			}
		}(i)
	}
	wg.Wait()
	if errCount.Load() != 0 {
		t.Fatalf("concurrent run reported %d errors", errCount.Load())
	}
}

func TestDefaultTLSConfig_CacheKeyByCertConfigPathAndBound(t *testing.T) {
	ClearCache()
	t.Cleanup(ClearCache)

	baseTime := time.Date(2026, 11, 28, 14, 0, 0, 0, time.UTC)
	curTime := baseTime
	origNow := nowFunc
	nowFunc = func() time.Time { return curTime }
	t.Cleanup(func() { nowFunc = origNow })

	clientcerttest.Setenv(t, "GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")

	cfgA, certADER := clientcerttest.Workload(t)
	cfgB, certBDER := clientcerttest.Workload(t)
	cfgC := filepath.Join(t.TempDir(), "malformed.json")
	clientcerttest.WriteFile(t, cfgC, []byte(`{`))

	// t = 0: config A.
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgA)
	tlsA, ok, err := DefaultTLSConfig(VerifyOptions{})
	if err != nil || !ok || !bytes.Equal(extractClientCertDER(t, tlsA), certADER) {
		t.Fatalf("config A load failed: ok=%v err=%v", ok, err)
	}

	// t = 10s: switch to config B must not return stale certADER.
	curTime = baseTime.Add(10 * time.Second)
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgB)
	tlsB, ok, err := DefaultTLSConfig(VerifyOptions{})
	if err != nil || !ok || !bytes.Equal(extractClientCertDER(t, tlsB), certBDER) {
		t.Fatalf("config B load failed or returned stale cert: ok=%v err=%v", ok, err)
	}

	// t = 20s: switch to malformed config C returns (nil, false, nil).
	curTime = baseTime.Add(20 * time.Second)
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", cfgC)
	if tlsC, ok, err := DefaultTLSConfig(VerifyOptions{}); tlsC != nil || ok || err != nil {
		t.Fatalf("config C = (%v, %v, %v), want (nil, false, nil)", tlsC, ok, err)
	}

	// Load 65 distinct valid configs within 300 s.
	ClearCache()
	curTime = baseTime
	paths := make([]string, 65)
	ders := make([][]byte, 65)
	for i := range 65 {
		paths[i], ders[i] = clientcerttest.Workload(t)
		curTime = baseTime.Add(time.Duration(i) * time.Second)
		clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", paths[i])
		gotCfg, ok, err := DefaultTLSConfig(VerifyOptions{})
		if err != nil || !ok || !bytes.Equal(extractClientCertDER(t, gotCfg), ders[i]) {
			t.Fatalf("config %d failed: ok=%v err=%v", i+1, ok, err)
		}
	}

	// Config 65 must be cached: overwriting its PEM on disk still returns ders[64].
	clientcerttest.Rotate(t, paths[64])
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", paths[64])
	got65, ok, err := DefaultTLSConfig(VerifyOptions{})
	if err != nil || !ok || !bytes.Equal(extractClientCertDER(t, got65), ders[64]) {
		t.Fatalf("config 65 was not cached on repeat")
	}

	// Config 1 was evicted when entry 65 was inserted: rotating its PEM returns the new cert.
	rotated1DER := clientcerttest.Rotate(t, paths[0])
	clientcerttest.Setenv(t, "GOOGLE_API_CERTIFICATE_CONFIG", paths[0])
	got1, ok, err := DefaultTLSConfig(VerifyOptions{})
	if err != nil || !ok || !bytes.Equal(extractClientCertDER(t, got1), rotated1DER) {
		t.Fatalf("config 1 was not evicted (returned stale cert instead of rotated cert)")
	}
}
