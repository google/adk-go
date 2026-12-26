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

package web

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gorilla/mux"
	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/sdk/resource"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"golang.org/x/oauth2"
	"golang.org/x/oauth2/google"

	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adkrest"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/telemetry"
)

func TestH2CFlag(t *testing.T) {
	for _, tc := range []struct {
		name    string
		args    []string
		wantH2C bool
	}{
		{
			name: "disabled by default",
		},
		{
			name:    "enabled",
			args:    []string{"--h2c"},
			wantH2C: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			launcher := NewLauncher().(*webLauncher)
			if _, err := launcher.Parse(tc.args); err != nil {
				t.Fatalf("Parse(%v) failed: %v", tc.args, err)
			}

			srv := launcher.buildHTTPServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("X-Request-Protocol", r.Proto)
				w.WriteHeader(http.StatusNoContent)
			}))
			listener, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatalf("net.Listen() failed: %v", err)
			}
			serveErr := make(chan error, 1)
			go func() {
				serveErr <- srv.Serve(listener)
			}()
			t.Cleanup(func() {
				if err := srv.Close(); err != nil {
					t.Errorf("server Close() failed: %v", err)
				}
				if err := <-serveErr; err != http.ErrServerClosed {
					t.Errorf("server Serve() error = %v, want %v", err, http.ErrServerClosed)
				}
			})

			url := "http://" + listener.Addr().String()
			assertProtocol(t, http.DefaultClient, url, 1)

			h2cProtocols := new(http.Protocols)
			h2cProtocols.SetUnencryptedHTTP2(true)
			h2cClient := &http.Client{
				Transport: &http.Transport{Protocols: h2cProtocols},
			}
			t.Cleanup(h2cClient.CloseIdleConnections)

			resp, err := h2cClient.Get(url)
			if !tc.wantH2C {
				if err == nil {
					if closeErr := resp.Body.Close(); closeErr != nil {
						t.Errorf("response body Close() failed: %v", closeErr)
					}
					t.Fatalf("h2c request unexpectedly succeeded with protocol %q", resp.Proto)
				}
				return
			}
			if err != nil {
				t.Fatalf("h2c request failed: %v", err)
			}
			defer func() {
				if err := resp.Body.Close(); err != nil {
					t.Errorf("response body Close() failed: %v", err)
				}
			}()
			if resp.ProtoMajor != 2 {
				t.Errorf("h2c response protocol = %q, want HTTP/2", resp.Proto)
			}
			if got := resp.Header.Get("X-Request-Protocol"); got != "HTTP/2.0" {
				t.Errorf("handler request protocol = %q, want %q", got, "HTTP/2.0")
			}
		})
	}
}

func assertProtocol(t *testing.T, client *http.Client, url string, wantMajor int) {
	t.Helper()

	resp, err := client.Get(url)
	if err != nil {
		t.Fatalf("HTTP request failed: %v", err)
	}
	defer func() {
		if err := resp.Body.Close(); err != nil {
			t.Errorf("response body Close() failed: %v", err)
		}
	}()
	if _, err := io.Copy(io.Discard, resp.Body); err != nil {
		t.Fatalf("reading response body failed: %v", err)
	}
	if resp.ProtoMajor != wantMajor {
		t.Errorf("response protocol = %q, want HTTP/%d", resp.Proto, wantMajor)
	}
}

type telemetryFailSublauncher struct{}

func (telemetryFailSublauncher) Keyword() string { return "repro" }

func (telemetryFailSublauncher) Parse(args []string) ([]string, error)             { return args, nil }
func (telemetryFailSublauncher) CommandLineSyntax() string                         { return "" }
func (telemetryFailSublauncher) SimpleDescription() string                         { return "" }
func (telemetryFailSublauncher) UserMessage(webURL string, printer func(v ...any)) {}
func (telemetryFailSublauncher) SetupSubrouters(r *mux.Router, c *launcher.Config) error {
	return nil
}

// TestRunDoesNotLeakListenerWhenTelemetryInitFails covers issue #1350: when
// telemetry initialization fails, Run must not leave an HTTP listener bound.
func TestRunDoesNotLeakListenerWhenTelemetryInitFails(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("net.Listen() failed: %v", err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	if err := ln.Close(); err != nil {
		t.Fatalf("listener Close() failed: %v", err)
	}

	l := NewLauncher(telemetryFailSublauncher{}).(*webLauncher)
	if _, err := l.Parse([]string{"--port", fmt.Sprint(port), "repro"}); err != nil {
		t.Fatalf("Parse() failed: %v", err)
	}

	// A resource whose schema URL conflicts with resource.Default()'s makes
	// resource.Merge fail, so telemetry init fails without touching the network.
	bad := resource.NewWithAttributes("https://conflicting.invalid/schema/v1")
	config := &launcher.Config{
		TelemetryOptions: []telemetry.Option{telemetry.WithResource(bad)},
	}

	if err := l.Run(context.Background(), config); err == nil {
		t.Fatalf("Run() succeeded, want telemetry initialization failure")
	}

	addr := fmt.Sprintf("127.0.0.1:%d", port)
	deadline := time.Now().Add(300 * time.Millisecond)
	for time.Now().Before(deadline) {
		conn, err := net.DialTimeout("tcp", addr, 100*time.Millisecond)
		if err == nil {
			_ = conn.Close()
			t.Fatalf("port %d still bound after Run() returned an error: listener leaked", port)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestApplyServiceDefaultsFillsEmptyConfig(t *testing.T) {
	config := &launcher.Config{}

	applyServiceDefaults(config)

	if config.SessionService == nil {
		t.Error("SessionService is nil after applyServiceDefaults, want a default in-memory service")
	}
	if config.ArtifactService == nil {
		t.Error("ArtifactService is nil after applyServiceDefaults, want a default in-memory service")
	}
	if config.MemoryService == nil {
		t.Error("MemoryService is nil after applyServiceDefaults, want a default in-memory service")
	}
}

// TestApplyServiceDefaultsKeepsSuppliedServices covers the partial cases too:
// defaulting one service must not clobber the two the caller did supply, and
// supplying one must not stop the other two from being defaulted.
func TestApplyServiceDefaultsKeepsSuppliedServices(t *testing.T) {
	for _, tc := range []struct {
		name           string
		supplySession  bool
		supplyArtifact bool
		supplyMemory   bool
	}{
		{
			name:           "all supplied",
			supplySession:  true,
			supplyArtifact: true,
			supplyMemory:   true,
		},
		{
			name:          "only session supplied",
			supplySession: true,
		},
		{
			name:           "only artifact supplied",
			supplyArtifact: true,
		},
		{
			name:         "only memory supplied",
			supplyMemory: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			config := &launcher.Config{}
			var (
				wantSession  session.Service
				wantArtifact artifact.Service
				wantMemory   memory.Service
			)
			if tc.supplySession {
				wantSession = session.InMemoryService()
				config.SessionService = wantSession
			}
			if tc.supplyArtifact {
				wantArtifact = artifact.InMemoryService()
				config.ArtifactService = wantArtifact
			}
			if tc.supplyMemory {
				wantMemory = memory.InMemoryService()
				config.MemoryService = wantMemory
			}

			applyServiceDefaults(config)

			assertService(t, "SessionService", config.SessionService, wantSession)
			assertService(t, "ArtifactService", config.ArtifactService, wantArtifact)
			assertService(t, "MemoryService", config.MemoryService, wantMemory)
		})
	}
}

// TestApplyServiceDefaultsLogsWhatItDefaulted covers the diagnostic rather than
// the wiring. cmd/launcher/prod runs through the same Run path, so a deployment
// that meant to configure a durable artifact or memory service and did not gets
// a server that looks healthy and loses everything on restart. The log line is
// the only thing that says so.
func TestApplyServiceDefaultsLogsWhatItDefaulted(t *testing.T) {
	for _, tc := range []struct {
		name    string
		config  *launcher.Config
		want    []string
		notWant []string
	}{
		{
			name:   "nothing supplied",
			config: &launcher.Config{},
			want:   []string{"session", "artifact", "memory"},
		},
		{
			name:    "only session supplied",
			config:  &launcher.Config{SessionService: session.InMemoryService()},
			want:    []string{"artifact", "memory"},
			notWant: []string{"session"},
		},
		{
			name: "all supplied",
			config: &launcher.Config{
				SessionService:  session.InMemoryService(),
				ArtifactService: artifact.InMemoryService(),
				MemoryService:   memory.InMemoryService(),
			},
			notWant: []string{"session", "artifact", "memory"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var buf bytes.Buffer
			flags := log.Flags()
			log.SetOutput(&buf)
			log.SetFlags(0)
			t.Cleanup(func() {
				log.SetOutput(os.Stderr)
				log.SetFlags(flags)
			})

			applyServiceDefaults(tc.config)

			got := buf.String()
			if len(tc.want) == 0 && got != "" {
				t.Fatalf("applyServiceDefaults logged %q, want nothing: every service was supplied", got)
			}
			for _, name := range tc.want {
				if line := "No " + name + " service configured"; !strings.Contains(got, line) {
					t.Errorf("applyServiceDefaults logged %q, want a line starting %q", got, line)
				}
			}
			for _, name := range tc.notWant {
				if line := "No " + name + " service configured"; strings.Contains(got, line) {
					t.Errorf("applyServiceDefaults logged %q, want no %q line: the caller supplied it", got, line)
				}
			}
		})
	}
}

// assertService checks that applyServiceDefaults left a service set. When the
// caller supplied one, want is that value and the check is pointer identity:
// the default must not replace it.
func assertService(t *testing.T, name string, got, want any) {
	t.Helper()

	if got == nil {
		t.Errorf("%s is nil after applyServiceDefaults, want a default in-memory service", name)
		return
	}
	if want != nil && got != want {
		t.Errorf("%s = %p, want the caller-supplied service %p", name, got, want)
	}
}

// TestApplyServiceDefaultsServesRESTRoutes pins the reason the defaults exist.
// Before them, an artifact route reached a nil service and panicked, which
// dropped the TCP connection without sending any HTTP response at all.
//
// The assertion is 200, not merely "some status": the artifact controller has
// since grown its own nil guard that answers 503, so accepting any status would
// let the defaults disappear unnoticed. The session controller has no such
// guard, so its route still panics outright without them.
func TestApplyServiceDefaultsServesRESTRoutes(t *testing.T) {
	config := &launcher.Config{}
	applyServiceDefaults(config)

	server, err := adkrest.NewServer(adkrest.ServerConfig{
		SessionService:  config.SessionService,
		ArtifactService: config.ArtifactService,
		MemoryService:   config.MemoryService,
		AgentLoader:     config.AgentLoader,
	})
	if err != nil {
		t.Fatalf("adkrest.NewServer() failed: %v", err)
	}

	for _, tc := range []struct {
		name string
		path string
	}{
		{
			name: "list artifacts",
			path: "/apps/a/users/u/sessions/s/artifacts",
		},
		{
			name: "list sessions",
			path: "/apps/a/users/u/sessions",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodGet, tc.path, nil)
			rec := serveWithoutPanic(t, server, req)
			if rec.Code != http.StatusOK {
				t.Errorf("GET %s status = %d (%s), want %d", tc.path, rec.Code, rec.Body.String(), http.StatusOK)
			}
		})
	}
}

// TestApplyServiceDefaultsMemoryServiceIsCallable exercises the defaulted
// memory service. No REST route reaches it — it is handed to the runner and
// used by the load_memory tool mid-run — so the consequence is checked at the
// call site: a nil service panics there instead of returning an empty result.
func TestApplyServiceDefaultsMemoryServiceIsCallable(t *testing.T) {
	config := &launcher.Config{}
	applyServiceDefaults(config)

	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("SearchMemory on the defaulted memory service panicked: %v", r)
		}
	}()

	resp, err := config.MemoryService.SearchMemory(t.Context(), &memory.SearchRequest{
		AppName: "a",
		UserID:  "u",
		Query:   "anything",
	})
	if err != nil {
		t.Fatalf("SearchMemory() failed: %v", err)
	}
	if resp == nil {
		t.Error("SearchMemory() response is nil, want an empty result")
	}
}

// serveWithoutPanic serves one request and turns a handler panic into a named
// test failure, so a regression reports the route it broke instead of taking
// the whole test binary down with it.
func serveWithoutPanic(t *testing.T, handler http.Handler, req *http.Request) *httptest.ResponseRecorder {
	t.Helper()

	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("%s %s panicked: %v", req.Method, req.URL.Path, r)
		}
	}()

	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	return rec
}

func TestRegisterHealthRoute(t *testing.T) {
	router := BuildBaseRouter()
	registerHealthRoute(router)

	t.Run("GET", func(t *testing.T) {
		rec := serveWithoutPanic(t, router, httptest.NewRequest(http.MethodGet, "/health", nil))
		if rec.Code != http.StatusOK {
			t.Fatalf("GET /health status = %d, want %d", rec.Code, http.StatusOK)
		}

		var got map[string]string
		if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
			t.Fatalf("GET /health body %q is not JSON: %v", rec.Body.String(), err)
		}
		if got["status"] != "ok" {
			t.Errorf("GET /health body = %q, want status %q", rec.Body.String(), "ok")
		}
		// adkrest serves /api/health with this exact Content-Type. A probe that
		// checks the header must not care which of the two paths it is given.
		if got, want := rec.Header().Get("Content-Type"), "application/json"; got != want {
			t.Errorf("GET /health Content-Type = %q, want %q", got, want)
		}
	})

	t.Run("HEAD", func(t *testing.T) {
		rec := serveWithoutPanic(t, router, httptest.NewRequest(http.MethodHead, "/health", nil))
		if rec.Code != http.StatusOK {
			t.Errorf("HEAD /health status = %d, want %d", rec.Code, http.StatusOK)
		}
	})
}

// TestBuildBaseRouterLeavesHealthToTheCaller guards the reason the route lives
// in registerHealthRoute: mux serves the first matching route, so registering
// /health inside the exported constructor would silently shadow an embedder's
// own handler for that path.
func TestBuildBaseRouterLeavesHealthToTheCaller(t *testing.T) {
	router := BuildBaseRouter()
	router.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusTeapot)
	}).Methods(http.MethodGet)

	rec := serveWithoutPanic(t, router, httptest.NewRequest(http.MethodGet, "/health", nil))
	if rec.Code != http.StatusTeapot {
		t.Errorf("GET /health status = %d, want %d: the embedder's handler was shadowed", rec.Code, http.StatusTeapot)
	}
}

type trackingSpanProcessor struct {
	shutdownCalled atomic.Bool
}

func (p *trackingSpanProcessor) OnStart(context.Context, sdktrace.ReadWriteSpan) {}
func (p *trackingSpanProcessor) OnEnd(sdktrace.ReadOnlySpan)                     {}
func (p *trackingSpanProcessor) ForceFlush(context.Context) error                { return nil }
func (p *trackingSpanProcessor) Shutdown(context.Context) error {
	p.shutdownCalled.Store(true)
	return nil
}

// TestRunShutsDownTelemetryWhenServerFailsToStart covers issue #1469:
// when the HTTP server fails to start (e.g. port already bound),
// Run must shut down the initialized OpenTelemetry providers.
func TestRunShutsDownTelemetryWhenServerFailsToStart(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("net.Listen() failed: %v", err)
	}
	t.Cleanup(func() { _ = ln.Close() })
	port := ln.Addr().(*net.TCPAddr).Port

	l := NewLauncher(telemetryFailSublauncher{}).(*webLauncher)
	if _, err := l.Parse([]string{"--port", fmt.Sprint(port), "repro"}); err != nil {
		t.Fatalf("Parse() failed: %v", err)
	}

	tracker := &trackingSpanProcessor{}
	config := &launcher.Config{
		TelemetryOptions: []telemetry.Option{telemetry.WithSpanProcessors(tracker)},
	}

	if err := l.Run(t.Context(), config); err == nil {
		t.Fatalf("Run() succeeded, want server bind failure")
	}

	if !tracker.shutdownCalled.Load() {
		t.Errorf("telemetry shutdown was not called after server startup failure")
	}
}

type failingSpanProcessor struct {
	shutdownErr error
}

func (p *failingSpanProcessor) OnStart(context.Context, sdktrace.ReadWriteSpan) {}
func (p *failingSpanProcessor) OnEnd(sdktrace.ReadOnlySpan)                     {}
func (p *failingSpanProcessor) ForceFlush(context.Context) error                { return nil }
func (p *failingSpanProcessor) Shutdown(context.Context) error {
	return p.shutdownErr
}

// TestRunLogsWhenTelemetryShutdownFails covers the defer error branch:
// when telemetry shutdown fails, the error is logged to stderr rather than
// terminating or panicking.
func TestRunLogsWhenTelemetryShutdownFails(t *testing.T) {
	var buf bytes.Buffer
	orig := log.Writer()
	log.SetOutput(&buf)
	t.Cleanup(func() { log.SetOutput(orig) })

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("net.Listen() failed: %v", err)
	}
	t.Cleanup(func() { _ = ln.Close() })
	port := ln.Addr().(*net.TCPAddr).Port

	l := NewLauncher(telemetryFailSublauncher{}).(*webLauncher)
	if _, err := l.Parse([]string{"--port", fmt.Sprint(port), "repro"}); err != nil {
		t.Fatalf("Parse() failed: %v", err)
	}

	failingProcessor := &failingSpanProcessor{
		shutdownErr: fmt.Errorf("simulated flush error"),
	}
	config := &launcher.Config{
		TelemetryOptions: []telemetry.Option{telemetry.WithSpanProcessors(failingProcessor)},
	}

	if err := l.Run(t.Context(), config); err == nil {
		t.Fatalf("Run() succeeded, want server bind failure")
	}

	if got := buf.String(); !strings.Contains(got, "telemetry shutdown failed: simulated flush error") {
		t.Errorf("expected log output to contain telemetry shutdown error, got %q", got)
	}
}

type trackingSublauncher struct {
	telemetryFailSublauncher
	userMessageCalled atomic.Bool
}

func (s *trackingSublauncher) UserMessage(webURL string, printer func(v ...any)) {
	s.userMessageCalled.Store(true)
}

// TestRunDoesNotAnnounceURLWhenTelemetryInitFails covers issue #1469:
// sublauncher UserMessage and URL announcements must only occur after telemetry
// initialization succeeds.
func TestRunDoesNotAnnounceURLWhenTelemetryInitFails(t *testing.T) {
	var buf bytes.Buffer
	orig := log.Writer()
	log.SetOutput(&buf)
	t.Cleanup(func() { log.SetOutput(orig) })

	ln, err := net.Listen("tcp", ":0")
	if err != nil {
		t.Fatalf("net.Listen() failed: %v", err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	if err := ln.Close(); err != nil {
		t.Fatalf("listener Close() failed: %v", err)
	}

	sub := &trackingSublauncher{}
	l := NewLauncher(sub).(*webLauncher)
	if _, err := l.Parse([]string{"--port", fmt.Sprint(port), "repro"}); err != nil {
		t.Fatalf("Parse() failed: %v", err)
	}

	bad := resource.NewWithAttributes("https://conflicting.invalid/schema/v1")
	config := &launcher.Config{
		TelemetryOptions: []telemetry.Option{telemetry.WithResource(bad)},
	}

	if err := l.Run(t.Context(), config); err == nil || !strings.Contains(err.Error(), "telemetry initialization failed") {
		t.Fatalf("Run() error = %v, want error containing %q", err, "telemetry initialization failed")
	}

	if sub.userMessageCalled.Load() {
		t.Errorf("UserMessage was called before telemetry initialization succeeded")
	}
	startingPrefix, _, _ := strings.Cut(logStartingWebServer, "%")
	startsOnPrefix, _, _ := strings.Cut(logWebServerStartsOn, "%")
	if got := buf.String(); strings.Contains(got, startingPrefix) || strings.Contains(got, startsOnPrefix) {
		t.Errorf("startup banner was logged before telemetry initialization succeeded: %q", got)
	}
}

type optionAppendingSublauncher struct {
	telemetryFailSublauncher
	processor *trackingSpanProcessor
}

func (s *optionAppendingSublauncher) Keyword() string { return "appending" }

func (s *optionAppendingSublauncher) SetupSubrouters(r *mux.Router, c *launcher.Config) error {
	c.TelemetryOptions = append(c.TelemetryOptions, telemetry.WithSpanProcessors(s.processor))
	return nil
}

// TestRunSetupSubroutersCanAppendTelemetryOptions verifies the invariant that
// SetupSubrouters runs before telemetry initialization, so that subrouters can
// append telemetry options (e.g. span processors) that are picked up by Run.
func TestRunSetupSubroutersCanAppendTelemetryOptions(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("net.Listen() failed: %v", err)
	}
	t.Cleanup(func() { _ = ln.Close() })
	port := ln.Addr().(*net.TCPAddr).Port

	tracker := &trackingSpanProcessor{}
	sub := &optionAppendingSublauncher{processor: tracker}
	l := NewLauncher(sub).(*webLauncher)
	if _, err := l.Parse([]string{"--port", fmt.Sprint(port), "appending"}); err != nil {
		t.Fatalf("Parse() failed: %v", err)
	}

	config := &launcher.Config{}
	if err := l.Run(t.Context(), config); err == nil {
		t.Fatalf("Run() succeeded, want server bind failure")
	}

	if !tracker.shutdownCalled.Load() {
		t.Errorf("span processor appended in SetupSubrouters was not initialized/shut down")
	}
}

func TestHostBinding(t *testing.T) {
	for _, tc := range []struct {
		name string
		args []string
		want string
	}{
		{
			// The web server must default to loopback-only so it cannot
			// accidentally be exposed to the network.
			name: "loopback by default",
			want: "127.0.0.1:8080",
		},
		{
			name: "explicit loopback",
			args: []string{"--host", "127.0.0.1"},
			want: "127.0.0.1:8080",
		},
		{
			name: "all interfaces",
			args: []string{"--host", "0.0.0.0"},
			want: "0.0.0.0:8080",
		},
		{
			// An empty value must not resolve to ":8080", which binds every
			// interface. Only the explicit 0.0.0.0 above may do that.
			name: "empty host falls back to loopback",
			args: []string{"--host", ""},
			want: "127.0.0.1:8080",
		},
		{
			name: "IPv6 loopback",
			args: []string{"--host", "::1"},
			want: "[::1]:8080",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			launcher := NewLauncher().(*webLauncher)
			if _, err := launcher.Parse(tc.args); err != nil {
				t.Fatalf("Parse(%v) failed: %v", tc.args, err)
			}
			srv := launcher.buildHTTPServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(http.StatusNoContent)
			}))
			if got := srv.Addr; got != tc.want {
				t.Errorf("server Addr = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestWebURL(t *testing.T) {
	for _, tc := range []struct {
		name string
		host string
		port int
		want string
	}{
		{name: "localhost", host: "localhost", port: 8080, want: "http://localhost:8080"},
		// Loopback-ish hosts are normalized to "localhost" so the displayed
		// URL matches the ADK Web UI backend origin (http://localhost:8080/api)
		// and avoids a browser CORS mismatch.
		{name: "IPv4 loopback", host: "127.0.0.1", port: 8080, want: "http://localhost:8080"},
		{name: "IPv6 loopback", host: "::1", port: 8080, want: "http://localhost:8080"},
		{name: "all interfaces IPv4", host: "0.0.0.0", port: 8080, want: "http://localhost:8080"},
		{name: "all interfaces IPv6", host: "::", port: 8080, want: "http://localhost:8080"},
		// Non-loopback configured hosts are left untouched.
		{name: "custom hostname", host: "example.com", port: 8080, want: "http://example.com:8080"},
		{name: "custom IP", host: "192.168.1.10", port: 8080, want: "http://192.168.1.10:8080"},
		// A non-loopback IPv6 host is not normalized, so the URL must bracket
		// it rather than emit an ambiguous host:port string.
		{name: "custom IPv6", host: "2001:db8::1", port: 8080, want: "http://[2001:db8::1]:8080"},
		// An empty host is the default, so it must print the loopback URL
		// rather than the malformed "http://:8080".
		{name: "empty host", host: "", port: 8080, want: "http://localhost:8080"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w := &webLauncher{config: &webConfig{host: tc.host, port: tc.port}}
			if got := w.webURL(); got != tc.want {
				t.Errorf("webURL() = %q, want %q", got, tc.want)
			}
		})
	}
}

// bindHostRecordingSublauncher captures the bind address the launcher hands its
// sublaunchers.
type bindHostRecordingSublauncher struct {
	telemetryFailSublauncher
	seen string
}

func (s *bindHostRecordingSublauncher) Keyword() string { return "recording" }

func (s *bindHostRecordingSublauncher) SetupSubrouters(r *mux.Router, c *launcher.Config) error {
	s.seen = c.BindHost
	return nil
}

// TestRunPassesResolvedBindHostToSublaunchers pins that sublaunchers receive the
// address the server is bound to, resolved rather than raw.
//
// The REST server arms its Host check on a declared loopback bind, and that
// check is the only one that sees a rebound page's same-origin GET, which
// carries no Origin header. An empty -host must therefore arrive as the
// loopback default, not as "": the check reads an empty value as "no bind
// declared" and stays off.
func TestRunPassesResolvedBindHostToSublaunchers(t *testing.T) {
	for _, tc := range []struct {
		name string
		args []string
		want string
	}{
		{name: "default", want: defaultHost},
		{name: "empty host resolves to the default", args: []string{"--host", ""}, want: defaultHost},
		{name: "explicit loopback", args: []string{"--host", "127.0.0.1"}, want: "127.0.0.1"},
		{name: "all interfaces", args: []string{"--host", "0.0.0.0"}, want: "0.0.0.0"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Occupy the port so Run fails at bind, after SetupSubrouters.
			ln, err := net.Listen("tcp", net.JoinHostPort(tc.want, "0"))
			if err != nil {
				t.Fatalf("net.Listen() failed: %v", err)
			}
			t.Cleanup(func() { _ = ln.Close() })
			port := ln.Addr().(*net.TCPAddr).Port

			sub := &bindHostRecordingSublauncher{}
			l := NewLauncher(sub).(*webLauncher)
			args := append(append([]string{}, tc.args...), "--port", fmt.Sprint(port), "recording")
			if _, err := l.Parse(args); err != nil {
				t.Fatalf("Parse(%v) failed: %v", args, err)
			}

			config := &launcher.Config{}
			if err := l.Run(t.Context(), config); err == nil {
				t.Fatalf("Run() succeeded, want server bind failure")
			}

			if sub.seen != tc.want {
				t.Errorf("sublauncher saw BindHost = %q, want %q", sub.seen, tc.want)
			}
			if host, _, err := net.SplitHostPort(l.buildHTTPServer(nil).Addr); err != nil {
				t.Fatalf("SplitHostPort(%q) failed: %v", l.buildHTTPServer(nil).Addr, err)
			} else if host != sub.seen {
				t.Errorf("sublauncher saw BindHost = %q, but the server binds %q", sub.seen, host)
			}
		})
	}
}

// guardedSublauncher registers one route and keeps the router it was given, so
// a test can send requests through the middleware the launcher installs after
// setup has run.
type guardedSublauncher struct {
	telemetryFailSublauncher
	// keyword selects it on the command line and prefixes its route; empty
	// means "guarded".
	keyword string
	// contributes, when set, is appended to the allowed origins the way the
	// api sublauncher appends the web UI origin.
	contributes string
	// seen is AllowedOrigins as SetupSubrouters found it, which is the list
	// anything this sublauncher built would have been given.
	seen   []string
	router *mux.Router
}

func (s *guardedSublauncher) Keyword() string {
	if s.keyword == "" {
		return "guarded"
	}
	return s.keyword
}

func (s *guardedSublauncher) SetupSubrouters(r *mux.Router, c *launcher.Config) error {
	s.seen = slices.Clone(c.AllowedOrigins)
	if s.contributes != "" {
		c.AllowedOrigins = append(c.AllowedOrigins, s.contributes)
	}
	// StatusTeapot so that reaching the handler cannot be confused with any
	// status the guard itself writes.
	r.PathPrefix("/" + s.Keyword()).HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusTeapot)
	})
	s.router = r
	return nil
}

// runForRouter runs the launcher with subs far enough to install the guard, and
// returns the router it built.
//
// Run is stopped by an occupied port, which fails the bind after both setup and
// the guard, so the router comes back in the state a served request would meet.
func runForRouter(t *testing.T, config *launcher.Config, args []string, subs ...*guardedSublauncher) *mux.Router {
	t.Helper()
	sublaunchers := make([]Sublauncher, len(subs))
	for i, s := range subs {
		sublaunchers[i] = s
	}
	l := NewLauncher(sublaunchers...).(*webLauncher)
	args = slices.Clone(args)
	for _, s := range subs {
		args = append(args, s.Keyword())
	}
	if _, err := l.Parse(args); err != nil {
		t.Fatalf("Parse(%v) failed: %v", args, err)
	}
	ln, err := net.Listen("tcp", net.JoinHostPort(l.bindHost(), "0"))
	if err != nil {
		t.Fatalf("net.Listen() failed: %v", err)
	}
	t.Cleanup(func() { _ = ln.Close() })
	l.config.port = ln.Addr().(*net.TCPAddr).Port

	if err := l.Run(t.Context(), config); err == nil {
		t.Fatalf("Run() succeeded, want server bind failure")
	}
	if subs[0].router == nil {
		t.Fatalf("Run() returned before SetupSubrouters, so no router was captured")
	}
	return subs[0].router
}

// statusFor sends a GET for path through router, with the Host and Origin
// headers given, and returns the response status. An empty host leaves
// httptest's "example.com", and an empty origin sends no Origin header.
func statusFor(router *mux.Router, path, host, origin string) int {
	req := httptest.NewRequest(http.MethodGet, path, nil)
	if host != "" {
		req.Host = host
	}
	if origin != "" {
		req.Header.Set("Origin", origin)
	}
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)
	return rec.Code
}

// TestRunGuardsEverySublauncherRoute pins that the launcher's origin guard
// covers the routes a sublauncher registered, and the root routes it registers
// itself.
//
// Several of these routes run an agent, so a page that reaches one through
// rebound DNS executes tools on the machine the server runs on. The guard sits
// on the launcher's router rather than inside each sublauncher, so that none
// of them can be added without it.
func TestRunGuardsEverySublauncherRoute(t *testing.T) {
	twoFlags := []string{"--allow_origins", "https://one.example.com", "--allow_origins", "https://two.example.com"}
	for _, tc := range []struct {
		name        string
		args        []string
		contributes string // appended by the sublauncher
		path        string
		host        string
		origin      string
		want        int
	}{
		{
			name: "loopback host is served",
			path: "/guarded/x",
			host: "localhost:8080",
			want: http.StatusTeapot,
		},
		{
			name:   "rebound host is refused",
			path:   "/guarded/x",
			host:   "rebind.attacker.com:8080",
			origin: "http://rebind.attacker.com:8080",
			want:   http.StatusForbidden,
		},
		{
			// A rebound page's same-origin request carries no Origin at all,
			// so the Host header is the only thing that gives it away.
			name: "rebound host with no origin is refused",
			path: "/guarded/x",
			host: "rebind.attacker.com:8080",
			want: http.StatusForbidden,
		},
		{
			// An empty -host binds the loopback default, and the guard has to
			// be armed by that rather than by the empty flag value.
			name: "rebound host is refused when -host is empty",
			args: []string{"--host", ""},
			path: "/guarded/x",
			host: "rebind.attacker.com:8080",
			want: http.StatusForbidden,
		},
		{
			name: "root health route is guarded too",
			path: "/health",
			host: "rebind.attacker.com:8080",
			want: http.StatusForbidden,
		},
		{
			name: "health is served over loopback",
			path: "/health",
			host: "127.0.0.1:8080",
			want: http.StatusOK,
		},
		{
			name:        "origin a sublauncher contributed is served",
			contributes: "https://ui.example.com",
			path:        "/guarded/x",
			host:        "localhost:8080",
			origin:      "https://ui.example.com",
			want:        http.StatusTeapot,
		},
		{
			// Contributing an origin vouches for its host, which is how this
			// runs behind a proxy on the same machine.
			name:        "host of a contributed origin is served",
			contributes: "https://ui.example.com",
			path:        "/guarded/x",
			host:        "ui.example.com",
			want:        http.StatusTeapot,
		},
		{
			name:   "first -allow_origins value is served",
			args:   twoFlags,
			path:   "/guarded/x",
			host:   "localhost:8080",
			origin: "https://one.example.com",
			want:   http.StatusTeapot,
		},
		{
			name:   "repeated -allow_origins value is served",
			args:   twoFlags,
			path:   "/guarded/x",
			host:   "localhost:8080",
			origin: "https://two.example.com",
			want:   http.StatusTeapot,
		},
		{
			name:   "unlisted origin is refused",
			args:   []string{"--allow_origins", "https://one.example.com"},
			path:   "/guarded/x",
			host:   "localhost:8080",
			origin: "https://evil.example.com",
			want:   http.StatusForbidden,
		},
		{
			// The escape hatch has to turn the guard off wholesale, or an
			// operator who knows their deployment is exposed cannot serve it.
			name: "star allows a rebound host",
			args: []string{"--allow_origins", "*"},
			path: "/guarded/x",
			host: "rebind.attacker.com:8080",
			want: http.StatusTeapot,
		},
		{
			// On a non-loopback bind the server is legitimately reachable under
			// whatever name resolves to it, so the Host check must not fire.
			name: "no host check when bound to all interfaces",
			args: []string{"--host", "0.0.0.0"},
			path: "/guarded/x",
			host: "anything.example.com",
			want: http.StatusTeapot,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router := runForRouter(t, &launcher.Config{}, tc.args, &guardedSublauncher{contributes: tc.contributes})

			if got := statusFor(router, tc.path, tc.host, tc.origin); got != tc.want {
				t.Errorf("GET %s with Host %q and Origin %q = %d, want %d", tc.path, tc.host, tc.origin, got, tc.want)
			}
		})
	}
}

// TestRunAllowedOriginsReachSublaunchers pins which allowed origins each
// sublauncher is handed, and which the guard is built from.
//
// A sublauncher that builds a server from the list, as the api one builds the
// REST server, refuses whatever it was not given, even after the launcher's
// guard passed it. So the caller's entries and the -allow_origins ones must be
// in place before the first sublauncher runs, and the guard must be built from
// the list as the last sublauncher left it.
func TestRunAllowedOriginsReachSublaunchers(t *testing.T) {
	const (
		fromCaller = "https://caller.example.com"
		fromFlag   = "https://flag.example.com"
		fromFirst  = "https://first.example.com"
		fromSecond = "https://second.example.com"
	)
	// Spare capacity, so that an append into the caller's array would land in
	// it rather than in a fresh one, where this test could not see it.
	callerOrigins := make([]string, 1, 4)
	callerOrigins[0] = fromCaller
	first := &guardedSublauncher{keyword: "first", contributes: fromFirst}
	second := &guardedSublauncher{keyword: "second", contributes: fromSecond}

	router := runForRouter(t, &launcher.Config{AllowedOrigins: callerOrigins}, []string{"--allow_origins", fromFlag}, first, second)

	if want := []string{fromCaller, fromFlag}; !slices.Equal(first.seen, want) {
		t.Errorf("first sublauncher saw AllowedOrigins = %q, want %q", first.seen, want)
	}
	if want := []string{fromCaller, fromFlag, fromFirst}; !slices.Equal(second.seen, want) {
		t.Errorf("second sublauncher saw AllowedOrigins = %q, want %q", second.seen, want)
	}
	if spare := callerOrigins[1:cap(callerOrigins)]; slices.ContainsFunc(spare, func(s string) bool { return s != "" }) {
		t.Errorf("Run wrote %q into the spare capacity of the caller's AllowedOrigins", spare)
	}
	for _, origin := range []string{fromCaller, fromFlag, fromFirst, fromSecond} {
		if got := statusFor(router, "/first/x", "localhost:8080", origin); got != http.StatusTeapot {
			t.Errorf("GET /first/x with Origin %q = %d, want %d", origin, got, http.StatusTeapot)
		}
	}
}

type metricRecordingSublauncher struct {
	telemetryFailSublauncher
}

func (s *metricRecordingSublauncher) Keyword() string { return "metricrec" }

func (s *metricRecordingSublauncher) SetupSubrouters(r *mux.Router, _ *launcher.Config) error {
	r.HandleFunc("/record", func(w http.ResponseWriter, req *http.Request) {
		counter, err := otel.Meter("web-test").Int64Counter("web_test_requests")
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		counter.Add(req.Context(), 1)
		w.WriteHeader(http.StatusOK)
	}).Methods(http.MethodGet)
	return nil
}

type metricCountingTransport struct {
	metricExports atomic.Int32
}

func (mt *metricCountingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.URL.Path == "/v1/metrics" {
		mt.metricExports.Add(1)
	}
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     make(http.Header),
		Body:       http.NoBody,
		Request:    req,
	}, nil
}

// TestRunInstallsTelemetryHTTPMiddleware verifies that webLauncher.Run wraps
// its HTTP server handler with telemetry.Providers.HTTPMiddleware so metrics
// drain before a request completes on Agent Engine.
func TestRunInstallsTelemetryHTTPMiddleware(t *testing.T) {
	origTP := otel.GetTracerProvider()
	origMP := otel.GetMeterProvider()
	t.Cleanup(func() {
		otel.SetTracerProvider(origTP)
		otel.SetMeterProvider(origMP)
	})

	t.Setenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", "1234567890")
	t.Setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "")
	t.Setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "")
	t.Setenv("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT", "")
	t.Setenv("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", "")

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("net.Listen() failed: %v", err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	if err := ln.Close(); err != nil {
		t.Fatalf("listener Close() failed: %v", err)
	}

	l := NewLauncher(&metricRecordingSublauncher{}).(*webLauncher)
	if _, err := l.Parse([]string{"--port", fmt.Sprint(port), "metricrec"}); err != nil {
		t.Fatalf("Parse() failed: %v", err)
	}

	transport := &metricCountingTransport{}
	runCtx, cancel := context.WithCancel(
		context.WithValue(t.Context(), oauth2.HTTPClient, &http.Client{Transport: transport}),
	)
	config := &launcher.Config{
		TelemetryOptions: []telemetry.Option{
			telemetry.WithOtelToCloud(true),
			telemetry.WithGoogleCredentials(&google.Credentials{
				ProjectID:   "test-project",
				TokenSource: oauth2.StaticTokenSource(&oauth2.Token{AccessToken: "test-token"}),
			}),
		},
	}

	runErr := make(chan error, 1)
	go func() { runErr <- l.Run(runCtx, config) }()
	t.Cleanup(func() {
		cancel()
		if err := <-runErr; err != nil {
			t.Errorf("Run() error = %v", err)
		}
	})

	url := fmt.Sprintf("http://127.0.0.1:%d/record", port)
	var resp *http.Response
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		resp, err = http.Get(url)
		if err == nil {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if err != nil {
		t.Fatalf("GET %s failed: %v", url, err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET %s status = %d, want 200", url, resp.StatusCode)
	}
	// Drain to EOF: the middleware flushes headers/body early and holds the
	// response EOF until the drain export completes.
	if _, err := io.Copy(io.Discard, resp.Body); err != nil {
		t.Fatalf("reading response body failed: %v", err)
	}
	if got := transport.metricExports.Load(); got != 1 {
		t.Errorf("metric exports upon response completion = %d, want 1", got)
	}
}

type blockingRouteSublauncher struct {
	telemetryFailSublauncher
	entered chan struct{}
	release chan struct{}
}

func (s *blockingRouteSublauncher) Keyword() string { return "blocking" }

func (s *blockingRouteSublauncher) SetupSubrouters(r *mux.Router, _ *launcher.Config) error {
	r.HandleFunc("/block", func(w http.ResponseWriter, _ *http.Request) {
		close(s.entered)
		<-s.release
		w.WriteHeader(http.StatusNoContent)
	})
	return nil
}

func freeTCPPort(t *testing.T) int {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("net.Listen() failed: %v", err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	if err := ln.Close(); err != nil {
		t.Fatalf("listener Close() failed: %v", err)
	}
	return port
}

func TestRunClosesPluginsOnShutdown(t *testing.T) {
	t.Run("closes plugins after in-flight HTTP request finishes", func(t *testing.T) {
		port := freeTCPPort(t)
		sub := &blockingRouteSublauncher{
			entered: make(chan struct{}),
			release: make(chan struct{}),
		}
		l := NewLauncher(sub).(*webLauncher)
		if _, err := l.Parse([]string{"--port", fmt.Sprint(port), "blocking"}); err != nil {
			t.Fatalf("Parse() failed: %v", err)
		}

		var mu sync.Mutex
		var closeOrder []string
		var pluginClosed atomic.Bool
		p1, err := plugin.New(plugin.Config{
			Name: "p1",
			CloseFunc: func() error {
				pluginClosed.Store(true)
				mu.Lock()
				closeOrder = append(closeOrder, "p1")
				mu.Unlock()
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(p1) failed: %v", err)
		}
		p2, err := plugin.New(plugin.Config{
			Name: "p2",
			CloseFunc: func() error {
				mu.Lock()
				closeOrder = append(closeOrder, "p2")
				mu.Unlock()
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(p2) failed: %v", err)
		}

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()

		runErrCh := make(chan error, 1)
		go func() {
			runErrCh <- l.Run(ctx, &launcher.Config{
				PluginConfig: runner.PluginConfig{Plugins: []*plugin.Plugin{p1, p2}},
			})
		}()

		client := &http.Client{Timeout: 2 * time.Second}
		defer client.CloseIdleConnections()

		reqDone := make(chan error, 1)
		url := fmt.Sprintf("http://127.0.0.1:%d/block", port)
		go func() {
			deadline := time.Now().Add(3 * time.Second)
			for {
				resp, err := client.Get(url)
				if err == nil {
					_ = resp.Body.Close()
					reqDone <- nil
					return
				}
				if time.Now().After(deadline) {
					reqDone <- err
					return
				}
			}
		}()

		select {
		case <-sub.entered:
		case err := <-runErrCh:
			t.Fatalf("Run() exited prematurely before request arrived: %v", err)
		case <-time.After(3 * time.Second):
			t.Fatal("timed out waiting for HTTP handler to enter")
		}

		cancel()

		if pluginClosed.Load() {
			t.Fatal("plugin closed while HTTP request was still in flight")
		}

		close(sub.release)

		if err := <-reqDone; err != nil {
			t.Fatalf("blocking HTTP request failed: %v", err)
		}
		if err := <-runErrCh; err != nil {
			t.Fatalf("Run() error = %v, want nil", err)
		}
		if !pluginClosed.Load() {
			t.Fatal("plugin CloseFunc was not called on web launcher shutdown")
		}
		mu.Lock()
		gotOrder := slices.Clone(closeOrder)
		mu.Unlock()
		if want := []string{"p1", "p2"}; !slices.Equal(gotOrder, want) {
			t.Errorf("close order = %v, want %v", gotOrder, want)
		}
	})

	t.Run("logs plugin close error and still closes remaining plugins", func(t *testing.T) {
		var buf bytes.Buffer
		orig := log.Writer()
		log.SetOutput(&buf)
		t.Cleanup(func() { log.SetOutput(orig) })

		port := freeTCPPort(t)
		l := NewLauncher(telemetryFailSublauncher{}).(*webLauncher)
		if _, err := l.Parse([]string{"--port", fmt.Sprint(port), "repro"}); err != nil {
			t.Fatalf("Parse() failed: %v", err)
		}

		var secondClosed atomic.Bool
		p1, err := plugin.New(plugin.Config{
			Name:      "failing",
			CloseFunc: func() error { return fmt.Errorf("simulated plugin close failure") },
		})
		if err != nil {
			t.Fatalf("plugin.New(failing) failed: %v", err)
		}
		p2, err := plugin.New(plugin.Config{
			Name: "second",
			CloseFunc: func() error {
				secondClosed.Store(true)
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(second) failed: %v", err)
		}

		bad := resource.NewWithAttributes("https://conflicting.invalid/schema/v1")
		config := &launcher.Config{
			TelemetryOptions: []telemetry.Option{telemetry.WithResource(bad)},
			PluginConfig:     runner.PluginConfig{Plugins: []*plugin.Plugin{p1, p2}},
		}
		if err := l.Run(t.Context(), config); err == nil {
			t.Fatal("Run() succeeded, want telemetry init failure")
		}

		if !secondClosed.Load() {
			t.Error("second plugin was not closed after first plugin failed")
		}
		if got := buf.String(); !strings.Contains(got, "plugin shutdown failed:") || !strings.Contains(got, "simulated plugin close failure") {
			t.Errorf("expected plugin shutdown failure log, got %q", got)
		}
	})

	t.Run("honors PluginConfig.CloseTimeout on hanging plugin", func(t *testing.T) {
		var buf bytes.Buffer
		orig := log.Writer()
		log.SetOutput(&buf)
		t.Cleanup(func() { log.SetOutput(orig) })

		port := freeTCPPort(t)
		l := NewLauncher(telemetryFailSublauncher{}).(*webLauncher)
		if _, err := l.Parse([]string{"--port", fmt.Sprint(port), "repro"}); err != nil {
			t.Fatalf("Parse() failed: %v", err)
		}

		unblock := make(chan struct{})
		defer close(unblock)
		var secondClosed atomic.Bool
		p1, err := plugin.New(plugin.Config{
			Name: "hanging",
			CloseFunc: func() error {
				<-unblock
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(hanging) failed: %v", err)
		}
		p2, err := plugin.New(plugin.Config{
			Name: "after-hang",
			CloseFunc: func() error {
				secondClosed.Store(true)
				return nil
			},
		})
		if err != nil {
			t.Fatalf("plugin.New(after-hang) failed: %v", err)
		}

		bad := resource.NewWithAttributes("https://conflicting.invalid/schema/v1")
		config := &launcher.Config{
			TelemetryOptions: []telemetry.Option{telemetry.WithResource(bad)},
			PluginConfig: runner.PluginConfig{
				Plugins:      []*plugin.Plugin{p1, p2},
				CloseTimeout: 30 * time.Millisecond,
			},
		}

		start := time.Now()
		_ = l.Run(t.Context(), config)
		if elapsed := time.Since(start); elapsed >= 2*time.Second {
			t.Errorf("Run() took %v despite 30ms CloseTimeout", elapsed)
		}
		if !secondClosed.Load() {
			t.Error("second plugin was not closed after first plugin timed out")
		}
		if got := buf.String(); !strings.Contains(got, "plugin shutdown failed:") {
			t.Errorf("expected plugin shutdown timeout log, got %q", got)
		}
	})
}
