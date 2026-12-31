// Copyright 2025 Google LLC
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

// Package api provides a sublauncher that adds ADK REST API capabilities.
package api

import (
	"bufio"
	"flag"
	"fmt"
	"net"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/gorilla/mux"

	"google.golang.org/adk/v2/cmd/launcher"
	weblauncher "google.golang.org/adk/v2/cmd/launcher/web"
	"google.golang.org/adk/v2/internal/cli/util"
	"google.golang.org/adk/v2/internal/originguard"
	"google.golang.org/adk/v2/server/adkrest"
	"google.golang.org/adk/v2/telemetry"
)

// apiConfig contains parameters for launching ADK REST API
type apiConfig struct {
	frontendAddress string
	pathPrefix      string
	sseWriteTimeout time.Duration
	traceCapacity   int
	includeDebugAPI bool
}

// apiLauncher can launch ADK REST API
type apiLauncher struct {
	flags  *flag.FlagSet
	config *apiConfig
}

// apiMethods are the verbs a browser may use against the API.
//
// The mount itself no longer filters on them; see [registerAPIRoutes]. They are
// what a CORS preflight is told, which is a separate question from what the
// mount forwards: the preflight answers "may script on this origin send this
// verb", and these are the verbs the API is designed for.
var apiMethods = []string{
	http.MethodGet,
	http.MethodHead,
	http.MethodPost,
	http.MethodPut,
	http.MethodPatch,
	http.MethodDelete,
	http.MethodOptions,
}

// corsAllowMethods is the Access-Control-Allow-Methods value, built from
// apiMethods so the two cannot drift apart.
var corsAllowMethods = strings.Join(apiMethods, ", ")

// CommandLineSyntax returns the command-line syntax for the API launcher.
func (a *apiLauncher) CommandLineSyntax() string {
	return util.FormatFlagUsage(a.flags)
}

// corsWithArgs adds CORS headers which allow calling ADK REST API from another
// web app (like ADK WebUI).
//
// Access-Control-Allow-Origin names the request's Origin when it is one of
// allowedOrigins, and frontendAddress otherwise, so that every page the REST
// server's origin check admits can also read the response. A "*" in either
// makes it "*". Addresses are normalized once, when the middleware is built,
// rather than on every request.
func corsWithArgs(frontendAddress string, allowedOrigins []string) func(next http.Handler) http.Handler {
	// The same normalization the REST server's origin check applies, so that
	// the origins this header advertises and the origins that check accepts
	// cannot drift apart.
	origin := originguard.NormalizeOrigin(frontendAddress)
	allowed := make(map[string]bool, len(allowedOrigins))
	for _, o := range allowedOrigins {
		switch o = originguard.NormalizeOrigin(o); o {
		case "":
		case "*":
			origin = "*"
		default:
			allowed[o] = true
		}
	}
	if origin == "*" {
		allowed = nil
	}
	// Whether the header can differ between two requests only by their Origin.
	// A cache must then not serve a response carrying it to a different origin.
	vary := origin != "*" && (origin != "" || len(allowed) > 0)
	return func(next http.Handler) http.Handler {
		return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			allowOrigin := origin
			// Looked up as sent, not parsed: a browser serializes its origin
			// in the normalized form, and this runs before anything has
			// authorized the caller.
			if requestOrigin := r.Header.Get("Origin"); allowed[requestOrigin] {
				allowOrigin = requestOrigin
			}
			if allowOrigin != "" {
				w.Header().Set("Access-Control-Allow-Origin", allowOrigin)
			}
			if vary {
				w.Header().Add("Vary", "Origin")
			}
			w.Header().Set("Access-Control-Allow-Methods", corsAllowMethods)
			w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization")
			if r.Method == http.MethodOptions {
				w.WriteHeader(http.StatusOK)
				return
			}
			next.ServeHTTP(w, r)
		})
	}
}

// trimTrailingSlash drops a trailing slash from the request path before the
// REST router sees it.
//
// The REST router runs with StrictSlash(true), so it answers /list-apps/ with a
// redirect rather than a match. Two things go wrong with that under a mounted
// prefix. The redirect it writes is relative to the mount, so it loses the
// prefix and 404s. And a redirect turns a POST into a GET at the client, so
// POST /apps/x/users/y/sessions/ came back as a session list from the GET
// handler on the same path, with the request body discarded.
//
// Normalising here instead means the intended handler runs directly, with its
// method and body intact, and no redirect is involved at all. It is safe
// because no REST route is registered with a trailing slash, so no route needs
// one to match.
func trimTrailingSlash(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		// Count trailing slashes on the escaped path so an encoded %2F inside a
		// path variable is left alone.
		escaped := r.URL.EscapedPath()
		n := len(escaped) - len(strings.TrimRight(escaped, "/"))
		if n == len(escaped) {
			// The path is nothing but slashes ("/" or ""). Keep one, so the
			// router always sees a rooted path.
			n--
		}
		if n <= 0 && r.URL.Path != "" {
			next.ServeHTTP(w, r)
			return
		}
		r2 := r.Clone(r.Context())
		if n > 0 {
			r2.URL.Path = r.URL.Path[:len(r.URL.Path)-n]
			if r2.URL.RawPath != "" {
				r2.URL.RawPath = r.URL.RawPath[:len(r.URL.RawPath)-n]
			}
		}
		if r2.URL.Path == "" {
			r2.URL.Path = "/"
		}
		next.ServeHTTP(w, r2)
	})
}

// redirectRewriter restores the mount prefix on a redirect written by the
// handler underneath it, and keeps the method on a redirected unsafe request.
type redirectRewriter struct {
	http.ResponseWriter
	prefix      string
	safeMethod  bool // the request method is GET or HEAD
	wroteHeader bool
}

func (w *redirectRewriter) WriteHeader(code int) {
	if w.wroteHeader {
		w.ResponseWriter.WriteHeader(code)
		return
	}
	w.wroteHeader = true
	if code >= 300 && code < 400 {
		if loc := w.Header().Get("Location"); strings.HasPrefix(loc, "/") &&
			loc != w.prefix && !strings.HasPrefix(loc, w.prefix+"/") {
			w.Header().Set("Location", w.prefix+loc)
		}
		if !w.safeMethod {
			// 301 and 302 license a client to re-issue the request as a GET,
			// which would land on a different handler. 308 and 307 mean the
			// same thing but keep the method and the body.
			switch code {
			case http.StatusMovedPermanently:
				code = http.StatusPermanentRedirect
			case http.StatusFound:
				code = http.StatusTemporaryRedirect
			}
		}
	}
	w.ResponseWriter.WriteHeader(code)
}

// Flush keeps SSE responses streaming through the wrapper.
func (w *redirectRewriter) Flush() {
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

// Unwrap lets http.ResponseController reach the real writer, which the SSE
// handler needs for SetWriteDeadline.
func (w *redirectRewriter) Unwrap() http.ResponseWriter { return w.ResponseWriter }

// Hijack lets /run_live take over the connection for its WebSocket upgrade.
//
// gorilla/websocket type-asserts the ResponseWriter to http.Hijacker directly
// and does not consult Unwrap, so a wrapper that omits this method turns every
// upgrade into a 500. Only the prefixed mount wraps the writer, which is why
// the failure shows on the default /api path and not on an empty prefix.
//
// Anything else that wraps a ResponseWriter here has to forward this too.
func (w *redirectRewriter) Hijack() (net.Conn, *bufio.ReadWriter, error) {
	h, ok := w.ResponseWriter.(http.Hijacker)
	if !ok {
		// Wrapping the sentinel keeps errors.Is(err, http.ErrNotSupported)
		// true. http.ResponseController finds this method before it follows
		// Unwrap, so without the wrap this type would silently change that
		// answer from true to false for everything underneath it.
		return nil, nil, fmt.Errorf("redirectRewriter: underlying %T is not an http.Hijacker: %w",
			w.ResponseWriter, http.ErrNotSupported)
	}
	return h.Hijack()
}

// rewriteRedirects re-adds pathPrefix to a redirect written below the mount.
//
// The handler under a mount is served a path with the prefix stripped, so any
// Location it derives from that path is missing the prefix and does not
// resolve. gorilla/mux emits one for an uncleaned path such as //list-apps.
// Rewriting the header here is the only place that knows the prefix.
func rewriteRedirects(pathPrefix string, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		next.ServeHTTP(&redirectRewriter{
			ResponseWriter: w,
			prefix:         pathPrefix,
			safeMethod:     r.Method == http.MethodGet || r.Method == http.MethodHead,
		}, r)
	})
}

// registerAPIRoutes mounts handler on router under pathPrefix.
//
// The mount matches on path only, never on method. Method matching here would
// happen before the REST router is reached, so a verb the mount did not list
// was a blanket 405 for every API path no matter what the REST router served —
// that is how PATCH (updateSession), PUT (createTest, updateEvalCase) and HEAD
// came to be disabled. Worse, an outer 405 carries no Allow header, because
// this layer knows only that something is mounted here, not which verbs each
// path underneath serves. Forwarding everything puts the answer where that is
// known: the REST router replies 405 with an accurate Allow.
//
// Shared by SetupSubrouters and the tests so that both exercise the same
// registration.
func registerAPIRoutes(router *mux.Router, pathPrefix string, handler http.Handler) {
	// If prefix is empty, don't use PathPrefix("") because it's too greedy.
	// Instead, attach the handler to the main router directly.
	// This allows other routes (like /ui/) to match first if registered.
	if pathPrefix == "" || pathPrefix == "/" {
		router.NewRoute().Handler(trimTrailingSlash(handler))
		return
	}

	mounted := rewriteRedirects(pathPrefix, http.StripPrefix(pathPrefix, trimTrailingSlash(handler)))
	// PathPrefix(pathPrefix) alone is not segment-aware: it captures /apifoo
	// and hands the REST router /foo. Matching prefix+"/" and the bare prefix
	// separately keeps the mount on segment boundaries. The prefix route is
	// registered first so that a request for the mount root is not answered
	// with an outer StrictSlash redirect.
	router.PathPrefix(pathPrefix + "/").Handler(mounted)
	router.Path(pathPrefix).Handler(mounted)
}

// UserMessage implements web.Sublauncher. Prints message to the user
func (a *apiLauncher) UserMessage(webURL string, printer func(v ...any)) {
	printer(fmt.Sprintf("       api:  you can access API using %s%s", webURL, a.config.pathPrefix))
	printer(fmt.Sprintf("       api:      for instance: %s%s/list-apps", webURL, a.config.pathPrefix))
	if !a.config.includeDebugAPI {
		// Otherwise the only signal is a 404 in the browser console.
		printer("       api:      debug excluded: for the web UI's Traces and agent structure panels, use -include_debug_api")
	}
}

// SetupSubrouters adds the API router to the parent router.
func (a *apiLauncher) SetupSubrouters(router *mux.Router, config *launcher.Config) error {
	// The web UI origin belongs to the whole server, not to this mount alone:
	// the UI is loaded from it and then calls the API, and the launcher's guard
	// sees those calls before the REST server does. Clipped so an embedder
	// calling SetupSubrouters directly does not have its backing array
	// overwritten.
	config.AllowedOrigins = append(slices.Clip(config.AllowedOrigins), a.config.frontendAddress)

	// Create the ADK REST API handler
	restServer, err := adkrest.NewServer(adkrest.ServerConfig{
		SessionService:  config.SessionService,
		MemoryService:   config.MemoryService,
		AgentLoader:     config.AgentLoader,
		ArtifactService: config.ArtifactService,
		MaxPayloadSize:  config.MaxPayloadSize,
		SSEWriteTimeout: a.config.sseWriteTimeout,
		PluginConfig:    config.PluginConfig,
		Authenticator:   config.Authenticator,
		Authorizer:      config.Authorizer,
		FileURIPolicy:   config.FileURIPolicy,
		Compaction:      config.Compaction,
		BindHost:        config.BindHost,
		// Everything allowed so far: the web UI origin appended above, the
		// operator's -allow_origins entries, and whatever the sublaunchers set
		// up before this one added. An origin whose script may read our
		// responses is one we should accept requests from, and whose host is a
		// legitimate way to reach us. This server repeats the launcher's checks
		// on its own, so an origin missing here is refused on these routes even
		// though the launcher's guard passed it.
		AllowedOrigins: config.AllowedOrigins,
		DebugConfig: adkrest.DebugTelemetryConfig{
			TraceCapacity: a.config.traceCapacity,
		},
		DebugAPIConfig: adkrest.DebugAPIConfig{
			IncludeDebugAPI: a.config.includeDebugAPI,
		},
	})
	if err != nil {
		return fmt.Errorf("failed to create REST server: %w", err)
	}

	// Register debug processors only when debug routes are served, matching
	// adk-python@22d9bd69 (api_server.py:1645), and leave TracerProvider unset
	// when nothing else configures tracing, omitting the deprecated empty
	// TracerProvider() fallback (api_server.py:1042).
	if a.config.includeDebugAPI {
		config.TelemetryOptions = append(
			config.TelemetryOptions,
			telemetry.WithSpanProcessors(restServer.SpanProcessor()),
			telemetry.WithLogRecordProcessors(restServer.LogProcessor()),
		)
	}

	// Wrap it with CORS middleware, over the same origins the REST server was
	// given.
	corsHandler := corsWithArgs(a.config.frontendAddress, config.AllowedOrigins)(restServer)

	registerAPIRoutes(router, a.config.pathPrefix, corsHandler)
	return nil
}

// Keyword implements web.Sublauncher. Returns the command-line keyword for API launcher.
func (a *apiLauncher) Keyword() string {
	return "api"
}

// Parse parses the command-line arguments for the API launcher.
func (a *apiLauncher) Parse(args []string) ([]string, error) {
	err := a.flags.Parse(args)
	if err != nil || !a.flags.Parsed() {
		return nil, fmt.Errorf("failed to parse api flags: %v", err)
	}
	p := a.config.pathPrefix
	if !strings.HasPrefix(p, "/") {
		p = "/" + p
	}
	a.config.pathPrefix = strings.TrimSuffix(p, "/")

	restArgs := a.flags.Args()
	return restArgs, nil
}

// SimpleDescription implements web.Sublauncher. Returns a simple description of the API launcher.
func (a *apiLauncher) SimpleDescription() string {
	return "starts ADK REST API server, accepting origins specified by webui_address (CORS)"
}

// NewLauncher creates new api launcher. It extends Web launcher
func NewLauncher() weblauncher.Sublauncher {
	config := &apiConfig{}

	fs := flag.NewFlagSet("web", flag.ContinueOnError)
	fs.StringVar(&config.frontendAddress, "webui_address", "localhost:8080", "ADK WebUI origin as seen from the user browser. It is sent as the CORS allowed origin and is allowed on every route of the web server, like a web -allow_origins entry; other cross-origin browser requests are refused with 403. Accepts a full origin such as 'http://localhost:8080'; a bare hostname and optional port is read as http. '*' allows any origin and turns the origin and DNS-rebinding checks off on every route - do not use it on a server reachable from an untrusted network, since these endpoints are unauthenticated.")
	fs.StringVar(&config.pathPrefix, "path_prefix", "/api", "ADK REST API path prefix. Default is '/api'.")
	fs.DurationVar(&config.sseWriteTimeout, "sse-write-timeout", 120*time.Second, "SSE server write timeout (i.e. '10s', '2m' - see time.ParseDuration for details) - for writing the SSE response after reading the headers & body")
	fs.IntVar(&config.traceCapacity, "trace_capacity", 10000, "Maximum number of traces to keep in memory.")
	fs.BoolVar(&config.includeDebugAPI, "include_debug_api", false, ""+
		"Serve the debug trace and agent graph endpoints, which expose tool-call "+
		"arguments, responses and tool names. The web UI's Traces and agent "+
		"structure panels need them. "+
		"!!! WARNING !!! : debug endpoints are not safe to be used in production "+
		"environment, do not set them to true in production.")

	return &apiLauncher{
		config: config,
		flags:  fs,
	}
}
