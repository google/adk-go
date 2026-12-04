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

package a2aserve

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2acompat/a2av0"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/a2aproject/a2a-go/v2/a2asrv/push"
	"github.com/a2aproject/a2a-go/v2/a2asrv/taskstore"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/runner"
	adka2a "google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

// Config holds the settings of NewHandler. Only Agent is required.
//
// NewHandler reads the config once and keeps only the objects it names
// (the agent, a supplied card, the stores, the services of RunnerConfig and
// the executor the factory returns); later changes to the Config value do
// not reach the handler.
type Config struct {
	// Agent is the root of the agent card and, unless RunnerConfig is set,
	// of the runner that serves each request. Required. A graph workflow is
	// passed as its workflowagent agent. NewHandler never modifies it.
	Agent agent.Agent
	// Host is the host of the RPC URL the built card advertises. Nil means
	// "localhost". A pointer to "" is a set value and is formatted as given,
	// so Host: new("") advertises "http://:8000". Nothing listens on the
	// advertised URL and nothing validates it.
	Host *string
	// Port is the port of the advertised RPC URL. Nil means 8000. A pointer
	// to 0 or to a negative value is formatted as given.
	Port *int
	// Protocol is the scheme of the advertised RPC URL. Nil means "http". A
	// pointer to "" is formatted as given and advertises "://host:port".
	Protocol *string
	// RPCPath is the path the handler is mounted under, with its leading and
	// trailing "/" removed: "a", "/a" and "/a/" all mount the routes under
	// "/a", and "", "/" and "//" mount them at the root. Interior slashes
	// stay. The path is matched literally: "team/{id}" serves only the
	// request path "/team/{id}" (escaped on the wire as "/team/%7Bid%7D").
	// The advertised URL of a built card ends with the same prefix.
	RPCPath string
	// AgentCard, when non-nil, is served as given instead of a built card;
	// the card builder never runs. It must be marshalable to JSON and must
	// not be modified after NewHandler returns. Mutually exclusive with
	// AgentCardFile. Its URLs are not rewritten for RPCPath.
	AgentCard *a2a.AgentCard
	// AgentCardFile, when non-empty, is the path of a card file that
	// NewHandler reads once and serves instead of a built card. The file is
	// a JSON object in the A2A 0.3 form, with a top-level "url", or the A2A
	// 1.0 form, with "supportedInterfaces"; both need non-null "name",
	// "description", "version", "capabilities", "defaultInputModes",
	// "defaultOutputModes" and "skills". Keys are read by their wire names.
	// Any failure to read, check or parse the file makes NewHandler return
	// an error whose text starts "Failed to load agent card from <path>: ".
	// Mutually exclusive with AgentCard.
	AgentCardFile string
	// PushConfigStore holds the push notification configs that the
	// push-config RPC methods save and read. Nil means a new in-memory store.
	// No push notification is ever sent, whatever the store holds.
	PushConfigStore push.ConfigStore
	// TaskStore stores the tasks of the A2A request handler. Nil means
	// a2a-go's in-memory store.
	TaskStore taskstore.Store
	// RunnerConfig, when non-nil, is the config the executor builds each
	// request's runner from, used as given: NewHandler fills nothing in and
	// never closes its services or plugins. Its Agent and SessionService
	// must be non-nil. Nil means a config with AppName
	// Agent.Name() (or "adk_agent" when the name is empty), Agent, and
	// in-memory session, artifact and memory services created
	// once per handler and shared by every request.
	RunnerConfig *runner.Config
	// ExecutorFactory, when non-nil, builds the executor that serves every
	// request. NewHandler calls it exactly once, last, with the runner
	// config the default executor would use. It must return a non-nil
	// executor or an error, which NewHandler returns wrapped. Nil means
	// adka2a.NewExecutor over that runner config.
	ExecutorFactory func(runner.Config) (a2asrv.AgentExecutor, error)
	// SecuritySchemes are declared on the built card. They are card metadata
	// only: no request is checked against them. Nil and empty build the
	// same card. With AgentCard or AgentCardFile set they are ignored, and a
	// non-nil value, empty included, logs a warning.
	SecuritySchemes a2a.NamedSecuritySchemes
	// DefaultSkillSecurity is copied onto the skills of the built card, as
	// adka2a.AgentCardBuilderConfig.DefaultSkillSecurity describes. It is
	// metadata only and is treated like SecuritySchemes when a card is
	// supplied.
	DefaultSkillSecurity a2a.SecurityRequirementsOptions
	// Logger receives, at slog.LevelWarn, the warnings about a supplied card
	// combined with RPCPath or with a security field, and the card builder's
	// diagnostics. Nil discards them. a2a-go's request handlers do not use
	// it.
	Logger *slog.Logger
}

// NewHandler returns an http.Handler that serves cfg.Agent over the A2A
// protocol. It is safe for concurrent use, holds no goroutine, socket or
// file, and needs no closing.
//
// NewHandler builds or reads the agent card once, checks that it marshals to
// JSON, resolves the runner config, and calls cfg.ExecutorFactory last. ctx
// is used only while NewHandler runs: the card builder hands it to the agent
// tree's toolsets. Requests run on their own contexts.
//
// The routes, with prefix the mount prefix of cfg.RPCPath, are listed in the
// package documentation: JSON-RPC at prefix (or "/"), the card at
// prefix+"/.well-known/agent-card.json" and, with no prefix, also at
// "/.well-known/agent.json".
//
// On failure NewHandler returns a nil handler and an error, having started
// nothing and called no user code after the failing step. It fails for a nil
// cfg.Agent, for both cfg.AgentCard and cfg.AgentCardFile set, for a
// cfg.RunnerConfig without Agent or SessionService, for a card
// file that cannot be loaded, for a card build error (a canceled ctx after a
// toolset failed), for a card that cannot be marshaled, and for a factory
// error or nil executor.
func NewHandler(ctx context.Context, cfg Config) (http.Handler, error) {
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	prefix := mountPrefix(cfg.RPCPath)
	card, err := cfg.servedCard(ctx, prefix)
	if err != nil {
		return nil, err
	}
	producer := a2av0.NewStaticAgentCardProducer(card)
	jsonProducer, ok := producer.(a2asrv.AgentCardJSONProducer)
	if !ok {
		return nil, fmt.Errorf("a2aserve: card producer %T does not produce JSON", producer)
	}
	if _, err := jsonProducer.CardJSON(ctx); err != nil {
		return nil, fmt.Errorf("a2aserve: marshal AgentCard: %w", err)
	}
	exec, err := cfg.executor(cfg.resolvedRunnerConfig())
	if err != nil {
		return nil, err
	}
	reqHandler := a2asrv.NewHandler(exec, cfg.requestOptions()...)
	return &routes{
		rpcPath:   cmp.Or(prefix, "/"),
		cardPaths: cardPaths(prefix),
		rpc: &versionRoute{
			v1:  a2asrv.NewJSONRPCHandler(reqHandler),
			v03: a2av0.NewJSONRPCHandler(reqHandler),
		},
		card: a2asrv.NewAgentCardHandler(producer),
	}, nil
}

// validate reports the first precondition of NewHandler that cfg breaks.
func (cfg *Config) validate() error {
	if cfg.Agent == nil {
		return errors.New("a2aserve: Agent must not be nil")
	}
	if cfg.AgentCard != nil && cfg.AgentCardFile != "" {
		return errors.New("a2aserve: AgentCard and AgentCardFile are mutually exclusive")
	}
	if rc := cfg.RunnerConfig; rc != nil {
		switch {
		case rc.Agent == nil:
			return errors.New("a2aserve: RunnerConfig.Agent must not be nil")
		case rc.SessionService == nil:
			return errors.New("a2aserve: RunnerConfig.SessionService must not be nil")
		}
	}
	return nil
}

// mountPrefix returns "/" followed by rpcPath without its outer slashes, or
// "" when nothing is left.
func mountPrefix(rpcPath string) string {
	trimmed := strings.Trim(rpcPath, "/")
	if trimmed == "" {
		return ""
	}
	return "/" + trimmed
}

// advertisedURL formats the RPC URL a built card advertises from the values
// as given, as "{protocol}://{host}:{port}{prefix}/".
func (cfg *Config) advertisedURL(prefix string) string {
	protocol, host, port := "http", "localhost", 8000
	if cfg.Protocol != nil {
		protocol = *cfg.Protocol
	}
	if cfg.Host != nil {
		host = *cfg.Host
	}
	if cfg.Port != nil {
		port = *cfg.Port
	}
	return protocol + "://" + host + ":" + strconv.Itoa(port) + prefix + "/"
}

// logger returns cfg.Logger, or a logger that discards when it is nil.
func (cfg *Config) logger() *slog.Logger {
	if cfg.Logger == nil {
		return slog.New(slog.DiscardHandler)
	}
	return cfg.Logger
}

// resolvedRunnerConfig returns a copy of cfg.RunnerConfig, or the default
// config with in-memory services.
func (cfg *Config) resolvedRunnerConfig() runner.Config {
	if cfg.RunnerConfig != nil {
		return *cfg.RunnerConfig
	}
	return runner.Config{
		AppName:         cmp.Or(cfg.Agent.Name(), "adk_agent"),
		Agent:           cfg.Agent,
		SessionService:  session.InMemoryService(),
		ArtifactService: artifact.InMemoryService(),
		MemoryService:   memory.InMemoryService(),
	}
}

// executor returns the executor that serves every request: the factory's,
// or the default one over rc.
func (cfg *Config) executor(rc runner.Config) (a2asrv.AgentExecutor, error) {
	if cfg.ExecutorFactory == nil {
		return adka2a.NewExecutor(adka2a.ExecutorConfig{RunnerConfig: rc}), nil
	}
	exec, err := cfg.ExecutorFactory(rc)
	if err != nil {
		return nil, fmt.Errorf("a2aserve: ExecutorFactory: %w", err)
	}
	if exec == nil {
		return nil, errors.New("a2aserve: ExecutorFactory returned a nil executor and no error")
	}
	return exec, nil
}

// requestOptions returns the options of the A2A request handler: push
// configs always (with a sender that sends nothing), and the task store
// when one is set.
func (cfg *Config) requestOptions() []a2asrv.RequestHandlerOption {
	var pushStore push.ConfigStore = push.NewInMemoryStore()
	if cfg.PushConfigStore != nil {
		pushStore = cfg.PushConfigStore
	}
	opts := []a2asrv.RequestHandlerOption{a2asrv.WithPushNotifications(pushStore, noopSender{})}
	if cfg.TaskStore != nil {
		opts = append(opts, a2asrv.WithTaskStore(cfg.TaskStore))
	}
	return opts
}

// noopSender is a push.Sender that sends nothing. The request handler gets a
// push config store and this sender, so the push-config methods work and no
// notification is sent.
type noopSender struct{}

func (noopSender) SendPush(context.Context, *a2a.PushConfig, a2a.Event) error { return nil }

// routes is the handler NewHandler returns. It answers a method a path does
// not serve with 405 and an Allow header, and a served path with trailing
// slashes added with a 307 to the path without them.
type routes struct {
	rpcPath   string
	cardPaths []string
	rpc       http.Handler
	card      http.Handler
}

// ServeHTTP implements http.Handler.
func (h *routes) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	p := r.URL.Path
	if p == h.rpcPath {
		if r.Method != http.MethodPost {
			writeText(w, http.StatusMethodNotAllowed, "Method Not Allowed", "POST")
			return
		}
		h.rpc.ServeHTTP(w, r)
		return
	}
	if slices.Contains(h.cardPaths, p) {
		h.serveCard(w, r)
		return
	}
	if trimmed := strings.TrimRight(p, "/"); p != "/" && trimmed != p && h.served(trimmed) {
		redirect(w, r, trimmed)
		return
	}
	writeText(w, http.StatusNotFound, "Not Found", "")
}

// serveCard answers a request on a card path. a2a-go's card handler answers
// OPTIONS with 200 and refuses HEAD, so a HEAD request runs it as a GET
// through a writer that discards the body, and a method other than GET or
// HEAD gets 405.
func (h *routes) serveCard(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		h.card.ServeHTTP(w, r)
	case http.MethodHead:
		get := r.Clone(r.Context())
		get.Method = http.MethodGet
		h.card.ServeHTTP(bodyless{w}, get)
	default:
		writeText(w, http.StatusMethodNotAllowed, "Method Not Allowed", "GET, HEAD")
	}
}

// served reports whether p is the RPC path or a card path.
func (h *routes) served(p string) bool {
	return p == h.rpcPath || slices.Contains(h.cardPaths, p)
}

// redirect answers 307 with the absolute URL of path on the request's host,
// keeping the query.
func redirect(w http.ResponseWriter, r *http.Request, path string) {
	scheme := "http"
	if r.TLS != nil {
		scheme = "https"
	}
	loc := scheme + "://" + r.Host + (&url.URL{Path: path}).EscapedPath()
	if r.URL.RawQuery != "" {
		loc += "?" + r.URL.RawQuery
	}
	w.Header().Set("Location", loc)
	w.WriteHeader(http.StatusTemporaryRedirect)
}

// writeText writes a plain-text answer with status and body, and the Allow
// header when allow is non-empty.
func writeText(w http.ResponseWriter, status int, body, allow string) {
	if allow != "" {
		w.Header().Set("Allow", allow)
	}
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.WriteHeader(status)
	_, _ = w.Write([]byte(body)) // A failed write means the client is gone; there is no one to tell.
}

// bodyless is a response writer that drops the body.
type bodyless struct{ http.ResponseWriter }

func (b bodyless) Write(p []byte) (int, error) { return len(p), nil }

// versionRoute sends a request to the A2A 1.0 JSON-RPC handler when it names
// version 1.0, and to the 0.3 handler otherwise.
type versionRoute struct {
	v1, v03 http.Handler
}

// ServeHTTP implements http.Handler.
func (v *versionRoute) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if slices.Equal(requestedVersions(r), []string{string(a2a.Version)}) {
		v.v1.ServeHTTP(w, r)
		return
	}
	v.v03.ServeHTTP(w, r)
}

// requestedVersions returns the A2A-Version values of r the way a2a-go's 1.0
// JSON-RPC handler collects them (a2asrv/svcparams.go, newHTTPServiceParams):
// the header's values when the header is present, even empty, and otherwise
// the non-empty query parameter of the same name. That handler serves a
// request only when this is exactly one value equal to a2a.Version.
func requestedVersions(r *http.Request) []string {
	if v, ok := a2asrv.NewServiceParams(r.Header).Get(a2a.SvcParamVersion); ok {
		return v
	}
	if v := r.URL.Query().Get(a2a.SvcParamVersion); v != "" {
		return []string{v}
	}
	return nil
}
