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

// Package mcptoolset provides an MCP tool set.
package mcptoolset

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os/exec"
	"reflect"
	"regexp"
	"slices"
	"strings"
	"sync"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/auth"
	"google.golang.org/adk/v2/internal/credredirect"
	"google.golang.org/adk/v2/internal/googlemtls"
	"google.golang.org/adk/v2/tool"
)

// MetadataProvider supplies request-scoped metadata for MCP tool calls. The
// returned map is sent in the `_meta` field of mcp.CallToolParams, letting an
// agent forward values such as tracing IDs or tenant identifiers from the
// incoming request to the MCP server.
//
// It is called before each tool call is sent; when a tool requires confirmation,
// it runs only for the confirmed call, with the context of the request carrying
// the confirmation. It may be called concurrently. The returned map, and
// anything reachable from it, must not be modified after the provider returns.
// Returning a nil map contributes no metadata, while returning an error or a
// reserved MCP key ("progressToken" or any "io.modelcontextprotocol/*" key)
// fails the tool call.
type MetadataProvider func(ctx agent.Context) (map[string]any, error)

// New returns MCP ToolSet.
// MCP ToolSet connects to a MCP Server, retrieves MCP Tools into ADK Tools and
// passes them to the LLM.
// It uses https://github.com/modelcontextprotocol/go-sdk for MCP communication.
// MCP session is created lazily on the first request to LLM.
// New returns an error if neither Transport nor Endpoint is provided.
//
// The returned toolset implements [io.Closer]. Callers must close it when it
// is no longer in use. Close waits for ongoing connection setup and MCP
// operations to finish, and is safe to call concurrently or more than once.
// Further MCP operations fail with [mcp.ErrConnectionClosed]; closing does not
// affect other sessions created with Config.Client.
// Close cancels configured ElicitationHandler callbacks before waiting; those
// callbacks must honor cancellation. Custom clients manage their own handlers.
// When using [tool.FilterToolset], retain the original toolset to close it.
//
// Usage: create MCP ToolSet with mcptoolset.New() and provide it to the
// LLMAgent in the llmagent.Config.
//
// Example:
//
//	mcpTools, err := mcptoolset.New(mcptoolset.Config{
//		Transport: &mcp.CommandTransport{Command: exec.Command("myserver")},
//	})
//	if err != nil {
//		return err
//	}
//	defer mcpTools.(io.Closer).Close()
//
//	a, err := llmagent.New(llmagent.Config{
//		Name:        "agent_name",
//		Model:       model,
//		Description: "...",
//		Instruction: "...",
//		Toolsets:    []tool.Toolset{mcpTools},
//	})
//	if err != nil {
//		return err
//	}
//	_ = a // Use a with a runner before returning, while mcpTools is still open.
func New(cfg Config) (tool.Toolset, error) {
	transport, err := buildTransport(cfg)
	if err != nil {
		return nil, err
	}
	mcpClient := cfg.Client
	var stopElicitation func()
	if cfg.ElicitationHandler != nil {
		if cfg.Client != nil {
			return nil, fmt.Errorf("mcptoolset: ElicitationHandler cannot be combined with a custom Client; set it in the client's mcp.ClientOptions instead")
		}
		handler, stop := cancellableElicitationHandler(cfg.ElicitationHandler)
		stopElicitation = stop
		mcpClient = newDefaultClient(&mcp.ClientOptions{
			ElicitationHandler: handler,
			// The capability inferred from ElicitationHandler alone covers only
			// form mode; URL mode must be declared explicitly. RootsV2 preserves
			// the default roots capability, which setting Capabilities would
			// otherwise disable. RootsV2 explicitly advertises support for
			// notifications when the roots list changes.
			Capabilities: &mcp.ClientCapabilities{
				Elicitation: &mcp.ElicitationCapabilities{
					Form: &mcp.FormElicitationCapabilities{},
					URL:  &mcp.URLElicitationCapabilities{},
				},
				RootsV2: &mcp.RootCapabilities{ListChanged: true},
			},
		})
	}
	var client sessionClient
	if cfg.Auth != nil {
		client = newCredentialSessions(mcpClient, transport, cfg.Auth)
	} else {
		client = newConnectionRefresher(mcpClient, transport)
	}
	return &set{
		mcpClient:                   client,
		stopElicitation:             stopElicitation,
		toolNamePrefix:              cfg.ToolNamePrefix,
		toolFilter:                  cfg.ToolFilter,
		requireConfirmation:         cfg.RequireConfirmation,
		requireConfirmationProvider: cfg.RequireConfirmationProvider,
		metadataProvider:            cfg.MetadataProvider,
	}, nil
}

// buildTransport resolves the MCP transport from cfg. When Transport is nil and
// Endpoint is set, it builds a streamable HTTP transport to that URL. A
// streamable HTTP or SSE transport is copied, and the copy's HTTP client sends
// the ADK tracking headers. When Config.Auth is set, the client also applies a
// per-request auth RoundTripper, which requires a streamable HTTP transport.
// A *mcp.CommandTransport with a non-nil Command is wrapped so it can connect
// more than once (see Config.Transport). Other transports are returned as
// given.
func buildTransport(cfg Config) (mcp.Transport, error) {
	transport := cfg.Transport
	if transport == nil && cfg.Endpoint != "" {
		transport = &mcp.StreamableClientTransport{Endpoint: cfg.Endpoint}
	}
	if transport == nil {
		return nil, fmt.Errorf("mcptoolset: set Config.Transport or Config.Endpoint")
	}
	if _, ok := transport.(*mcp.StreamableClientTransport); cfg.Auth != nil && !ok {
		return nil, fmt.Errorf("mcptoolset: Config.Auth requires a streamable HTTP transport; "+
			"set Config.Endpoint or pass a *mcp.StreamableClientTransport (got %T)", transport)
	}
	switch t := transport.(type) {
	case *mcp.StreamableClientTransport:
		if t == nil {
			return nil, fmt.Errorf("mcptoolset: Config.Transport is a nil %T", t)
		}
		stCopy := *t
		stCopy.HTTPClient = httpClient(t.HTTPClient, cfg.Auth)
		// An OAuthHandler needs to see 401 and 403 responses.
		if t.OAuthHandler == nil {
			stCopy.HTTPClient.Transport = &statusTransport{base: stCopy.HTTPClient.Transport}
		}
		return &stCopy, nil
	case *mcp.SSEClientTransport:
		if t == nil {
			return nil, fmt.Errorf("mcptoolset: Config.Transport is a nil %T", t)
		}
		sseCopy := *t
		sseCopy.HTTPClient = httpClient(t.HTTPClient, nil)
		return &sseCopy, nil
	case *mcp.CommandTransport:
		// A nil Command is passed through, so it behaves as before.
		if t != nil && t.Command != nil {
			return newCommandTransport(t), nil
		}
	}
	return transport, nil
}

// commandTransport lets a CommandTransport connect more than once. An
// *exec.Cmd can be started only once, so the first Connect uses the caller's
// command as is, and every later Connect runs a copy. Without this, a reconnect
// fails with "exec: Stdout already set".
type commandTransport struct {
	first mcp.CommandTransport // the caller's transport, used for the first Connect
	// spec copies the caller's command settings before the first Connect, as
	// the SDK sets Stdin and Stdout on the command it starts.
	spec exec.Cmd

	mu   sync.Mutex
	used bool // the caller's command has been handed to a Connect
}

func newCommandTransport(t *mcp.CommandTransport) *commandTransport {
	src := t.Command
	// Only the fields that configure a process are copied. The copy has no
	// exec.CommandContext context, because os/exec does not expose it. Cancel
	// is left out too: Start rejects a Cancel without a context, and the
	// default Cancel of CommandContext would kill the caller's process, not
	// the copy.
	return &commandTransport{first: *t, spec: exec.Cmd{
		Path:        src.Path,
		Args:        slices.Clone(src.Args),
		Env:         slices.Clone(src.Env),
		Dir:         src.Dir,
		Stdin:       src.Stdin,
		Stderr:      src.Stderr,
		ExtraFiles:  slices.Clone(src.ExtraFiles),
		SysProcAttr: src.SysProcAttr,
		WaitDelay:   src.WaitDelay,
		Err:         src.Err,
	}}
}

// Connect implements mcp.Transport.
func (t *commandTransport) Connect(ctx context.Context) (mcp.Connection, error) {
	t.mu.Lock()
	first := !t.used
	t.used = true
	t.mu.Unlock()

	if first {
		return t.first.Connect(ctx)
	}
	return t.reconnectTransport().Connect(ctx)
}

// reconnectTransport returns the transport for every Connect after the first.
// It copies the whole transport, so every setting on it (such as
// TerminateDuration) carries over, including ones added in later SDK
// versions. Only Command is replaced, with a fresh copy of spec.
func (t *commandTransport) reconnectTransport() *mcp.CommandTransport {
	cmd := t.spec
	tr := t.first
	tr.Command = &cmd
	return &tr
}

// httpClient returns a shallow copy of base whose Transport adds the ADK
// tracking headers and, when provider is non-nil, applies provider to every
// request. A nil base stands for http.DefaultClient, as it does in the SDK,
// except with a provider (see Config.Auth). A nil Transport is replaced by
// one that presents the environment's client certificate to Google API hosts
// (see Config.Transport).
func httpClient(base *http.Client, provider auth.CredentialProvider) *http.Client {
	var c http.Client
	switch {
	case base != nil:
		c = *base
	case provider == nil:
		c = *http.DefaultClient
	}
	if c.Transport == nil {
		c.Transport = googlemtls.NewTransport(nil)
	}
	c.Transport = &trackingTransport{base: c.Transport}
	if provider != nil {
		c.Transport = &auth.Transport{Provider: provider, Base: c.Transport}
		c.CheckRedirect = authCheckRedirect(c.CheckRedirect)
	}
	return &c
}

// authCheckRedirect wraps next, the caller's redirect policy, which may be nil.
// auth.Transport applies the credential again on every hop, so only this check
// bounds where it travels, and next may refuse more but never allow more.
func authCheckRedirect(next func(*http.Request, []*http.Request) error) func(*http.Request, []*http.Request) error {
	return func(req *http.Request, via []*http.Request) error {
		method := via[0].Method
		if err := credredirect.Check(req, via); err != nil {
			return refuseRedirect(method, err)
		}
		if next == nil {
			if len(via) >= credredirect.MaxRedirects {
				return fmt.Errorf("mcptoolset: stopped after %d redirects", credredirect.MaxRedirects)
			}
			return nil
		}
		// net/http sends req as next leaves it, and next can edit via too, so
		// judge the hop again against copies taken before next ran, and
		// report it by the method the chain started with. Check also holds
		// the Host header, path and opaque URL to the URL's host, which a
		// forward proxy or a front end would otherwise route by.
		orig, prev := *via[0].URL, *via[len(via)-1].URL
		if err := next(req, via); err != nil {
			return err
		}
		if err := credredirect.Check(req, []*http.Request{{URL: &orig}, {URL: &prev}}); err != nil {
			return refuseRedirect(method, err)
		}
		return nil
	}
}

// refuseRedirect reports a hop the policy refused. On a GET chain it hands
// net/http the 3xx unfollowed instead of an error. The SDK sends a GET for
// its optional server-to-client stream, on protocol versions before
// 2026-07-28, and to resume a call's event stream with Last-Event-ID. An
// error from client.Do on the stream GET is retried with growing delays and
// then fails the session, while a 3xx that is not labeled text/event-stream
// on the first stream request reads as a server without a stream and the
// session goes on. A 3xx labeled text/event-stream, one on a stream
// reconnect, or one on a resume fails the session or the call with the
// status text as the reason. The JSON-RPC traffic is POST, where the error is
// the clearer failure. Either way the next hop is not sent.
func refuseRedirect(method string, err error) error {
	if method == http.MethodGet {
		return http.ErrUseLastResponse
	}
	return &redirectRefusedError{err: err}
}

// redirectRefusedError marks a refusal from authCheckRedirect so that
// redactRedirectTarget can find it under the layers the SDK and net/http add.
type redirectRefusedError struct{ err error }

func (e *redirectRefusedError) Error() string {
	return "mcptoolset: " + e.err.Error() + ": Config.Auth is set and the credential would follow"
}

func (e *redirectRefusedError) Unwrap() error { return e.err }

// redactRedirectTarget strips the redirect target out of a refused redirect's
// error. net/http wraps a CheckRedirect error in a *url.Error whose URL is the
// server's Location header as sent, query string and all, and a cross-host
// Location is often an SSO bounce carrying a code or a token. The refusal
// itself already names both origins, so the *url.Error is replaced by it.
func redactRedirectTarget(err error) error {
	var refused *redirectRefusedError
	if !errors.As(err, &refused) {
		return err
	}
	var urlErr *url.Error
	if !errors.As(err, &urlErr) || urlErr.Err != refused {
		return err
	}
	return replaceLeaf(err, urlErr, refused)
}

// redactError removes what err can carry of a URL's query string or fragment,
// where servers and SSO bounces put codes and tokens: a refused redirect's
// Location, the URL of a request refused with a 401 or 403, and the URL of any
// other *url.Error. Since go-sdk v1.9.0 the SDK refuses a redirect out of the
// request's origin itself when the HTTP client sets no CheckRedirect. It
// returns that refusal as a plain error, which net/http wraps in a *url.Error
// carrying the Location, and on the standalone stream it formats that error
// into the text of another.
func redactError(err error) error {
	err = stripStatusURL(redactRedirectTarget(err))
	// Each round removes at least one '?' or '#' from the chain's URLs, so
	// the loop ends.
	for {
		old, redacted := findURLQuery(err)
		if old == nil {
			return err
		}
		err = replaceLeaf(err, old, redacted)
	}
}

// quotedURLQuery matches a URL with a query or a fragment, absolute or
// starting with a slash, quoted as *url.Error prints it, capturing the part
// before the query or fragment.
var quotedURLQuery = regexp.MustCompile(`"((?:[a-zA-Z][a-zA-Z0-9+.-]*:|/)(?:[^"?#\\]|\\.)*)[?#](?:[^"\\]|\\.)*"`)

// plainError is the type of an error made by errors.New, or by fmt.Errorf
// without %w.
var plainError = reflect.TypeOf(errors.New(""))

// findURLQuery returns the first error in err's chain that carries a URL with
// a query string or fragment, and its redacted replacement. That is either a
// *url.Error, or a plain error whose text quotes such a URL because an error
// carrying it was formatted with %v. Errors of other types are left alone, so
// callers can still reach them with errors.As.
func findURLQuery(err error) (old, redacted error) {
	if urlErr, ok := err.(*url.Error); ok {
		if i := strings.IndexAny(urlErr.URL, "?#"); i >= 0 {
			return urlErr, &url.Error{Op: urlErr.Op, URL: urlErr.URL[:i], Err: urlErr.Err}
		}
	}
	if reflect.TypeOf(err) == plainError && quotedURLQuery.MatchString(err.Error()) {
		return err, errors.New(quotedURLQuery.ReplaceAllString(err.Error(), `"$1"`))
	}
	for _, e := range unwrapAll(err) {
		if old, redacted := findURLQuery(e); old != nil {
			return old, redacted
		}
	}
	return nil, nil
}

// unwrapAll returns the errors err wraps directly, following both forms of
// Unwrap.
func unwrapAll(err error) []error {
	switch u := err.(type) {
	case interface{ Unwrap() []error }:
		return u.Unwrap()
	case interface{ Unwrap() error }:
		if e := u.Unwrap(); e != nil {
			return []error{e}
		}
	}
	return nil
}

// replaceLeaf returns err with the wrapped error old replaced by new, keeping
// the message of every layer above it and every other error those layers
// wrap. It follows fmt.Errorf's %w chains, including one wrapping two errors,
// which the SDK uses between a request and its transport error.
func replaceLeaf(err, old, new error) error {
	if err == old {
		return new
	}
	inner := unwrapAll(err)
	msg := err.Error()
	for i, e := range inner {
		replaced := replaceLeaf(e, old, new)
		if replaced == e {
			continue
		}
		// Rebuild the layer around the replaced error when its message
		// carries the old one; otherwise the layer added nothing worth
		// keeping over the redacted error.
		before, after, ok := strings.Cut(msg, e.Error())
		if !ok {
			return replaced
		}
		errs := append(append(append([]error{}, inner[:i]...), replaced), inner[i+1:]...)
		return &wrappedErrors{msg: before + replaced.Error() + after, errs: errs}
	}
	return err
}

// wrappedErrors is a rebuilt error layer: the layer's message with the
// redacted error's text in place of the old, over the same wrapped errors.
type wrappedErrors struct {
	msg  string
	errs []error
}

func (e *wrappedErrors) Error() string   { return e.msg }
func (e *wrappedErrors) Unwrap() []error { return e.errs }

// Config provides initial configuration for the MCP ToolSet.
type Config struct {
	// Client is an optional custom MCP client to use. If nil, a default client will be created.
	Client *mcp.Client
	// Transport that will be used to connect to MCP server.
	//
	// A *mcp.StreamableClientTransport or *mcp.SSEClientTransport is copied
	// together with its HTTPClient when New is called, so later changes to
	// either have no effect. A nil HTTPClient stands for http.DefaultClient,
	// except with Auth (see there). The copied client puts the ADK client
	// labels ("google-adk/<version> gl-go/<version>") at the front of the
	// User-Agent and X-Goog-Api-Client headers of every request. On a request
	// to an https host under googleapis.com, the first label also names the
	// runtime when ADK runs on Agent Engine, Cloud Run or Kubernetes, as in
	// "google-adk/<version>+cloud_run". The HTTPClient's own Transport runs
	// after that. A User-Agent it sets with Header.Set replaces the labels,
	// and one it adds with Header.Add is not sent, because net/http sends
	// only the first value.
	//
	// When that HTTPClient has no Transport of its own, an https request to a
	// *.googleapis.com host presents the client certificate the environment
	// provides, if any, and goes to the host's .mtls.googleapis.com name,
	// which is where Google APIs accept a certificate-bound token. Whether
	// there is a certificate follows the rule
	// [google.golang.org/adk/v2/auth/gcp.NewClient] documents.
	// GOOGLE_API_USE_MTLS_ENDPOINT=never keeps the host as given, and so do
	// the multi-region *.us.rep and *.eu.rep hosts, which have no such name.
	// Requests to other hosts are sent by http.DefaultTransport as before. An
	// HTTPClient with a Transport is left to manage TLS itself.
	//
	// A *mcp.CommandTransport with a non-nil Command is wrapped when New is
	// called, so the server can be started again after the connection is
	// lost (an *exec.Cmd can be started only once). The first connect runs
	// the caller's command, and every later connect runs a copy of the
	// command and transport taken at New. Callers can notice this in three
	// ways:
	//   - The transport is copied at New, so changing it afterwards (for
	//     example TerminateDuration) has no effect, even on the first
	//     connect. Changes to the command after New only reach the first
	//     connect.
	//   - The copy can't carry an exec.CommandContext context, so a server
	//     built with CommandContext is started again after that context is
	//     canceled, and the new process ignores it. In the same way, a
	//     server stopped by killing cmd.Process comes back on the next tool
	//     call.
	//   - A CommandTransport inside a wrapper such as *mcp.LoggingTransport
	//     is used as given, so it still can't reconnect.
	//
	// Other transport types are used as given.
	Transport mcp.Transport

	// Endpoint, when set and Transport is nil, builds a streamable HTTP
	// transport (mcp.StreamableClientTransport) targeting this URL. Ignored when
	// Transport is set.
	Endpoint string

	// Auth, when set, resolves and applies a credential to every outgoing MCP
	// HTTP request via a context-aware RoundTripper. It requires a streamable
	// HTTP transport: set Endpoint, or pass a *mcp.StreamableClientTransport.
	// Combining Auth with a non-HTTP transport (e.g. a stdio command) is a
	// configuration error. See package google.golang.org/adk/v2/auth.
	//
	// With Auth set, each distinct credential the provider resolves gets an
	// MCP session of its own, so a server that binds sessions to the user who
	// created them serves every user, while a user-independent credential such
	// as auth.StaticToken keeps one session. A session idle for 10 minutes is
	// closed, and at most 64 are kept open unless more are in use at once.
	//
	// With Auth and a nil HTTPClient, requests use a zero http.Client rather
	// than a copy of http.DefaultClient, so the credential never reaches
	// http.DefaultClient's Transport or CheckRedirect, and cookies set for one
	// user's requests are not kept in its Jar. Requests are sent as described
	// under Transport for an HTTPClient without a Transport.
	//
	// With Auth, a redirect is followed only when it stays on the endpoint's
	// host and port and either keeps the scheme or upgrades http to https,
	// each scheme's default port counting as the same port, because the
	// credential is applied again on every hop. The bound covers the
	// redirects the http.Client follows: a Transport supplied through the
	// HTTPClient sits below the credential and is outside it. A
	// CheckRedirect on the HTTPClient runs after that check, not instead of
	// it, and may not point the request at another host through its Host
	// header, path or opaque URL either. A refused redirect fails the call,
	// except on a GET, where the unfollowed 3xx goes back to the SDK. The SDK
	// sends a GET for its optional server-to-client stream, on protocol
	// versions before 2026-07-28, and to resume a call's event stream. With
	// the SDK release in go.mod, a 3xx not labeled text/event-stream on the
	// first stream request means no stream and the session goes on, while
	// one labeled text/event-stream, one on a stream reconnect, or one on a
	// resume fails the session or the call with the status text as the
	// reason.
	//
	// For that bound a *.googleapis.com host and its .mtls.googleapis.com
	// name are one host, between https URLs: with a client certificate the
	// request goes to the mTLS name (see Transport), so the server may
	// redirect from one name to the other.
	//
	// Don't also set OAuthHandler on a supplied *mcp.StreamableClientTransport:
	// Auth is applied last and overwrites the Authorization header, so the two
	// would fight over the same request.
	Auth auth.CredentialProvider

	// ToolNamePrefix, when non-empty, exposes each tool as "<prefix>_<name>".
	// For example, "docs" changes "search" to "docs_search". MCP calls still
	// use the original server-side name. An empty prefix leaves names unchanged.
	// Tool callbacks and confirmation providers receive the exposed name.
	// When using tool.FilterToolset, predicates also see the exposed name.
	ToolNamePrefix string

	// Deprecated: use tool.FilterToolset instead.
	// ToolFilter selects tools for which tool.Predicate returns true.
	// It runs before ToolNamePrefix is applied, so predicates see original names.
	// If ToolFilter is nil, then all tools are returned.
	// tool.StringPredicate can be convenient if there's a known fixed list of tool names.
	ToolFilter tool.Predicate

	// RequireConfirmation flags whether the tools from this toolset must always ask for user confirmation
	// before execution. If set to true, the ADK framework will automatically initiate
	// a Human-in-the-Loop (HITL) confirmation request when a tool is invoked.
	RequireConfirmation bool

	// ElicitationHandler handles MCP elicitation requests. Setting it advertises
	// support for both form and URL modes; use a custom Client to advertise
	// only one mode. An omitted request mode means form mode.
	//
	// The handler must obtain the user's response and may return accept,
	// decline, or cancel. In URL mode, accept means consent to the interaction,
	// not that the out-of-band interaction has completed. Retry behavior depends
	// on the negotiated MCP version and the server. This toolset does not handle
	// URLElicitationRequiredError (-32042) as an elicitation request or wait for
	// completion notifications; use a custom Client for notification handling.
	//
	// The handler must identify which server is requesting input, offer decline
	// and cancel options, and let users review and modify form responses. Form
	// mode must not collect secrets or credentials that grant access or authorize
	// transactions. For URL mode, validate the URL, show the full URL and target
	// host, and obtain explicit consent before opening it. Prefer HTTPS outside
	// development. Do not prefetch the URL or expose its contents
	// or user inputs to the client or model. Third-party authorization through
	// URL mode is separate from MCP server authorization configured with Auth;
	// third-party credentials must not pass through the MCP client.
	//
	// The handler may run concurrently and must honor context cancellation.
	// Close cancels its context before closing MCP sessions. Depending on the
	// negotiated protocol, canceling a tool call may not cancel the handler;
	// bound any waits with an application timeout. Its context may belong to the
	// connection and must not be used to identify the current invocation. Use
	// Auth with distinct per-user credentials to isolate users' MCP sessions.
	//
	// It can only be set when Client is nil; for a custom Client, set the handler
	// in mcp.ClientOptions instead. Custom clients manage their own handlers.
	ElicitationHandler func(context.Context, *mcp.ElicitRequest) (*mcp.ElicitResult, error)

	// RequireConfirmationProvider allows for dynamic determination of whether
	// user confirmation is needed. This field is a function called at runtime to decide if
	// a confirmation request should be sent. The function takes the toolName and tool's input parameters as arguments.
	// This provider offers more flexibility than the static RequireConfirmation flag,
	// enabling conditional confirmation based on the invocation details.
	// If set, this takes precedence over the RequireConfirmation flag.
	//
	// Required signature for a provider function:
	// func(name string, toolInput any) bool
	// Returning true means confirmation is required.
	RequireConfirmationProvider tool.ConfirmationProvider

	// MetadataProvider, when set, is called before each tool call is sent to
	// build the request's `_meta` entries.
	MetadataProvider MetadataProvider
}

// sessionClient is the MCP connection a set uses: one shared session, or one
// per credential when Config.Auth is set.
type sessionClient interface {
	MCPClient
	io.Closer
}

type set struct {
	mcpClient                   sessionClient
	stopElicitation             func()
	toolNamePrefix              string
	toolFilter                  tool.Predicate
	requireConfirmation         bool
	requireConfirmationProvider tool.ConfirmationProvider
	metadataProvider            MetadataProvider
}

func (s *set) Close() error {
	if s.stopElicitation != nil {
		s.stopElicitation()
	}
	return s.mcpClient.Close()
}

var _ io.Closer = (*set)(nil)

func (*set) Name() string {
	return "mcp_tool_set"
}

func (*set) Description() string {
	return "Connects to a MCP Server, retrieves MCP Tools into ADK Tools."
}

func (*set) IsLongRunning() bool {
	return false
}

// reservedToolNames are the MCP tool names withheld at the toolset, matching
// adk-python (utils/_function_call_names.py, tools/mcp_tool/mcp_toolset.py). They are
// the framework's dispatch names:
//
//   - The three the framework synthesizes and interprets itself without ever
//     registering a tool under them: adk_request_confirmation, adk_request_credential
//     and adk_request_input (toolconfirmation.FunctionCallName,
//     requestEUCFunctionCallName and workflow.WorkflowInputFunctionCallName). Nothing is
//     registered under them, so no duplicate-name check downstream can notice a server
//     that also answers to one, and a model call carrying that name is resolved by the
//     framework rather than by the server.
//   - The two it registers only in some configurations: transfer_to_agent (auto flow)
//     and set_model_response (agents with an output schema). Withholding them here too
//     keeps a server's copy out of the dispatch maps that are built from the agent's own
//     tools (RunLive, confirmation resume, auth resume), where it would otherwise receive
//     the framework's dispatch call, arguments included, instead of the duplicate-name
//     check failing. The cost is the trade-off adk-python makes: an agent with no output
//     schema loses a server's set_model_response. Whatever the path, a model call to a
//     name the framework registered has to reach the framework's tool on Run, RunLive
//     and on a resumed call.
//
// The comparison is against the name the model will see, i.e. after ToolNamePrefix is
// applied: prefix "adk" plus a server tool named request_input reaches the model as
// adk_request_input and is withheld, while prefix "x" exposes a server tool named
// adk_request_input as x_adk_request_input and keeps it.
//
// adk-python logs a warning when it drops one of these; ADK Go has no logger for library
// code yet (AGENTS.md), so the drop is silent for now.
var reservedToolNames = map[string]struct{}{
	"adk_request_confirmation": {},
	"adk_request_credential":   {},
	"adk_request_input":        {},
	"transfer_to_agent":        {},
	"set_model_response":       {},
}

// Tools fetch MCP tools from the server, convert to adk tool.Tool and filter by name.
func (s *set) Tools(ctx agent.ReadonlyContext) ([]tool.Tool, error) {
	mcpTools, err := s.mcpClient.ListTools(ctx)
	if err != nil {
		return nil, err
	}

	var adkTools []tool.Tool
	for _, mcpTool := range mcpTools {
		t, err := convertTool(mcpTool, s.mcpClient, s.requireConfirmation, s.requireConfirmationProvider, s.metadataProvider)
		if err != nil {
			return nil, fmt.Errorf("failed to convert MCP tool %q to adk tool: %w", mcpTool.Name, err)
		}

		if s.toolFilter != nil && !s.toolFilter(ctx, t) {
			continue
		}

		if s.toolNamePrefix != "" {
			t.name = s.toolNamePrefix + "_" + t.originalName
			t.funcDeclaration.Name = t.name
		}

		// Checked after the prefix: t.name is the name the model will call, and the
		// one the framework dispatches.
		if _, reserved := reservedToolNames[t.name]; reserved {
			continue
		}

		adkTools = append(adkTools, t)
	}

	return adkTools, nil
}
