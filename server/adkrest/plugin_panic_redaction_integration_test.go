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

package adkrest_test

import (
	"bytes"
	"encoding/json"
	"io"
	"iter"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adkrest"
	"google.golang.org/adk/v2/server/authn"
	"google.golang.org/adk/v2/session"
)

const (
	panicApp  = "plugin_panic_app"
	panicUser = "u"
	// Carries no substring of the redacted message, so a match on it is
	// always a leak and never the attribution.
	panicValue = "boom-from-the-callback"
	// What the agent answers if it ever runs, which here it must not.
	agentAnswer = "the agent answered"
)

// A plugin panic becomes the run's error, and /run and /run_sse serialize that
// error's text straight into the response body. This test pins the boundary
// the redaction exists for: whatever a plugin panicked with must not leave the
// process over HTTP.
//
// Redaction here is unconditional, and this pins that: callPlugin returns the
// redacted error whatever the content-capture setting, which is why the test
// is green under every value of it. Capture decides only what
// telemetry.RecordPanic writes to the span, and no span content reaches the
// response writer. The client gets the plugin and the callback, nothing else.
//
// The unit-level guard in runner/plugin_panic_test.go asserts the same of the
// error Run yields. This one is separate because the invariant is only worth
// anything at the edge: a future handler that wrapped or re-rendered the error
// could reintroduce the leak with that test still green.
func TestRESTPluginPanicIsRedactedToClients(t *testing.T) {
	t.Parallel()

	srv := httptest.NewServer(newPanickingPluginServer(t))
	// Not defer: the subtests below are parallel, so they run after this
	// function returns and would find the server already closed.
	t.Cleanup(srv.Close)

	for _, path := range []string{"/run", "/run_sse"} {
		t.Run(strings.TrimPrefix(path, "/"), func(t *testing.T) {
			t.Parallel()

			sid := createPanicSession(t, srv.URL)
			body := postForBody(t, srv.URL+path, map[string]any{
				"appName":    panicApp,
				"userId":     panicUser,
				"sessionId":  sid,
				"newMessage": genai.NewContentFromText("hi", genai.RoleUser),
			})

			// The response has to name the failure, or redaction would be
			// indistinguishable from swallowing it. The plugin name and the
			// callback are the whole of what a client may learn. Matched
			// without the quotes around the name: /run writes the message as
			// text and /run_sse writes it as a JSON string, so the escaping
			// differs.
			for _, want := range []string{"panicker", "BeforeRunCallback"} {
				if !strings.Contains(body, want) {
					t.Errorf("POST %s body does not mention %q; got %d bytes", path, want, len(body))
				}
			}
			// Neither the panic value nor the stack. The message reports the
			// sentinel and the length and never the body itself: in the case
			// this test exists to catch, the body is the leak.
			for _, leaked := range []string{panicValue, "goroutine "} {
				if strings.Contains(body, leaked) {
					t.Errorf("POST %s body carries %q, want it redacted; got %d bytes", path, leaked, len(body))
				}
			}
			// The panic precedes the agent, so its answer cannot appear. This
			// separates a run that failed from one that succeeded and had an
			// error appended to it.
			if strings.Contains(body, agentAnswer) {
				t.Errorf("POST %s body carries the agent's answer, want the run to fail before it; got %d bytes", path, len(body))
			}
		})
	}
}

// newPanickingPluginServer serves an agent whose BeforeRunCallback panics.
// That callback is the one whose panic fails the run outright, so the error
// reaches the client rather than only the span.
func newPanickingPluginServer(t *testing.T) *adkrest.Server {
	t.Helper()

	a, err := agent.New(agent.Config{
		Name: panicApp,
		Run: func(ictx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				ev := session.NewEvent(ictx, ictx.InvocationID())
				ev.LLMResponse.Content = genai.NewContentFromText(agentAnswer, genai.RoleModel)
				yield(ev, nil)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}

	p, err := plugin.New(plugin.Config{
		Name: "panicker",
		BeforeRunCallback: func(agent.InvocationContext) (*genai.Content, error) {
			panic(panicValue)
		},
	})
	if err != nil {
		t.Fatalf("plugin.New() error = %v", err)
	}

	srv, err := adkrest.NewServer(adkrest.ServerConfig{
		SessionService: session.InMemoryService(),
		AgentLoader:    agent.NewSingleLoader(a),
		PluginConfig:   runner.PluginConfig{Plugins: []*plugin.Plugin{p}},
		Authenticator: authn.NewCustom(func(*http.Request) (*authn.Caller, error) {
			return &authn.Caller{UserID: panicUser}, nil
		}),
	})
	if err != nil {
		t.Fatalf("adkrest.NewServer() error = %v", err)
	}
	return srv
}

func createPanicSession(t *testing.T, baseURL string) string {
	t.Helper()
	var resp struct {
		ID string `json:"id"`
	}
	postJSON(t, baseURL+"/apps/"+panicApp+"/users/"+panicUser+"/sessions", map[string]any{}, &resp)
	if resp.ID == "" {
		t.Fatal("create session returned an empty ID")
	}
	return resp.ID
}

// postForBody returns the raw response body whatever the status. A failing run
// is the point here, so the status is not asserted: /run and /run_sse report
// one differently, and either way the body is what reaches the client.
func postForBody(t *testing.T, url string, body any) string {
	t.Helper()
	raw, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal request: %v", err)
	}
	resp, err := http.Post(url, "application/json", bytes.NewReader(raw))
	if err != nil {
		t.Fatalf("POST %s: %v", url, err)
	}
	defer func() { _ = resp.Body.Close() }()
	got, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("reading %s body: %v", url, err)
	}
	return string(got)
}
