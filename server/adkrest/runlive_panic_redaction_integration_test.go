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
	"errors"
	"iter"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adkrest"
	"google.golang.org/adk/v2/session"
)

const (
	livePanicApp = "live_plugin_panic_app"
	// Short enough to survive the 123-byte close-reason cap, so a leak would
	// actually reach the client rather than being truncated away. Carries no
	// substring of the redacted message.
	livePanicValue = "boom-from-the-live-callback"
)

// A plugin panic becomes the run's error on the live path too, and /run_live
// writes that error's text into the WebSocket close reason. There are two such
// close paths and they fail at different points in the run, so each needs its
// own case:
//
//   - setup, the sendClose in RunLiveHandler that reports what RunLive returned
//     before any event streamed;
//   - the streaming loop, which writes its own close frame for an error the
//     event iterator yielded partway through.
//
// Redaction happens once, where callPlugin assigns PanicError.Redacted, so
// both are guarded by the same line — and that is the point: this pins the two
// places the redacted text is actually handed to a client, where a future
// change could re-render the error without going back through callPlugin.
//
// The close reason is capped at maxCloseReason bytes, which is why
// livePanicValue is short: a leak has to be able to fit, or the cap would hide
// it and the test would pass for the wrong reason.
func TestRunLivePluginPanicIsRedactedToClients(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name string
		// callback is both the plugin callback to panic in and the text the
		// close reason has to name.
		callback string
		cfg      func(*plugin.Config)
		// yieldsEvent says whether the agent has to produce an event for the
		// callback to run at all.
		yieldsEvent bool
	}{
		{
			name:     "setup close reports a BeforeRunCallback panic",
			callback: "BeforeRunCallback",
			cfg: func(c *plugin.Config) {
				c.BeforeRunCallback = func(agent.InvocationContext) (*genai.Content, error) {
					panic(livePanicValue)
				}
			},
		},
		{
			name:     "streaming close reports an OnEventCallback panic",
			callback: "OnEventCallback",
			cfg: func(c *plugin.Config) {
				c.OnEventCallback = func(agent.InvocationContext, *session.Event) (*session.Event, error) {
					panic(livePanicValue)
				}
			},
			yieldsEvent: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			cfg := plugin.Config{Name: "panicker"}
			tc.cfg(&cfg)
			p, err := plugin.New(cfg)
			if err != nil {
				t.Fatalf("plugin.New() error = %v", err)
			}

			conn := dialHeldRunLive(t, serveLivePanicRunLive(t, p, tc.yieldsEvent))
			_ = conn.SetReadDeadline(time.Now().Add(10 * time.Second))

			_, _, err = conn.ReadMessage()
			var closeErr *websocket.CloseError
			if !errors.As(err, &closeErr) {
				t.Fatalf("ReadMessage() error = %v, want a WebSocket close frame", err)
			}
			reason := closeErr.Text

			// Without this, a close frame that carried the same text under a
			// different code would pass.
			if closeErr.Code != websocket.CloseInternalServerErr {
				t.Errorf("close code = %d, want %d (CloseInternalServerErr)",
					closeErr.Code, websocket.CloseInternalServerErr)
			}

			// The client has to be told which plugin failed and where, or
			// redaction would be indistinguishable from swallowing the panic.
			for _, want := range []string{"panicker", tc.callback} {
				if !strings.Contains(reason, want) {
					t.Errorf("close reason does not mention %q; got %d bytes, close code %d",
						want, len(reason), closeErr.Code)
				}
			}
			// Neither the panic value nor the stack. The message reports the
			// sentinel and the length and never the reason itself: in the case
			// this test exists to catch, the reason is the leak.
			for _, leaked := range []string{livePanicValue, "goroutine "} {
				if strings.Contains(reason, leaked) {
					t.Errorf("close reason carries %q, want it redacted; got %d bytes, close code %d",
						leaked, len(reason), closeErr.Code)
				}
			}
		})
	}
}

// serveLivePanicRunLive starts a server whose live agent runs through p, and
// returns its /run_live URL. The agent is live-capable because RunLive refuses
// a plain agent before it reaches any plugin callback — a non-live agent would
// close with "does not support Live Run" and pass the absence checks without
// ever running the panicking callback.
func serveLivePanicRunLive(t *testing.T, p *plugin.Plugin, yieldsEvent bool) string {
	t.Helper()

	root, err := agent.New(agent.Config{Name: livePanicApp, Description: "root agent"})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}

	sessions := session.InMemoryService()
	if _, err := sessions.Create(t.Context(), &session.CreateRequest{
		AppName:   livePanicApp,
		UserID:    "u1",
		SessionID: "s1",
	}); err != nil {
		t.Fatalf("Create() error = %v", err)
	}

	srv, err := adkrest.NewServer(adkrest.ServerConfig{
		SessionService:  sessions,
		MemoryService:   memory.InMemoryService(),
		ArtifactService: artifact.InMemoryService(),
		AgentLoader:     agent.NewSingleLoader(&panicLiveAgent{Agent: root, yieldsEvent: yieldsEvent}),
		PluginConfig:    runner.PluginConfig{Plugins: []*plugin.Plugin{p}},
		BindHost:        "127.0.0.1",
	})
	if err != nil {
		t.Fatalf("adkrest.NewServer() error = %v", err)
	}
	ts := httptest.NewServer(srv)
	t.Cleanup(ts.Close)

	return "ws" + strings.TrimPrefix(ts.URL, "http") +
		"/run_live?appName=" + livePanicApp + "&userId=u1&sessionId=s1"
}

// panicLiveAgent is live-capable so RunLive gets as far as the plugin
// callbacks. With yieldsEvent it produces one event, which is what makes
// OnEventCallback run; without it the stream holds until the session closes,
// as heldLiveAgent does, since the BeforeRunCallback case fails before any
// event would be read.
type panicLiveAgent struct {
	agent.Agent
	yieldsEvent bool
}

func (a *panicLiveAgent) RunLive(ictx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error) {
	s := &closableLiveSession{closed: make(chan struct{})}
	return s, func(yield func(*session.Event, error) bool) {
		if a.yieldsEvent {
			ev := session.NewEvent(ictx, ictx.InvocationID())
			ev.LLMResponse.Content = genai.NewContentFromText("the agent answered", genai.RoleModel)
			if !yield(ev, nil) {
				return
			}
		}
		<-s.closed
	}, nil
}
