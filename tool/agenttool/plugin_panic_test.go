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

package agenttool_test

import (
	"encoding/json"
	"strings"
	"sync/atomic"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
)

// agenttool starts its sub-runner with the parent's plugins, so a plugin
// callback that panics while the sub-agent runs comes back to the parent as
// that tool call's error. What this pins is that the error stays a *PanicError
// across that hop, so ModelErrorText still replaces it with the generic text:
// the model, the session and REST clients all read these events. Redaction of
// the error's own message is pinned in plugininternal, not here.
// Everywhere else a plugin panic stops at the run, so without this the path
// that turns one into a function response is not exercised.
func TestAgentTool_PluginPanicInSubAgentStaysOutOfTheResponse(t *testing.T) {
	t.Parallel()

	const panicValue = "secret-user-data-123"

	sub, err := llmagent.New(llmagent.Config{
		Name:        "sub",
		Description: "Answers on behalf of the parent.",
		Model: &testutil.MockModel{Responses: []*genai.Content{
			genai.NewContentFromText("sub done", genai.RoleModel),
		}},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	m := &testutil.MockModel{Responses: []*genai.Content{
		{Role: "model", Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "sub", Args: map[string]any{"request": "go"}}}}},
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	root, err := llmagent.New(llmagent.Config{Name: "root", Model: m, Tools: []tool.Tool{agenttool.New(sub, nil)}})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}

	// The root agent's own BeforeAgentCallback runs first; the sub-agent's is
	// the next one, and the one that must not take its panic to the model.
	var calls atomic.Int32
	p, err := plugin.New(plugin.Config{
		Name: "panicker",
		BeforeAgentCallback: func(agent.Context) (*genai.Content, error) {
			if calls.Add(1) > 1 {
				panic(panicValue)
			}
			return nil, nil
		},
	})
	if err != nil {
		t.Fatalf("plugin.New() error = %v", err)
	}

	var events []*session.Event
	var responses []map[string]any
	var runErrs []string
	runner := testutil.NewTestAgentRunnerWithPluginManager(t, root, runner.PluginConfig{Plugins: []*plugin.Plugin{p}})
	for ev, err := range runner.Run(t, "s1", "hi") {
		if err != nil {
			runErrs = append(runErrs, err.Error())
			continue
		}
		events = append(events, ev)
		if ev.LLMResponse.Content == nil {
			continue
		}
		for _, part := range ev.LLMResponse.Content.Parts {
			if part.FunctionResponse != nil && part.FunctionResponse.Name == "sub" {
				responses = append(responses, part.FunctionResponse.Response)
			}
		}
	}

	if len(responses) != 1 {
		t.Fatalf("the run produced %d function responses for the sub-agent, want 1", len(responses))
	}
	got, _ := responses[0]["error"].(string)
	if want := "Invoking `sub()` failed with an internal error."; got != want {
		t.Errorf("function response error = %q, want %q", got, want)
	}

	// Serialize the whole event rather than formatting its content, because fmt
	// prints the parts behind a *genai.Content as addresses, which would make
	// this scan pass whatever they hold.
	var scanned strings.Builder
	for _, ev := range events {
		encoded, err := json.Marshal(ev)
		if err != nil {
			t.Fatalf("marshaling an event of the run failed: %v", err)
		}
		scanned.Write(encoded)
	}
	for _, e := range runErrs {
		scanned.WriteString(e)
	}
	text := scanned.String()
	// What the scan must find keeps it honest: a scan that reads none of the
	// part content would pass the leak check below for free.
	if !strings.Contains(text, "Invoking `sub()` failed with an internal error.") {
		t.Fatalf("the scanned events do not contain the function response, so the leak check below reads nothing")
	}
	for _, leaked := range []string{panicValue, "goroutine", "PanicError"} {
		if strings.Contains(text, leaked) {
			t.Errorf("the events of the run leak %q", leaked)
		}
	}
}
