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

package contextfilter_test

import (
	"errors"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/loopagent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/exp/contextfilter"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/loadartifactstool"
)

func user(text string) *genai.Content {
	return genai.NewContentFromText(text, genai.RoleUser)
}

func modelText(text string) *genai.Content {
	return genai.NewContentFromText(text, genai.RoleModel)
}

func call(name, id string) *genai.Content {
	return &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
		{FunctionCall: &genai.FunctionCall{Name: name, ID: id, Args: map[string]any{}}},
	}}
}

func response(name, id string) *genai.Content {
	return &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{
		{FunctionResponse: &genai.FunctionResponse{Name: name, ID: id, Response: map[string]any{"result": "ok"}}},
	}}
}

func file(displayName string) *genai.Content {
	return genai.NewContentFromParts([]*genai.Part{
		{InlineData: &genai.Blob{Data: []byte("file"), MIMEType: "image/png", DisplayName: displayName}},
	}, genai.RoleUser)
}

// callbackContext is the context of an invocation that message started.
type callbackContext struct {
	agent.ContextMock
	message *genai.Content
}

func (c *callbackContext) UserContent() *genai.Content { return c.message }

// run applies the plugin built from cfg to contents, in an invocation that
// message started, and returns what the model would be sent.
func run(t *testing.T, cfg contextfilter.Config, message *genai.Content, contents []*genai.Content) []*genai.Content {
	t.Helper()
	p, err := contextfilter.New(cfg)
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	req := &model.LLMRequest{Contents: contents}
	resp, err := p.BeforeModelCallback()(&callbackContext{message: message}, req)
	if resp != nil || err != nil {
		t.Fatalf("BeforeModelCallback() = (%v, %v), want (nil, nil)", resp, err)
	}
	return req.Contents
}

func TestNewRejectsRemoveAmountBelowOne(t *testing.T) {
	for _, n := range []int{0, -1} {
		_, err := contextfilter.New(contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: n})
		if err == nil || err.Error() != "remove_amount must be at least 1" {
			t.Errorf("New(RemoveAmount: %d) error = %v, want %q", n, err, "remove_amount must be at least 1")
		}
	}
}

func TestName(t *testing.T) {
	p, err := contextfilter.New(contextfilter.Config{RemoveAmount: 1})
	if err != nil {
		t.Fatal(err)
	}
	if got := p.Name(); got != contextfilter.DefaultName {
		t.Errorf("Name() = %q, want %q", got, contextfilter.DefaultName)
	}
	p, err = contextfilter.New(contextfilter.Config{RemoveAmount: 1, Name: "custom"})
	if err != nil {
		t.Fatal(err)
	}
	if got := p.Name(); got != "custom" {
		t.Errorf("Name() = %q, want %q", got, "custom")
	}
}

func TestFilter(t *testing.T) {
	dropModel := func(cs []*genai.Content) ([]*genai.Content, error) {
		var out []*genai.Content
		for _, c := range cs {
			if c.Role != genai.RoleModel {
				out = append(out, c)
			}
		}
		return out, nil
	}
	tests := []struct {
		name     string
		cfg      contextfilter.Config
		message  *genai.Content
		contents []*genai.Content
		want     []*genai.Content
	}{
		{
			name:     "no options keeps everything",
			cfg:      contextfilter.Config{RemoveAmount: 1},
			contents: []*genai.Content{user("u1"), modelText("m1")},
			want:     []*genai.Content{user("u1"), modelText("m1")},
		},
		{
			name:     "keeps last invocation",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2"), modelText("m2")},
			want:     []*genai.Content{user("u2"), modelText("m2")},
		},
		{
			name:     "consecutive user contents are one invocation",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2a"), user("u2b"), modelText("m2")},
			want:     []*genai.Content{user("u2a"), user("u2b"), modelText("m2")},
		},
		{
			name:     "non-positive keep does not truncate",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 0, RemoveAmount: 1},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2")},
			want:     []*genai.Content{user("u1"), modelText("m1"), user("u2")},
		},
		{
			name:     "fewer invocations than kept",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 3, RemoveAmount: 1},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2")},
			want:     []*genai.Content{user("u1"), modelText("m1"), user("u2")},
		},
		{
			name:     "below remove threshold is not truncated",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 2, RemoveAmount: 2},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2"), modelText("m2"), user("u3")},
			want:     []*genai.Content{user("u1"), modelText("m1"), user("u2"), modelText("m2"), user("u3")},
		},
		{
			name: "at remove threshold is truncated",
			cfg:  contextfilter.Config{NumInvocationsToKeep: 2, RemoveAmount: 2},
			contents: []*genai.Content{
				user("u1"), modelText("m1"), user("u2"), modelText("m2"), user("u3"), modelText("m3"), user("u4"),
			},
			want: []*genai.Content{user("u3"), modelText("m3"), user("u4")},
		},
		{
			name:     "function response is not an invocation start",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2"), call("t", "c1"), response("t", "c1"), modelText("m2")},
			want:     []*genai.Content{user("u2"), call("t", "c1"), response("t", "c1"), modelText("m2")},
		},
		{
			name: "split moves back to keep a call with its response",
			cfg:  contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			// The response in the kept invocation answers a call made in
			// the dropped one.
			contents: []*genai.Content{user("u1"), call("t", "c1"), user("u2"), response("t", "c1"), modelText("m2")},
			want:     []*genai.Content{call("t", "c1"), user("u2"), response("t", "c1"), modelText("m2")},
		},
		{
			name:     "unmatched response keeps everything",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2"), response("t", "unmatched")},
			want:     []*genai.Content{user("u1"), modelText("m1"), user("u2"), response("t", "unmatched")},
		},
		{
			name:     "calls and responses without IDs are not paired",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			contents: []*genai.Content{user("u1"), call("t", ""), user("u2"), response("t", ""), modelText("m2")},
			want:     []*genai.Content{user("u2"), response("t", ""), modelText("m2")},
		},
		{
			name:     "content added by a tool belongs to the call",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			message:  user("u2"),
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2"), call("t", "c1"), response("t", "c1"), user("file")},
			want:     []*genai.Content{user("u2"), call("t", "c1"), response("t", "c1"), user("file")},
		},
		{
			name:     "content added by a tool is not counted",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 2, RemoveAmount: 1},
			message:  user("u2"),
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2"), call("t", "c1"), response("t", "c1"), user("file1"), user("file2")},
			want:     []*genai.Content{user("u1"), modelText("m1"), user("u2"), call("t", "c1"), response("t", "c1"), user("file1"), user("file2")},
		},
		{
			name: "content added by a tool in a resumed invocation",
			cfg:  contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			// The user sent the result of a long-running call.
			message:  response("t", "c1"),
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2"), call("t", "c1"), response("t", "c1"), user("file")},
			want:     []*genai.Content{user("u2"), call("t", "c1"), response("t", "c1"), user("file")},
		},
		{
			name:     "content added by a tool in a run without a message",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2"), call("t", "c1"), response("t", "c1"), file("")},
			want:     []*genai.Content{user("u2"), call("t", "c1"), response("t", "c1"), file("")},
		},
		{
			name: "message after a function response starts an invocation",
			cfg:  contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			// The tool of the first invocation skipped the summarization.
			message:  user("u2"),
			contents: []*genai.Content{user("u1"), call("t", "c1"), response("t", "c1"), user("u2")},
			want:     []*genai.Content{user("u2")},
		},
		{
			name: "message with a file after a function response starts an invocation",
			cfg:  contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			// For the Gemini API, ADK clears the display name in the request.
			message:  file("photo.png"),
			contents: []*genai.Content{user("u1"), call("t", "c1"), response("t", "c1"), file("")},
			want:     []*genai.Content{file("")},
		},
		{
			name:     "message with content added by a tool starts an invocation",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			message:  user("u2"),
			contents: []*genai.Content{user("u1"), call("t", "c1"), response("t", "c1"), user("u2"), user("state")},
			want:     []*genai.Content{user("u2"), user("state")},
		},
		{
			name:     "earlier message after a function response starts an invocation",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			message:  user("u3"),
			contents: []*genai.Content{user("u1"), call("t", "c1"), response("t", "c1"), user("u2"), modelText("m2")},
			want:     []*genai.Content{user("u2"), modelText("m2")},
		},
		{
			name: "changed message after a model answer starts an invocation",
			cfg:  contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			// Another plugin changed the message in the request.
			message:  user("u2"),
			contents: []*genai.Content{user("u1"), call("t", "c1"), response("t", "c1"), modelText("m1"), user("changed")},
			want:     []*genai.Content{user("changed")},
		},
		{
			name:     "contents without a user message are kept",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			contents: []*genai.Content{modelText("m1"), call("t", "c1"), response("t", "c1")},
			want:     []*genai.Content{modelText("m1"), call("t", "c1"), response("t", "c1")},
		},
		{
			name:     "content with nil parts is tolerated",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			contents: []*genai.Content{{Role: genai.RoleUser}, user("u1"), modelText("m1"), user("u2"), modelText("m2")},
			want:     []*genai.Content{user("u2"), modelText("m2")},
		},
		{
			name:     "custom filter",
			cfg:      contextfilter.Config{RemoveAmount: 1, CustomFilter: dropModel},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2")},
			want:     []*genai.Content{user("u1"), user("u2")},
		},
		{
			name: "custom filter runs after truncation",
			cfg: contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1, CustomFilter: func(cs []*genai.Content) ([]*genai.Content, error) {
				return cs[1:], nil
			}},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2"), modelText("m2")},
			want:     []*genai.Content{modelText("m2")},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := run(t, tt.cfg, tt.message, tt.contents)
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("contents mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// The model answers a question about an artifact that it loaded, so it needs
// both.
func TestLoadedArtifactKeepsQuestion(t *testing.T) {
	ctx := t.Context()
	loadCall := genai.NewContentFromFunctionCall("load_artifacts", map[string]any{"artifact_names": []any{"logo.png"}}, genai.RoleModel)
	llm := &testutil.MockModel{Responses: []*genai.Content{modelText("m1"), loadCall, modelText("m2")}}
	a, err := llmagent.New(llmagent.Config{Name: "agent", Model: llm, Tools: []tool.Tool{loadartifactstool.New()}})
	if err != nil {
		t.Fatal(err)
	}
	p, err := contextfilter.New(contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1})
	if err != nil {
		t.Fatal(err)
	}
	artifacts := artifact.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             a,
		SessionService:    session.InMemoryService(),
		ArtifactService:   artifacts,
		PluginConfig:      runner.PluginConfig{Plugins: []*plugin.Plugin{p}},
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	logo := genai.NewPartFromBytes([]byte("logo"), "image/png")
	if _, err := artifacts.Save(ctx, &artifact.SaveRequest{AppName: "app", UserID: "user", SessionID: "session", FileName: "logo.png", Part: logo}); err != nil {
		t.Fatal(err)
	}
	for _, message := range []string{"u1", "Is the logo blue?"} {
		if _, err := testutil.CollectEvents(r.Run(ctx, "user", "session", user(message), agent.RunConfig{})); err != nil {
			t.Fatal(err)
		}
	}

	contents := llm.Requests[len(llm.Requests)-1].Contents
	if diff := cmp.Diff(user("Is the logo blue?"), contents[0]); diff != "" {
		t.Errorf("first content of the last request mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(logo, contents[len(contents)-1].Parts[1]); diff != "" {
		t.Errorf("last part of the last request mismatch (-want +got):\n%s", diff)
	}
}

// The writer's tool ends each of its turns, so the critic's next reply follows
// a function response.
func TestOtherAgentReplyStartsInvocation(t *testing.T) {
	saveCall := genai.NewContentFromFunctionCall("save", map[string]any{}, genai.RoleModel)
	save, err := functiontool.New(functiontool.Config{Name: "save", Description: "Saves the poem."}, func(ctx agent.Context, _ struct{}) (map[string]any, error) {
		ctx.Actions().SkipSummarization = true
		return nil, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	critic, err := llmagent.New(llmagent.Config{Name: "critic", Model: &testutil.MockModel{Responses: []*genai.Content{modelText("Too long."), modelText("Too short.")}}})
	if err != nil {
		t.Fatal(err)
	}
	writerLLM := &testutil.MockModel{Responses: []*genai.Content{saveCall, saveCall}}
	writer, err := llmagent.New(llmagent.Config{Name: "writer", Model: writerLLM, Tools: []tool.Tool{save}})
	if err != nil {
		t.Fatal(err)
	}
	loop, err := loopagent.New(loopagent.Config{MaxIterations: 2, AgentConfig: agent.Config{Name: "loop", SubAgents: []agent.Agent{critic, writer}}})
	if err != nil {
		t.Fatal(err)
	}
	p, err := contextfilter.New(contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1})
	if err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             loop,
		SessionService:    session.InMemoryService(),
		PluginConfig:      runner.PluginConfig{Plugins: []*plugin.Plugin{p}},
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := testutil.CollectEvents(r.Run(t.Context(), "user", "session", user("Write a poem."), agent.RunConfig{})); err != nil {
		t.Fatal(err)
	}

	want := []*genai.Content{genai.NewContentFromParts([]*genai.Part{{Text: "For context:"}, {Text: "[critic] said: Too short."}}, genai.RoleUser)}
	if diff := cmp.Diff(want, writerLLM.Requests[1].Contents); diff != "" {
		t.Errorf("contents of the last request mismatch (-want +got):\n%s", diff)
	}
}

func TestCustomFilterErrorFailsModelCall(t *testing.T) {
	errFilter := errors.New("filter error")
	p, err := contextfilter.New(contextfilter.Config{
		NumInvocationsToKeep: 1,
		RemoveAmount:         1,
		CustomFilter: func(cs []*genai.Content) ([]*genai.Content, error) {
			// Mutate the input in place to check the request is unaffected.
			cs[0] = nil
			return nil, errFilter
		},
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	contents := []*genai.Content{user("u1"), modelText("m1"), user("u2"), modelText("m2")}
	req := &model.LLMRequest{Contents: contents}
	resp, err := p.BeforeModelCallback()(nil, req)
	if resp != nil {
		t.Errorf("BeforeModelCallback() response = %v, want nil", resp)
	}
	if !errors.Is(err, errFilter) {
		t.Errorf("BeforeModelCallback() error = %v, want %v", err, errFilter)
	}
	want := []*genai.Content{user("u1"), modelText("m1"), user("u2"), modelText("m2")}
	if diff := cmp.Diff(want, req.Contents); diff != "" {
		t.Errorf("contents mismatch (-want +got):\n%s", diff)
	}
}
