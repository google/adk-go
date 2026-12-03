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

package remoteagent

import (
	"context"
	"testing"

	legacyA2A "github.com/a2aproject/a2a-go/a2a"
	legacyASrv "github.com/a2aproject/a2a-go/a2asrv"
	v2a2a "github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2acompat/a2av0"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a"
	"google.golang.org/adk/v2/session"
)

const compatDenied = `[A2A file reference not loaded: name="", mime="image/png"]`

var denyAll = adka2a.FileURIPredicate(func(context.Context, adka2a.FileURIRequest) bool { return false })

func TestCompat_FileURIPolicy_RemoteAgent(t *testing.T) {
	tests := []struct {
		name   string
		env    string
		policy *adka2a.FileURIPolicy
		want   string // the text or URI the agent's event carries
	}{
		{name: "default denies", want: compatDenied},
		{name: "env var allows all", env: "true", want: "gs://peer-charts/a.png"},
		{name: "a policy in code wins over the env var", env: "true", policy: denyAll, want: compatDenied},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("ADK_A2A_ALLOW_ALL_FILE_URIS", tc.env)
			server := startA2AServer(t, &mockV2Executor{events: []v2a2a.Event{
				v2a2a.NewMessage(v2a2a.MessageRoleAgent, v2a2a.NewFileURLPart("gs://peer-charts/a.png", "image/png")),
			}})
			agnt, err := NewA2A(A2AConfig{Name: "remote-agent", AgentCard: newLegacyCard(server.URL), FileURIPolicy: tc.policy})
			if err != nil {
				t.Fatalf("NewA2A() error = %v", err)
			}
			events, err := runAndCollect(newInvocationContext(t, []*session.Event{newUserHello()}), agnt)
			if err != nil {
				t.Fatalf("agent.Run() error = %v", err)
			}
			var got []string
			for _, ev := range events {
				if ev.Content == nil {
					continue
				}
				for _, p := range ev.Content.Parts {
					switch {
					case p.FileData != nil:
						got = append(got, p.FileData.FileURI)
					case p.Text != "":
						got = append(got, p.Text)
					}
				}
			}
			if len(got) != 1 || got[0] != tc.want {
				t.Errorf("agent events carry %q, want [%q]", got, tc.want)
			}
		})
	}
}

func TestCompat_FileURIPolicy_Executor(t *testing.T) {
	tests := []struct {
		name   string
		env    string
		policy *adka2a.FileURIPolicy
		want   string // the text or URI the model receives for the file
	}{
		{name: "default denies", want: compatDenied},
		{name: "a policy in code wins over the env var", env: "true", policy: denyAll, want: compatDenied},
		{name: "a policy admits", policy: adka2a.AllowAllFileURIs(), want: "gs://caller-files/a.png"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("ADK_A2A_ALLOW_ALL_FILE_URIS", tc.env)
			llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("ok", genai.RoleModel)}}
			ag, err := llmagent.New(llmagent.Config{Name: "agent", Model: llm})
			if err != nil {
				t.Fatal(err)
			}
			executor := adka2a.NewExecutor(adka2a.ExecutorConfig{
				RunnerConfig:  runner.Config{AppName: "app", Agent: ag, SessionService: session.InMemoryService()},
				FileURIPolicy: tc.policy,
			})
			reqCtx := &legacyASrv.RequestContext{
				ContextID: "ctx",
				TaskID:    legacyA2A.NewTaskID(),
				Message: legacyA2A.NewMessage(legacyA2A.MessageRoleUser,
					a2av0.FromV1Part(v2a2a.NewFileURLPart("gs://caller-files/a.png", "image/png"))),
			}
			if err := executor.Execute(t.Context(), reqCtx, &mockQueue{}); err != nil {
				t.Fatalf("Execute() error = %v", err)
			}
			if len(llm.Requests) == 0 {
				t.Fatal("the model was not called")
			}
			var got []string
			for _, c := range llm.Requests[0].Contents {
				for _, p := range c.Parts {
					switch {
					case p.FileData != nil:
						got = append(got, p.FileData.FileURI)
					case p.Text != "":
						got = append(got, p.Text)
					}
				}
			}
			if len(got) != 1 || got[0] != tc.want {
				t.Errorf("model request carries %q, want [%q]", got, tc.want)
			}
		})
	}
}

func TestCompat_ToGenAIPart_DeniesFileURIs(t *testing.T) {
	t.Setenv("ADK_A2A_ALLOW_ALL_FILE_URIS", "")
	got, err := adka2a.ToGenAIPart(a2av0.FromV1Part(v2a2a.NewFileURLPart("gs://caller-files/a.png", "image/png")))
	if err != nil {
		t.Fatalf("ToGenAIPart() error = %v", err)
	}
	if got.FileData != nil || got.Text != compatDenied {
		t.Errorf("ToGenAIPart() = %+v, want the placeholder", got)
	}
}
