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
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a"
	"google.golang.org/adk/v2/server/fileuri"
	"google.golang.org/adk/v2/session"
)

const compatDenied = `[A2A file reference not loaded: name="", mime="image/png"]`

// converterDenied is the placeholder for a file part the legacy converters
// below returned, told apart from compatDenied by its MIME type.
const converterDenied = `[A2A file reference not loaded: name="", mime="image/jpeg"]`

var denyAll = fileuri.Predicate(func(context.Context, fileuri.Request) bool { return false })

// converterURI is the file URI the legacy converters below return, with MIME
// type image/jpeg, so a test can tell their output from the default
// conversion's.
const converterURI = "gs://converter-out/a.jpg"

var admitConverterURI = fileuri.Predicate(func(_ context.Context, req fileuri.Request) bool {
	return req.URI == converterURI
})

// legacyEventConverter turns every legacy message into an event with a file
// part at converterURI.
func legacyEventConverter(ctx agent.InvocationContext, _ *legacyA2A.MessageSendParams, event legacyA2A.Event, err error) (*session.Event, error) {
	if err != nil || event == nil {
		return nil, err
	}
	if _, ok := event.(*legacyA2A.Message); !ok {
		return nil, nil
	}
	ev := adka2a.NewRemoteAgentEvent(ctx)
	ev.Content = genai.NewContentFromParts([]*genai.Part{{FileData: &genai.FileData{FileURI: converterURI, MIMEType: "image/jpeg"}}}, genai.RoleModel)
	return ev, nil
}

// legacyPartConverter turns every legacy file part with a URI into file data
// at converterURI.
func legacyPartConverter(_ context.Context, _ legacyA2A.Event, part legacyA2A.Part) (*genai.Part, error) {
	if fp, ok := part.(legacyA2A.FilePart); ok {
		if _, ok := fp.File.(legacyA2A.FileURI); ok {
			return &genai.Part{FileData: &genai.FileData{FileURI: converterURI, MIMEType: "image/jpeg"}}, nil
		}
	}
	return adka2a.ToGenAIPart(part)
}

func TestCompat_FileURIPolicy_RemoteAgent(t *testing.T) {
	tests := []struct {
		name          string
		env           string
		policy        *fileuri.Policy
		converter     A2AEventConverter
		partConverter adka2a.A2APartConverter
		want          string // the text or URI the agent's event carries
	}{
		{name: "default denies", want: compatDenied},
		{name: "env var allows all", env: "true", want: "gs://peer-charts/a.png"},
		{name: "a policy in code wins over the env var", env: "true", policy: denyAll, want: compatDenied},
		{name: "a converter without a policy keeps its file parts", converter: legacyEventConverter, want: converterURI},
		{name: "a policy admits a converter's file parts", policy: admitConverterURI, converter: legacyEventConverter, want: converterURI},
		{name: "a policy checks a converter's file parts", env: "true", policy: denyAll, converter: legacyEventConverter, want: converterDenied},
		{name: "a part converter without a policy keeps its file parts", partConverter: legacyPartConverter, want: converterURI},
		{name: "a policy admits a part converter's file parts", policy: admitConverterURI, partConverter: legacyPartConverter, want: converterURI},
		{name: "a policy checks a part converter's file parts", env: "true", policy: denyAll, partConverter: legacyPartConverter, want: converterDenied},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("ADK_A2A_ALLOW_ALL_FILE_URIS", tc.env)
			server := startA2AServer(t, &mockV2Executor{events: []v2a2a.Event{
				v2a2a.NewMessage(v2a2a.MessageRoleAgent, v2a2a.NewFileURLPart("gs://peer-charts/a.png", "image/png")),
			}})
			agnt, err := NewA2A(A2AConfig{Name: "remote-agent", AgentCard: newLegacyCard(server.URL), FileURIPolicy: tc.policy, Converter: tc.converter, A2APartConverter: tc.partConverter})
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
		name      string
		env       string
		policy    *fileuri.Policy
		converter adka2a.A2APartConverter
		want      string // the text or URI the model receives for the file
	}{
		{name: "default denies", want: compatDenied},
		{name: "a policy in code wins over the env var", env: "true", policy: denyAll, want: compatDenied},
		{name: "env var allows all", env: "true", want: "gs://caller-files/a.png"},
		{name: "a policy admits", policy: fileuri.AllowAll(), want: "gs://caller-files/a.png"},
		{name: "a prefix policy admits under its prefix", policy: mustAllowPrefixes(t, "gs://caller-files/"), want: "gs://caller-files/a.png"},
		{name: "a prefix policy denies outside its prefix", env: "true", policy: mustAllowPrefixes(t, "gs://caller-files-2/", "gs://other/"), want: compatDenied},
		{name: "a converter without a policy keeps its file parts", converter: legacyPartConverter, want: converterURI},
		{name: "a policy admits a converter's file parts", policy: admitConverterURI, converter: legacyPartConverter, want: converterURI},
		{name: "a policy checks a converter's file parts", env: "true", policy: denyAll, converter: legacyPartConverter, want: converterDenied},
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
				RunnerConfig:     runner.Config{AppName: "app", Agent: ag, SessionService: session.InMemoryService()},
				FileURIPolicy:    tc.policy,
				A2APartConverter: tc.converter,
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

// compatExecuteFiles runs one caller message holding a file with uri through
// the legacy executor and returns the file URIs in the model's request.
func compatExecuteFiles(t *testing.T, cfg adka2a.ExecutorConfig, uri string) []string {
	t.Helper()
	llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("ok", genai.RoleModel)}}
	ag, err := llmagent.New(llmagent.Config{Name: "agent", Model: llm})
	if err != nil {
		t.Fatal(err)
	}
	cfg.RunnerConfig = runner.Config{AppName: "app", Agent: ag, SessionService: session.InMemoryService()}
	reqCtx := &legacyASrv.RequestContext{
		ContextID: "ctx",
		TaskID:    legacyA2A.NewTaskID(),
		Message:   legacyA2A.NewMessage(legacyA2A.MessageRoleUser, a2av0.FromV1Part(v2a2a.NewFileURLPart(v2a2a.URL(uri), "image/png"))),
	}
	if err := adka2a.NewExecutor(cfg).Execute(t.Context(), reqCtx, &mockQueue{}); err != nil {
		t.Fatalf("Execute() error = %v", err)
	}
	if len(llm.Requests) == 0 {
		t.Fatal("the model was not called")
	}
	var got []string
	for _, c := range llm.Requests[0].Contents {
		for _, p := range c.Parts {
			if p.FileData != nil {
				got = append(got, p.FileData.FileURI)
			}
		}
	}
	return got
}

func TestCompat_ExecutorAgentGetsCallerMessage(t *testing.T) {
	const sent = "gs://caller-files/original.png"
	for name, edit := range map[string]func(*legacyASrv.RequestContext){
		"edited in place": func(reqCtx *legacyASrv.RequestContext) {
			reqCtx.Message.Parts[0] = a2av0.FromV1Part(v2a2a.NewFileURLPart("gs://caller-files/edited.png", "image/png"))
		},
		"replaced": func(reqCtx *legacyASrv.RequestContext) {
			reqCtx.Message = legacyA2A.NewMessage(legacyA2A.MessageRoleUser,
				a2av0.FromV1Part(v2a2a.NewFileURLPart("gs://caller-files/replaced.png", "image/png")))
		},
	} {
		t.Run(name, func(t *testing.T) {
			got := compatExecuteFiles(t, adka2a.ExecutorConfig{
				FileURIPolicy: mustAllowPrefixes(t, "gs://caller-files/"),
				BeforeExecuteCallback: func(ctx context.Context, reqCtx *legacyASrv.RequestContext) (context.Context, error) {
					edit(reqCtx)
					return ctx, nil
				},
			}, sent)
			if diff := cmp.Diff([]string{sent}, got); diff != "" {
				t.Errorf("model request files (-want +got):\n%s", diff)
			}
		})
	}
}

func TestCompat_ExecutorPolicyGetsBeforeExecuteContext(t *testing.T) {
	type tenantKey struct{}
	const uri = "gs://caller-files/a.png"
	got := compatExecuteFiles(t, adka2a.ExecutorConfig{
		FileURIPolicy: fileuri.Predicate(func(ctx context.Context, _ fileuri.Request) bool {
			return ctx.Value(tenantKey{}) == "from callback"
		}),
		BeforeExecuteCallback: func(ctx context.Context, _ *legacyASrv.RequestContext) (context.Context, error) {
			return context.WithValue(ctx, tenantKey{}, "from callback"), nil
		},
	}, uri)
	if diff := cmp.Diff([]string{uri}, got); diff != "" {
		t.Errorf("model request files (-want +got):\n%s", diff)
	}
}

func mustAllowPrefixes(t *testing.T, prefixes ...string) *fileuri.Policy {
	t.Helper()
	policy, err := fileuri.AllowPrefixes(prefixes...)
	if err != nil {
		t.Fatal(err)
	}
	return policy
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
