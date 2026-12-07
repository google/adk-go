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

package adka2a

import (
	"context"
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/fileuriinternal"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/fileuri"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// a2aConversation drives several executor turns in one A2A context, all
// stored in the same session service.
type a2aConversation struct {
	svc       session.Service
	contextID string
}

func newA2AConversation() *a2aConversation {
	return &a2aConversation{svc: session.InMemoryService(), contextID: a2a.NewContextID()}
}

// session returns the executor's session for this context, creating it.
func (c *a2aConversation) session(t *testing.T) session.Session {
	t.Helper()
	req := &session.GetRequest{AppName: "app", UserID: "A2A_USER_" + c.contextID, SessionID: c.contextID}
	if got, err := c.svc.Get(t.Context(), req); err == nil {
		return got.Session
	}
	created, err := c.svc.Create(t.Context(), &session.CreateRequest{AppName: req.AppName, UserID: req.UserID, SessionID: req.SessionID})
	if err != nil {
		t.Fatal(err)
	}
	return created.Session
}

// store appends ev to the conversation's session, as earlier code would have.
func (c *a2aConversation) store(t *testing.T, ev *session.Event) {
	t.Helper()
	if err := c.svc.AppendEvent(t.Context(), c.session(t), ev); err != nil {
		t.Fatal(err)
	}
}

// turn sends one caller message through an executor configured with config,
// and returns the file references in the model's first request: each FileData
// URI, and each placeholder that replaced one.
func (c *a2aConversation) turn(t *testing.T, config ExecutorConfig, parts ...*a2a.Part) []string {
	t.Helper()
	return c.turnContext(t, t.Context(), config, parts...)
}

// turnContext is turn with the request's context ctx.
func (c *a2aConversation) turnContext(t *testing.T, ctx context.Context, config ExecutorConfig, parts ...*a2a.Part) []string {
	t.Helper()
	llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("ok", genai.RoleModel)}}
	ag, err := llmagent.New(llmagent.Config{Name: "agent", Model: llm})
	if err != nil {
		t.Fatal(err)
	}
	config.RunnerConfig = runner.Config{AppName: "app", Agent: ag, SessionService: c.svc}
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: c.contextID}
	msg := a2a.NewMessageForTask(a2a.MessageRoleUser, task, append([]*a2a.Part{a2a.NewTextPart("go on")}, parts...)...)
	reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: msg, StoredTask: task}
	for _, err := range NewExecutor(config).Execute(ctx, reqCtx) {
		if err != nil {
			t.Fatalf("Execute() error = %v", err)
		}
	}
	if len(llm.Requests) == 0 {
		t.Fatal("the model was not called")
	}
	var got []string
	for _, content := range llm.Requests[0].Contents {
		for _, p := range content.Parts {
			switch {
			case p.FileData != nil:
				got = append(got, p.FileData.FileURI)
			case strings.HasPrefix(p.Text, "[A2A file reference"):
				got = append(got, p.Text)
			case p.FunctionResponse != nil:
				for _, frp := range p.FunctionResponse.Parts {
					if frp.FileData != nil {
						got = append(got, "function response: "+frp.FileData.FileURI)
					}
				}
			}
		}
	}
	return got
}

// storedFileURIs returns every FileData URI in the conversation's stored events.
func (c *a2aConversation) storedFileURIs(t *testing.T) []string {
	t.Helper()
	var got []string
	for ev := range c.session(t).Events().All() {
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FileData != nil {
				got = append(got, p.FileData.FileURI)
			}
		}
	}
	return got
}

func storedEvent(author string, meta map[string]any, uri string) *session.Event {
	ev := session.NewEvent(context.Background(), "earlier-invocation")
	ev.Author = author
	ev.CustomMetadata = meta
	ev.Content = genai.NewContentFromParts([]*genai.Part{
		genai.NewPartFromText("earlier reply"),
		{FileData: &genai.FileData{FileURI: uri, MIMEType: "application/pdf"}},
	}, genai.RoleModel)
	return ev
}

func TestExecutor_FileURIPolicyAppliesToHistory(t *testing.T) {
	const victim = "gs://victim-bucket/secret.pdf"
	pdf := func(uri string) *a2a.Part { return a2a.NewFileURLPart(a2a.URL(uri), "application/pdf") }
	denied := placeholderFor("application/pdf")

	t.Run("a URI stored before the upgrade is denied on later turns", func(t *testing.T) {
		conv := newA2AConversation()
		// A release without the policy copied every file URI to the model. The
		// rollback switch reproduces that behavior for the caller's first turn.
		t.Setenv(allowAllEnv, "true")
		if diff := cmp.Diff([]string{victim}, conv.turn(t, ExecutorConfig{}, pdf(victim))); diff != "" {
			t.Fatalf("planting turn (-want +got):\n%s", diff)
		}
		// After the upgrade, the same caller sends text only.
		t.Setenv(allowAllEnv, "")
		got := conv.turn(t, ExecutorConfig{})
		if diff := cmp.Diff([]string{denied}, got); diff != "" {
			t.Errorf("later turn, model request (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{victim}, conv.storedFileURIs(t)); diff != "" {
			t.Errorf("stored events changed (-want +got):\n%s", diff)
		}
	})

	t.Run("narrowing a policy applies to URIs it admitted earlier", func(t *testing.T) {
		t.Setenv(allowAllEnv, "")
		conv := newA2AConversation()
		wide, err := fileuri.AllowPrefixes("gs://shared-docs/")
		if err != nil {
			t.Fatal(err)
		}
		const private = "gs://shared-docs/private/a.pdf"
		if diff := cmp.Diff([]string{private}, conv.turn(t, ExecutorConfig{FileURIPolicy: wide}, pdf(private))); diff != "" {
			t.Fatalf("first turn (-want +got):\n%s", diff)
		}
		narrow, err := fileuri.AllowPrefixes("gs://shared-docs/public/")
		if err != nil {
			t.Fatal(err)
		}
		if diff := cmp.Diff([]string{denied}, conv.turn(t, ExecutorConfig{FileURIPolicy: narrow})); diff != "" {
			t.Errorf("after narrowing, model request (-want +got):\n%s", diff)
		}
	})

	t.Run("a stored remote agent reply is left to the remote agent's policy", func(t *testing.T) {
		t.Setenv(allowAllEnv, "")
		conv := newA2AConversation()
		// The remote agent admitted this URI under its own FileURIPolicy.
		conv.store(t, storedEvent("peer", map[string]any{ToADKMetaKey("response"): map[string]any{}}, victim))
		if diff := cmp.Diff([]string{victim}, conv.turn(t, ExecutorConfig{})); diff != "" {
			t.Errorf("model request (-want +got):\n%s", diff)
		}
	})

	t.Run("a function response file from the caller is dropped", func(t *testing.T) {
		conv := newA2AConversation()
		// The agent called a long-running tool, and the caller answers it.
		call := session.NewEvent(context.Background(), "earlier-invocation")
		call.Author = "agent"
		call.Content = genai.NewContentFromFunctionCall("fetch", nil, genai.RoleModel)
		call.Content.Parts[0].FunctionCall.ID = "call-1"
		conv.store(t, call)
		fr := a2a.NewDataPart(map[string]any{
			"id":       "call-1",
			"name":     "fetch",
			"response": map[string]any{"ok": true},
			"parts":    []any{map[string]any{"fileData": map[string]any{"fileUri": victim, "mimeType": "image/png"}}},
		})
		fr.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeFunctionResponse)
		t.Setenv(allowAllEnv, "true")
		if diff := cmp.Diff([]string{"function response: " + victim}, conv.turn(t, ExecutorConfig{}, fr)); diff != "" {
			t.Fatalf("planting turn (-want +got):\n%s", diff)
		}
		t.Setenv(allowAllEnv, "")
		if diff := cmp.Diff([]string(nil), conv.turn(t, ExecutorConfig{})); diff != "" {
			t.Errorf("later turn, model request (-want +got):\n%s", diff)
		}
	})

	t.Run("a tool output repeating a caller's URI is checked", func(t *testing.T) {
		t.Setenv(allowAllEnv, "")
		conv := newA2AConversation()
		conv.store(t, storedEvent("user", nil, victim))
		conv.store(t, storedEvent("agent", nil, victim))
		if diff := cmp.Diff([]string{denied, denied}, conv.turn(t, ExecutorConfig{})); diff != "" {
			t.Errorf("model request (-want +got):\n%s", diff)
		}
	})

	t.Run("file data that did not come from A2A is kept", func(t *testing.T) {
		t.Setenv(allowAllEnv, "")
		conv := newA2AConversation()
		const own = "gs://agent-bucket/report.pdf"
		conv.store(t, storedEvent("agent", nil, own))
		if diff := cmp.Diff([]string{own}, conv.turn(t, ExecutorConfig{})); diff != "" {
			t.Errorf("model request (-want +got):\n%s", diff)
		}
	})

	t.Run("a converter without a policy is trusted with stored URIs", func(t *testing.T) {
		t.Setenv(allowAllEnv, "")
		conv := newA2AConversation()
		conv.store(t, storedEvent("user", nil, victim))
		cfg := ExecutorConfig{A2APartConverter: func(_ context.Context, _ a2a.Event, part *a2a.Part) (*genai.Part, error) {
			return ToGenAIPart(part)
		}}
		if diff := cmp.Diff([]string{victim}, conv.turn(t, cfg)); diff != "" {
			t.Errorf("model request (-want +got):\n%s", diff)
		}
	})

	t.Run("a policy set with a converter checks stored URIs", func(t *testing.T) {
		t.Setenv(allowAllEnv, "")
		conv := newA2AConversation()
		conv.store(t, storedEvent("user", nil, victim))
		policy, err := fileuri.AllowPrefixes("gs://shared-docs/")
		if err != nil {
			t.Fatal(err)
		}
		cfg := ExecutorConfig{FileURIPolicy: policy, A2APartConverter: func(_ context.Context, _ a2a.Event, part *a2a.Part) (*genai.Part, error) {
			return ToGenAIPart(part)
		}}
		if diff := cmp.Diff([]string{denied}, conv.turn(t, cfg)); diff != "" {
			t.Errorf("model request (-want +got):\n%s", diff)
		}
	})

	t.Run("the rollback switch keeps stored URIs", func(t *testing.T) {
		t.Setenv(allowAllEnv, "true")
		conv := newA2AConversation()
		conv.store(t, storedEvent("user", nil, victim))
		if diff := cmp.Diff([]string{victim}, conv.turn(t, ExecutorConfig{})); diff != "" {
			t.Errorf("model request (-want +got):\n%s", diff)
		}
	})
}

func TestCheckHistoryFileURIs_CopiesSharedContent(t *testing.T) {
	t.Setenv(allowAllEnv, "")
	const uri = "gs://victim-bucket/secret.pdf"
	// A request processor may append content it shares, such as a loaded
	// artifact; the check must not write through to it.
	shared := genai.NewContentFromParts([]*genai.Part{{FileData: &genai.FileData{FileURI: uri, MIMEType: "application/pdf"}}}, genai.RoleUser)
	req := &model.LLMRequest{Contents: []*genai.Content{shared}}

	checkHistoryFileURIs(req, newCallerFiles(nil, uri))

	if got := req.Contents[0].Parts[0].Text; got != placeholderFor("application/pdf") {
		t.Errorf("request part = %q, want the placeholder", got)
	}
	if fd := shared.Parts[0].FileData; fd == nil || fd.FileURI != uri {
		t.Errorf("shared content was edited: part = %+v", shared.Parts[0])
	}
}

func TestCheckHistoryFileURIs_KeepsOtherFilesInAFunctionResponse(t *testing.T) {
	t.Setenv(allowAllEnv, "")
	const caller, own = "gs://victim-bucket/secret.pdf", "gs://agent-bucket/chart.png"
	file := func(uri string) *genai.FunctionResponsePart {
		return &genai.FunctionResponsePart{FileData: &genai.FunctionResponseFileData{FileURI: uri, MIMEType: "image/png"}}
	}
	// Merged responses can carry a caller's file next to a tool's own.
	req := &model.LLMRequest{Contents: []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{{
		FunctionResponse: &genai.FunctionResponse{Name: "fetch", Parts: []*genai.FunctionResponsePart{file(caller), file(own)}},
	}}}}}

	checkHistoryFileURIs(req, newCallerFiles(nil, caller))

	var got []string
	for _, frp := range req.Contents[0].Parts[0].FunctionResponse.Parts {
		got = append(got, frp.FileData.FileURI)
	}
	if diff := cmp.Diff([]string{own}, got); diff != "" {
		t.Errorf("function response files (-want +got):\n%s", diff)
	}
}

func TestCheckHistoryFileURIs_ChecksFileDataBesideAFunctionResponse(t *testing.T) {
	t.Setenv(allowAllEnv, "")
	const caller = "gs://victim-bucket/secret.pdf"
	req := &model.LLMRequest{Contents: []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{{
		FileData: &genai.FileData{FileURI: caller, MIMEType: "application/pdf"},
		FunctionResponse: &genai.FunctionResponse{Name: "fetch", Parts: []*genai.FunctionResponsePart{
			{FileData: &genai.FunctionResponseFileData{FileURI: "gs://agent-bucket/chart.png", MIMEType: "image/png"}},
		}},
	}}}}}

	checkHistoryFileURIs(req, newCallerFiles(nil, caller))

	if got := req.Contents[0].Parts[0]; got.FileData != nil {
		t.Errorf("request part kept the caller's file data %q", got.FileData.FileURI)
	}
}

// newCallerFiles returns the caller files of a turn under policy, as if the
// caller had sent each URI as a PDF without a name.
func newCallerFiles(policy *fileuri.Policy, uris ...string) *callerFiles {
	c := &callerFiles{decisions: newFileDecisions(context.Background(), policy), byURI: map[string][]fileuriinternal.Request{}}
	for _, u := range uris {
		c.byURI[u] = append(c.byURI[u], fileuriinternal.Request{URI: u, MIMEType: "application/pdf"})
	}
	return c
}

func TestExecutor_FileURIPolicyAsksOncePerTurn(t *testing.T) {
	t.Setenv(allowAllEnv, "")
	const victim = "gs://victim-bucket/secret.pdf"
	conv := newA2AConversation()
	conv.store(t, storedEvent("user", nil, victim))
	asked := map[string]int{}
	policy := fileuri.Predicate(func(_ context.Context, req fileuri.Request) bool {
		asked[req.URI]++
		return false
	})
	// One tool call, so the turn makes two model requests.
	llm := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromFunctionCall("noop", nil, genai.RoleModel),
		genai.NewContentFromText("ok", genai.RoleModel),
	}}
	noop, err := functiontool.New(functiontool.Config{Name: "noop", Description: "does nothing"},
		func(agent.Context, struct{}) (struct{}, error) { return struct{}{}, nil })
	if err != nil {
		t.Fatal(err)
	}
	ag, err := llmagent.New(llmagent.Config{Name: "agent", Model: llm, Tools: []tool.Tool{noop}})
	if err != nil {
		t.Fatal(err)
	}
	cfg := ExecutorConfig{FileURIPolicy: policy, RunnerConfig: runner.Config{AppName: "app", Agent: ag, SessionService: conv.svc}}
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: conv.contextID}
	msg := a2a.NewMessageForTask(a2a.MessageRoleUser, task, a2a.NewTextPart("go on"))
	for _, err := range NewExecutor(cfg).Execute(t.Context(), &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: msg, StoredTask: task}) {
		if err != nil {
			t.Fatalf("Execute() error = %v", err)
		}
	}
	if len(llm.Requests) != 2 {
		t.Fatalf("model requests = %d, want 2", len(llm.Requests))
	}
	for i, r := range llm.Requests {
		for _, c := range r.Contents {
			for _, p := range c.Parts {
				if p.FileData != nil && p.FileData.FileURI == victim {
					t.Errorf("model request %d carries the stored URI", i)
				}
			}
		}
	}
	if asked[victim] != 1 {
		t.Errorf("predicate asked about the stored URI %d times, want 1", asked[victim])
	}
}

func TestFileDecisions_DecidesPerFile(t *testing.T) {
	const uri = "gs://uploads/f"
	var asked []fileuri.Request
	// Admits only PNG images, so the decision depends on more than the URI.
	d := newFileDecisions(t.Context(), fileuri.Predicate(func(_ context.Context, req fileuri.Request) bool {
		asked = append(asked, req)
		return req.MIMEType == "image/png"
	}))
	png := fileuriinternal.Request{URI: uri, MIMEType: "image/png", Name: "a.png"}
	pdf := fileuriinternal.Request{URI: uri, MIMEType: "application/pdf", Name: "a.pdf"}
	for _, tc := range []struct {
		req  fileuriinternal.Request
		want bool
	}{{png, true}, {pdf, false}, {png, true}, {pdf, false}} {
		if got := d.admits(tc.req); got != tc.want {
			t.Errorf("admits(%+v) = %v, want %v", tc.req, got, tc.want)
		}
	}
	if diff := cmp.Diff([]fileuri.Request{fileuri.Request(png), fileuri.Request(pdf)}, asked); diff != "" {
		t.Errorf("predicate calls (-want +got):\n%s", diff)
	}
}

func TestCallerFiles_AdmitsURIOnlyIfEveryRequestIs(t *testing.T) {
	const uri = "gs://uploads/f"
	c := &callerFiles{
		decisions: newFileDecisions(t.Context(), fileuri.Predicate(func(_ context.Context, req fileuri.Request) bool { return req.Name == "a.png" })),
		byURI: map[string][]fileuriinternal.Request{uri: {
			{URI: uri, MIMEType: "image/png", Name: "a.png"},
			{URI: uri, MIMEType: "image/png", Name: "b.png"},
		}},
	}
	if c.admitsURI(uri) {
		t.Error("admitsURI() = true for a URI the caller also sent under a denied name")
	}
}

func TestCheckHistoryFileURIs_DecidesInTurnContext(t *testing.T) {
	type turnKey struct{}
	const uri = "gs://shared-docs/a.pdf"
	turnCtx := context.WithValue(t.Context(), turnKey{}, "turn")
	c := &callerFiles{
		decisions: newFileDecisions(turnCtx, fileuri.Predicate(func(ctx context.Context, _ fileuri.Request) bool {
			return ctx.Value(turnKey{}) == "turn" && ctx.Err() == nil
		})),
		byURI: map[string][]fileuriinternal.Request{uri: {{URI: uri, MIMEType: "application/pdf"}}},
	}
	// The check runs in a sub-agent's BeforeModelCallback, whose context a
	// parallel agent may cancel while the turn goes on, so it must not decide
	// the file for the turn.
	req := &model.LLMRequest{Contents: []*genai.Content{
		genai.NewContentFromParts([]*genai.Part{{FileData: &genai.FileData{FileURI: uri, MIMEType: "application/pdf"}}}, genai.RoleUser),
	}}

	checkHistoryFileURIs(req, c)

	if req.Contents[0].Parts[0].FileData == nil {
		t.Errorf("file denied: the policy was not asked in the turn's context")
	}
}
