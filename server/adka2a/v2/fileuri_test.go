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
	"bytes"
	"context"
	"log/slog"
	"strings"
	"sync"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/a2aproject/a2a-go/v2/log"
	"github.com/google/go-cmp/cmp"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/fileuriinternal"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/fileuri"
	"google.golang.org/adk/v2/session"
)

// executeOnce runs one caller message in a new conversation and returns the
// model.
func executeOnce(t *testing.T, ctx context.Context, cfg ExecutorConfig, backend genai.Backend, parts ...*a2a.Part) *testutil.MockModel {
	t.Helper()
	llm := &testutil.MockModel{Backend: backend, Responses: []*genai.Content{genai.NewContentFromText("ok", genai.RoleModel)}}
	ag, err := llmagent.New(llmagent.Config{Name: "agent", Model: llm})
	if err != nil {
		t.Fatal(err)
	}
	cfg.RunnerConfig = runner.Config{AppName: "app", Agent: ag, SessionService: session.InMemoryService()}
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	msg := a2a.NewMessageForTask(a2a.MessageRoleUser, task, append([]*a2a.Part{a2a.NewTextPart("summarize")}, parts...)...)
	for _, err := range NewExecutor(cfg).Execute(ctx, &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: msg, StoredTask: task}) {
		if err != nil {
			t.Fatalf("Execute() error = %v", err)
		}
	}
	if len(llm.Requests) == 0 {
		t.Fatal("the model was not called")
	}
	return llm
}

// requestFileURIs returns the FileData URIs in the model's first request.
func requestFileURIs(llm *testutil.MockModel) []string {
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

func TestCurrentFileDecidedOnce(t *testing.T) {
	var mu sync.Mutex
	calls := 0
	policy := fileuri.Predicate(func(context.Context, fileuri.Request) bool {
		mu.Lock()
		defer mu.Unlock()
		calls++
		return true
	})
	executeOnce(t, t.Context(), ExecutorConfig{FileURIPolicy: policy}, genai.BackendUnspecified,
		a2a.NewFileURLPart("gs://shared/a.pdf", "application/pdf"))
	if calls != 1 {
		t.Errorf("predicate called %d times for one file in one turn, want 1", calls)
	}
}

func TestExecutor_FileURIPolicyReadsNameAsSent(t *testing.T) {
	// The Gemini API request processor clears FileData.DisplayName in the
	// model request, before the history re-check sees it.
	for _, backend := range []genai.Backend{genai.BackendUnspecified, genai.BackendGeminiAPI, genai.BackendVertexAI} {
		var mu sync.Mutex
		var names []string
		policy := fileuri.Predicate(func(_ context.Context, req fileuri.Request) bool {
			mu.Lock()
			defer mu.Unlock()
			names = append(names, req.Name)
			return req.Name == "a.pdf"
		})
		part := a2a.NewFileURLPart("gs://shared/a.pdf", "application/pdf")
		part.Filename = "a.pdf"
		llm := executeOnce(t, t.Context(), ExecutorConfig{FileURIPolicy: policy}, backend, part)
		if diff := cmp.Diff([]string{"gs://shared/a.pdf"}, requestFileURIs(llm)); diff != "" {
			t.Errorf("backend %v: model request files (-want +got):\n%s", backend, diff)
		}
		if diff := cmp.Diff([]string{"a.pdf"}, names); diff != "" {
			t.Errorf("backend %v: names asked (-want +got):\n%s", backend, diff)
		}
	}
}

type ctxKey struct{}

// contextPredicate returns a policy that admits a URI only when the context
// carries want under ctxKey, and records whether each call saw it.
func contextPredicate(want string, saw *[]bool, mu *sync.Mutex) *fileuri.Policy {
	return fileuri.Predicate(func(ctx context.Context, _ fileuri.Request) bool {
		ok := ctx.Value(ctxKey{}) == want
		mu.Lock()
		*saw = append(*saw, ok)
		mu.Unlock()
		return ok
	})
}

func TestExecutor_FileURIPolicyGetsRequestContext(t *testing.T) {
	const uri = "gs://shared/a.pdf"
	var mu sync.Mutex
	var saw []bool
	ctx := context.WithValue(t.Context(), ctxKey{}, "caller")
	llm := executeOnce(t, ctx, ExecutorConfig{FileURIPolicy: contextPredicate("caller", &saw, &mu)}, genai.BackendUnspecified,
		a2a.NewFileURLPart(uri, "application/pdf"))
	if diff := cmp.Diff([]string{uri}, requestFileURIs(llm)); diff != "" {
		t.Errorf("model request files (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]bool{true}, saw); diff != "" {
		t.Errorf("predicate saw the request's value (-want +got):\n%s", diff)
	}
}

func TestExecutor_FileURIPolicyGetsBeforeExecuteContext(t *testing.T) {
	const uri = "gs://shared/a.pdf"
	before := func(ctx context.Context, _ *a2asrv.ExecutorContext) (context.Context, error) {
		return context.WithValue(ctx, ctxKey{}, "from callback"), nil
	}

	t.Run("arrival", func(t *testing.T) {
		var mu sync.Mutex
		var saw []bool
		cfg := ExecutorConfig{FileURIPolicy: contextPredicate("from callback", &saw, &mu), BeforeExecuteCallback: before}
		llm := executeOnce(t, t.Context(), cfg, genai.BackendUnspecified, a2a.NewFileURLPart(uri, "application/pdf"))
		if diff := cmp.Diff([]string{uri}, requestFileURIs(llm)); diff != "" {
			t.Errorf("model request files (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]bool{true}, saw); diff != "" {
			t.Errorf("predicate saw the callback's value (-want +got):\n%s", diff)
		}
	})

	t.Run("history", func(t *testing.T) {
		var mu sync.Mutex
		var saw []bool
		conv := newA2AConversation()
		conv.store(t, storedEvent("user", nil, uri))
		cfg := ExecutorConfig{FileURIPolicy: contextPredicate("from callback", &saw, &mu), BeforeExecuteCallback: before}
		if diff := cmp.Diff([]string{uri}, conv.turn(t, cfg)); diff != "" {
			t.Errorf("model request (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]bool{true}, saw); diff != "" {
			t.Errorf("predicate saw the callback's value (-want +got):\n%s", diff)
		}
	})

	t.Run("a rejected request is not checked", func(t *testing.T) {
		var buf bytes.Buffer
		ctx := log.AttachLogger(t.Context(), slog.New(slog.NewTextHandler(&buf, nil)))
		asked := false
		cfg := ExecutorConfig{
			FileURIPolicy: fileuri.Predicate(func(context.Context, fileuri.Request) bool { asked = true; return false }),
			BeforeExecuteCallback: func(context.Context, *a2asrv.ExecutorContext) (context.Context, error) {
				return nil, context.Canceled
			},
			RunnerConfig: runner.Config{AppName: "app", Agent: utils.Must(llmagent.New(llmagent.Config{Name: "agent", Model: &testutil.MockModel{}})), SessionService: session.InMemoryService()},
		}
		task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
		msg := a2a.NewMessageForTask(a2a.MessageRoleUser, task, a2a.NewFileURLPart(uri, "application/pdf"))
		var gotErr error
		for _, err := range NewExecutor(cfg).Execute(ctx, &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: msg, StoredTask: task}) {
			if err != nil {
				gotErr = err
			}
		}
		if gotErr == nil {
			t.Fatal("Execute() returned no error for a request the callback rejected")
		}
		if asked || strings.Contains(buf.String(), "denied") {
			t.Errorf("a rejected request was checked: predicate asked = %v, log = %q", asked, buf.String())
		}
	})
}

func TestExecutor_HistoryRecheckLogsNothing(t *testing.T) {
	t.Setenv(allowAllEnv, "")
	const victim = "gs://victim-bucket/secret.pdf"
	conv := newA2AConversation()
	conv.store(t, storedEvent("user", nil, victim))
	var buf bytes.Buffer
	recorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	// The model callback runs inside ADK's own spans, so they must record too.
	telemetry.OverrideTracerForTesting(t, tp)
	ctx, span := tp.Tracer("test").Start(log.AttachLogger(t.Context(), slog.New(slog.NewTextHandler(&buf, nil))), "request")
	got := conv.turnContext(t, ctx, ExecutorConfig{})
	span.End()
	if diff := cmp.Diff([]string{placeholderFor("application/pdf")}, got); diff != "" {
		t.Errorf("model request (-want +got):\n%s", diff)
	}
	if strings.Contains(buf.String(), "denied") {
		t.Errorf("history re-check logged a denial: %q", buf.String())
	}
	for _, s := range recorder.Ended() {
		for _, ev := range s.Events() {
			if ev.Name == fileuriinternal.DeniedEvent {
				t.Errorf("history re-check recorded a span event on %q", s.Name())
			}
		}
	}
}

func TestFileDecisions_ConcurrentUse(t *testing.T) {
	var mu sync.Mutex
	calls := map[string]int{}
	d := newFileDecisions(t.Context(), fileuri.Predicate(func(_ context.Context, req fileuri.Request) bool {
		mu.Lock()
		defer mu.Unlock()
		calls[req.URI]++
		return strings.HasPrefix(req.URI, "gs://ok-bucket/")
	}))
	reqs := []fileuriinternal.Request{
		{URI: "gs://ok-bucket/a.pdf"}, {URI: "gs://ok-bucket/b.pdf"}, {URI: "gs://no-bucket/a.pdf"}, {URI: "gs://no-bucket/b.pdf"},
	}
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			for range 50 {
				for _, req := range reqs {
					if got, want := d.admits(req), strings.HasPrefix(req.URI, "gs://ok-bucket/"); got != want {
						t.Errorf("admits(%q) = %v, want %v", req.URI, got, want)
						return
					}
				}
			}
		})
	}
	wg.Wait()
	for _, req := range reqs {
		if calls[req.URI] != 1 {
			t.Errorf("predicate asked about %q %d times, want 1", req.URI, calls[req.URI])
		}
	}
}

func TestToGenAIPartWithPolicy_LogsDenials(t *testing.T) {
	t.Setenv(allowAllEnv, "")
	var buf bytes.Buffer
	ctx := log.AttachLogger(t.Context(), slog.New(slog.NewTextHandler(&buf, nil)))
	if _, err := ToGenAIPartWithPolicy(ctx, a2a.NewFileURLPart("gs://secret-bucket/a.pdf", "application/pdf"), nil); err != nil {
		t.Fatal(err)
	}
	if _, err := ToGenAIPartWithPolicy(ctx, a2a.NewTextPart("no file"), nil); err != nil {
		t.Fatal(err)
	}
	got := buf.String()
	if strings.Count(got, "\n") != 1 || !strings.Contains(got, "level=WARN") || !strings.Contains(got, "uri_scheme=gs") {
		t.Errorf("log = %q, want one WARN line with uri_scheme=gs", got)
	}
	if strings.Contains(got, "secret") {
		t.Errorf("log %q reveals the URI", got)
	}
}

func TestFileURIPolicy_DeniedFunctionResponseFileIsReported(t *testing.T) {
	t.Setenv(allowAllEnv, "")
	var buf bytes.Buffer
	recorder := tracetest.NewSpanRecorder()
	ctx, span := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder)).Tracer("test").Start(
		log.AttachLogger(t.Context(), slog.New(slog.NewTextHandler(&buf, nil))), "request")
	var policy *fileuri.Policy
	got := policy.CheckPart(ctx, &genai.Part{FunctionResponse: &genai.FunctionResponse{Name: "fetch", Parts: []*genai.FunctionResponsePart{
		{FileData: &genai.FunctionResponseFileData{FileURI: "gs://secret-bucket/a.png", MIMEType: "image/png"}},
	}}})
	span.End()
	if len(got.FunctionResponse.Parts) != 0 {
		t.Errorf("CheckPart() kept the denied function response file: %+v", got.FunctionResponse.Parts)
	}
	if log := buf.String(); strings.Count(log, "\n") != 1 || !strings.Contains(log, "level=WARN") || !strings.Contains(log, "uri_scheme=gs") || strings.Contains(log, "secret") {
		t.Errorf("log = %q, want one WARN line with uri_scheme=gs and no URI", log)
	}
	var events []string
	for _, ev := range recorder.Ended()[0].Events() {
		for _, attr := range ev.Attributes {
			events = append(events, ev.Name+" "+string(attr.Key)+"="+attr.Value.String())
		}
	}
	if diff := cmp.Diff([]string{fileuriinternal.DeniedEvent + " uri_scheme=gs"}, events); diff != "" {
		t.Errorf("span events (-want +got):\n%s", diff)
	}
}

func TestToGenAIParts_DefaultPolicy(t *testing.T) {
	t.Setenv(allowAllEnv, "")
	frPart := a2a.NewDataPart(map[string]any{
		"id":       "call-1",
		"name":     "fetch",
		"response": map[string]any{"ok": true},
		"parts": []any{
			map[string]any{"fileData": map[string]any{"fileUri": "gs://other-bucket/a.png", "mimeType": "image/png"}},
		},
	})
	frPart.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeFunctionResponse)
	got, err := ToGenAIParts([]*a2a.Part{
		a2a.NewTextPart("before"),
		a2a.NewFileURLPart("gs://bucket/a.pdf", "application/pdf"),
		{Content: a2a.Raw("bytes"), MediaType: "text/plain"},
		frPart,
		a2a.NewTextPart("after"),
	})
	if err != nil {
		t.Fatalf("ToGenAIParts() error = %v", err)
	}
	want := []*genai.Part{
		{Text: "before"},
		{Text: `[A2A file reference not loaded: name="", mime="application/pdf"]`},
		{InlineData: &genai.Blob{Data: []byte("bytes"), MIMEType: "text/plain"}},
		{FunctionResponse: &genai.FunctionResponse{ID: "call-1", Name: "fetch", Response: map[string]any{"ok": true}, Parts: []*genai.FunctionResponsePart{}}},
		{Text: "after"},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("ToGenAIParts() (-want +got):\n%s", diff)
	}
}

func TestExecutor_ConverterSharesTurnDecisions(t *testing.T) {
	const uri = "gs://shared/a.pdf"
	var mu sync.Mutex
	calls := 0
	policy := fileuri.Predicate(func(context.Context, fileuri.Request) bool {
		mu.Lock()
		defer mu.Unlock()
		calls++
		return true
	})
	// A converter written as A2APartConverter's doc asks.
	converter := func(ctx context.Context, _ a2a.Event, part *a2a.Part) (*genai.Part, error) {
		return ToGenAIPartWithPolicy(ctx, part, policy)
	}
	llm := executeOnce(t, t.Context(), ExecutorConfig{FileURIPolicy: policy, A2APartConverter: converter}, genai.BackendUnspecified,
		a2a.NewFileURLPart(uri, "application/pdf"))
	if diff := cmp.Diff([]string{uri}, requestFileURIs(llm)); diff != "" {
		t.Errorf("model request files (-want +got):\n%s", diff)
	}
	if calls != 1 {
		t.Errorf("predicate called %d times for one file in one turn, want 1", calls)
	}
}

func TestExecutor_ConvertsMessageBeforeExecuteCallbackLeaves(t *testing.T) {
	policy, err := fileuri.AllowPrefixes("gs://allowed/")
	if err != nil {
		t.Fatal(err)
	}
	original := a2a.NewFileURLPart("gs://allowed/original.pdf", "application/pdf")
	for name, tc := range map[string]struct {
		edit func(*a2asrv.ExecutorContext)
		want []string
	}{
		"replaced": {
			edit: func(ec *a2asrv.ExecutorContext) {
				ec.Message = a2a.NewMessageForTask(a2a.MessageRoleUser, ec, a2a.NewFileURLPart("gs://allowed/replaced.pdf", "application/pdf"))
			},
			want: []string{"gs://allowed/replaced.pdf"},
		},
		"edited in place": {
			edit: func(ec *a2asrv.ExecutorContext) {
				ec.Message.Parts[len(ec.Message.Parts)-1] = a2a.NewFileURLPart("gs://allowed/edited.pdf", "application/pdf")
			},
			want: []string{"gs://allowed/edited.pdf"},
		},
	} {
		t.Run(name, func(t *testing.T) {
			before := func(ctx context.Context, ec *a2asrv.ExecutorContext) (context.Context, error) {
				tc.edit(ec)
				return ctx, nil
			}
			llm := executeOnce(t, t.Context(), ExecutorConfig{FileURIPolicy: policy, BeforeExecuteCallback: before}, genai.BackendUnspecified, original)
			if diff := cmp.Diff(tc.want, requestFileURIs(llm)); diff != "" {
				t.Errorf("model request files (-want +got):\n%s", diff)
			}
		})
	}

	t.Run("removed", func(t *testing.T) {
		cfg := ExecutorConfig{
			FileURIPolicy: policy,
			BeforeExecuteCallback: func(ctx context.Context, ec *a2asrv.ExecutorContext) (context.Context, error) {
				ec.Message = nil
				return ctx, nil
			},
			RunnerConfig: runner.Config{AppName: "app", Agent: utils.Must(llmagent.New(llmagent.Config{Name: "agent", Model: &testutil.MockModel{}})), SessionService: session.InMemoryService()},
		}
		task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
		msg := a2a.NewMessageForTask(a2a.MessageRoleUser, task, original)
		var gotErr error
		for _, err := range NewExecutor(cfg).Execute(t.Context(), &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: msg, StoredTask: task}) {
			if err != nil {
				gotErr = err
			}
		}
		if gotErr == nil {
			t.Error("Execute() returned no error after the callback removed the message")
		}
	})
}
