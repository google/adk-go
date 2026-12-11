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
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/a2aproject/a2a-go/v2/a2asrv/taskstore"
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
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/fileuri"
	"google.golang.org/adk/v2/session"
)

// executeOnce runs one caller message in a new conversation and returns the
// model.
func executeOnce(t *testing.T, ctx context.Context, cfg ExecutorConfig, parts ...*a2a.Part) *testutil.MockModel {
	t.Helper()
	llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("ok", genai.RoleModel)}}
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

type ctxKey struct{}

// contextPredicate returns a policy that admits a URI only when the context
// carries want under ctxKey, so a file reaches the model only if the
// predicate saw that value.
func contextPredicate(want string) *fileuri.Policy {
	return fileuri.Predicate(func(ctx context.Context, _ fileuri.Request) bool {
		return ctx.Value(ctxKey{}) == want
	})
}

func TestExecutor_FileURIPolicyGetsRequestContext(t *testing.T) {
	const uri = "gs://shared/a.pdf"
	ctx := context.WithValue(t.Context(), ctxKey{}, "caller")
	llm := executeOnce(t, ctx, ExecutorConfig{FileURIPolicy: contextPredicate("caller")}, a2a.NewFileURLPart(uri, "application/pdf"))
	if diff := cmp.Diff([]string{uri}, requestFileURIs(llm)); diff != "" {
		t.Errorf("model request files (-want +got):\n%s", diff)
	}
}

func TestExecutor_FileURIPolicyGetsBeforeExecuteContext(t *testing.T) {
	const uri = "gs://shared/a.pdf"
	before := func(ctx context.Context, _ *a2asrv.ExecutorContext) (context.Context, error) {
		return context.WithValue(ctx, ctxKey{}, "from callback"), nil
	}

	cfg := ExecutorConfig{FileURIPolicy: contextPredicate("from callback"), BeforeExecuteCallback: before}
	llm := executeOnce(t, t.Context(), cfg, a2a.NewFileURLPart(uri, "application/pdf"))
	if diff := cmp.Diff([]string{uri}, requestFileURIs(llm)); diff != "" {
		t.Errorf("model request files (-want +got):\n%s", diff)
	}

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

func TestCheckPart_ReportsDeniedFunctionResponseFile(t *testing.T) {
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

func TestExecutor_DefaultPolicyReportsDenial(t *testing.T) {
	t.Setenv(allowAllEnv, "")
	var buf bytes.Buffer
	recorder := tracetest.NewSpanRecorder()
	tp := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	telemetry.OverrideTracerForTesting(t, tp)
	ctx, span := tp.Tracer("test").Start(log.AttachLogger(t.Context(), slog.New(slog.NewTextHandler(&buf, nil))), "request")

	executeOnce(t, ctx, ExecutorConfig{}, a2a.NewFileURLPart("gs://secret-bucket/a.pdf", "application/pdf"))
	span.End()

	if log := buf.String(); strings.Count(log, "level=WARN") != 1 || !strings.Contains(log, "uri_scheme=gs") || strings.Contains(log, "secret") {
		t.Errorf("log = %q, want one WARN with uri_scheme=gs and no URI", log)
	}
	if got := deniedEvents(recorder); got != 1 {
		t.Errorf("%s span events = %d, want 1", fileuriinternal.DeniedEvent, got)
	}
}

// deniedEvents counts the denial events on every span recorder saw end.
func deniedEvents(recorder *tracetest.SpanRecorder) int {
	n := 0
	for _, s := range recorder.Ended() {
		for _, ev := range s.Events() {
			if ev.Name == fileuriinternal.DeniedEvent {
				n++
			}
		}
	}
	return n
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
		{Text: `[File reference not loaded: name="", mime="application/pdf"]`},
		{InlineData: &genai.Blob{Data: []byte("bytes"), MIMEType: "text/plain"}},
		{FunctionResponse: &genai.FunctionResponse{ID: "call-1", Name: "fetch", Response: map[string]any{"ok": true}, Parts: []*genai.FunctionResponsePart{}}},
		{Text: "after"},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("ToGenAIParts() (-want +got):\n%s", diff)
	}

	t.Setenv(allowAllEnv, "true")
	got, err = ToGenAIParts([]*a2a.Part{a2a.NewFileURLPart("gs://bucket/a.pdf", "application/pdf")})
	if err != nil {
		t.Fatalf("ToGenAIParts() with the env var error = %v", err)
	}
	if len(got) != 1 || got[0].FileData == nil || got[0].FileData.FileURI != "gs://bucket/a.pdf" {
		t.Errorf("ToGenAIParts() with the env var = %+v, want the file kept", got)
	}
}

func TestExecutor_AgentGetsCallerMessage(t *testing.T) {
	policy, err := fileuri.AllowPrefixes("gs://allowed/")
	if err != nil {
		t.Fatal(err)
	}
	const sent = "gs://allowed/original.pdf"
	for name, edit := range map[string]func(*a2asrv.ExecutorContext){
		"replaced": func(ec *a2asrv.ExecutorContext) {
			ec.Message = a2a.NewMessageForTask(a2a.MessageRoleUser, ec, a2a.NewFileURLPart("gs://allowed/replaced.pdf", "application/pdf"))
		},
		"edited in place": func(ec *a2asrv.ExecutorContext) {
			ec.Message.Parts[len(ec.Message.Parts)-1] = a2a.NewFileURLPart("gs://allowed/edited.pdf", "application/pdf")
		},
		"removed": func(ec *a2asrv.ExecutorContext) { ec.Message = nil },
	} {
		t.Run(name, func(t *testing.T) {
			before := func(ctx context.Context, ec *a2asrv.ExecutorContext) (context.Context, error) {
				edit(ec)
				return ctx, nil
			}
			llm := executeOnce(t, t.Context(), ExecutorConfig{FileURIPolicy: policy, BeforeExecuteCallback: before},
				a2a.NewFileURLPart(sent, "application/pdf"))
			if diff := cmp.Diff([]string{sent}, requestFileURIs(llm)); diff != "" {
				t.Errorf("model request files (-want +got):\n%s", diff)
			}
		})
	}
}

// replyingConfig returns an executor config whose agent answers twice, and
// that counts the calls to RunnerProvider and to before, if not nil.
func replyingConfig(t *testing.T, before BeforeExecuteCallback, providerCalls, callbackCalls *int) (ExecutorConfig, *testutil.MockModel) {
	t.Helper()
	llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("ok", genai.RoleModel), genai.NewContentFromText("ok", genai.RoleModel)}}
	ag, err := llmagent.New(llmagent.Config{Name: "agent", Model: llm})
	if err != nil {
		t.Fatal(err)
	}
	rc := runner.Config{AppName: "app", Agent: ag, SessionService: session.InMemoryService()}
	provider := newDefaultRunnerProvider(rc)
	return ExecutorConfig{
		RunnerConfig: rc,
		RunnerProvider: func(ctx context.Context, ec *a2asrv.ExecutorContext, p *plugin.Plugin) (RunnerConfig, Runner, error) {
			*providerCalls++
			return provider(ctx, ec, p)
		},
		BeforeExecuteCallback: func(ctx context.Context, ec *a2asrv.ExecutorContext) (context.Context, error) {
			*callbackCalls++
			if before == nil {
				return ctx, nil
			}
			return before(ctx, ec)
		},
	}, llm
}

func TestExecutor_TaskHistoryHoldsCallerMessage(t *testing.T) {
	var providerCalls, callbackCalls int
	cfg, _ := replyingConfig(t, func(ctx context.Context, ec *a2asrv.ExecutorContext) (context.Context, error) {
		ec.Message = a2a.NewMessageForTask(a2a.MessageRoleUser, ec, a2a.NewTextPart("server only"))
		return ctx, nil
	}, &providerCalls, &callbackCalls)

	res, err := a2asrv.NewHandler(NewExecutor(cfg)).SendMessage(t.Context(),
		&a2a.SendMessageRequest{Message: a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("from caller"))})
	if err != nil {
		t.Fatalf("SendMessage() error = %v", err)
	}
	task, ok := res.(*a2a.Task)
	if !ok {
		t.Fatalf("SendMessage() = %T, want *a2a.Task", res)
	}
	var got []string
	for _, m := range task.History {
		if m.Role != a2a.MessageRoleUser {
			continue
		}
		for _, p := range m.Parts {
			got = append(got, p.Text())
		}
	}
	if diff := cmp.Diff([]string{"from caller"}, got); diff != "" {
		t.Errorf("caller messages in Task.History (-want +got):\n%s", diff)
	}
}

func TestExecutor_CallbackDoesNotChangeInputRequired(t *testing.T) {
	response := func() *a2a.Part {
		fr := a2a.NewDataPart(map[string]any{"id": "c1", "name": "f", "response": map[string]any{"ok": true}})
		fr.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeFunctionResponse)
		return fr
	}
	for name, tc := range map[string]struct {
		sent      *a2a.Part
		edit      func(*a2asrv.ExecutorContext)
		wantState a2a.TaskState
		wantModel bool
	}{
		"callback supplies the missing response": {
			sent: a2a.NewTextPart("from caller"),
			edit: func(ec *a2asrv.ExecutorContext) {
				ec.Message = a2a.NewMessageForTask(a2a.MessageRoleUser, ec, response())
			},
			wantState: a2a.TaskStateInputRequired,
		},
		"callback removes the sent response": {
			sent:      response(),
			edit:      func(ec *a2asrv.ExecutorContext) { ec.Message.Parts[0] = a2a.NewTextPart("server only") },
			wantState: a2a.TaskStateCompleted,
			wantModel: true,
		},
	} {
		t.Run(name, func(t *testing.T) {
			var providerCalls, callbackCalls int
			cfg, llm := replyingConfig(t, func(ctx context.Context, ec *a2asrv.ExecutorContext) (context.Context, error) {
				tc.edit(ec)
				return ctx, nil
			}, &providerCalls, &callbackCalls)
			store := taskstore.NewInMemory(nil)
			call := a2a.NewDataPart(map[string]any{"id": "c1", "name": "f", "args": map[string]any{}})
			call.SetMeta(a2aDataPartMetaTypeKey, a2aDataPartTypeFunctionCall)
			call.SetMeta(a2aDataPartMetaLongRunningKey, true)
			task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
			task.Status = a2a.TaskStatus{State: a2a.TaskStateInputRequired, Message: a2a.NewMessageForTask(a2a.MessageRoleAgent, task, call)}
			if _, err := store.Create(t.Context(), task); err != nil {
				t.Fatal(err)
			}

			res, err := a2asrv.NewHandler(NewExecutor(cfg), a2asrv.WithTaskStore(store)).SendMessage(t.Context(),
				&a2a.SendMessageRequest{Message: a2a.NewMessageForTask(a2a.MessageRoleUser, task, tc.sent)})
			if err != nil {
				t.Fatalf("SendMessage() error = %v", err)
			}
			got, ok := res.(*a2a.Task)
			if !ok {
				t.Fatalf("SendMessage() = %T, want *a2a.Task", res)
			}
			if got.Status.State != tc.wantState {
				t.Errorf("task state = %v, want %v", got.Status.State, tc.wantState)
			}
			if called := len(llm.Requests) > 0; called != tc.wantModel {
				t.Errorf("model called = %v, want %v", called, tc.wantModel)
			}
		})
	}
}

func TestExecutor_ConversionErrorBeforeRunnerProvider(t *testing.T) {
	var providerCalls, callbackCalls int
	cfg, _ := replyingConfig(t, nil, &providerCalls, &callbackCalls)
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	// A part with no content fails conversion.
	msg := a2a.NewMessageForTask(a2a.MessageRoleUser, task, &a2a.Part{})
	var gotErr error
	for _, err := range NewExecutor(cfg).Execute(t.Context(), &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: msg, StoredTask: task}) {
		if err != nil {
			gotErr = err
		}
	}
	if gotErr == nil {
		t.Fatal("Execute() returned no error for a message that fails conversion")
	}
	if providerCalls != 0 || callbackCalls != 0 {
		t.Errorf("RunnerProvider called %d times, BeforeExecuteCallback %d times, want 0 and 0", providerCalls, callbackCalls)
	}
}

func TestExecutor_ConverterContext(t *testing.T) {
	type requestKey struct{}
	const uri = "gs://shared/a.pdf"
	var converterSawRequest bool
	converter := func(ctx context.Context, _ a2a.Event, part *a2a.Part) (*genai.Part, error) {
		// The converter runs before the callback: it sees the request's
		// values but not the one the callback adds.
		converterSawRequest = ctx.Value(requestKey{}) == "request" && ctx.Value(ctxKey{}) == nil
		if url := part.URL(); url != "" {
			return &genai.Part{FileData: &genai.FileData{FileURI: string(url), MIMEType: part.MediaType}}, nil
		}
		return ToGenAIPart(part)
	}
	cfg := ExecutorConfig{
		A2APartConverter: converter,
		// The executor checks the converter's output in the callback's context.
		FileURIPolicy: contextPredicate("from callback"),
		BeforeExecuteCallback: func(ctx context.Context, _ *a2asrv.ExecutorContext) (context.Context, error) {
			return context.WithValue(ctx, ctxKey{}, "from callback"), nil
		},
	}
	ctx := context.WithValue(t.Context(), requestKey{}, "request")

	llm := executeOnce(t, ctx, cfg, a2a.NewFileURLPart(uri, "application/pdf"))

	if !converterSawRequest {
		t.Error("the converter did not get the request's context from before the callback")
	}
	if diff := cmp.Diff([]string{uri}, requestFileURIs(llm)); diff != "" {
		t.Errorf("model request files (-want +got):\n%s", diff)
	}
}

func TestExecutor_RoleReadBeforeCallback(t *testing.T) {
	var role string
	cfg := ExecutorConfig{
		BeforeExecuteCallback: func(ctx context.Context, ec *a2asrv.ExecutorContext) (context.Context, error) {
			ec.Message.Role = a2a.MessageRoleAgent
			return ctx, nil
		},
		// The runner rewrites the inbound role for the model, so read the
		// content the executor hands to the runner.
		AfterExecuteCallback: func(ec ExecutorContext, _ *a2a.TaskStatusUpdateEvent, _ error) error {
			role = ec.UserContent().Role
			return nil
		},
	}
	executeOnce(t, t.Context(), cfg)
	if role != genai.RoleUser {
		t.Errorf("UserContent().Role = %q, want %q", role, genai.RoleUser)
	}
}
