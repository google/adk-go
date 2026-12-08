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
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/fileuri"
	"google.golang.org/adk/v2/session"
)

// modelFileParts runs one caller message through an executor over an LLM
// agent and returns, for each part of the model's request that came from a
// file, its FileData URI or its text.
func modelFileParts(t *testing.T, config ExecutorConfig, parts ...*a2a.Part) []string {
	t.Helper()
	llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("ok", genai.RoleModel)}}
	ag, err := llmagent.New(llmagent.Config{Name: "agent", Model: llm})
	if err != nil {
		t.Fatal(err)
	}
	config.RunnerConfig = runner.Config{AppName: "app", Agent: ag, SessionService: session.InMemoryService()}
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	msg := a2a.NewMessageForTask(a2a.MessageRoleUser, task, append([]*a2a.Part{a2a.NewTextPart("summarize")}, parts...)...)
	reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: msg, StoredTask: task}
	for _, err := range NewExecutor(config).Execute(t.Context(), reqCtx) {
		if err != nil {
			t.Fatalf("Execute() error = %v", err)
		}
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
			case p.Text != "" && p.Text != "summarize":
				got = append(got, p.Text)
			}
		}
	}
	return got
}

// allowAllEnv names the environment variable that widens the default policy.
const allowAllEnv = "ADK_A2A_ALLOW_ALL_FILE_URIS"

func placeholderFor(mimeType string) string {
	return `[A2A file reference not loaded: name="", mime="` + mimeType + `"]`
}

func TestExecutor_FileURIPolicy(t *testing.T) {
	pdf := func(uri string) *a2a.Part { return a2a.NewFileURLPart(a2a.URL(uri), "application/pdf") }
	denied := placeholderFor("application/pdf")

	t.Run("default denies every URI", func(t *testing.T) {
		t.Setenv(allowAllEnv, "")
		for _, uri := range []string{
			"gs://other-bucket/sessions/s1/report.pdf",
			"https://files.example.com/report.pdf",
			"files/abc123",
			"artifact://apps/app/users/u/artifacts/f/versions/1",
		} {
			got := modelFileParts(t, ExecutorConfig{}, pdf(uri))
			if diff := cmp.Diff([]string{denied}, got); diff != "" {
				t.Errorf("%s: model request (-want +got):\n%s", uri, diff)
			}
		}
	})

	t.Run("env var allows all", func(t *testing.T) {
		t.Setenv(allowAllEnv, "true")
		got := modelFileParts(t, ExecutorConfig{}, pdf("gs://bucket-a/a.pdf"), pdf("file:///etc/passwd"))
		if diff := cmp.Diff([]string{"gs://bucket-a/a.pdf", denied}, got); diff != "" {
			t.Errorf("model request (-want +got):\n%s", diff)
		}
	})

	t.Run("prefixes admit their URIs only", func(t *testing.T) {
		t.Setenv(allowAllEnv, "true")
		policy, err := fileuri.AllowPrefixes("gs://shared-docs/public/")
		if err != nil {
			t.Fatal(err)
		}
		got := modelFileParts(t, ExecutorConfig{FileURIPolicy: policy},
			pdf("gs://shared-docs/public/a.pdf"), pdf("gs://shared-docs/private/a.pdf"))
		if diff := cmp.Diff([]string{"gs://shared-docs/public/a.pdf", denied}, got); diff != "" {
			t.Errorf("model request (-want +got):\n%s", diff)
		}
	})

	toFileData := func(_ context.Context, _ a2a.Event, part *a2a.Part) (*genai.Part, error) {
		if url := part.URL(); url != "" {
			return &genai.Part{FileData: &genai.FileData{FileURI: string(url), MIMEType: part.MediaType}}, nil
		}
		return ToGenAIPart(part)
	}

	t.Run("a converter without a policy keeps its file parts", func(t *testing.T) {
		t.Setenv(allowAllEnv, "")
		got := modelFileParts(t, ExecutorConfig{A2APartConverter: toFileData}, pdf("gs://bucket-a/a.pdf"))
		if diff := cmp.Diff([]string{"gs://bucket-a/a.pdf"}, got); diff != "" {
			t.Errorf("model request (-want +got):\n%s", diff)
		}
	})

	t.Run("a policy checks a converter's file parts", func(t *testing.T) {
		policy, err := fileuri.AllowPrefixes("gs://bucket-a/")
		if err != nil {
			t.Fatal(err)
		}
		got := modelFileParts(t, ExecutorConfig{A2APartConverter: toFileData, FileURIPolicy: policy},
			pdf("gs://bucket-a/a.pdf"), pdf("gs://bucket-b/b.pdf"))
		if diff := cmp.Diff([]string{"gs://bucket-a/a.pdf", denied}, got); diff != "" {
			t.Errorf("model request (-want +got):\n%s", diff)
		}
	})
}

func TestCheckContent_FunctionResponseFiles(t *testing.T) {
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
	msg := a2a.NewMessage(a2a.MessageRoleUser, frPart)

	content, err := convertMessage(t.Context(), msg, nil)
	if err != nil {
		t.Fatalf("convertMessage() error = %v", err)
	}
	checkContent(t.Context(), content, nil, nil)
	fr := content.Parts[0].FunctionResponse
	if fr == nil || fr.Name != "fetch" || len(fr.Parts) != 0 {
		t.Errorf("checkContent() function response = %+v, want it without its file part", fr)
	}
}
