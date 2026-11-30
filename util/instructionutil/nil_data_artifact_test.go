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

package instructionutil_test

import (
	"sync"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/util/instructionutil"
)

// TestInjectSessionState_NilDataArtifacts checks that artifact placeholders
// whose stored inline data has nil Data render a notice naming the artifact
// and its MIME type, in the agent's instructions and in concurrent
// InjectSessionState calls, while Gemini-inline types and empty non-nil data
// render as "".
func TestInjectSessionState_NilDataArtifacts(t *testing.T) {
	artifacts := artifact.InMemoryService()
	for _, item := range []struct {
		fileName string
		part     *genai.Part
	}{
		{
			fileName: "user:notes.txt",
			part:     genai.NewPartFromBytes([]byte("decoded text"), ""),
		},
		{
			fileName: "missing_bytes.bin",
			part:     &genai.Part{InlineData: &genai.Blob{MIMEType: " ; charset=utf-8", Data: nil}},
		},
		{
			fileName: "nil_text.txt",
			part:     &genai.Part{InlineData: &genai.Blob{MIMEType: "Text/Plain; charset=utf-8", Data: nil}},
		},
		{
			fileName: "nil_image.png",
			part:     &genai.Part{InlineData: &genai.Blob{MIMEType: "IMAGE/PNG", Data: nil}},
		},
		{
			fileName: "zero_bytes.bin",
			part:     &genai.Part{InlineData: &genai.Blob{MIMEType: "application/zip", Data: []byte{}}},
		},
	} {
		if _, err := artifacts.Save(t.Context(), &artifact.SaveRequest{
			AppName:   appName,
			UserID:    userID,
			SessionID: sessionID,
			FileName:  item.fileName,
			Part:      item.part,
		}); err != nil {
			t.Fatalf("Save(%q) error = %v", item.fileName, err)
		}
	}

	const (
		globalTemplate        = "Global={artifact.user:notes.txt}|Nil={artifact.missing_bytes.bin}"
		instructionTemplate   = "NilText={artifact.nil_text.txt}|NilImg={artifact.nil_image.png}|Zero={artifact.zero_bytes.bin}"
		wantGlobal            = "Global=decoded text|Nil=[Artifact: missing_bytes.bin, type: application/octet-stream. No inline data was provided.]"
		wantInstruction       = "NilText=[Artifact: nil_text.txt, type: text/plain. No inline data was provided.]|NilImg=|Zero="
		wantSystemInstruction = wantGlobal + "\n\n" + wantInstruction + "\n\nYou are an agent. Your internal name is \"nil_data_agent\"."
		workers               = 16
	)

	type callResult struct {
		got string
		err error
	}

	var (
		called               bool
		gotSystemInstruction string
	)
	a, err := llmagent.New(llmagent.Config{
		Name: "nil_data_agent",
		Model: &testutil.MockModel{Responses: []*genai.Content{
			genai.NewContentFromText("done", genai.RoleModel),
		}},
		GlobalInstruction: globalTemplate,
		Instruction:       instructionTemplate,
		BeforeModelCallbacks: []llmagent.BeforeModelCallback{func(ctx agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
			called = true
			if req.Config == nil || req.Config.SystemInstruction == nil {
				t.Fatal("req.Config.SystemInstruction = nil, want non-nil")
			}
			if gotParts := len(req.Config.SystemInstruction.Parts); gotParts != 1 {
				t.Fatalf("len(req.Config.SystemInstruction.Parts) = %d, want 1", gotParts)
			}
			gotSystemInstruction = req.Config.SystemInstruction.Parts[0].Text

			results := make([]callResult, workers)
			var wg sync.WaitGroup
			for i := range workers {
				wg.Go(func() {
					results[i].got, results[i].err = instructionutil.InjectSessionState(ctx, instructionTemplate)
				})
			}
			wg.Wait()
			for i, res := range results {
				if res.err != nil {
					t.Errorf("worker %d: InjectSessionState() error = %v, want nil", i, res.err)
				}
				if res.got != wantInstruction {
					t.Errorf("worker %d: InjectSessionState() = %q, want %q", i, res.got, wantInstruction)
				}
			}
			return nil, nil
		}},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}

	sessions := session.InMemoryService()
	if _, err := sessions.Create(t.Context(), &session.CreateRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	}); err != nil {
		t.Fatalf("sessions.Create() error = %v", err)
	}

	r, err := runner.New(runner.Config{
		AppName:         appName,
		Agent:           a,
		SessionService:  sessions,
		ArtifactService: artifacts,
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}

	for _, err := range r.Run(t.Context(), userID, sessionID, genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("r.Run() error = %v", err)
		}
	}

	if !called {
		t.Fatal("BeforeModelCallback was never called")
	}
	if gotSystemInstruction != wantSystemInstruction {
		t.Errorf("SystemInstruction.Parts[0].Text = %q, want %q", gotSystemInstruction, wantSystemInstruction)
	}
}
