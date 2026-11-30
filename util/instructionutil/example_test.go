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
	"context"
	"fmt"
	"iter"
	"log"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/util/instructionutil"
)

type inspectingModel struct{}

func (inspectingModel) Name() string { return "inspecting-model" }

func (inspectingModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (inspectingModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	if req.Config != nil && req.Config.SystemInstruction != nil && len(req.Config.SystemInstruction.Parts) > 0 {
		sys := req.Config.SystemInstruction.Parts[0].Text
		if before, _, ok := strings.Cut(sys, "\n\nYou are an agent."); ok {
			sys = before
		}
		fmt.Println(sys)
	}
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(&model.LLMResponse{
			Content:      genai.NewContentFromText("done", genai.RoleModel),
			FinishReason: genai.FinishReasonStop,
		}, nil)
	}
}

// InjectSessionState resolves state and artifact placeholders inside an
// InstructionProvider while leaving JSON examples and $ or \ escaped braces
// untouched.
func ExampleInjectSessionState() {
	ctx := context.Background()
	artifacts := artifact.InMemoryService()

	for _, item := range []struct {
		name string
		part *genai.Part
	}{
		{
			name: "guide.txt",
			part: genai.NewPartFromText("Cite primary sources."),
		},
		{
			name: "empty_notes.txt",
			part: &genai.Part{InlineData: &genai.Blob{MIMEType: "text/plain", Data: nil}},
		},
	} {
		if _, err := artifacts.Save(ctx, &artifact.SaveRequest{
			AppName:   "app",
			UserID:    "alice",
			SessionID: "s1",
			FileName:  item.name,
			Part:      item.part,
		}); err != nil {
			log.Fatal(err)
		}
	}

	sessions := session.InMemoryService()
	if _, err := sessions.Create(ctx, &session.CreateRequest{
		AppName:   "app",
		UserID:    "alice",
		SessionID: "s1",
		State: map[string]any{
			"topic":      "orbital mechanics",
			"app:env":    "prod",
			"user:style": "concise",
		},
	}); err != nil {
		log.Fatal(err)
	}

	const tmpl = `Topic: {topic} | Env: {app:env} | Style: {user:style} | Step: {temp:step}
Optional missing: [{missing_key?}] [{artifact.missing.txt?}]
Guide: {artifact.guide.txt}
Nil data notice: {artifact.empty_notes.txt}
Literals: {"status": "ok"} ${API_URL} \{raw_brace}`

	a, err := llmagent.New(llmagent.Config{
		Name:  "researcher",
		Model: inspectingModel{},
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{
			func(cb agent.Context) (*genai.Content, error) {
				return nil, cb.State().Set("temp:step", 1)
			},
		},
		InstructionProvider: func(rctx agent.ReadonlyContext) (string, error) {
			return instructionutil.InjectSessionState(rctx, tmpl)
		},
	})
	if err != nil {
		log.Fatal(err)
	}

	r, err := runner.New(runner.Config{
		AppName:         "app",
		Agent:           a,
		SessionService:  sessions,
		ArtifactService: artifacts,
	})
	if err != nil {
		log.Fatal(err)
	}

	msg := genai.NewContentFromText("Summarize.", genai.RoleUser)
	for _, err := range r.Run(ctx, "alice", "s1", msg, agent.RunConfig{}) {
		if err != nil {
			log.Fatal(err)
		}
	}
	// Output:
	// Topic: orbital mechanics | Env: prod | Style: concise | Step: 1
	// Optional missing: [] []
	// Guide: Cite primary sources.
	// Nil data notice: [Artifact: empty_notes.txt, type: text/plain. No inline data was provided.]
	// Literals: {"status": "ok"} ${API_URL} \{raw_brace}
}
