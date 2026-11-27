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

//go:build unix

package bashtool_test

import (
	"context"
	"fmt"
	"iter"
	"log"
	"os"
	"path/filepath"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/bashtool"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

// A command outside the allowlist is answered at once. An allowed command
// waits for the user: the run ends with a confirmation request, and the next
// run, which carries the user's answer, runs the command. The model here is
// scripted.
func Example_confirmation() {
	ctx := context.Background()
	workspace, err := os.MkdirTemp("", "workspace")
	if err != nil {
		log.Fatal(err)
	}
	defer func() {
		if err := os.RemoveAll(workspace); err != nil {
			log.Fatal(err)
		}
	}()
	if err := os.WriteFile(filepath.Join(workspace, "notes.txt"), []byte("buy milk\n"), 0o644); err != nil {
		log.Fatal(err)
	}

	bash, err := bashtool.New(bashtool.Config{
		Workspace:              workspace,
		AllowedCommandPrefixes: []string{"ls", "cat"},
	})
	if err != nil {
		log.Fatal(err)
	}
	a, err := llmagent.New(llmagent.Config{
		Name: "shell_assistant",
		Model: &bashCallingModel{replies: []*genai.Part{
			genai.NewPartFromFunctionCall("execute_bash", map[string]any{"command": "rm notes.txt"}),
			genai.NewPartFromFunctionCall("execute_bash", map[string]any{"command": "cat notes.txt"}),
			genai.NewPartFromText("The note says: buy milk."),
		}},
		Tools: []tool.Tool{bash},
	})
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.NewInMemory("app", a)
	if err != nil {
		log.Fatal(err)
	}

	var confirmationID string
	msg := genai.NewContentFromText("What does notes.txt say?", genai.RoleUser)
	for ev, err := range r.Run(ctx, "user", "session", msg, agent.RunConfig{}) {
		if err != nil {
			log.Fatal(err)
		}
		for _, p := range eventParts(ev) {
			if p.FunctionResponse != nil {
				printBashResult(p.FunctionResponse.Response)
			}
			fc := p.FunctionCall
			if fc == nil || fc.Name != toolconfirmation.FunctionCallName {
				continue
			}
			confirmationID = fc.ID
			original, err := toolconfirmation.OriginalCallFrom(fc)
			if err != nil {
				log.Fatal(err)
			}
			fmt.Printf("confirm? %v\n", original.Args["command"])
		}
	}

	approval := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
		ID:       confirmationID,
		Name:     toolconfirmation.FunctionCallName,
		Response: map[string]any{"confirmed": true},
	}}}}
	for ev, err := range r.Run(ctx, "user", "session", approval, agent.RunConfig{}) {
		if err != nil {
			log.Fatal(err)
		}
		for _, p := range eventParts(ev) {
			if p.FunctionResponse != nil {
				printBashResult(p.FunctionResponse.Response)
			}
		}
		if ev.IsFinalResponse() && ev.Content != nil && ev.Content.Parts[0].Text != "" {
			fmt.Println("answer:", ev.Content.Parts[0].Text)
		}
	}
	// Output:
	// error: Command blocked. Permitted prefixes are: ls, cat
	// error: This tool call requires confirmation, please approve or reject.
	// confirm? cat notes.txt
	// returncode: 0, stdout: "buy milk\n", stderr: "<no stderr captured>"
	// answer: The note says: buy milk.
}

// eventParts returns the parts of ev's content, or nil when it has none.
func eventParts(ev *session.Event) []*genai.Part {
	if ev.Content == nil {
		return nil
	}
	return ev.Content.Parts
}

// printBashResult prints an execute_bash result: its error text, or the
// command's exit status and output.
func printBashResult(res map[string]any) {
	if msg, ok := res["error"]; ok {
		fmt.Println("error:", msg)
		return
	}
	fmt.Printf("returncode: %v, stdout: %q, stderr: %q\n", res["returncode"], res["stdout"], res["stderr"])
}

// bashCallingModel answers each request with its next reply.
type bashCallingModel struct {
	replies []*genai.Part
}

func (*bashCallingModel) Name() string { return "scripted" }

func (*bashCallingModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *bashCallingModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		if len(m.replies) == 0 {
			yield(nil, fmt.Errorf("bashCallingModel: no reply left"))
			return
		}
		part := m.replies[0]
		m.replies = m.replies[1:]
		yield(&model.LLMResponse{Content: genai.NewContentFromParts([]*genai.Part{part}, genai.RoleModel)}, nil)
	}
}
