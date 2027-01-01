// Copyright 2027 Google LLC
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

package console

import (
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

func TestConsoleDefaultsArtifactAndMemoryServices(t *testing.T) {
	var saveErr, searchErr error
	var called bool
	probe, err := functiontool.New(functiontool.Config{Name: "probe"},
		func(ctx agent.Context, _ struct{}) (struct{}, error) {
			if ctx.Artifacts() != nil {
				called = true
				_, saveErr = ctx.Artifacts().Save(ctx, "report.txt", genai.NewPartFromText("report"))
			}
			_, searchErr = ctx.SearchMemory(ctx, "report")
			return struct{}{}, nil
		})
	if err != nil {
		t.Fatalf("functiontool.New() error = %v", err)
	}
	a, err := llmagent.New(llmagent.Config{
		Name:  "test",
		Tools: []tool.Tool{probe},
		Model: &testutil.MockModel{Responses: []*genai.Content{
			genai.NewContentFromFunctionCall("probe", map[string]any{}, genai.RoleModel),
			genai.NewContentFromText("done", genai.RoleModel),
		}},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	config := &launcher.Config{AgentLoader: agent.NewSingleLoader(a)}

	runConsole(t, config, "hi\n", "-streaming_mode", "none")

	if !called {
		t.Error("the tool had no artifact service")
	} else if saveErr != nil {
		t.Errorf("Artifacts().Save() error = %v", saveErr)
	}
	if searchErr != nil {
		t.Errorf("SearchMemory() error = %v", searchErr)
	}
}
