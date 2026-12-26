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

package skilltoolset_test

import (
	"context"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/loadartifactstool"
	"google.golang.org/adk/v2/tool/skilltoolset"
	"google.golang.org/adk/v2/tool/skilltoolset/skill"
)

type mockSource struct {
	skill.Source
	frontmatters []*skill.Frontmatter
}

func (m *mockSource) ListFrontmatters(ctx context.Context) ([]*skill.Frontmatter, error) {
	return m.frontmatters, nil
}

func TestProcessRequest(t *testing.T) {
	source := &mockSource{
		frontmatters: []*skill.Frontmatter{
			{
				Name:        "skill0",
				Description: "description0",
			},
			{
				Name:          "skill1",
				Description:   "description1",
				Compatibility: "...",
				Metadata: map[string]string{
					"flag1": "key1",
					"flag2": "key2",
				},
			},
		},
	}
	ts, err := skilltoolset.New(t.Context(), skilltoolset.Config{Source: source})
	if err != nil {
		t.Fatalf("skilltoolset.New failed: %v", err)
	}
	req := &model.LLMRequest{}

	err = ts.ProcessRequest(nil, req)
	if err != nil {
		t.Fatalf("ProcessRequest failed: %v", err)
	}
	if req.Config == nil {
		t.Fatalf("ProcessRequest: req.Config is nil")
	}
	if req.Config.SystemInstruction == nil {
		t.Fatalf("ProcessRequest: req.Config.SystemInstruction is nil")
	}
	if len(req.Config.SystemInstruction.Parts) != 1 {
		t.Fatalf("ProcessRequest: got %d parts, expected 1", len(req.Config.SystemInstruction.Parts))
	}
	gotText := req.Config.SystemInstruction.Parts[0].Text
	for _, want := range []string{"SKILL.md", "skills", "<available_skills>", "skill0", "description1"} {
		if !strings.Contains(gotText, want) {
			t.Errorf("ProcessRequest: got %q, want to contain %q", gotText, want)
		}
	}
}

func TestProcessRequest_NoSkills(t *testing.T) {
	ts, err := skilltoolset.New(t.Context(), skilltoolset.Config{Source: &mockSource{}})
	if err != nil {
		t.Fatalf("skilltoolset.New failed: %v", err)
	}
	req := &model.LLMRequest{}

	err = ts.ProcessRequest(nil, req)
	if err != nil {
		t.Fatalf("ProcessRequest failed: %v", err)
	}
	if req.Config != nil && req.Config.SystemInstruction != nil && len(req.Config.SystemInstruction.Parts) > 0 {
		t.Errorf("ProcessRequest: got %d parts, expected 0", len(req.Config.SystemInstruction.Parts))
	}
}

func TestNew_MissingSource(t *testing.T) {
	_, err := skilltoolset.New(t.Context(), skilltoolset.Config{})
	if err == nil {
		t.Errorf("skilltoolset.New: expected error when source is missing")
	}
}

func TestTools(t *testing.T) {
	toolset, err := skilltoolset.New(t.Context(), skilltoolset.Config{Source: &mockSource{}})
	if err != nil {
		t.Fatalf("skilltoolset.New failed: %v", err)
	}

	tools, err := toolset.Tools(nil)
	if err != nil {
		t.Fatalf("Tools failed: %v", err)
	}
	var got []string
	for _, t := range tools {
		got = append(got, t.Name())
	}
	want := []string{"list_skills", "load_skill", "load_skill_resource"}
	if diff := cmp.Diff(want, got, cmpopts.SortSlices(func(a, b string) bool { return a < b })); diff != "" {
		t.Errorf("Tools result mismatch (-want +got):\n%s", diff)
	}
}

type artifactsToolset struct{}

func (artifactsToolset) Name() string { return "artifacts" }

func (artifactsToolset) Tools(agent.ReadonlyContext) ([]tool.Tool, error) {
	return []tool.Tool{loadartifactstool.New()}, nil
}

// Both tools append the file they load to the request, so the one that runs
// second has to find its call before the content that the first one appended.
func TestLoadSkillResourceTogetherWithLoadArtifacts(t *testing.T) {
	const skillImage, artifactImage = "\x89PNG\r\n\x1a\nskill", "\x89PNG\r\n\x1a\nartifact"
	source, err := skill.NewInMemorySource(skill.InMemorySkill{
		Frontmatter: &skill.Frontmatter{Name: "brand", Description: "Brand assets."},
		Resources:   map[string][]byte{"assets/logo.png": []byte(skillImage)},
	})
	if err != nil {
		t.Fatalf("NewInMemorySource failed: %v", err)
	}
	skills, err := skilltoolset.New(t.Context(), skilltoolset.Config{Source: source})
	if err != nil {
		t.Fatalf("skilltoolset.New failed: %v", err)
	}

	tests := []struct {
		name     string
		toolsets []tool.Toolset
	}{
		{name: "load_skill_resource first", toolsets: []tool.Toolset{skills, artifactsToolset{}}},
		{name: "load_artifacts first", toolsets: []tool.Toolset{artifactsToolset{}, skills}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			llm := &testutil.MockModel{Responses: []*genai.Content{
				genai.NewContentFromParts([]*genai.Part{
					genai.NewPartFromFunctionCall("load_skill_resource", map[string]any{"skill_name": "brand", "resource_path": "assets/logo.png"}),
					genai.NewPartFromFunctionCall("load_artifacts", map[string]any{"artifact_names": []any{"photo.png"}}),
				}, genai.RoleModel),
				genai.NewContentFromText("Two images.", genai.RoleModel),
			}}
			a, err := llmagent.New(llmagent.Config{Name: "designer", Model: llm, Toolsets: tc.toolsets})
			if err != nil {
				t.Fatalf("llmagent.New failed: %v", err)
			}
			artifacts := artifact.InMemoryService()
			if _, err := artifacts.Save(t.Context(), &artifact.SaveRequest{
				AppName: "app", UserID: "user", SessionID: "session", FileName: "photo.png",
				Part: genai.NewPartFromBytes([]byte(artifactImage), "image/png"),
			}); err != nil {
				t.Fatalf("Save failed: %v", err)
			}
			r, err := runner.New(runner.Config{
				AppName:           "app",
				Agent:             a,
				SessionService:    session.InMemoryService(),
				ArtifactService:   artifacts,
				AutoCreateSession: true,
			})
			if err != nil {
				t.Fatalf("runner.New failed: %v", err)
			}
			for _, err := range r.Run(t.Context(), "user", "session", genai.NewContentFromText("Compare them.", genai.RoleUser), agent.RunConfig{}) {
				if err != nil {
					t.Fatalf("Run failed: %v", err)
				}
			}

			if len(llm.Requests) != 2 {
				t.Fatalf("model got %d requests, want 2", len(llm.Requests))
			}
			var got []string
			for _, c := range llm.Requests[1].Contents {
				for _, p := range c.Parts {
					if p.InlineData != nil {
						got = append(got, string(p.InlineData.Data))
					}
				}
			}
			if diff := cmp.Diff([]string{artifactImage, skillImage}, got, cmpopts.SortSlices(strings.Compare)); diff != "" {
				t.Errorf("files in the second request mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
