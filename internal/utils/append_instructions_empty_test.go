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

package utils_test

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
)

// TestAppendInstructions_EmptyAndExistingParts checks that empty strings add
// no part and no config, and that text goes after a last part that is not text.
func TestAppendInstructions_EmptyAndExistingParts(t *testing.T) {
	existingReq := func(text string) *model.LLMRequest {
		return &model.LLMRequest{
			Config: &genai.GenerateContentConfig{
				SystemInstruction: genai.NewContentFromText(text, genai.RoleUser),
			},
		}
	}

	t.Run("empty_string_on_empty_request_leaves_config_nil", func(t *testing.T) {
		req := &model.LLMRequest{}
		utils.AppendInstructions(req, "")
		if req.Config != nil {
			t.Errorf("req.Config is non-nil, want nil")
		}
	})

	t.Run("multiple_empty_strings_on_empty_request_leave_config_nil", func(t *testing.T) {
		req := &model.LLMRequest{}
		utils.AppendInstructions(req, "", "")
		if req.Config != nil {
			t.Errorf("req.Config is non-nil, want nil")
		}
	})

	t.Run("zero_args_on_existing_text_is_noop", func(t *testing.T) {
		req := existingReq("Existing")
		utils.AppendInstructions(req)
		want := []*genai.Part{{Text: "Existing"}}
		if diff := cmp.Diff(want, req.Config.SystemInstruction.Parts); diff != "" {
			t.Errorf("SystemInstruction.Parts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("empty_string_on_existing_text_appends_blank_line", func(t *testing.T) {
		req := existingReq("Existing")
		utils.AppendInstructions(req, "")
		want := []*genai.Part{{Text: "Existing\n\n"}}
		if diff := cmp.Diff(want, req.Config.SystemInstruction.Parts); diff != "" {
			t.Errorf("SystemInstruction.Parts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("empty_string_on_blob_part_is_noop", func(t *testing.T) {
		req := &model.LLMRequest{
			Config: &genai.GenerateContentConfig{
				SystemInstruction: &genai.Content{
					Role:  genai.RoleUser,
					Parts: []*genai.Part{{InlineData: &genai.Blob{Data: []byte("b")}}},
				},
			},
		}
		utils.AppendInstructions(req, "")
		want := []*genai.Part{{InlineData: &genai.Blob{Data: []byte("b")}}}
		if diff := cmp.Diff(want, req.Config.SystemInstruction.Parts); diff != "" {
			t.Errorf("SystemInstruction.Parts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("mixed_empty_and_non_empty_strings_filter_empties", func(t *testing.T) {
		req := &model.LLMRequest{}
		utils.AppendInstructions(req, "", "First", "", "Second", "")
		want := &genai.Content{
			Role:  genai.RoleUser,
			Parts: []*genai.Part{{Text: "First\n\nSecond"}},
		}
		if diff := cmp.Diff(want, req.Config.SystemInstruction); diff != "" {
			t.Errorf("SystemInstruction mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("whitespace_only_string_counts_as_non_empty", func(t *testing.T) {
		req := &model.LLMRequest{}
		utils.AppendInstructions(req, "   ")
		want := &genai.Content{
			Role:  genai.RoleUser,
			Parts: []*genai.Part{{Text: "   "}},
		}
		if diff := cmp.Diff(want, req.Config.SystemInstruction); diff != "" {
			t.Errorf("SystemInstruction mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("non_empty_after_blob_appends_new_part", func(t *testing.T) {
		req := &model.LLMRequest{
			Config: &genai.GenerateContentConfig{
				SystemInstruction: &genai.Content{
					Role:  genai.RoleUser,
					Parts: []*genai.Part{{InlineData: &genai.Blob{Data: []byte("b")}}},
				},
			},
		}
		utils.AppendInstructions(req, "AfterBlob")
		want := []*genai.Part{
			{InlineData: &genai.Blob{Data: []byte("b")}},
			{Text: "AfterBlob"},
		}
		if diff := cmp.Diff(want, req.Config.SystemInstruction.Parts); diff != "" {
			t.Errorf("SystemInstruction.Parts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("nil_request_is_noop", func(t *testing.T) {
		utils.AppendInstructions(nil, "First")
	})

	t.Run("empty_string_on_trailing_nil_part_is_noop", func(t *testing.T) {
		req := &model.LLMRequest{
			Config: &genai.GenerateContentConfig{
				SystemInstruction: &genai.Content{
					Role:  genai.RoleUser,
					Parts: []*genai.Part{{Text: "Earlier"}, nil},
				},
			},
		}
		utils.AppendInstructions(req, "")
		want := []*genai.Part{{Text: "Earlier"}, nil}
		if diff := cmp.Diff(want, req.Config.SystemInstruction.Parts); diff != "" {
			t.Errorf("SystemInstruction.Parts mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("non_empty_after_trailing_nil_part_appends_new_part", func(t *testing.T) {
		req := &model.LLMRequest{
			Config: &genai.GenerateContentConfig{
				SystemInstruction: &genai.Content{
					Role:  genai.RoleUser,
					Parts: []*genai.Part{nil},
				},
			},
		}
		utils.AppendInstructions(req, "AfterNil")
		want := []*genai.Part{nil, {Text: "AfterNil"}}
		if diff := cmp.Diff(want, req.Config.SystemInstruction.Parts); diff != "" {
			t.Errorf("SystemInstruction.Parts mismatch (-want +got):\n%s", diff)
		}
	})
}
