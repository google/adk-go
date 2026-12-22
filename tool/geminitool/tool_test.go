// Copyright 2025 Google LLC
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

package geminitool_test

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool/geminitool"
)

func TestGeminiTool_ProcessRequest(t *testing.T) {
	testCases := []struct {
		name      string
		inputTool *genai.Tool
		req       *model.LLMRequest
		wantTools []*genai.Tool
		wantErr   bool
	}{
		{
			name: "add to empty request",
			inputTool: &genai.Tool{
				GoogleSearch: &genai.GoogleSearch{},
			},
			req: &model.LLMRequest{},
			wantTools: []*genai.Tool{
				{GoogleSearch: &genai.GoogleSearch{}},
			},
		},
		{
			name: "add to existing tools",
			inputTool: &genai.Tool{
				GoogleSearch: &genai.GoogleSearch{},
			},
			req: &model.LLMRequest{
				Config: &genai.GenerateContentConfig{
					Tools: []*genai.Tool{
						{
							GoogleMaps: &genai.GoogleMaps{},
						},
					},
				},
			},
			wantTools: []*genai.Tool{
				{GoogleMaps: &genai.GoogleMaps{}},
				{GoogleSearch: &genai.GoogleSearch{}},
			},
		},
		{
			name:    "error on nil request",
			wantErr: true,
		},
	}

	for _, tt := range testCases {
		t.Run(tt.name, func(t *testing.T) {
			geminiTool := geminitool.New("test_tool", "test_description", tt.inputTool)

			requestProcessor, ok := geminiTool.(toolinternal.RequestProcessor)
			if !ok {
				t.Fatal("geminiTool does not implement RequestProcessor")
			}

			err := requestProcessor.ProcessRequest(nil, tt.req)
			if (err != nil) != tt.wantErr {
				t.Fatalf("ProcessRequest() error = %v, wantErr %v", err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}

			if diff := cmp.Diff(tt.wantTools, tt.req.Config.Tools); diff != "" {
				t.Errorf("ProcessRequest returned unexpected tools (-want +got):\n%s", diff)
			}
		})
	}
}

func TestBuiltInTools_ProcessRequest_NilRequest(t *testing.T) {
	tools := []struct {
		name string
		tool toolinternal.RequestProcessor
	}{
		{"GoogleSearch", geminitool.GoogleSearch{}},
		{"GoogleMaps", geminitool.GoogleMaps{}},
		{"UrlContext", geminitool.UrlContext{}},
	}
	for _, tt := range tools {
		t.Run(tt.name, func(t *testing.T) {
			if err := tt.tool.ProcessRequest(nil, nil); err == nil {
				t.Fatalf("%s.ProcessRequest(nil, nil) = nil, want error", tt.name)
			}
		})
	}
}

func TestGoogleSearch_ProcessRequest_Gemini1(t *testing.T) {
	testCases := []struct {
		name    string
		req     *model.LLMRequest
		wantErr bool
	}{
		{
			name: "no existing tools succeeds",
			req: &model.LLMRequest{
				Model: "gemini-1.5-flash",
			},
			wantErr: false,
		},
		{
			name: "existing Config.Tools fails",
			req: &model.LLMRequest{
				Model: "gemini-1.5-flash",
				Config: &genai.GenerateContentConfig{
					Tools: []*genai.Tool{{EnterpriseWebSearch: &genai.EnterpriseWebSearch{}}},
				},
			},
			wantErr: true,
		},
		{
			name: "existing req.Tools fails",
			req: &model.LLMRequest{
				Model: "gemini-1.5-flash",
				Tools: map[string]any{"fn": struct{}{}},
			},
			wantErr: true,
		},
	}
	for _, tt := range testCases {
		t.Run(tt.name, func(t *testing.T) {
			err := (geminitool.GoogleSearch{}).ProcessRequest(nil, tt.req)
			if (err != nil) != tt.wantErr {
				t.Fatalf("GoogleSearch.ProcessRequest() error = %v, wantErr %v", err, tt.wantErr)
			}
		})
	}
}
