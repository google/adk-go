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

package gemini

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"iter"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/httprr"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/internal/version"
	"google.golang.org/adk/v2/internal/version/versiontest"
	"google.golang.org/adk/v2/model"
)

//go:generate go test -httprecord=testdata/.*\.httprr

func TestModel_Generate(t *testing.T) {
	tests := []struct {
		name      string
		modelName string
		req       *model.LLMRequest
		want      *model.LLMResponse
		wantErr   bool
	}{
		{
			name:      "ok",
			modelName: "gemini-2.5-flash",
			req: &model.LLMRequest{
				Contents: genai.Text("What is the capital of France? One word."),
				Config: &genai.GenerateContentConfig{
					Temperature: new(float32),
				},
			},
			want: &model.LLMResponse{
				Content: genai.NewContentFromText("Paris", genai.RoleModel),
				UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
					CandidatesTokenCount:    1,
					CandidatesTokensDetails: nil,
					PromptTokenCount:        11,
					PromptTokensDetails:     []*genai.ModalityTokenCount{{Modality: "TEXT", TokenCount: 11}},
					ThoughtsTokenCount:      34,
					TotalTokenCount:         46,
				},
				ModelVersion: "gemini-2.5-flash",
				FinishReason: "STOP",
			},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			httpRecordFilename := filepath.Join("testdata", strings.ReplaceAll(t.Name(), "/", "_")+".httprr")

			testModel, err := NewModel(t.Context(), tt.modelName, testutil.NewGeminiTestClientConfig(t, httpRecordFilename))
			if err != nil {
				t.Fatal(err)
			}

			for got, err := range testModel.GenerateContent(t.Context(), tt.req, false) {
				if (err != nil) != tt.wantErr {
					t.Errorf("Model.Generate() error = %v, wantErr %v", err, tt.wantErr)
					return
				}
				if diff := cmp.Diff(tt.want, got, cmpopts.IgnoreFields(model.LLMResponse{}, "AvgLogprobs")); diff != "" {
					t.Errorf("Model.Generate() = %v, want %v\ndiff(-want +got):\n%v", got, tt.want, diff)
				}
			}
		})
	}
}

func TestModel_GenerateStream(t *testing.T) {
	tests := []struct {
		name      string
		modelName string
		req       *model.LLMRequest
		want      string
		wantErr   bool
	}{
		{
			name:      "ok",
			modelName: "gemini-2.5-flash",
			req: &model.LLMRequest{
				Contents: genai.Text("What is the capital of France? One word."),
				Config: &genai.GenerateContentConfig{
					Temperature: new(float32),
				},
			},
			want: "Paris",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			httpRecordFilename := filepath.Join("testdata", strings.ReplaceAll(t.Name(), "/", "_")+".httprr")

			model, err := NewModel(t.Context(), tt.modelName, testutil.NewGeminiTestClientConfig(t, httpRecordFilename))
			if err != nil {
				t.Fatal(err)
			}

			// Transforms the stream into strings, concatenating the text value of the response parts
			got, err := readResponse(model.GenerateContent(t.Context(), tt.req, true))
			if (err != nil) != tt.wantErr {
				t.Errorf("Model.GenerateStream() error = %v, wantErr %v", err, tt.wantErr)
				return
			}

			if diff := cmp.Diff(tt.want, got.PartialText); diff != "" {
				t.Errorf("Model.GenerateStream() = %v, want %v\ndiff(-want +got):\n%v", got.PartialText, tt.want, diff)
			}
			// Since we are expecting GenerateStream to aggregate partial events, the text should be the same
			if diff := cmp.Diff(tt.want, got.FinalText); diff != "" {
				t.Errorf("Model.GenerateStream() = %v, want %v\ndiff(-want +got):\n%v", got.FinalText, tt.want, diff)
			}
		})
	}
}

func TestModel_GeneratePreservesEmptyTextForTrailingThoughtSignature(t *testing.T) {
	signature := []byte("trailing-signature")
	aggregator := llminternal.NewStreamingResponseAggregator()
	chunks := []*genai.GenerateContentResponse{
		{
			Candidates: []*genai.Candidate{{
				Content: &genai.Content{
					Role:  genai.RoleModel,
					Parts: []*genai.Part{{Text: "Hel"}},
				},
			}},
		},
		{
			Candidates: []*genai.Candidate{{
				Content: &genai.Content{
					Role:  genai.RoleModel,
					Parts: []*genai.Part{{Text: "lo"}},
				},
			}},
		},
		{
			Candidates: []*genai.Candidate{{
				Content: &genai.Content{
					Role: genai.RoleModel,
					Parts: []*genai.Part{{
						Text:             "",
						ThoughtSignature: signature,
					}},
				},
				FinishReason: genai.FinishReasonStop,
			}},
		},
	}
	for _, chunk := range chunks {
		for _, err := range aggregator.ProcessResponse(t.Context(), chunk) {
			if err != nil {
				t.Fatalf("ProcessResponse() error = %v", err)
			}
		}
	}
	aggregated := aggregator.Close()
	if aggregated == nil || aggregated.Content == nil {
		t.Fatal("Close() returned no content")
	}
	if got, want := len(aggregated.Content.Parts), 2; got != want {
		t.Fatalf("len(aggregated.Content.Parts) = %d, want %d", got, want)
	}
	if got, want := aggregated.Content.Parts[0].Text, "Hello"; got != want {
		t.Fatalf("aggregated text = %q, want %q", got, want)
	}
	if got := aggregated.Content.Parts[1].ThoughtSignature; !cmp.Equal(got, signature) {
		t.Fatalf("trailing thought signature mismatch: got %q", got)
	}

	var requestBody []byte
	transport := roundTripFunc(func(req *http.Request) (*http.Response, error) {
		var err error
		requestBody, err = io.ReadAll(req.Body)
		if err != nil {
			return nil, err
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": {"application/json"}},
			Body: io.NopCloser(strings.NewReader(
				`{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`,
			)),
		}, nil
	})
	testModel, err := NewModel(t.Context(), "gemini-3-flash-preview", &genai.ClientConfig{
		Backend:    genai.BackendVertexAI,
		Project:    "test-project",
		Location:   "eu",
		HTTPClient: &http.Client{Transport: transport},
	})
	if err != nil {
		t.Fatalf("NewModel() error = %v", err)
	}
	req := &model.LLMRequest{
		Contents: []*genai.Content{
			aggregated.Content,
			genai.NewContentFromText("Continue", genai.RoleUser),
		},
	}
	for _, err := range testModel.GenerateContent(t.Context(), req, false) {
		if err != nil {
			t.Fatalf("GenerateContent() error = %v", err)
		}
	}

	var payload struct {
		Contents []struct {
			Parts []map[string]any `json:"parts"`
		} `json:"contents"`
	}
	if err := json.Unmarshal(requestBody, &payload); err != nil {
		t.Fatalf("json.Unmarshal(request body) error = %v", err)
	}
	if got, want := len(payload.Contents), 2; got != want {
		t.Fatalf("request contents count = %d, want %d", got, want)
	}
	parts := payload.Contents[0].Parts
	if got, want := len(parts), 2; got != want {
		t.Fatalf("model history parts count = %d, want %d", got, want)
	}
	if got, want := parts[0]["text"], any("Hello"); got != want {
		t.Errorf("serialized answer text = %#v, want %#v", got, want)
	}
	if got, ok := parts[1]["text"]; !ok || got != "" {
		t.Errorf("serialized trailing part text = %#v, present = %t; want present empty text", got, ok)
	}
	if _, ok := parts[1]["thoughtSignature"]; !ok {
		t.Error("serialized trailing part lost thoughtSignature")
	}
}

func TestConfigPreservingEmptyTextThoughtSignatures(t *testing.T) {
	providerCalls := 0
	originalProvider := func(body map[string]any) map[string]any {
		providerCalls++
		body["providerMarker"] = true
		return body
	}
	original := &genai.GenerateContentConfig{HTTPOptions: &genai.HTTPOptions{
		ExtrasRequestProvider: originalProvider,
	}}
	configured := configPreservingEmptyTextThoughtSignatures(original, nil)

	parts := []any{
		map[string]any{"text": "Hello", "thoughtSignature": "first"},
		map[string]any{"thoughtSignature": "second"},
		map[string]any{"functionCall": map[string]any{"name": "tool"}, "thoughtSignature": "tool-signature"},
		map[string]any{"text": "ordinary"},
		map[string]any{"thought": true, "thoughtSignature": "thought-only"},
		map[string]any{"thought": true},
		map[string]any{"speechMetadata": map[string]any{"speaker": "speaker-1"}, "thoughtSignature": "speech"},
		map[string]any{"audioMetadata": map[string]any{"endOffset": "1s"}, "thoughtSignature": "audio"},
		map[string]any{"documentMetadata": map[string]any{"startPage": 1}, "thoughtSignature": "document"},
		map[string]any{"spreadsheetMetadata": map[string]any{"visibleCells": "A1:B2"}, "thoughtSignature": "spreadsheet"},
		map[string]any{"imageMetadata": map[string]any{"referenceType": "MASK"}, "thoughtSignature": "image"},
	}
	body := map[string]any{
		"contents": []any{map[string]any{"role": "model", "parts": parts}},
	}
	got := configured.HTTPOptions.ExtrasRequestProvider(body)

	if providerCalls != 1 {
		t.Fatalf("original ExtrasRequestProvider calls = %d, want 1", providerCalls)
	}
	if marker, ok := got["providerMarker"].(bool); !ok || !marker {
		t.Error("original ExtrasRequestProvider result was not preserved")
	}
	if got := parts[0].(map[string]any)["text"]; got != "Hello" {
		t.Errorf("signed text part changed to %#v", got)
	}
	if got := parts[0].(map[string]any)["thoughtSignature"]; got != "first" {
		t.Errorf("first thought signature changed to %#v", got)
	}
	if got, ok := parts[1].(map[string]any)["text"]; !ok || got != "" {
		t.Errorf("signature-only part text = %#v, present = %t; want present empty text", got, ok)
	}
	if got := parts[1].(map[string]any)["thoughtSignature"]; got != "second" {
		t.Errorf("second thought signature changed to %#v", got)
	}
	if _, ok := parts[2].(map[string]any)["text"]; ok {
		t.Error("function-call part gained a second data field")
	}
	if got := parts[3].(map[string]any)["text"]; got != "ordinary" {
		t.Errorf("ordinary text part changed to %#v", got)
	}
	if got, ok := parts[4].(map[string]any)["text"]; !ok || got != "" {
		t.Errorf("thought-only signature part text = %#v, present = %t; want present empty text", got, ok)
	}
	if _, ok := parts[5].(map[string]any)["text"]; ok {
		t.Error("metadata-only part without a thought signature gained a text field")
	}
	if got, ok := parts[6].(map[string]any)["text"]; !ok || got != "" {
		t.Errorf("speech-metadata signature part text = %#v, present = %t; want present empty text", got, ok)
	}
	for _, part := range parts[7:] {
		if got, ok := part.(map[string]any)["text"]; !ok || got != "" {
			t.Errorf("metadata signature part %v text = %#v, present = %t; want present empty text", part, got, ok)
		}
	}

	if original.HTTPOptions == configured.HTTPOptions {
		t.Error("configPreservingEmptyTextThoughtSignatures reused the caller's HTTPOptions")
	}
	originalPart := map[string]any{"thoughtSignature": "original"}
	original.HTTPOptions.ExtrasRequestProvider(map[string]any{
		"contents": []any{map[string]any{"parts": []any{originalPart}}},
	})
	if _, ok := originalPart["text"]; ok {
		t.Error("configPreservingEmptyTextThoughtSignatures replaced the caller's provider")
	}
}

func TestConfigPreservingEmptyTextThoughtSignaturesNil(t *testing.T) {
	configured := configPreservingEmptyTextThoughtSignatures(nil, nil)
	if configured == nil || configured.HTTPOptions == nil || configured.HTTPOptions.ExtrasRequestProvider == nil {
		t.Fatal("nil config did not produce a request provider")
	}
	part := map[string]any{"thoughtSignature": "signature"}
	configured.HTTPOptions.ExtrasRequestProvider(map[string]any{
		"contents": []any{map[string]any{"parts": []any{part}}},
	})
	if text, ok := part["text"]; !ok || text != "" {
		t.Errorf("signature-only part text = %#v, present = %t; want present empty text", text, ok)
	}
}

func TestConfigPreservingEmptyTextThoughtSignaturesProviderOrder(t *testing.T) {
	clientProviderCalls := 0
	original := &genai.GenerateContentConfig{HTTPOptions: &genai.HTTPOptions{
		ExtrasRequestProvider: func(body map[string]any) map[string]any {
			return map[string]any{
				"contents": []any{map[string]any{"parts": []any{map[string]any{"thoughtSignature": "signature"}}}},
			}
		},
	}}
	configured := configPreservingEmptyTextThoughtSignatures(original, func(body map[string]any) map[string]any {
		clientProviderCalls++
		return map[string]any{
			"contents": []any{map[string]any{"parts": []any{map[string]any{"thoughtSignature": "client-signature"}}}},
		}
	})
	got := configured.HTTPOptions.ExtrasRequestProvider(map[string]any{})
	if clientProviderCalls != 0 {
		t.Fatalf("client ExtrasRequestProvider calls = %d, want 0 when request provider is set", clientProviderCalls)
	}
	contents := mapsFromSlice(got["contents"])
	parts := mapsFromSlice(contents[0]["parts"])
	if text, ok := parts[0]["text"]; !ok || text != "" {
		t.Errorf("provider-created signature-only part text = %#v, present = %t; want present empty text", text, ok)
	}
}

func TestNormalizeContentFreeThoughtSignaturePart(t *testing.T) {
	textPart := map[string]any{"text": "server-side media result"}
	signaturePart := map[string]any{"thoughtSignature": "call-context"}
	parts := []any{textPart, signaturePart}
	preserveEmptyTextThoughtSignatureParts(map[string]any{
		"contents": []any{map[string]any{"role": "model", "parts": parts}},
	})
	if got, want := len(parts), 2; got != want {
		t.Fatalf("parts count = %d, want %d", got, want)
	}
	if got := parts[0].(map[string]any)["text"]; got != "server-side media result" {
		t.Errorf("first part text = %#v, want server-side media result", got)
	}
	if text, ok := signaturePart["text"]; !ok || text != "" {
		t.Errorf("content-free signature part text = %#v, present = %t; want present empty text", text, ok)
	}
	if got := signaturePart["thoughtSignature"]; got != "call-context" {
		t.Errorf("content-free thought signature = %#v, want call-context", got)
	}
}

func TestPreserveEmptyTextThoughtSignaturePartsMapSlices(t *testing.T) {
	part := map[string]any{"thoughtSignature": "signature"}
	preserveEmptyTextThoughtSignatureParts(map[string]any{
		"contents": []map[string]any{{"parts": []map[string]any{part}}},
	})
	if text, ok := part["text"]; !ok || text != "" {
		t.Errorf("signature-only part text = %#v, present = %t; want present empty text", text, ok)
	}
}

func TestModel_PreservesClientExtrasRequestProvider(t *testing.T) {
	var requestBody []byte
	transport := roundTripFunc(func(req *http.Request) (*http.Response, error) {
		var err error
		requestBody, err = io.ReadAll(req.Body)
		if err != nil {
			return nil, err
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": {"application/json"}},
			Body: io.NopCloser(strings.NewReader(
				`{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`,
			)),
		}, nil
	})
	testModel, err := NewModel(t.Context(), "gemini-3-flash-preview", &genai.ClientConfig{
		Backend:    genai.BackendVertexAI,
		Project:    "test-project",
		Location:   "eu",
		HTTPClient: &http.Client{Transport: transport},
		HTTPOptions: genai.HTTPOptions{ExtrasRequestProvider: func(body map[string]any) map[string]any {
			body["clientMarker"] = "preserved"
			return body
		}},
	})
	if err != nil {
		t.Fatalf("NewModel() error = %v", err)
	}
	for _, err := range testModel.GenerateContent(t.Context(), &model.LLMRequest{Contents: genai.Text("hello")}, false) {
		if err != nil {
			t.Fatalf("GenerateContent() error = %v", err)
		}
	}
	var body map[string]any
	if err := json.Unmarshal(requestBody, &body); err != nil {
		t.Fatalf("json.Unmarshal(request body) error = %v", err)
	}
	if got := body["clientMarker"]; got != "preserved" {
		t.Errorf("client provider marker = %#v, want preserved", got)
	}
}

func TestModel_DirectGenerateWithNilConfig(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			var requestBody []byte
			transport := roundTripFunc(func(req *http.Request) (*http.Response, error) {
				var err error
				requestBody, err = io.ReadAll(req.Body)
				if err != nil {
					return nil, err
				}
				contentType, responseBody := "application/json", `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`
				if stream {
					contentType, responseBody = "text/event-stream", "data: "+responseBody+"\n\n"
				}
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {contentType}},
					Body:       io.NopCloser(strings.NewReader(responseBody)),
				}, nil
			})
			llm, err := NewModel(t.Context(), "gemini-3-flash-preview", &genai.ClientConfig{
				Backend: genai.BackendVertexAI, Project: "test-project", Location: "eu",
				HTTPClient: &http.Client{Transport: transport},
			})
			if err != nil {
				t.Fatalf("NewModel() error = %v", err)
			}
			m := llm.(*geminiModel)
			req := &model.LLMRequest{Contents: []*genai.Content{
				{Role: genai.RoleModel, Parts: []*genai.Part{{ThoughtSignature: []byte("signature")}}},
				genai.NewContentFromText("Continue", genai.RoleUser),
			}}
			if stream {
				for _, err := range m.generateStream(t.Context(), req) {
					if err != nil {
						t.Fatalf("generateStream() error = %v", err)
					}
				}
			} else if _, err := m.generate(t.Context(), req); err != nil {
				t.Fatalf("generate() error = %v", err)
			}
			var payload struct {
				Contents []struct {
					Parts []map[string]any `json:"parts"`
				} `json:"contents"`
			}
			if err := json.Unmarshal(requestBody, &payload); err != nil {
				t.Fatalf("json.Unmarshal(request body) error = %v", err)
			}
			part := payload.Contents[0].Parts[0]
			if text, ok := part["text"]; !ok || text != "" {
				t.Errorf("signature-only part text = %#v, present = %t; want present empty text", text, ok)
			}
			if req.Config != nil {
				t.Error("direct generate mutated request config")
			}
		})
	}
}

func TestModel_GenerateStreamPreservesEmptyTextForThoughtSignature(t *testing.T) {
	var requestBody []byte
	transport := roundTripFunc(func(req *http.Request) (*http.Response, error) {
		var err error
		requestBody, err = io.ReadAll(req.Body)
		if err != nil {
			return nil, err
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": {"text/event-stream"}},
			Body: io.NopCloser(strings.NewReader(
				"data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"ok\"}]},\"finishReason\":\"STOP\"}]}\n\n",
			)),
		}, nil
	})
	testModel, err := NewModel(t.Context(), "gemini-3-flash-preview", &genai.ClientConfig{
		Backend:    genai.BackendVertexAI,
		Project:    "test-project",
		Location:   "eu",
		HTTPClient: &http.Client{Transport: transport},
	})
	if err != nil {
		t.Fatalf("NewModel() error = %v", err)
	}
	req := &model.LLMRequest{
		Contents: []*genai.Content{
			{
				Role: genai.RoleModel,
				Parts: []*genai.Part{{
					ThoughtSignature: []byte("stream-signature"),
				}},
			},
			genai.NewContentFromText("Continue", genai.RoleUser),
		},
	}
	for _, err := range testModel.GenerateContent(t.Context(), req, true) {
		if err != nil {
			t.Fatalf("GenerateContent(stream=true) error = %v", err)
		}
	}

	var payload struct {
		Contents []struct {
			Parts []map[string]any `json:"parts"`
		} `json:"contents"`
	}
	if err := json.Unmarshal(requestBody, &payload); err != nil {
		t.Fatalf("json.Unmarshal(request body) error = %v", err)
	}
	part := payload.Contents[0].Parts[0]
	if got, ok := part["text"]; !ok || got != "" {
		t.Errorf("serialized streaming history part text = %#v, present = %t; want present empty text", got, ok)
	}
	if _, ok := part["thoughtSignature"]; !ok {
		t.Error("serialized streaming history part lost thoughtSignature")
	}
}

// TestModel_GenerateStripsPartMetadataOnVertexAI checks that a part carrying
// PartMetadata reaches the Vertex AI backend without it: the genai SDK
// rejects such parts before the request is sent, so the call itself proves
// the strip happened. The caller's part keeps its PartMetadata.
func TestModel_GenerateStripsPartMetadataOnVertexAI(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%t", stream), func(t *testing.T) {
			var requestBody []byte
			transport := roundTripFunc(func(req *http.Request) (*http.Response, error) {
				var err error
				requestBody, err = io.ReadAll(req.Body)
				if err != nil {
					return nil, err
				}
				if stream {
					return &http.Response{
						StatusCode: http.StatusOK,
						Header:     http.Header{"Content-Type": {"text/event-stream"}},
						Body: io.NopCloser(strings.NewReader(
							"data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"ok\"}]},\"finishReason\":\"STOP\"}]}\n\n",
						)),
					}, nil
				}
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {"application/json"}},
					Body: io.NopCloser(strings.NewReader(
						`{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`,
					)),
				}, nil
			})
			testModel, err := NewModel(t.Context(), "gemini-3-flash-preview", &genai.ClientConfig{
				Backend:    genai.BackendVertexAI,
				Project:    "test-project",
				Location:   "eu",
				HTTPClient: &http.Client{Transport: transport},
			})
			if err != nil {
				t.Fatalf("NewModel() error = %v", err)
			}
			part := &genai.Part{Text: "media", PartMetadata: map[string]any{"origin": "caller"}}
			req := &model.LLMRequest{
				Contents: []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{part}}},
			}
			for _, err := range testModel.GenerateContent(t.Context(), req, stream) {
				if err != nil {
					t.Fatalf("GenerateContent(stream=%t) error = %v", stream, err)
				}
			}

			var payload struct {
				Contents []struct {
					Parts []map[string]any `json:"parts"`
				} `json:"contents"`
			}
			if err := json.Unmarshal(requestBody, &payload); err != nil {
				t.Fatalf("json.Unmarshal(request body) error = %v", err)
			}
			if got, want := len(payload.Contents), 1; got != want {
				t.Fatalf("request contents count = %d, want %d", got, want)
			}
			got := payload.Contents[0].Parts[0]
			if _, ok := got["partMetadata"]; ok {
				t.Errorf("serialized part = %v, want no partMetadata on the Vertex AI backend", got)
			}
			if got["text"] != "media" {
				t.Errorf("serialized part text = %v, want %q", got["text"], "media")
			}
			if part.PartMetadata == nil {
				t.Error("caller's part lost its PartMetadata; the strip must copy, not mutate")
			}
		})
	}
}

// TestContentsForBackend pins the strip's guards: only the Vertex AI backend
// strips, only when a part actually carries PartMetadata, and the input is
// never modified.
func TestContentsForBackend(t *testing.T) {
	withMetadata := func() []*genai.Content {
		return []*genai.Content{
			{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "plain"}}},
			{Role: genai.RoleModel, Parts: []*genai.Part{{Text: "tagged", PartMetadata: map[string]any{"k": "v"}}}},
			nil,
		}
	}

	t.Run("gemini api passes contents through", func(t *testing.T) {
		contents := withMetadata()
		if got := contentsForBackend(contents, genai.BackendGeminiAPI); len(got) != len(contents) || got[1] != contents[1] {
			t.Errorf("contentsForBackend(GeminiAPI) = %v, want the input contents unchanged", got)
		}
	})

	t.Run("vertex without part metadata passes contents through", func(t *testing.T) {
		contents := []*genai.Content{{Role: genai.RoleUser, Parts: []*genai.Part{{Text: "plain"}}}}
		got := contentsForBackend(contents, genai.BackendVertexAI)
		if len(got) != 1 || got[0] != contents[0] {
			t.Errorf("contentsForBackend(VertexAI, no metadata) = %v, want the input contents unchanged", got)
		}
	})

	t.Run("vertex strips on copies", func(t *testing.T) {
		contents := withMetadata()
		got := contentsForBackend(contents, genai.BackendVertexAI)
		if len(got) != len(contents) {
			t.Fatalf("len(contentsForBackend()) = %d, want %d", len(got), len(contents))
		}
		if got[0] != contents[0] {
			t.Error("content without PartMetadata was copied; want it shared")
		}
		if got[2] != nil {
			t.Errorf("nil content became %v, want nil", got[2])
		}
		stripped := got[1].Parts[0]
		if stripped.PartMetadata != nil {
			t.Errorf("stripped part PartMetadata = %v, want nil", stripped.PartMetadata)
		}
		if stripped.Text != "tagged" {
			t.Errorf("stripped part text = %q, want %q", stripped.Text, "tagged")
		}
		if contents[1].Parts[0].PartMetadata == nil {
			t.Error("input part lost its PartMetadata; the strip must not mutate the input")
		}
	})
}

func TestModel_TrackingHeaders(t *testing.T) {
	tests := []struct {
		name      string
		useVertex bool
	}{
		{"vertex_enabled", true},
		{"vertex_disabled", false},
	}
	for _, tt := range tests {
		t.Run("verifies_headers_are_set_"+tt.name, func(t *testing.T) {
			t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", strconv.FormatBool(tt.useVertex))

			httpRecordFilename := filepath.Join("testdata", strings.ReplaceAll(t.Name(), "/", "_")+".httprr")

			baseTransport, err := testutil.NewGeminiTransport(httpRecordFilename)
			if err != nil {
				t.Fatal(err)
			}

			headersChecked := false
			interceptor := &headerInterceptor{
				base: baseTransport,
				check: func(req *http.Request) {
					headersChecked = true
					// Verify that standard tracking headers are present.
					// The exact expected values for these may need adjustment based on
					// the specific implementation of the tracking logic.
					if len(req.Header.Values("User-Agent")) != 1 {
						t.Errorf("User-Agent header should have exactly one value, but got %v", req.Header.Values("User-Agent"))
					}
					if len(req.Header.Values("x-goog-api-client")) != 1 {
						t.Errorf("x-goog-api-client header should have exactly one value, but got %v", req.Header.Values("x-goog-api-client"))
					}
					if ua := req.Header.Get("User-Agent"); !strings.Contains(ua, "google-adk/") || !strings.Contains(ua, "gl-go/") {
						t.Errorf("User-Agent header should contain both 'google-adk/' and 'gl-go/', but got: %q", ua)
					}
					if xgac := req.Header.Get("x-goog-api-client"); !strings.Contains(xgac, "google-adk/") || !strings.Contains(xgac, "gl-go/") {
						t.Errorf("x-goog-api-client header should contain both 'google-adk/' and 'gl-go/', but got: %q", xgac)
					}
				},
			}

			apiKey := ""
			if recording, _ := httprr.Recording(httpRecordFilename); !recording {
				apiKey = "fakekey"
			}

			cfg := &genai.ClientConfig{
				HTTPClient: &http.Client{Transport: interceptor},
				APIKey:     apiKey,
			}

			geminiModel, err := NewModel(t.Context(), "gemini-2.0-flash", cfg)
			if err != nil {
				t.Fatal(err)
			}

			// Trigger a request to fire the interceptor.
			// We don't strictly care about the success of the call, only that it was attempted with headers.
			req := &model.LLMRequest{Contents: genai.Text("ping")}
			for _, err := range geminiModel.GenerateContent(t.Context(), req, false) {
				if err != nil {
					t.Logf("GenerateContent finished with error (expected if no recording exists): %v", err)
				}
			}

			if !headersChecked {
				t.Error("HTTP request was not intercepted; headers not verified")
			}
		})
	}
}

// TestModel_NoSideEffects verifies that NewModel does not modify the passed http.Client.
func TestModel_NoSideEffects(t *testing.T) {
	// Create a custom transport to identify the client
	originalTransport := &http.Transport{}
	httpClient := &http.Client{
		Transport: originalTransport,
	}
	cfg := &genai.ClientConfig{
		HTTPClient: httpClient,
		APIKey:     "fake-api-key",
	}

	// We expect NewModel to fail because of the fake API key (or network),
	// but we only care about the side effects on httpClient.
	_, _ = NewModel(t.Context(), "gemini-2.0-flash", cfg)

	if httpClient.Transport != originalTransport {
		t.Errorf("NewModel modified the passed http.Client.Transport; got %v, want %v", httpClient.Transport, originalTransport)
	}
}

func TestModel_LiveTrackingHeaders(t *testing.T) {
	adk := version.TrackingHeader(nil)
	tests := []struct {
		name          string
		clientHeaders http.Header
		wantUA        string
		wantAPIClient string
	}{
		{
			name:          "no_client_headers",
			wantUA:        adk,
			wantAPIClient: adk,
		},
		{
			name:          "client_headers_follow_adk_labels",
			clientHeaders: http.Header{"User-Agent": {"my-app/1.0"}, "X-Goog-Api-Client": {"my-lib/2.0"}},
			wantUA:        adk + " my-app/1.0",
			wantAPIClient: adk + " my-lib/2.0",
		},
		{
			name:          "lowercase_client_header_keys",
			clientHeaders: http.Header{"user-agent": {"my-app/1.0"}, "x-goog-api-client": {"my-lib/2.0"}},
			wantUA:        adk + " my-app/1.0",
			wantAPIClient: adk + " my-lib/2.0",
		},
		{
			name:          "client_header_with_stale_adk_label",
			clientHeaders: http.Header{"X-Goog-Api-Client": {"my-lib/2.0 google-adk/0.0.1"}},
			wantUA:        adk,
			wantAPIClient: adk + " my-lib/2.0 google-adk/0.0.1",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			handshakes := make(chan http.Header, 1)
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				handshakes <- r.Header.Clone()
				http.Error(w, "no upgrade", http.StatusBadRequest)
			}))
			defer server.Close()

			var clientHeaders http.Header
			if tt.clientHeaders != nil {
				clientHeaders = tt.clientHeaders.Clone()
			}
			cfg := &genai.ClientConfig{
				Backend: genai.BackendGeminiAPI,
				APIKey:  "fakekey",
				HTTPOptions: genai.HTTPOptions{
					BaseURL:    "ws://" + strings.TrimPrefix(server.URL, "http://"),
					APIVersion: "v1beta",
					Headers:    clientHeaders,
				},
			}
			llm, err := NewModel(t.Context(), "gemini-live-test", cfg)
			if err != nil {
				t.Fatal(err)
			}

			if _, err := llm.(*geminiModel).Client().Live.Connect(t.Context(), "gemini-live-test", &genai.LiveConnectConfig{}); err == nil {
				t.Fatal("Live.Connect() succeeded against a server that rejects the upgrade")
			}

			checkLiveHandshake(t, handshakes, tt.wantUA, tt.wantAPIClient)
			if diff := cmp.Diff(tt.clientHeaders, cfg.HTTPOptions.Headers); diff != "" {
				t.Errorf("NewModel modified the caller's headers (-want +got):\n%s", diff)
			}
		})
	}
}

// A nil config is filled from the environment by genai, and still gets the
// tracking headers.
func TestModel_LiveTrackingHeaders_NilConfig(t *testing.T) {
	handshakes := make(chan http.Header, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		handshakes <- r.Header.Clone()
		http.Error(w, "no upgrade", http.StatusBadRequest)
	}))
	defer server.Close()
	t.Setenv("GOOGLE_GENAI_USE_VERTEXAI", "false")
	t.Setenv("GOOGLE_API_KEY", "fakekey")
	t.Setenv("GOOGLE_GEMINI_BASE_URL", "ws://"+strings.TrimPrefix(server.URL, "http://"))

	llm, err := NewModel(t.Context(), "gemini-live-test", nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := llm.(*geminiModel).Client().Live.Connect(t.Context(), "gemini-live-test", &genai.LiveConnectConfig{}); err == nil {
		t.Fatal("Live.Connect() succeeded against a server that rejects the upgrade")
	}
	adk := version.TrackingHeader(nil)
	checkLiveHandshake(t, handshakes, adk, adk)
}

// checkLiveHandshake checks the headers of the one handshake a test server
// recorded on handshakes.
func checkLiveHandshake(t *testing.T, handshakes <-chan http.Header, wantUA, wantAPIClient string) {
	t.Helper()
	var handshake http.Header
	select {
	case handshake = <-handshakes:
	case <-time.After(10 * time.Second):
		t.Fatal("Live.Connect() never reached the test server")
	}
	if got := handshake.Values("User-Agent"); len(got) != 1 || got[0] != wantUA {
		t.Errorf("handshake User-Agent = %q, want [%q]", got, wantUA)
	}
	if got := handshake.Values("X-Goog-Api-Client"); !isLiveAPIClient(got, wantAPIClient) {
		t.Errorf("handshake X-Goog-Api-Client = %q, want [%q, \"google-genai-sdk/...\"]", got, wantAPIClient)
	}
}

// isLiveAPIClient reports whether a Live handshake's X-Goog-Api-Client values
// are want followed by the genai SDK's own label, which the SDK appends as a
// second value since v1.79.0.
func isLiveAPIClient(got []string, want string) bool {
	return len(got) == 2 && got[0] == want && strings.HasPrefix(got[1], "google-genai-sdk/")
}

func TestModel_RespectsRequestModel(t *testing.T) {
	tests := []struct {
		name            string
		constructorName string
		reqModel        string
		wantInURL       string
	}{
		{
			name:            "uses_constructor_name_when_req_model_empty",
			constructorName: "gemini-2.5-flash",
			reqModel:        "",
			wantInURL:       "gemini-2.5-flash",
		},
		{
			name:            "uses_req_model_when_set",
			constructorName: "gemini-2.5-flash",
			reqModel:        "gemini-2.0-flash",
			wantInURL:       "gemini-2.0-flash",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var capturedURL string
			interceptor := &headerInterceptor{
				check: func(req *http.Request) {
					capturedURL = req.URL.Path
				},
			}

			cfg := &genai.ClientConfig{
				HTTPClient: &http.Client{Transport: interceptor},
				APIKey:     "fakekey",
			}

			geminiModel, err := NewModel(t.Context(), tt.constructorName, cfg)
			if err != nil {
				t.Fatal(err)
			}

			req := &model.LLMRequest{
				Model:    tt.reqModel,
				Contents: genai.Text("ping"),
			}
			for range geminiModel.GenerateContent(t.Context(), req, false) { //nolint:errcheck // the interceptor fails the request; the test asserts the URL it captured
			}

			if capturedURL == "" {
				t.Fatal("HTTP request was not intercepted")
			}
			if !strings.Contains(capturedURL, tt.wantInURL) {
				t.Errorf("URL path = %q, want it to contain %q", capturedURL, tt.wantInURL)
			}
		})
	}
}

// TextResponse holds the concatenated text from a response stream,
// separated into partial and final parts.
type TextResponse struct {
	// PartialText is the full text concatenated from all partial (streaming) responses.
	PartialText string
	// FinalText is the full text concatenated from all final (non-partial) responses.
	FinalText string
}

// readResponse transforms a sequence into a TextResponse, concatenating the text value of the response parts
// depending on the readPartial value it will only concatenate the text of partial events or the text of non partial events
func readResponse(s iter.Seq2[*model.LLMResponse, error]) (TextResponse, error) {
	var partialBuilder, finalBuilder strings.Builder
	var result TextResponse

	for resp, err := range s {
		if err != nil {
			// Return what we have so far, along with the error.
			result.PartialText = partialBuilder.String()
			result.FinalText = finalBuilder.String()
			return result, err
		}
		if resp.Content == nil || len(resp.Content.Parts) == 0 {
			return result, fmt.Errorf("encountered an empty response: %v", resp)
		}

		text := resp.Content.Parts[0].Text
		if resp.Partial {
			partialBuilder.WriteString(text)
		} else {
			finalBuilder.WriteString(text)
		}
	}

	result.PartialText = partialBuilder.String()
	result.FinalText = finalBuilder.String()
	return result, nil
}

// headerInterceptor is a http.RoundTripper that executes a check function on the request
// before delegating to the base transport.
type headerInterceptor struct {
	base  http.RoundTripper
	check func(*http.Request)
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func (h *headerInterceptor) RoundTrip(req *http.Request) (*http.Response, error) {
	if h.check != nil {
		h.check(req)
	}
	if h.base == nil {
		return http.DefaultTransport.RoundTrip(req)
	}
	return h.base.RoundTrip(req)
}

// TestModel_GenerateWithoutCandidates checks that a response without
// candidates is converted rather than failed, with and without streaming: a
// blocked prompt is reported through ErrorCode and ErrorMessage, and a
// response with no prompt feedback is an empty model turn, as in adk-python's
// LlmResponse.create.
func TestModel_GenerateWithoutCandidates(t *testing.T) {
	tests := []struct {
		name             string
		body             string
		wantErrorCode    string
		wantErrorMessage string
	}{
		{
			name:             "blocked_prompt",
			body:             `{"promptFeedback":{"blockReason":"PROHIBITED_CONTENT","blockReasonMessage":"The prompt was blocked."}}`,
			wantErrorCode:    "PROHIBITED_CONTENT",
			wantErrorMessage: "The prompt was blocked.",
		},
		{
			name: "no_prompt_feedback",
			body: `{"modelVersion":"gemini-2.5-flash"}`,
		},
	}
	for _, tt := range tests {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%t", tt.name, stream), func(t *testing.T) {
				transport := roundTripFunc(func(req *http.Request) (*http.Response, error) {
					contentType, body := "application/json", tt.body
					if stream {
						contentType, body = "text/event-stream", "data: "+tt.body+"\n\n"
					}
					return &http.Response{
						StatusCode: http.StatusOK,
						Header:     http.Header{"Content-Type": {contentType}},
						Body:       io.NopCloser(strings.NewReader(body)),
					}, nil
				})
				llm, err := NewModel(t.Context(), "gemini-2.5-flash", &genai.ClientConfig{
					APIKey:     "test-key",
					Backend:    genai.BackendGeminiAPI,
					HTTPClient: &http.Client{Transport: transport},
				})
				if err != nil {
					t.Fatalf("NewModel() error = %v", err)
				}
				req := &model.LLMRequest{Contents: genai.Text("hello")}
				var final *model.LLMResponse
				for resp, err := range llm.GenerateContent(t.Context(), req, stream) {
					if err != nil {
						t.Fatalf("GenerateContent() error = %v", err)
					}
					if !resp.Partial {
						final = resp
					}
				}
				if final == nil {
					t.Fatal("GenerateContent() yielded no final response")
				}
				if final.ErrorCode != tt.wantErrorCode || final.ErrorMessage != tt.wantErrorMessage {
					t.Errorf("final response ErrorCode, ErrorMessage = %q, %q; want %q, %q", final.ErrorCode, final.ErrorMessage, tt.wantErrorCode, tt.wantErrorMessage)
				}
				if final.Content != nil && len(final.Content.Parts) > 0 {
					t.Errorf("final response has %d parts, want none", len(final.Content.Parts))
				}
			})
		}
	}
}

func TestModel_MaybeAppendUserContent(t *testing.T) {
	tests := []struct {
		name     string
		contents []*genai.Content
		want     []*genai.Content
	}{
		{
			name: "user turn last",
			contents: []*genai.Content{
				genai.NewContentFromText("Hello", genai.RoleUser),
			},
			want: []*genai.Content{
				genai.NewContentFromText("Hello", genai.RoleUser),
			},
		},
		{
			name: "model turn last",
			contents: []*genai.Content{
				genai.NewContentFromText("Hello", genai.RoleUser),
				genai.NewContentFromText("Response", genai.RoleModel),
			},
			want: []*genai.Content{
				genai.NewContentFromText("Hello", genai.RoleUser),
				genai.NewContentFromText("Response", genai.RoleModel),
				genai.NewContentFromText("Continue processing previous requests as instructed. Exit or provide a summary if no more outputs are needed.", "user"),
			},
		},
	}
	// reference: test_maybe_append_user_content
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			req := &model.LLMRequest{Contents: tt.contents}
			(&geminiModel{}).maybeAppendUserContent(req)
			if diff := cmp.Diff(tt.want, req.Contents); diff != "" {
				t.Errorf("maybeAppendUserContent() diff (-want +got):\n%s", diff)
			}
		})
	}
}

// The hosting runtime is reported only when the request goes to a Google API
// endpoint, which for a Gemini model is decided by the base URL in effect: the
// one genai resolved for the client, or the one a request sets.
func TestModel_TrackingHeaders_RuntimeSuffix(t *testing.T) {
	const proxy = "https://proxy.example.com/"
	plain := version.TrackingHeader(nil)
	tagged := strings.Replace(plain, " ", "+cloud_run ", 1)

	tests := []struct {
		name string
		cfg  genai.ClientConfig
		env  map[string]string
		// reqBaseURL is the base URL the request itself sets, if any.
		reqBaseURL string
		wantHost   string
		// wantClient and wantRequest are the labels on the client, which the
		// live handshake sends, and on the generate request.
		wantClient, wantRequest string
	}{
		{
			name:        "Gemini API default endpoint",
			cfg:         genai.ClientConfig{Backend: genai.BackendGeminiAPI, APIKey: "fakekey"},
			wantHost:    "generativelanguage.googleapis.com",
			wantClient:  tagged,
			wantRequest: tagged,
		},
		{
			name:        "Vertex AI default endpoint",
			cfg:         genai.ClientConfig{Backend: genai.BackendVertexAI, Project: "p", Location: "us-central1"},
			wantHost:    "us-central1-aiplatform.googleapis.com",
			wantClient:  tagged,
			wantRequest: tagged,
		},
		{
			name:        "base URL in the config",
			cfg:         genai.ClientConfig{Backend: genai.BackendGeminiAPI, APIKey: "fakekey", HTTPOptions: genai.HTTPOptions{BaseURL: proxy}},
			wantHost:    "proxy.example.com",
			wantClient:  plain,
			wantRequest: plain,
		},
		{
			name:        "base URL from the environment",
			cfg:         genai.ClientConfig{Backend: genai.BackendGeminiAPI, APIKey: "fakekey"},
			env:         map[string]string{"GOOGLE_GEMINI_BASE_URL": proxy},
			wantHost:    "proxy.example.com",
			wantClient:  plain,
			wantRequest: plain,
		},
		{
			name:        "request overrides a Google base URL",
			cfg:         genai.ClientConfig{Backend: genai.BackendGeminiAPI, APIKey: "fakekey"},
			reqBaseURL:  proxy,
			wantHost:    "proxy.example.com",
			wantClient:  tagged,
			wantRequest: plain,
		},
		{
			name:        "request overrides with a Google base URL",
			cfg:         genai.ClientConfig{Backend: genai.BackendGeminiAPI, APIKey: "fakekey", HTTPOptions: genai.HTTPOptions{BaseURL: proxy}},
			reqBaseURL:  "https://generativelanguage.googleapis.com/",
			wantHost:    "generativelanguage.googleapis.com",
			wantClient:  plain,
			wantRequest: tagged,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			versiontest.ClearRuntimeEnv(t)
			for _, name := range []string{"GOOGLE_GEMINI_BASE_URL", "GOOGLE_VERTEX_BASE_URL", "GOOGLE_API_KEY", "GEMINI_API_KEY"} {
				t.Setenv(name, "")
			}
			t.Setenv("K_SERVICE", "svc")
			for name, value := range tt.env {
				t.Setenv(name, value)
			}

			var sent *http.Request
			cfg := tt.cfg
			cfg.HTTPClient = &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				sent = r
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {"application/json"}},
					Body:       io.NopCloser(strings.NewReader(`{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]}}]}`)),
					Request:    r,
				}, nil
			})}
			llm, err := NewModel(t.Context(), "gemini-2.0-flash", &cfg)
			if err != nil {
				t.Fatal(err)
			}

			clientHeaders := llm.(*geminiModel).Client().ClientConfig().HTTPOptions.Headers
			for _, name := range []string{"User-Agent", "X-Goog-Api-Client"} {
				if got := clientHeaders.Values(name); len(got) != 1 || got[0] != tt.wantClient {
					t.Errorf("client %s = %q, want [%q]", name, got, tt.wantClient)
				}
			}

			req := &model.LLMRequest{Contents: genai.Text("ping")}
			if tt.reqBaseURL != "" {
				req.Config = &genai.GenerateContentConfig{HTTPOptions: &genai.HTTPOptions{BaseURL: tt.reqBaseURL}}
			}
			for _, err := range llm.GenerateContent(t.Context(), req, false) {
				if err != nil {
					t.Fatalf("GenerateContent() error = %v", err)
				}
			}
			if sent == nil {
				t.Fatal("no request was sent")
			}
			if got := sent.URL.Hostname(); got != tt.wantHost {
				t.Fatalf("request went to %q, want %q", got, tt.wantHost)
			}
			for _, name := range []string{"User-Agent", "X-Goog-Api-Client"} {
				got := sent.Header.Values(name)
				if len(got) != 1 || !strings.HasPrefix(got[0], tt.wantRequest+" ") {
					t.Fatalf("request %s = %q, want one value that starts with %q", name, got, tt.wantRequest)
				}
				// The label for another destination must not follow, either.
				wantLabel, _, _ := strings.Cut(tt.wantRequest, " ")
				if diff := cmp.Diff([]string{wantLabel}, adkLabels(got[0])); diff != "" {
					t.Errorf("request %s = %q: ADK labels mismatch (-want +got):\n%s", name, got[0], diff)
				}
			}
		})
	}
}

// The live handshake names the hosting runtime when it goes to a Google API
// endpoint. Not parallel: it swaps websocket.DefaultDialer, which genai dials
// with.
func TestModel_LiveTrackingHeaders_RuntimeSuffix(t *testing.T) {
	plain := version.TrackingHeader(nil)
	tagged := strings.Replace(plain, " ", "+cloud_run ", 1)

	handshakes := make(chan http.Header, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		handshakes <- r.Header.Clone()
		http.Error(w, "no upgrade", http.StatusBadRequest)
	}))
	defer server.Close()

	// The dialer stands in for TLS to the host in the URL and connects to the
	// test server instead, so the handshake of a wss URL can be read.
	var dialed string
	dialer := *websocket.DefaultDialer
	dialer.Proxy = nil
	dialer.NetDialTLSContext = func(ctx context.Context, network, addr string) (net.Conn, error) {
		dialed = addr
		return (&net.Dialer{}).DialContext(ctx, network, server.Listener.Addr().String())
	}
	orig := websocket.DefaultDialer
	t.Cleanup(func() { websocket.DefaultDialer = orig })
	websocket.DefaultDialer = &dialer

	tests := []struct {
		name     string
		baseURL  string
		wantDial string
		want     string
	}{
		{name: "default endpoint", wantDial: "generativelanguage.googleapis.com:443", want: tagged},
		{name: "Google base URL", baseURL: "https://generativelanguage.mtls.googleapis.com/", wantDial: "generativelanguage.mtls.googleapis.com:443", want: tagged},
		{name: "other base URL", baseURL: "https://proxy.example.com/", wantDial: "proxy.example.com:443", want: plain},
		{name: "address with a zone that ends in the suffix", baseURL: "https://[::1%25.googleapis.com]/", wantDial: "[::1%.googleapis.com]:443", want: plain},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			versiontest.ClearRuntimeEnv(t)
			for _, name := range []string{"GOOGLE_GEMINI_BASE_URL", "GOOGLE_API_KEY", "GEMINI_API_KEY"} {
				t.Setenv(name, "")
			}
			t.Setenv("K_SERVICE", "svc")
			llm, err := NewModel(t.Context(), "gemini-live-test", &genai.ClientConfig{
				Backend:     genai.BackendGeminiAPI,
				APIKey:      "fakekey",
				HTTPOptions: genai.HTTPOptions{BaseURL: tt.baseURL},
			})
			if err != nil {
				t.Fatal(err)
			}
			dialed = ""
			if _, err := llm.(*geminiModel).Client().Live.Connect(t.Context(), "gemini-live-test", &genai.LiveConnectConfig{}); err == nil {
				t.Fatal("Live.Connect() succeeded against a server that rejects the upgrade")
			}
			if dialed != tt.wantDial {
				t.Fatalf("Live.Connect() dialed %q, want %q", dialed, tt.wantDial)
			}
			checkLiveHandshake(t, handshakes, tt.want, tt.want)
		})
	}
}

// adkLabels returns the tokens of a tracking header value that are ADK's own
// label, with or without a runtime suffix.
func adkLabels(header string) []string {
	var labels []string
	for token := range strings.FieldsSeq(header) {
		if strings.HasPrefix(token, "google-adk/") {
			labels = append(labels, token)
		}
	}
	return labels
}

func TestGeminiModel_Capabilities(t *testing.T) {
	vertexCfg := &genai.ClientConfig{
		Backend:    genai.BackendVertexAI,
		Project:    "test-project",
		Location:   "us-central1",
		HTTPClient: &http.Client{},
	}
	geminiAPICfg := &genai.ClientConfig{
		Backend:    genai.BackendGeminiAPI,
		APIKey:     "fake-key",
		HTTPClient: &http.Client{},
	}
	tests := []struct {
		name      string
		modelName string
		config    *genai.ClientConfig
		want      bool
	}{
		{name: "gemini_2_0_on_vertex", modelName: "gemini-2.0-flash", config: vertexCfg, want: true},
		{name: "gemini_2_5_on_vertex", modelName: "gemini-2.5-flash", config: vertexCfg, want: true},
		{name: "gemini_1_5_on_vertex", modelName: "gemini-1.5-pro", config: vertexCfg, want: false},
		{name: "gemini_unnumbered_on_vertex", modelName: "gemini-early-exp", config: vertexCfg, want: true},
		{name: "gemini_latest_alias_on_vertex", modelName: "gemini-flash-latest", config: vertexCfg, want: true},
		{name: "gemini_unnumbered_pre_3_on_vertex", modelName: "gemini-pro", config: vertexCfg, want: false},
		{name: "gemini_latest_alias_on_gemini_api", modelName: "gemini-flash-latest", config: geminiAPICfg, want: false},
		{name: "gemma_on_vertex", modelName: "gemma-3-27b-it", config: vertexCfg, want: true},
		{name: "tuned_endpoint_on_vertex", modelName: "projects/p/locations/us-central1/endpoints/12345", config: vertexCfg, want: true},
		{name: "gemini_2_5_on_gemini_api", modelName: "gemini-2.5-flash", config: geminiAPICfg, want: false},
		{name: "gemini_3_0_on_gemini_api", modelName: "gemini-3.0-pro", config: geminiAPICfg, want: false},
		{name: "gemma_on_gemini_api", modelName: "gemma-3-27b-it", config: geminiAPICfg, want: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			llm, err := NewModel(t.Context(), tt.modelName, tt.config)
			if err != nil {
				t.Fatalf("NewModel() error = %v", err)
			}
			if got := llm.Capabilities().AcceptsOutputSchemaAndTools; got != tt.want {
				t.Errorf("Capabilities().AcceptsOutputSchemaAndTools = %t, want %t", got, tt.want)
			}
		})
	}
	t.Run("nil_receiver", func(t *testing.T) {
		var m *geminiModel
		if got := m.Capabilities(); got != (model.Capabilities{}) {
			t.Errorf("(*geminiModel)(nil).Capabilities() = %+v, want zero value", got)
		}
	})
}

// TestGeminiModel_LabelsStrippedOnGeminiAPIAndKeptOnVertex checks that request
// labels, which the flow fills with the calling agent's name, reach the wire
// only on Vertex AI. The body sent to the Gemini Developer API carries none,
// since that API's v1 refuses the field, while the caller's config keeps them.
func TestGeminiModel_LabelsStrippedOnGeminiAPIAndKeptOnVertex(t *testing.T) {
	tests := []struct {
		name       string
		config     *genai.ClientConfig
		wantLabels map[string]any
	}{
		{
			name:   "gemini_api",
			config: &genai.ClientConfig{Backend: genai.BackendGeminiAPI, APIKey: "test-key"},
		},
		{
			name:       "vertex_ai",
			config:     &genai.ClientConfig{Backend: genai.BackendVertexAI, Project: "test-project", Location: "eu"},
			wantLabels: map[string]any{"adk_agent_name": "my_agent", "team": "core"},
		},
	}
	for _, tt := range tests {
		for _, stream := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/stream=%t", tt.name, stream), func(t *testing.T) {
				var requestBody []byte
				transport := roundTripFunc(func(req *http.Request) (*http.Response, error) {
					var err error
					requestBody, err = io.ReadAll(req.Body)
					if err != nil {
						return nil, err
					}
					contentType, responseBody := "application/json", `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`
					if stream {
						contentType, responseBody = "text/event-stream", "data: "+responseBody+"\n\n"
					}
					return &http.Response{
						StatusCode: http.StatusOK,
						Header:     http.Header{"Content-Type": {contentType}},
						Body:       io.NopCloser(strings.NewReader(responseBody)),
					}, nil
				})
				clientConfig := *tt.config
				clientConfig.HTTPClient = &http.Client{Transport: transport}
				llm, err := NewModel(t.Context(), "gemini-2.5-flash", &clientConfig)
				if err != nil {
					t.Fatalf("NewModel() error = %v", err)
				}
				req := &model.LLMRequest{
					Contents: genai.Text("hello"),
					Config: &genai.GenerateContentConfig{
						Labels: map[string]string{"adk_agent_name": "my_agent", "team": "core"},
					},
				}
				for _, err := range llm.GenerateContent(t.Context(), req, stream) {
					if err != nil {
						t.Fatalf("GenerateContent() error = %v", err)
					}
				}
				if requestBody == nil {
					t.Fatal("no request reached the transport")
				}
				var payload map[string]any
				if err := json.Unmarshal(requestBody, &payload); err != nil {
					t.Fatalf("json.Unmarshal(request body) error = %v", err)
				}
				// Vertex AI takes labels at the top level of the body.
				gotLabels, sent := payload["labels"]
				if tt.wantLabels == nil && sent {
					t.Errorf("request body carries labels %v, want none", gotLabels)
				}
				if tt.wantLabels != nil {
					if diff := cmp.Diff(tt.wantLabels, gotLabels); diff != "" {
						t.Errorf("request body labels mismatch (-want +got):\n%s", diff)
					}
				}
				wantCallerLabels := map[string]string{"adk_agent_name": "my_agent", "team": "core"}
				if diff := cmp.Diff(wantCallerLabels, req.Config.Labels); diff != "" {
					t.Errorf("req.Config.Labels changed (-want +got):\n%s", diff)
				}
			})
		}
	}
}

func TestNewModel_VertexModelPathBackend(t *testing.T) {
	const vertexPublisherModel = "projects/test-project/locations/us-central1/publishers/google/models/gemini-2.5-flash"

	tests := []struct {
		name                   string
		modelName              string
		env                    map[string]string
		useADC                 bool
		cfg                    *genai.ClientConfig
		wantBackend            genai.Backend
		wantBaseURL            string
		wantAPIVersion         string
		wantCredentials        bool
		wantAcceptsSchemaTools bool
	}{
		{
			name:                   "projects_publisher_model_unspecified_backend_with_api_key",
			modelName:              vertexPublisherModel,
			cfg:                    &genai.ClientConfig{APIKey: "fake-key"},
			wantBackend:            genai.BackendVertexAI,
			wantBaseURL:            "https://aiplatform.googleapis.com/",
			wantAPIVersion:         "v1beta1",
			wantAcceptsSchemaTools: true,
		},
		{
			name:                   "projects_minimal_prefix_selects_vertex",
			modelName:              "projects/foo",
			cfg:                    &genai.ClientConfig{APIKey: "fake-key"},
			wantBackend:            genai.BackendVertexAI,
			wantBaseURL:            "https://aiplatform.googleapis.com/",
			wantAPIVersion:         "v1beta1",
			wantAcceptsSchemaTools: true,
		},
		{
			name:      "projects_endpoint_unspecified_backend_with_project_location",
			modelName: "projects/test-project/locations/us-central1/endpoints/12345",
			cfg: &genai.ClientConfig{
				Project:    "test-project",
				Location:   "us-central1",
				HTTPClient: &http.Client{},
			},
			wantBackend:            genai.BackendVertexAI,
			wantBaseURL:            "https://us-central1-aiplatform.googleapis.com/",
			wantAPIVersion:         "v1beta1",
			wantAcceptsSchemaTools: true,
		},
		{
			name:      "projects_model_nil_config_overrides_vertex_env_false",
			modelName: vertexPublisherModel,
			env: map[string]string{
				"GOOGLE_GENAI_USE_VERTEXAI": "false",
				"GOOGLE_API_KEY":            "fake-key",
			},
			wantBackend:            genai.BackendVertexAI,
			wantBaseURL:            "https://aiplatform.googleapis.com/",
			wantAPIVersion:         "v1beta1",
			wantAcceptsSchemaTools: true,
		},
		{
			name:      "projects_model_non_nil_config_overrides_vertex_env_false",
			modelName: vertexPublisherModel,
			env: map[string]string{
				"GOOGLE_GENAI_USE_VERTEXAI": "false",
			},
			cfg:                    &genai.ClientConfig{APIKey: "fake-key"},
			wantBackend:            genai.BackendVertexAI,
			wantBaseURL:            "https://aiplatform.googleapis.com/",
			wantAPIVersion:         "v1beta1",
			wantAcceptsSchemaTools: true,
		},
		{
			name:      "projects_model_nil_config_overrides_enterprise_env_false",
			modelName: vertexPublisherModel,
			env: map[string]string{
				"GOOGLE_GENAI_USE_ENTERPRISE": "false",
				"GOOGLE_API_KEY":              "fake-key",
			},
			wantBackend:            genai.BackendVertexAI,
			wantBaseURL:            "https://aiplatform.googleapis.com/",
			wantAPIVersion:         "v1beta1",
			wantAcceptsSchemaTools: true,
		},
		{
			name:      "projects_model_nil_config_with_gcp_env_and_adc",
			modelName: vertexPublisherModel,
			env: map[string]string{
				"GOOGLE_CLOUD_PROJECT":  "test-project",
				"GOOGLE_CLOUD_LOCATION": "us-central1",
			},
			useADC:                 true,
			wantBackend:            genai.BackendVertexAI,
			wantBaseURL:            "https://us-central1-aiplatform.googleapis.com/",
			wantAPIVersion:         "v1beta1",
			wantCredentials:        true,
			wantAcceptsSchemaTools: true,
		},
		{
			name:      "projects_model_uses_vertex_base_url_env",
			modelName: vertexPublisherModel,
			env: map[string]string{
				"GOOGLE_VERTEX_BASE_URL": "https://vertex-proxy.example.test/",
				"GOOGLE_GEMINI_BASE_URL": "https://gemini-proxy.example.test/",
				"GOOGLE_API_KEY":         "fake-key",
			},
			wantBackend:            genai.BackendVertexAI,
			wantBaseURL:            "https://vertex-proxy.example.test/",
			wantAPIVersion:         "v1beta1",
			wantAcceptsSchemaTools: true,
		},
		{
			name:      "projects_model_explicit_gemini_api_uses_gemini_base_url_env",
			modelName: vertexPublisherModel,
			env: map[string]string{
				"GOOGLE_VERTEX_BASE_URL": "https://vertex-proxy.example.test/",
				"GOOGLE_GEMINI_BASE_URL": "https://gemini-proxy.example.test/",
			},
			cfg:                    &genai.ClientConfig{Backend: genai.BackendGeminiAPI, APIKey: "fake-key"},
			wantBackend:            genai.BackendGeminiAPI,
			wantBaseURL:            "https://gemini-proxy.example.test/",
			wantAPIVersion:         "v1beta",
			wantAcceptsSchemaTools: false,
		},
		{
			name:                   "projects_model_explicit_gemini_api_backend_preserved",
			modelName:              vertexPublisherModel,
			cfg:                    &genai.ClientConfig{Backend: genai.BackendGeminiAPI, APIKey: "fake-key"},
			wantBackend:            genai.BackendGeminiAPI,
			wantBaseURL:            "https://generativelanguage.googleapis.com/",
			wantAPIVersion:         "v1beta",
			wantAcceptsSchemaTools: false,
		},
		{
			name:      "projects_model_explicit_gemini_api_overrides_vertex_env_true",
			modelName: vertexPublisherModel,
			env: map[string]string{
				"GOOGLE_GENAI_USE_VERTEXAI": "true",
			},
			cfg:                    &genai.ClientConfig{Backend: genai.BackendGeminiAPI, APIKey: "fake-key"},
			wantBackend:            genai.BackendGeminiAPI,
			wantBaseURL:            "https://generativelanguage.googleapis.com/",
			wantAPIVersion:         "v1beta",
			wantAcceptsSchemaTools: false,
		},
		{
			// genai.NewClient normalizes BackendEnterprise to BackendVertexAI.
			name:                   "projects_model_explicit_enterprise_backend_preserved",
			modelName:              vertexPublisherModel,
			cfg:                    &genai.ClientConfig{Backend: genai.BackendEnterprise, APIKey: "fake-key"},
			wantBackend:            genai.BackendVertexAI,
			wantBaseURL:            "https://aiplatform.googleapis.com/",
			wantAPIVersion:         "v1beta1",
			wantAcceptsSchemaTools: true,
		},
		{
			name:                   "short_gemini_model_unspecified_backend_defaults_to_gemini_api",
			modelName:              "gemini-2.5-flash",
			cfg:                    &genai.ClientConfig{APIKey: "fake-key"},
			wantBackend:            genai.BackendGeminiAPI,
			wantBaseURL:            "https://generativelanguage.googleapis.com/",
			wantAPIVersion:         "v1beta",
			wantAcceptsSchemaTools: false,
		},
		{
			name:      "short_gemini_model_nil_config_honors_vertex_env_true",
			modelName: "gemini-2.5-flash",
			env: map[string]string{
				"GOOGLE_GENAI_USE_VERTEXAI": "true",
				"GOOGLE_API_KEY":            "fake-key",
			},
			wantBackend:            genai.BackendVertexAI,
			wantBaseURL:            "https://aiplatform.googleapis.com/",
			wantAPIVersion:         "v1beta1",
			wantAcceptsSchemaTools: true,
		},
		{
			name:                   "empty_model_name_unspecified_backend_stays_gemini_api",
			modelName:              "",
			cfg:                    &genai.ClientConfig{APIKey: "fake-key"},
			wantBackend:            genai.BackendGeminiAPI,
			wantBaseURL:            "https://generativelanguage.googleapis.com/",
			wantAPIVersion:         "v1beta",
			wantAcceptsSchemaTools: true,
		},
		{
			name:                   "projects_without_slash_stays_gemini_api",
			modelName:              "projects",
			cfg:                    &genai.ClientConfig{APIKey: "fake-key"},
			wantBackend:            genai.BackendGeminiAPI,
			wantBaseURL:            "https://generativelanguage.googleapis.com/",
			wantAPIVersion:         "v1beta",
			wantAcceptsSchemaTools: true,
		},
		{
			name:                   "projects_wrong_case_stays_gemini_api",
			modelName:              "Projects/test-project/locations/us-central1/publishers/google/models/gemini-2.5-flash",
			cfg:                    &genai.ClientConfig{APIKey: "fake-key"},
			wantBackend:            genai.BackendGeminiAPI,
			wantBaseURL:            "https://generativelanguage.googleapis.com/",
			wantAPIVersion:         "v1beta",
			wantAcceptsSchemaTools: false,
		},
		{
			name:                   "projects_leading_space_stays_gemini_api",
			modelName:              " " + vertexPublisherModel,
			cfg:                    &genai.ClientConfig{APIKey: "fake-key"},
			wantBackend:            genai.BackendGeminiAPI,
			wantBaseURL:            "https://generativelanguage.googleapis.com/",
			wantAPIVersion:         "v1beta",
			wantAcceptsSchemaTools: false,
		},
		{
			name:                   "projects_non_prefix_substring_stays_gemini_api",
			modelName:              "models/" + vertexPublisherModel,
			cfg:                    &genai.ClientConfig{APIKey: "fake-key"},
			wantBackend:            genai.BackendGeminiAPI,
			wantBaseURL:            "https://generativelanguage.googleapis.com/",
			wantAPIVersion:         "v1beta",
			wantAcceptsSchemaTools: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			clearGenaiEnv(t)
			if tt.useADC {
				writeServiceAccount(t)
			}
			for k, v := range tt.env {
				t.Setenv(k, v)
			}

			var cfg *genai.ClientConfig
			var origBackend genai.Backend
			if tt.cfg != nil {
				copied := *tt.cfg
				cfg = &copied
				origBackend = cfg.Backend
			}

			llm, err := NewModel(t.Context(), tt.modelName, cfg)
			if err != nil {
				t.Fatalf("NewModel(%q) error = %v", tt.modelName, err)
			}

			if cfg != nil && cfg.Backend != origBackend {
				t.Errorf("caller cfg.Backend mutated to %v, want %v", cfg.Backend, origBackend)
			}

			gm := llm.(*geminiModel)
			gotCfg := gm.client.ClientConfig()
			if gotCfg.Backend != tt.wantBackend {
				t.Errorf("client.ClientConfig().Backend = %v, want %v", gotCfg.Backend, tt.wantBackend)
			}
			if got := googlellm.GetGoogleLLMVariant(llm); got != tt.wantBackend {
				t.Errorf("googlellm.GetGoogleLLMVariant(llm) = %v, want %v", got, tt.wantBackend)
			}
			if gotCfg.HTTPOptions.BaseURL != tt.wantBaseURL {
				t.Errorf("client.ClientConfig().HTTPOptions.BaseURL = %q, want %q", gotCfg.HTTPOptions.BaseURL, tt.wantBaseURL)
			}
			if gotCfg.HTTPOptions.APIVersion != tt.wantAPIVersion {
				t.Errorf("client.ClientConfig().HTTPOptions.APIVersion = %q, want %q", gotCfg.HTTPOptions.APIVersion, tt.wantAPIVersion)
			}
			if tt.wantCredentials && gotCfg.Credentials == nil {
				t.Error("client.ClientConfig().Credentials = nil, want non-nil ADC credentials")
			}
			liveCfg := gm.Client().ClientConfig()
			wantLiveAPIVersion := defaultGeminiLiveAPIVersion
			if tt.wantBackend == genai.BackendVertexAI {
				wantLiveAPIVersion = defaultVertexLiveAPIVersion
			}
			if liveCfg.Backend != tt.wantBackend {
				t.Errorf("Client().ClientConfig().Backend = %v, want %v", liveCfg.Backend, tt.wantBackend)
			}
			if liveCfg.HTTPOptions.BaseURL != tt.wantBaseURL {
				t.Errorf("Client().ClientConfig().HTTPOptions.BaseURL = %q, want %q", liveCfg.HTTPOptions.BaseURL, tt.wantBaseURL)
			}
			if liveCfg.HTTPOptions.APIVersion != wantLiveAPIVersion {
				t.Errorf("Client().ClientConfig().HTTPOptions.APIVersion = %q, want %q", liveCfg.HTTPOptions.APIVersion, wantLiveAPIVersion)
			}
			if got := llm.Capabilities().AcceptsOutputSchemaAndTools; got != tt.wantAcceptsSchemaTools {
				t.Errorf("Capabilities().AcceptsOutputSchemaAndTools = %t, want %t", got, tt.wantAcceptsSchemaTools)
			}
		})
	}

	t.Run("projects_model_nil_config_empty_env_returns_vertex_error", func(t *testing.T) {
		clearGenaiEnv(t)
		_, err := NewModel(t.Context(), vertexPublisherModel, nil)
		if err == nil {
			t.Fatal("NewModel() error = nil, want Vertex AI configuration error")
		}
		if !strings.Contains(err.Error(), "Vertex AI") {
			t.Errorf("NewModel() error = %q, want error mentioning Vertex AI", err)
		}
	})
}

func TestNewModel_GeminiAPIVersion(t *testing.T) {
	tests := []struct {
		name           string
		env            map[string]string
		cfg            *genai.ClientConfig
		wantBackend    genai.Backend
		wantAPIVersion string
		wantErr        bool
	}{
		{
			name:           "gemini_api_without_version_uses_v1beta",
			cfg:            &genai.ClientConfig{APIKey: "fake-key", Backend: genai.BackendGeminiAPI},
			wantBackend:    genai.BackendGeminiAPI,
			wantAPIVersion: "v1beta",
		},
		{
			name:           "backend_from_environment_uses_v1beta",
			env:            map[string]string{"GOOGLE_GENAI_USE_VERTEXAI": "false"},
			cfg:            &genai.ClientConfig{APIKey: "fake-key"},
			wantBackend:    genai.BackendGeminiAPI,
			wantAPIVersion: "v1beta",
		},
		{
			name:           "nil_config_uses_v1beta",
			env:            map[string]string{"GOOGLE_API_KEY": "fake-key"},
			wantBackend:    genai.BackendGeminiAPI,
			wantAPIVersion: "v1beta",
		},
		{
			name:           "caller_http_client_uses_v1beta",
			cfg:            &genai.ClientConfig{APIKey: "fake-key", HTTPClient: &http.Client{}},
			wantBackend:    genai.BackendGeminiAPI,
			wantAPIVersion: "v1beta",
		},
		{
			name: "configured_version_is_kept",
			cfg: &genai.ClientConfig{
				APIKey:      "fake-key",
				Backend:     genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{APIVersion: "v1"},
			},
			wantBackend:    genai.BackendGeminiAPI,
			wantAPIVersion: "v1",
		},
		{
			name:           "environment_version_is_kept",
			env:            map[string]string{"GOOGLE_GENAI_API_VERSION": "v1"},
			cfg:            &genai.ClientConfig{APIKey: "fake-key", Backend: genai.BackendGeminiAPI},
			wantBackend:    genai.BackendGeminiAPI,
			wantAPIVersion: "v1",
		},
		{
			name: "vertex_ai_keeps_the_sdk_default",
			cfg: &genai.ClientConfig{
				Backend:    genai.BackendVertexAI,
				Project:    "test-project",
				Location:   "us-central1",
				HTTPClient: &http.Client{},
			},
			wantBackend:    genai.BackendVertexAI,
			wantAPIVersion: "v1beta1",
		},
		{
			name: "vertex_ai_from_environment_keeps_the_sdk_default",
			env: map[string]string{
				"GOOGLE_GENAI_USE_VERTEXAI": "true",
				"GOOGLE_CLOUD_PROJECT":      "test-project",
				"GOOGLE_CLOUD_LOCATION":     "us-central1",
			},
			cfg:            &genai.ClientConfig{HTTPClient: &http.Client{}},
			wantBackend:    genai.BackendVertexAI,
			wantAPIVersion: "v1beta1",
		},
		{
			name: "enterprise_backend_keeps_the_sdk_default",
			cfg: &genai.ClientConfig{
				Backend:    genai.BackendEnterprise,
				Project:    "test-project",
				Location:   "us-central1",
				HTTPClient: &http.Client{},
			},
			wantBackend:    genai.BackendVertexAI,
			wantAPIVersion: "v1beta1",
		},
		{
			name: "enterprise_from_environment_keeps_the_sdk_default",
			env: map[string]string{
				"GOOGLE_GENAI_USE_ENTERPRISE": "true",
				"GOOGLE_CLOUD_PROJECT":        "test-project",
				"GOOGLE_CLOUD_LOCATION":       "us-central1",
			},
			cfg:            &genai.ClientConfig{HTTPClient: &http.Client{}},
			wantBackend:    genai.BackendVertexAI,
			wantAPIVersion: "v1beta1",
		},
		{
			// The SDK maps "beta" to each backend's beta version itself.
			name:           "environment_beta_uses_v1beta",
			env:            map[string]string{"GOOGLE_GENAI_API_VERSION": "beta"},
			cfg:            &genai.ClientConfig{APIKey: "fake-key", Backend: genai.BackendGeminiAPI},
			wantBackend:    genai.BackendGeminiAPI,
			wantAPIVersion: "v1beta",
		},
		{
			// Neither an API key nor a project: resolving the backend fails,
			// and so does NewModel.
			name:    "unusable_config_is_reported",
			cfg:     &genai.ClientConfig{},
			wantErr: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			clearGenaiEnv(t)
			for name, value := range tt.env {
				t.Setenv(name, value)
			}
			var callerVersion string
			if tt.cfg != nil {
				callerVersion = tt.cfg.HTTPOptions.APIVersion
			}

			llm, err := NewModel(t.Context(), "gemini-2.5-flash", tt.cfg)
			if tt.wantErr {
				if err == nil {
					t.Fatal("NewModel() succeeded, want an error")
				}
				return
			}
			if err != nil {
				t.Fatalf("NewModel() error = %v", err)
			}

			got := llm.(*geminiModel).client.ClientConfig()
			if got.Backend != tt.wantBackend {
				t.Errorf("client Backend = %v, want %v", got.Backend, tt.wantBackend)
			}
			if got.HTTPOptions.APIVersion != tt.wantAPIVersion {
				t.Errorf("client APIVersion = %q, want %q", got.HTTPOptions.APIVersion, tt.wantAPIVersion)
			}
			if tt.cfg != nil && tt.cfg.HTTPOptions.APIVersion != callerVersion {
				t.Errorf("NewModel changed the caller's APIVersion to %q, want %q", tt.cfg.HTTPOptions.APIVersion, callerVersion)
			}
		})
	}
}

func TestGenerateContent_LeavesCallerConfigAndHeadersUntouched(t *testing.T) {
	tests := []struct {
		name        string
		makeConfig  func() *genai.GenerateContentConfig
		cacheConfig *model.ContextCacheConfig
		stream      bool
		checkConfig func(t *testing.T, cfg *genai.GenerateContentConfig)
		wantCallerH string
	}{
		{
			name:       "nil config non-stream",
			makeConfig: func() *genai.GenerateContentConfig { return nil },
			checkConfig: func(t *testing.T, cfg *genai.GenerateContentConfig) {
				t.Helper()
				if cfg != nil {
					t.Errorf("req.Config = %+v, want nil", cfg)
				}
			},
		},
		{
			name:        "nil config with context cache",
			makeConfig:  func() *genai.GenerateContentConfig { return nil },
			cacheConfig: &model.ContextCacheConfig{},
			checkConfig: func(t *testing.T, cfg *genai.GenerateContentConfig) {
				t.Helper()
				if cfg != nil {
					t.Errorf("req.Config = %+v, want nil", cfg)
				}
			},
		},
		{
			name:       "nil http options",
			makeConfig: func() *genai.GenerateContentConfig { return &genai.GenerateContentConfig{} },
			stream:     true,
			checkConfig: func(t *testing.T, cfg *genai.GenerateContentConfig) {
				t.Helper()
				if cfg == nil {
					t.Fatal("req.Config = nil, want non-nil")
				}
				if cfg.HTTPOptions != nil {
					t.Errorf("req.Config.HTTPOptions = %+v, want nil", cfg.HTTPOptions)
				}
			},
		},
		{
			name: "nil headers map",
			makeConfig: func() *genai.GenerateContentConfig {
				return &genai.GenerateContentConfig{HTTPOptions: &genai.HTTPOptions{}}
			},
			checkConfig: func(t *testing.T, cfg *genai.GenerateContentConfig) {
				t.Helper()
				if cfg.HTTPOptions.Headers != nil {
					t.Errorf("req.Config.HTTPOptions.Headers = %v, want nil", cfg.HTTPOptions.Headers)
				}
			},
		},
		{
			name: "caller headers map is not mutated",
			makeConfig: func() *genai.GenerateContentConfig {
				return &genai.GenerateContentConfig{
					HTTPOptions: &genai.HTTPOptions{
						Headers: http.Header{"X-Caller": {"yes"}},
					},
				}
			},
			wantCallerH: "yes",
			checkConfig: func(t *testing.T, cfg *genai.GenerateContentConfig) {
				t.Helper()
				want := http.Header{"X-Caller": {"yes"}}
				if diff := cmp.Diff(want, cfg.HTTPOptions.Headers); diff != "" {
					t.Errorf("caller Headers mutated (-want +got):\n%s", diff)
				}
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var sentHeaders http.Header
			transport := roundTripFunc(func(req *http.Request) (*http.Response, error) {
				sentHeaders = req.Header.Clone()
				contentType := "application/json"
				body := `{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`
				if tc.stream {
					contentType = "text/event-stream"
					body = "data: " + body + "\n\n"
				}
				return &http.Response{
					StatusCode: http.StatusOK,
					Header:     http.Header{"Content-Type": {contentType}},
					Body:       io.NopCloser(strings.NewReader(body)),
				}, nil
			})

			llm, err := NewModel(t.Context(), "gemini-2.5-flash", &genai.ClientConfig{
				Backend:    genai.BackendGeminiAPI,
				APIKey:     "test-key",
				HTTPClient: &http.Client{Transport: transport},
			})
			if err != nil {
				t.Fatalf("NewModel() error = %v", err)
			}

			req := &model.LLMRequest{
				Contents:    genai.Text("hello"),
				Config:      tc.makeConfig(),
				CacheConfig: tc.cacheConfig,
			}
			for _, err := range llm.GenerateContent(t.Context(), req, tc.stream) {
				if err != nil {
					t.Fatalf("GenerateContent() error = %v", err)
				}
			}

			tc.checkConfig(t, req.Config)
			if sentHeaders == nil {
				t.Fatal("no request reached transport")
			}
			wantTracking := llm.(*geminiModel).trackingHeader(nil)
			if got := sentHeaders.Get("x-goog-api-client"); !strings.HasPrefix(got, wantTracking) {
				t.Errorf("sent x-goog-api-client = %q, want prefix %q", got, wantTracking)
			}
			if got := sentHeaders.Get("user-agent"); !strings.HasPrefix(got, wantTracking) {
				t.Errorf("sent user-agent = %q, want prefix %q", got, wantTracking)
			}
			if tc.wantCallerH != "" {
				if got := sentHeaders.Get("X-Caller"); got != tc.wantCallerH {
					t.Errorf("sent X-Caller = %q, want %q", got, tc.wantCallerH)
				}
			}
		})
	}
}

func TestGenerateContent_ConcurrentSharedConfig(t *testing.T) {
	transport := roundTripFunc(func(_ *http.Request) (*http.Response, error) {
		return &http.Response{
			StatusCode: http.StatusOK,
			Header:     http.Header{"Content-Type": {"application/json"}},
			Body:       io.NopCloser(strings.NewReader(`{"candidates":[{"content":{"role":"model","parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`)),
		}, nil
	})
	llm, err := NewModel(t.Context(), "gemini-2.5-flash", &genai.ClientConfig{
		Backend:    genai.BackendGeminiAPI,
		APIKey:     "test-key",
		HTTPClient: &http.Client{Transport: transport},
	})
	if err != nil {
		t.Fatalf("NewModel() error = %v", err)
	}

	sharedCfg := &genai.GenerateContentConfig{
		HTTPOptions: &genai.HTTPOptions{
			Headers: http.Header{"X-Shared": {"1"}},
		},
	}

	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			req := &model.LLMRequest{
				Contents: genai.Text("hello"),
				Config:   sharedCfg,
			}
			for _, err := range llm.GenerateContent(t.Context(), req, false) {
				if err != nil {
					t.Errorf("GenerateContent() error = %v", err)
				}
			}
		})
	}
	wg.Wait()

	want := http.Header{"X-Shared": {"1"}}
	if diff := cmp.Diff(want, sharedCfg.HTTPOptions.Headers); diff != "" {
		t.Errorf("shared Headers mutated (-want +got):\n%s", diff)
	}
}

func TestContextCache_NilRequestConfig(t *testing.T) {
	req := &model.LLMRequest{
		Contents:                 genai.Text("hello"),
		PreviousPromptTokenCount: 5000,
		CacheConfig:              &model.ContextCacheConfig{},
	}
	if got := estimatePrefixTokens(req, 1); got != 5000 {
		t.Errorf("estimatePrefixTokens() = %d, want 5000", got)
	}
	applied := applyCache(req, "cachedContents/test", 1)
	if applied.Config == nil || applied.Config.CachedContent != "cachedContents/test" {
		t.Errorf("applyCache() Config = %+v, want CachedContent=%q", applied.Config, "cachedContents/test")
	}
	if req.Config != nil {
		t.Errorf("applyCache() mutated req.Config to %+v, want nil", req.Config)
	}
}
