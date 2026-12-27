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

// Package geminidecisions implements
// [google.golang.org/adk/v2/exp/classifier.Classifier] for the Gemini Decisions
// API over direct HTTP on both the Gemini Developer API (default v1beta) and
// Vertex AI (default v1beta1).
//
// This package is experimental; its API and behavior may change or be removed
// in a later version without notice.
//
// The default model is [DefaultModel] ("gemini-decision-2"). Every question
// passed to [Classifier.Classify] must set Instructions, and
// [classifier.Binary] questions are sent with wire type "noul". Inputs may be
// strings, JSON-serializable values, or a single top-level [genai.Content]
// carrying text, inline data, or file URI parts (thought parts are skipped).
// When the API blocks an input (via a blocked HTTP 400 error code on the Gemini
// Developer API or prompt_feedback on a 2xx response), every requested question
// receives a [classifier.RefusalAnswer].
//
// By default the classifier targets the Gemini Developer API with an API key
// (Config.APIKey, GOOGLE_API_KEY, or GEMINI_API_KEY). When Config.VertexAI is
// nil, Vertex AI is selected only when no API key is configured and
// GOOGLE_GENAI_USE_ENTERPRISE (or, if unset, GOOGLE_GENAI_USE_VERTEXAI) is
// "1" or "true". On Vertex AI, the default location is [DefaultVertexLocation]
// ("global"); GOOGLE_CLOUD_LOCATION and GOOGLE_CLOUD_REGION are not read.
//
//	clf, err := geminidecisions.New(geminidecisions.Config{}) // reads GOOGLE_API_KEY on Classify
//	if err != nil {
//		return err
//	}
//	resp, err := clf.Classify(ctx, "My invoice was charged twice.", map[string]classifier.Question{
//		"department": classifier.Choice{
//			Instructions: "Which team should handle this ticket?",
//			Criteria: map[string]any{
//				"billing":   "Invoices, refunds, or subscription charges",
//				"technical": nil,
//			},
//		},
//	})
package geminidecisions
