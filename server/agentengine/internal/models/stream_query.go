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

package models

import (
	"encoding/json"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/genaijson"
	"google.golang.org/adk/v2/session"
)

// StreamQueryRequest is a struct representing JSON-encoded payload to async_stream_query method with dedicated Input with full genai.Content.
type StreamQueryRequest struct {
	ClassMethod string           `json:"class_method"`
	Input       StreamQueryInput `json:"input"`
}

// StreamQueryInput is the actual Input for async_stream_query method.
type StreamQueryInput struct {
	UserID    string        `json:"user_id"`
	SessionID string        `json:"session_id"`
	Message   genai.Content `json:"message"`
}

// UnmarshalJSON implements [encoding/json.Unmarshaler].
func (in *StreamQueryInput) UnmarshalJSON(b []byte) error {
	type fields StreamQueryInput
	req := struct {
		*fields
		Message messageJSON `json:"message"`
	}{fields: (*fields)(in)}
	if err := json.Unmarshal(b, &req); err != nil {
		return err
	}
	in.Message = genai.Content(req.Message)
	return nil
}

// messageJSON decodes a message from any Gen AI client. Python's
// content.model_dump(mode="json") writes snake_case keys and URL-safe base64,
// which the Python Agent Engine template (AdkApp) accepts next to camelCase.
type messageJSON genai.Content

// UnmarshalJSON implements [encoding/json.Unmarshaler].
func (m *messageJSON) UnmarshalJSON(b []byte) error {
	var content any
	if err := json.Unmarshal(b, &content); err != nil {
		return err
	}
	normalized, err := json.Marshal(genaijson.NormalizeContent(content))
	if err != nil {
		return err
	}
	return json.Unmarshal(normalized, (*genai.Content)(m))
}

// StreamQueryTextRequest is a struct representing JSON-encoded payload to async_stream_query method with dedicated Input with simple text as the content.
type StreamQueryTextRequest struct {
	ClassMethod string               `json:"class_method"`
	Input       StreamQueryTextInput `json:"input"`
}

// StreamQueryTextInput is the actual Input for async_stream_query method.
type StreamQueryTextInput struct {
	UserID    string `json:"user_id"`
	SessionID string `json:"session_id"`
	Message   string `json:"message"`
}

// StreamQueryResponse defines the content of event data for async_stream_query method.
// It is returned as one line with JSON-encoded StreamQuerySSEResponse
// Please mind that errors are also returned by this method
type StreamQuerySSEResponse session.Event
