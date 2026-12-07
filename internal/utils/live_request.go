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

package utils

import (
	"context"
	"errors"
	"maps"
	"slices"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// ErrUserFunctionCall is returned by [PrepareLiveRequest] when req.Content
// contains a FunctionCall part.
var ErrUserFunctionCall = errors.New("user message cannot contain function calls")

// PrepareLiveRequest shallow-clones req.StateDelta, strips nil parts, rejects
// user function calls with [ErrUserFunctionCall], and defaults an empty
// non-function-response Role to genai.RoleUser on a shallow copy of
// req.Content. Close sentinel requests (req.Close == true) and nil Content skip
// Content normalization and validation while still cloning non-nil StateDelta.
func PrepareLiveRequest(req *agent.LiveRequest) error {
	if req == nil {
		return nil
	}
	if req.StateDelta != nil {
		req.StateDelta = maps.Clone(req.StateDelta)
	}
	if req.Close || req.Content == nil {
		return nil
	}
	copied := false
	if slices.Contains(req.Content.Parts, nil) {
		content := *req.Content
		content.Parts = slices.DeleteFunc(slices.Clone(content.Parts), func(p *genai.Part) bool {
			return p == nil
		})
		req.Content = &content
		copied = true
	}
	if len(FunctionCalls(req.Content)) > 0 {
		return ErrUserFunctionCall
	}
	if len(req.Content.Parts) > 0 && len(FunctionResponses(req.Content)) == 0 && req.Content.Role == "" {
		if !copied {
			content := *req.Content
			req.Content = &content
		}
		req.Content.Role = genai.RoleUser
	}
	return nil
}

// NewLiveUserEvent builds the session user event to record for a prepared
// live request, or returns nil when req produces neither a user content event
// nor a state delta update.
func NewLiveUserEvent(ctx context.Context, invocationID string, req agent.LiveRequest) *session.Event {
	contentEvent := req.Content != nil && len(req.Content.Parts) > 0 && !req.Close && !req.Partial && len(FunctionResponses(req.Content)) == 0
	if !contentEvent && len(req.StateDelta) == 0 {
		return nil
	}
	ev := session.NewEvent(ctx, invocationID)
	ev.Author = genai.RoleUser
	if contentEvent {
		ev.LLMResponse = model.LLMResponse{
			Content: req.Content,
		}
	}
	if len(req.StateDelta) > 0 {
		ev.Actions.StateDelta = maps.Clone(req.StateDelta)
	}
	return ev
}

// WithoutTempState returns event without state-delta keys prefixed with
// "temp:", which session services do not persist on stored events. When event
// has no "temp:" state-delta keys (including nil or empty deltas),
// WithoutTempState returns event unchanged; otherwise it returns a shallow copy
// with a new Actions.StateDelta map holding the remaining keys (empty and
// non-nil when every key had the "temp:" prefix).
func WithoutTempState(event *session.Event) *session.Event {
	delta := event.Actions.StateDelta
	kept := make(map[string]any, len(delta))
	for k, v := range delta {
		if strings.HasPrefix(k, "temp:") {
			continue
		}
		kept[k] = v
	}
	if len(kept) == len(delta) {
		return event
	}
	clone := *event
	clone.Actions.StateDelta = kept
	return &clone
}
