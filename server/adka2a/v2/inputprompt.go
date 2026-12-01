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

package adka2a

import (
	"context"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	iremoteagent "google.golang.org/adk/v2/internal/agent/remoteagent"
	"google.golang.org/adk/v2/platform"
)

// withRequiredInputCall lets an ADK caller treat a non-ADK peer's pause for
// input or authentication as a long-running tool call. When state is
// input-required or auth-required and c holds no long-running id, it replaces
// the last part of c.parts that has a usable prompt by a synthetic function
// call whose only argument is that prompt, and records the call's id as c's
// only long-running id. For a task, c.parts holds the artifact parts followed
// by the used status message's parts, so an artifact part can be replaced.
func withRequiredInputCall(ctx context.Context, state a2a.TaskState, c convertedParts) convertedParts {
	if len(c.longRunning) > 0 {
		return c
	}
	var name, argKey string
	switch state {
	case a2a.TaskStateInputRequired:
		name, argKey = iremoteagent.RequiredInputCallName, "input_required"
	case a2a.TaskStateAuthRequired:
		name, argKey = iremoteagent.RequiredAuthCallName, "auth_required"
	default:
		return c
	}
	for i := len(c.parts) - 1; i >= 0; i-- {
		prompt := userInputPrompt(c.parts[i])
		if prompt == nil {
			continue
		}
		id := platform.NewUUID(ctx)
		c.parts[i] = &genai.Part{FunctionCall: &genai.FunctionCall{ID: id, Name: name, Args: map[string]any{argKey: prompt}}}
		c.longRunning = []string{id}
		return c
	}
	return c
}

// userInputPrompt returns the part's text when it is non-empty, or the data
// object of a tagged text/plain data blob in either of its forms when the
// object is non-empty, and nil otherwise.
func userInputPrompt(part *genai.Part) any {
	if part.Text != "" {
		return part.Text
	}
	raw, ok := validateDataPartJSON(part)
	if !ok {
		return nil
	}
	data, _, err := decodeDataPartBlob(raw)
	if err != nil {
		return nil
	}
	m, ok := data.(map[string]any)
	if !ok || len(m) == 0 {
		return nil
	}
	return m
}
