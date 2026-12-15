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

package remoteagent

import (
	"context"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/server/fileuri"
	"google.golang.org/adk/v2/session"
)

// fileURIPartConverter returns the part converter for an operator-set policy:
// next with every part it returns checked by policy, or policy's own
// conversion when next is nil.
func fileURIPartConverter(next adka2a.A2APartConverter, policy *fileuri.Policy) adka2a.A2APartConverter {
	if next == nil {
		return func(ctx context.Context, _ a2a.Event, part *a2a.Part) (*genai.Part, error) {
			return adka2a.ToGenAIPartWithPolicy(ctx, part, policy)
		}
	}
	return func(ctx context.Context, event a2a.Event, part *a2a.Part) (*genai.Part, error) {
		converted, err := next(ctx, event, part)
		if err != nil || converted == nil {
			return converted, err
		}
		return policy.CheckPart(ctx, converted), nil
	}
}

// checkFileURIs applies policy to the parts of an event a custom Converter
// returned. It replaces event.Content with a checked copy rather than editing
// the parts the converter returned.
func checkFileURIs(ctx context.Context, policy *fileuri.Policy, event *session.Event) {
	if event == nil || event.Content == nil {
		return
	}
	parts := make([]*genai.Part, len(event.Content.Parts))
	for i, part := range event.Content.Parts {
		parts[i] = policy.CheckPart(ctx, part)
	}
	content := *event.Content
	content.Parts = parts
	event.Content = &content
}
