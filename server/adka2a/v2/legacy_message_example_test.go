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

package adka2a_test

import (
	"context"
	"fmt"
	"strings"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	adka2a "google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

// A part converter may replace one part with several. This one sends each
// line of a text part as its own A2A text part and converts every other part
// by default.
func ExampleLegacyEventToMessage() {
	splitLines := func(_ context.Context, event *session.Event, part *genai.Part) ([]*a2a.Part, error) {
		if part.Text == "" {
			return adka2a.ToA2AParts([]*genai.Part{part}, event.LongRunningToolIDs)
		}
		var parts []*a2a.Part
		for line := range strings.Lines(part.Text) {
			parts = append(parts, a2a.NewTextPart(strings.TrimSuffix(line, "\n")))
		}
		return parts, nil
	}
	event := &session.Event{
		Author: "writer",
		LLMResponse: model.LLMResponse{
			Content: genai.NewContentFromText("first line\nsecond line", genai.RoleModel),
		},
	}

	msg, err := adka2a.LegacyEventToMessage(context.Background(), event, a2a.MessageRoleAgent, splitLines)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Println(msg.Role)
	for _, part := range msg.Parts {
		fmt.Println(part.Text())
	}
	// Output:
	// ROLE_AGENT
	// first line
	// second line
}
