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
	"log"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

// exampleStream is an agent run of three events: a streamed chunk, the final text that replaces it, and an
// event without content that escalates.
func exampleStream() []*session.Event {
	chunk := func(text string, partial bool) *session.Event {
		return &session.Event{
			Author:      "weather-agent",
			LLMResponse: model.LLMResponse{Content: genai.NewContentFromText(text, genai.RoleModel), Partial: partial},
		}
	}
	return []*session.Event{
		chunk("Sunny", true),
		chunk("Sunny, 21 degrees", false),
		{Author: "weather-agent", Actions: session.EventActions{Escalate: true}},
	}
}

func ExampleEventToA2AEvents() {
	ctx := context.Background()
	task := a2a.TaskInfo{TaskID: "task-1", ContextID: "ctx-1"}
	open := make(map[string]a2a.ArtifactID) // One map for the whole run.

	for _, ev := range exampleStream() {
		updates, err := adka2a.EventToA2AEvents(ctx, ev, open, task, nil)
		if err != nil {
			log.Fatal(err)
		}
		for _, u := range updates {
			switch u := u.(type) {
			case *a2a.TaskArtifactUpdateEvent:
				fmt.Printf("artifact append=%t last=%t open=%d\n", u.Append, u.LastChunk, len(open))
			case *a2a.TaskStatusUpdateEvent:
				fmt.Printf("status state=%s escalate=%v\n", u.Status.State, u.Status.Message.Metadata["adk_escalate"])
			}
		}
	}
	// Output:
	// artifact append=false last=false open=1
	// artifact append=false last=true open=0
	// status state=TASK_STATE_WORKING escalate=true
}

func ExampleEventToA2AEvents_executorHook() {
	config := adka2a.ExecutorConfig{
		// RunnerConfig: ..., // Your agent and services.
		ADKEventConverterProvider: func(ctx context.Context, task a2a.TaskInfo, pc adka2a.GenAIPartConverter) (adka2a.ADKEventConverter, error) {
			open := make(map[string]a2a.ArtifactID) // The executor calls the provider once per run.
			return func(ctx context.Context, ev *session.Event) ([]a2a.Event, error) {
				return adka2a.EventToA2AEvents(ctx, ev, open, task, pc)
			}, nil
		},
	}

	// The executor made with adka2a.NewExecutor(config) calls the provider and the converter itself; here they
	// are called directly over the events of one run.
	ctx := context.Background()
	convert, err := config.ADKEventConverterProvider(ctx, a2a.TaskInfo{TaskID: "task-1", ContextID: "ctx-1"}, nil)
	if err != nil {
		log.Fatal(err)
	}
	var firstID a2a.ArtifactID
	for _, ev := range exampleStream() {
		updates, err := convert(ctx, ev)
		if err != nil {
			log.Fatal(err)
		}
		for _, u := range updates {
			switch u := u.(type) {
			case *a2a.TaskArtifactUpdateEvent:
				if firstID == "" {
					firstID = u.Artifact.ID
				}
				fmt.Printf("artifact-update task=%s append=%t last=%t same-artifact=%t\n", u.TaskID, u.Append, u.LastChunk, u.Artifact.ID == firstID)
			case *a2a.TaskStatusUpdateEvent:
				fmt.Printf("status-update task=%s state=%s\n", u.TaskID, u.Status.State)
			}
		}
	}
	// Output:
	// artifact-update task=task-1 append=false last=false same-artifact=true
	// artifact-update task=task-1 append=false last=true same-artifact=true
	// status-update task=task-1 state=TASK_STATE_WORKING
}
