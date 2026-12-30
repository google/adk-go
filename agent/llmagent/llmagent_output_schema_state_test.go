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

package llmagent_test

import (
	"reflect"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

func outputSchemaReply(reply string) *scriptedLLM {
	return &scriptedLLM{turns: []*model.LLMResponse{{Content: &genai.Content{
		Role:  "model",
		Parts: []*genai.Part{genai.NewPartFromText(reply)},
	}}}}
}

func runOutputSchemaAgent(t *testing.T, root agent.Agent, svc session.Service, artifactService artifact.Service, sessionID string) ([]*session.Event, error) {
	t.Helper()
	r, err := runner.New(runner.Config{
		AppName:         "app",
		Agent:           root,
		SessionService:  svc,
		ArtifactService: artifactService,
	})
	if err != nil {
		t.Fatalf("runner.New: %v", err)
	}
	if _, err := svc.Create(t.Context(), &session.CreateRequest{
		AppName: "app", UserID: "u", SessionID: sessionID,
	}); err != nil {
		t.Fatalf("session.Create: %v", err)
	}
	var events []*session.Event
	var runErr error
	for ev, err := range r.Run(t.Context(), "u", sessionID, genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{}) {
		if ev != nil {
			events = append(events, ev)
		}
		if err != nil {
			runErr = err
		}
	}
	return events, runErr
}

func outputState(t *testing.T, svc session.Service, sessionID, key string) (any, bool) {
	t.Helper()
	got, err := svc.Get(t.Context(), &session.GetRequest{
		AppName: "app", UserID: "u", SessionID: sessionID,
	})
	if err != nil {
		t.Fatalf("session.Get: %v", err)
	}
	v, err := got.Session.State().Get(key)
	return v, err == nil
}

func TestOutputKeyWithOutputSchema(t *testing.T) {
	t.Parallel()
	objectSchema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"city": {Type: genai.TypeString},
		},
		Required: []string{"city"},
	}

	arraySchema := &genai.Schema{Type: genai.TypeArray, Items: &genai.Schema{Type: genai.TypeString}}

	tests := []struct {
		name    string
		schema  *genai.Schema
		reply   string
		want    any
		wantErr bool
	}{
		{
			name:   "valid object is stored parsed",
			schema: objectSchema,
			reply:  `{"city":"Paris"}`,
			want:   map[string]any{"city": "Paris"},
		},
		{
			name:    "invalid JSON fails the run",
			schema:  objectSchema,
			reply:   "not json at all",
			wantErr: true,
		},
		{
			name:    "object not matching the schema fails the run",
			schema:  objectSchema,
			reply:   `{"country":"France"}`,
			wantErr: true,
		},
		{
			name:   "valid array is stored parsed",
			schema: arraySchema,
			reply:  `["red","green"]`,
			want:   []any{"red", "green"},
		},
		{
			name:    "array with an incompatible item fails the run",
			schema:  arraySchema,
			reply:   `["red",1]`,
			wantErr: true,
		},
		{
			name:    "object under an array schema fails the run",
			schema:  arraySchema,
			reply:   `{}`,
			wantErr: true,
		},
		{
			name:   "valid string is stored without JSON quotes",
			schema: &genai.Schema{Type: genai.TypeString},
			reply:  `"red"`,
			want:   "red",
		},
		{
			name:   "valid number is stored parsed",
			schema: &genai.Schema{Type: genai.TypeNumber},
			reply:  `0.25`,
			want:   0.25,
		},
		{
			name:   "valid boolean is stored parsed",
			schema: &genai.Schema{Type: genai.TypeBoolean},
			reply:  `false`,
			want:   false,
		},
		{
			name:    "fraction under an integer schema fails the run",
			schema:  &genai.Schema{Type: genai.TypeInteger},
			reply:   `0.25`,
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			a, err := llmagent.New(llmagent.Config{
				Name:         "extract",
				Model:        outputSchemaReply(tc.reply),
				OutputSchema: tc.schema,
				OutputKey:    "out",
			})
			if err != nil {
				t.Fatalf("llmagent.New: %v", err)
			}
			svc := session.InMemoryService()
			_, runErr := runOutputSchemaAgent(t, a, svc, nil, "s")
			if (runErr != nil) != tc.wantErr {
				t.Fatalf("run error = %v, wantErr %v", runErr, tc.wantErr)
			}
			got, ok := outputState(t, svc, "s", "out")
			if tc.wantErr {
				if ok {
					t.Errorf("state[out] = %#v, want it unset after a failed run", got)
				}
				return
			}
			if !ok || !reflect.DeepEqual(got, tc.want) {
				t.Errorf("state[out] has type %T, present = %v; want a present %T with the parsed value", got, ok, tc.want)
			}
		})
	}
}

func TestOutputKeyWithOutputSchemaSequential(t *testing.T) {
	t.Parallel()
	schema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"city": {Type: genai.TypeString},
		},
		Required: []string{"city"},
	}

	for _, outArtifact := range []string{"", "reply.json"} {
		t.Run("OutputArtifact="+outArtifact, func(t *testing.T) {
			t.Parallel()
			extract, err := llmagent.New(llmagent.Config{
				Name:           "extract",
				Model:          outputSchemaReply(`{"city":"Paris"}`),
				OutputSchema:   schema,
				OutputKey:      "out",
				OutputArtifact: outArtifact,
			})
			if err != nil {
				t.Fatalf("llmagent.New: %v", err)
			}
			pipeline, err := sequentialagent.New(sequentialagent.Config{
				AgentConfig: agent.Config{Name: "pipeline", SubAgents: []agent.Agent{extract}},
			})
			if err != nil {
				t.Fatalf("sequentialagent.New: %v", err)
			}
			svc := session.InMemoryService()
			if _, err := runOutputSchemaAgent(t, pipeline, svc, artifact.InMemoryService(), "s"); err != nil {
				t.Fatalf("run: %v", err)
			}
			got, ok := outputState(t, svc, "s", "out")
			if !ok {
				t.Fatal("state[out] is unset, want the parsed object")
			}
			want := map[string]any{"city": "Paris"}
			if !reflect.DeepEqual(got, want) {
				t.Errorf("state[out] = %#v (%T), want %#v", got, got, want)
			}
		})
	}
}

func TestOutputKeyWithOutputSchemaBeforeAgentCallback(t *testing.T) {
	t.Parallel()
	schema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"city": {Type: genai.TypeString},
		},
		Required: []string{"city"},
	}

	tests := []struct {
		name    string
		reply   string
		want    any
		wantErr bool
	}{
		{
			name:  "valid object is stored parsed",
			reply: `{"city":"Paris"}`,
			want:  map[string]any{"city": "Paris"},
		},
		{
			name:    "invalid JSON fails the run",
			reply:   "not json at all",
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			a, err := llmagent.New(llmagent.Config{
				Name:         "extract",
				Model:        &FakeLLM{},
				OutputSchema: schema,
				OutputKey:    "out",
				BeforeAgentCallbacks: []agent.BeforeAgentCallback{
					func(agent.Context) (*genai.Content, error) {
						return genai.NewContentFromText(tc.reply, genai.RoleModel), nil
					},
				},
			})
			if err != nil {
				t.Fatalf("llmagent.New: %v", err)
			}
			svc := session.InMemoryService()
			events, runErr := runOutputSchemaAgent(t, a, svc, nil, "s")
			if (runErr != nil) != tc.wantErr {
				t.Fatalf("run error = %v, wantErr %v", runErr, tc.wantErr)
			}
			got, ok := outputState(t, svc, "s", "out")
			if tc.wantErr {
				if len(events) != 0 {
					t.Errorf("run yielded %d events, want none when the callback response fails validation", len(events))
				}
				if ok {
					t.Errorf("state[out] = %#v, want it unset after a failed run", got)
				}
				return
			}
			if len(events) != 1 {
				t.Errorf("run yielded %d events, want 1", len(events))
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("state[out] = %#v (%T), want %#v", got, got, tc.want)
			}
		})
	}
}

// A workflow node and an agent with OutputArtifact parse the reply on their own
// paths, so both have to accept the non-object schemas that a plain Run accepts.
func TestNonObjectOutputSchema(t *testing.T) {
	t.Parallel()
	stringSchema := &genai.Schema{Type: genai.TypeString}
	arraySchema := &genai.Schema{Type: genai.TypeArray, Items: stringSchema}

	tests := []struct {
		name    string
		schema  *genai.Schema
		reply   string
		want    any
		wantErr bool
	}{
		{name: "array", schema: arraySchema, reply: `["red","green"]`, want: []any{"red", "green"}},
		{name: "empty array", schema: arraySchema, reply: `[]`, want: []any{}},
		{name: "lowercase type", schema: &genai.Schema{Type: "array", Items: stringSchema}, reply: `["red"]`, want: []any{"red"}},
		{name: "string", schema: stringSchema, reply: `"red"`, want: "red"},
		{name: "number", schema: &genai.Schema{Type: genai.TypeNumber}, reply: `0.25`, want: 0.25},
		{name: "false", schema: &genai.Schema{Type: genai.TypeBoolean}, reply: `false`, want: false},
		{name: "anyOf", schema: &genai.Schema{AnyOf: []*genai.Schema{stringSchema, arraySchema}}, reply: `["red"]`, want: []any{"red"}},
		{name: "array with an incompatible item", schema: arraySchema, reply: `["red",1]`, wantErr: true},
		{name: "object under an array schema", schema: arraySchema, reply: `{}`, wantErr: true},
		{name: "null under a string schema", schema: stringSchema, reply: `null`, wantErr: true},
	}

	for _, tc := range tests {
		for _, placement := range []string{"node", "artifact"} {
			t.Run(tc.name+"/"+placement, func(t *testing.T) {
				t.Parallel()
				cfg := llmagent.Config{
					Name:         "extract",
					Model:        outputSchemaReply(tc.reply),
					OutputSchema: tc.schema,
				}
				// With OutputKey set, a bad reply already fails when the state
				// is saved, before the path under test sees it.
				if !tc.wantErr {
					cfg.OutputKey = "out"
				}
				if placement == "artifact" {
					cfg.OutputArtifact = "reply.json"
				}
				a, err := llmagent.New(cfg)
				if err != nil {
					t.Fatalf("llmagent.New: %v", err)
				}
				root := a
				if placement == "node" {
					node, err := workflow.NewAgentNode(a, workflow.NodeConfig{})
					if err != nil {
						t.Fatalf("workflow.NewAgentNode: %v", err)
					}
					root, err = workflowagent.New(workflowagent.Config{
						Name:      "root",
						SubAgents: []agent.Agent{a},
						Edges:     workflow.Chain(workflow.Start, node),
					})
					if err != nil {
						t.Fatalf("workflowagent.New: %v", err)
					}
				}
				svc := session.InMemoryService()
				events, runErr := runOutputSchemaAgent(t, root, svc, artifact.InMemoryService(), "s")
				if (runErr != nil) != tc.wantErr {
					t.Fatalf("run error = %v, wantErr %v", runErr, tc.wantErr)
				}
				if tc.wantErr {
					return
				}
				if got, ok := outputState(t, svc, "s", "out"); !ok || !reflect.DeepEqual(got, tc.want) {
					t.Errorf("state[out] = %#v, present = %v; want %#v", got, ok, tc.want)
				}
				if placement != "node" {
					return
				}
				var outputs []any
				for _, ev := range events {
					if ev.Author == "extract" && ev.Output != nil {
						outputs = append(outputs, ev.Output)
					}
				}
				if want := []any{tc.want}; !reflect.DeepEqual(outputs, want) {
					t.Errorf("node outputs = %#v, want %#v", outputs, want)
				}
			})
		}
	}
}

// ProcessLLMAgentOutput keeps the reply text for a literal null reply even
// under a non-nullable object schema with no required keys: validation
// would reject the null (#3101), but the agent's historical behavior is to
// treat the reply as plain text output.
func TestProcessLLMAgentOutputNullNonNullableObject(t *testing.T) {
	t.Parallel()
	a, err := llmagent.New(llmagent.Config{
		Name:  "extract",
		Model: outputSchemaReply("null"),
		OutputSchema: &genai.Schema{
			Type:       genai.TypeObject,
			Properties: map[string]*genai.Schema{"name": {Type: genai.TypeString}},
		},
	})
	if err != nil {
		t.Fatalf("llmagent.New: %v", err)
	}
	ev := &session.Event{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("null", genai.RoleModel)}}
	if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
		t.Fatalf("ProcessLLMAgentOutput(null) under non-nullable object schema: %v", err)
	}
	if ev.Output != nil {
		t.Errorf("Output = %#v, want nil", ev.Output)
	}
	if ev.NodeInfo == nil || !ev.NodeInfo.MessageAsOutput {
		t.Errorf("MessageAsOutput is not set")
	}
}

// ProcessLLMAgentOutput flags a null reply so that the event keeps the reply
// text as the node output.
func TestProcessLLMAgentOutputNullForNullableArray(t *testing.T) {
	t.Parallel()
	for _, reply := range []string{"null", " null\n"} {
		a, err := llmagent.New(llmagent.Config{
			Name:  "extract",
			Model: outputSchemaReply(reply),
			OutputSchema: &genai.Schema{
				Type: genai.TypeArray, Items: &genai.Schema{Type: genai.TypeString}, Nullable: new(true),
			},
		})
		if err != nil {
			t.Fatalf("llmagent.New: %v", err)
		}
		ev := &session.Event{LLMResponse: model.LLMResponse{Content: genai.NewContentFromText(reply, genai.RoleModel)}}
		if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
			t.Fatalf("ProcessLLMAgentOutput(%q): %v", reply, err)
		}
		if ev.Output != nil {
			t.Errorf("reply %q: Output = %#v, want nil", reply, ev.Output)
		}
		if ev.NodeInfo == nil || !ev.NodeInfo.MessageAsOutput {
			t.Errorf("reply %q: MessageAsOutput is not set", reply)
		}
	}
}
