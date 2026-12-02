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
	"errors"
	"slices"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

const deniedPNG = `[A2A file reference not loaded: name="", mime="image/png"]`

func pngPart(uri string) *a2a.Part { return a2a.NewFileURLPart(a2a.URL(uri), "image/png") }

// peerEventKinds are the ways a peer can return a file part.
var peerEventKinds = map[string]func(uri string) []a2a.Event{
	"message": func(uri string) []a2a.Event {
		return []a2a.Event{a2a.NewMessage(a2a.MessageRoleAgent, pngPart(uri))}
	},
	"task": func(uri string) []a2a.Event {
		return []a2a.Event{&a2a.Task{
			Status:    a2a.TaskStatus{State: a2a.TaskStateCompleted},
			Artifacts: []*a2a.Artifact{{ID: a2a.NewArtifactID(), Parts: a2a.ContentParts{pngPart(uri)}}},
		}}
	},
	"working status": func(uri string) []a2a.Event {
		return []a2a.Event{
			newFinalStatusUpdate(&a2a.Task{}, a2a.TaskStateWorking, pngPart(uri)),
			newFinalStatusUpdate(&a2a.Task{}, a2a.TaskStateCompleted),
		}
	},
	"final status": func(uri string) []a2a.Event {
		return []a2a.Event{newFinalStatusUpdate(&a2a.Task{}, a2a.TaskStateCompleted, pngPart(uri))}
	},
	"artifact update": func(uri string) []a2a.Event {
		update := a2a.NewArtifactUpdateEvent(&a2a.Task{}, a2a.NewArtifactID(), pngPart(uri))
		update.Append = false // the first update creates the artifact
		return []a2a.Event{update, newFinalStatusUpdate(&a2a.Task{}, a2a.TaskStateCompleted)}
	},
}

// remoteFileParts runs a remote agent whose peer replays events, followed by a
// local LLM agent, and returns the file parts (FileData URI or text other than
// the user's) in the remote agent's events and in the local model's request.
func remoteFileParts(t *testing.T, cfg A2AConfig, events []a2a.Event) (emitted, toModel []string) {
	t.Helper()
	emitted, _, toModel = remoteFilePartsMode(t, cfg, events, "")
	return emitted, toModel
}

// remoteFilePartsMode is remoteFileParts with the given streaming mode, and
// also returns the file parts in partial events. Any mode but
// StreamingModeNone streams from the peer.
func remoteFilePartsMode(t *testing.T, cfg A2AConfig, events []a2a.Event, mode agent.StreamingMode) (emitted, partial, toModel []string) {
	t.Helper()
	server := startA2AServer(newA2AEventReplay(t, events))
	t.Cleanup(server.Close)
	cfg.Name = "peer"
	cfg.AgentCard = &a2a.AgentCard{
		SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(server.URL, a2a.TransportProtocolJSONRPC)},
		Capabilities:        a2a.AgentCapabilities{Streaming: true},
	}
	remote := utils.Must(NewA2A(cfg))
	llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("ok", genai.RoleModel)}}
	local := utils.Must(llmagent.New(llmagent.Config{Name: "local", Model: llm}))
	root := utils.Must(sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{Name: "root", SubAgents: []agent.Agent{remote, local}},
	}))
	r, err := runner.New(runner.Config{AppName: "app", Agent: root, SessionService: session.InMemoryService(), AutoCreateSession: true})
	if err != nil {
		t.Fatal(err)
	}
	collect := func(c *genai.Content, into *[]string) {
		if c == nil {
			return
		}
		for _, p := range c.Parts {
			switch {
			case p.FileData != nil:
				*into = append(*into, p.FileData.FileURI)
			case p.Text != "" && p.Text != "hi" && p.Text != "ok" && p.Text != "For context:":
				*into = append(*into, p.Text)
			}
		}
	}
	for ev, err := range r.Run(t.Context(), "u", "s", genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{StreamingMode: mode}) {
		if err != nil {
			t.Fatalf("Run() error = %v", err)
		}
		switch {
		case ev.Author != "peer":
		case ev.Partial:
			collect(ev.Content, &partial)
		default:
			collect(ev.Content, &emitted)
		}
	}
	if len(llm.Requests) == 0 {
		t.Fatal("the local model was not called")
	}
	for _, c := range llm.Requests[0].Contents {
		collect(c, &toModel)
	}
	return emitted, partial, toModel
}

func TestRemoteAgent_FileURIPolicy(t *testing.T) {
	const uri = "gs://other-bucket/sessions/s1/chart.png"
	for name, events := range peerEventKinds {
		for _, mode := range []agent.StreamingMode{"", agent.StreamingModeNone} {
			t.Run("default denies/"+name+"/mode="+string(mode), func(t *testing.T) {
				t.Setenv("ADK_A2A_ALLOW_ALL_FILE_URIS", "")
				emitted, partial, toModel := remoteFilePartsMode(t, A2AConfig{}, events(uri), mode)
				wantEmitted, wantPartial := []string{deniedPNG}, []string(nil)
				streaming := mode != agent.StreamingModeNone
				switch name {
				case "working status":
					// A working status is a partial event when streaming, and
					// not part of the final result without streaming.
					wantEmitted = nil
					if streaming {
						wantPartial = []string{deniedPNG}
					}
				case "artifact update":
					// Streamed, the chunk comes before the aggregated event.
					if streaming {
						wantPartial = []string{deniedPNG}
					}
				}
				if diff := cmp.Diff(wantEmitted, emitted); diff != "" {
					t.Errorf("remote agent events (-want +got):\n%s", diff)
				}
				if diff := cmp.Diff(wantPartial, partial); diff != "" {
					t.Errorf("remote agent partial events (-want +got):\n%s", diff)
				}
				if slices.Contains(toModel, uri) {
					t.Errorf("the local model received the peer's URI: %q", toModel)
				}
			})
		}
	}

	t.Run("env var allows all", func(t *testing.T) {
		t.Setenv("ADK_A2A_ALLOW_ALL_FILE_URIS", "1")
		emitted, _ := remoteFileParts(t, A2AConfig{}, peerEventKinds["message"](uri))
		if diff := cmp.Diff([]string{uri}, emitted); diff != "" {
			t.Errorf("remote agent events (-want +got):\n%s", diff)
		}
	})

	policy, err := adka2a.AllowFileURIPrefixes("gs://peer-charts/")
	if err != nil {
		t.Fatal(err)
	}

	t.Run("prefixes admit their URIs only", func(t *testing.T) {
		t.Setenv("ADK_A2A_ALLOW_ALL_FILE_URIS", "true")
		events := []a2a.Event{a2a.NewMessage(a2a.MessageRoleAgent, pngPart("gs://peer-charts/a.png"), pngPart(uri))}
		emitted, _ := remoteFileParts(t, A2AConfig{FileURIPolicy: policy}, events)
		if diff := cmp.Diff([]string{"gs://peer-charts/a.png", deniedPNG}, emitted); diff != "" {
			t.Errorf("remote agent events (-want +got):\n%s", diff)
		}
	})

	toFileData := func(_ context.Context, _ a2a.Event, part *a2a.Part) (*genai.Part, error) {
		if url := part.URL(); url != "" {
			return &genai.Part{FileData: &genai.FileData{FileURI: string(url), MIMEType: part.MediaType}}, nil
		}
		return adka2a.ToGenAIPart(part)
	}

	t.Run("a part converter without a policy keeps its file parts", func(t *testing.T) {
		t.Setenv("ADK_A2A_ALLOW_ALL_FILE_URIS", "")
		emitted, _ := remoteFileParts(t, A2AConfig{A2APartConverter: toFileData}, peerEventKinds["message"](uri))
		if diff := cmp.Diff([]string{uri}, emitted); diff != "" {
			t.Errorf("remote agent events (-want +got):\n%s", diff)
		}
	})

	t.Run("a policy checks a part converter's file parts", func(t *testing.T) {
		events := []a2a.Event{a2a.NewMessage(a2a.MessageRoleAgent, pngPart("gs://peer-charts/a.png"), pngPart(uri))}
		emitted, _ := remoteFileParts(t, A2AConfig{A2APartConverter: toFileData, FileURIPolicy: policy}, events)
		if diff := cmp.Diff([]string{"gs://peer-charts/a.png", deniedPNG}, emitted); diff != "" {
			t.Errorf("remote agent events (-want +got):\n%s", diff)
		}
	})

	t.Run("a policy checks an event converter's file parts", func(t *testing.T) {
		converter := func(ctx agent.InvocationContext, _ *a2a.SendMessageRequest, event a2a.Event, err error) (*session.Event, error) {
			if err != nil || event == nil {
				return nil, err
			}
			if _, ok := event.(*a2a.Message); !ok {
				return nil, nil
			}
			ev := adka2a.NewRemoteAgentEvent(ctx)
			ev.Content = genai.NewContentFromParts([]*genai.Part{
				{FileData: &genai.FileData{FileURI: "gs://peer-charts/a.png", MIMEType: "image/png"}},
				{FileData: &genai.FileData{FileURI: uri, MIMEType: "image/png"}},
			}, genai.RoleModel)
			return ev, nil
		}
		emitted, _ := remoteFileParts(t, A2AConfig{Converter: converter, FileURIPolicy: policy}, peerEventKinds["message"](uri))
		if diff := cmp.Diff([]string{"gs://peer-charts/a.png", deniedPNG}, emitted); diff != "" {
			t.Errorf("remote agent events (-want +got):\n%s", diff)
		}
	})

	t.Run("a policy checks an event a converter returns with an error", func(t *testing.T) {
		converter := func(ctx agent.InvocationContext, _ *a2a.SendMessageRequest, event a2a.Event, err error) (*session.Event, error) {
			if _, ok := event.(*a2a.Message); !ok {
				return nil, err
			}
			ev := adka2a.NewRemoteAgentEvent(ctx)
			ev.Content = genai.NewContentFromParts([]*genai.Part{{FileData: &genai.FileData{FileURI: uri, MIMEType: "image/png"}}}, genai.RoleModel)
			return ev, errors.New("partly converted")
		}
		// The callback recovers from the error by keeping the event.
		recover := func(_ agent.Context, _ *a2a.SendMessageRequest, resp *session.Event, err error) (*session.Event, error) {
			return resp, nil
		}
		cfg := A2AConfig{Converter: converter, FileURIPolicy: policy, AfterRequestCallbacks: []AfterA2ARequestCallback{recover}}
		emitted, _ := remoteFileParts(t, cfg, peerEventKinds["message"](uri))
		if diff := cmp.Diff([]string{deniedPNG}, emitted); diff != "" {
			t.Errorf("remote agent events (-want +got):\n%s", diff)
		}
	})
}
