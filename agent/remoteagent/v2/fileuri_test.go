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
	"bytes"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/a2aproject/a2a-go/v2/log"
	"github.com/google/go-cmp/cmp"
	"go.opentelemetry.io/otel"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	"go.opentelemetry.io/otel/sdk/trace/tracetest"
	"google.golang.org/genai"

	"google.golang.org/adk/agent"
	"google.golang.org/adk/agent/llmagent"
	"google.golang.org/adk/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/internal/fileuriinternal"
	"google.golang.org/adk/internal/testutil"
	"google.golang.org/adk/internal/utils"
	"google.golang.org/adk/runner"
	"google.golang.org/adk/server/adka2a/v2"
	"google.golang.org/adk/server/fileuri"
	"google.golang.org/adk/session"
	"google.golang.org/adk/tool"
	"google.golang.org/adk/tool/agenttool"
)

const deniedPNG = `[File reference not loaded: name="", mime="image/png"]`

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
	"task with history and status message": func(uri string) []a2a.Event {
		return []a2a.Event{&a2a.Task{
			Status: a2a.TaskStatus{State: a2a.TaskStateCompleted, Message: a2a.NewMessage(a2a.MessageRoleAgent, pngPart(uri))},
			History: []*a2a.Message{
				a2a.NewMessage(a2a.MessageRoleUser, pngPart(uri)),
				a2a.NewMessage(a2a.MessageRoleAgent, pngPart(uri)),
			},
		}}
	},
	"input-required status": func(uri string) []a2a.Event {
		return []a2a.Event{newFinalStatusUpdate(&a2a.Task{}, a2a.TaskStateInputRequired, pngPart(uri))}
	},
	"failed status": func(uri string) []a2a.Event {
		return []a2a.Event{newFinalStatusUpdate(&a2a.Task{}, a2a.TaskStateFailed, a2a.NewTextPart("err"), pngPart(uri))}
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
	return remoteFilePartsContext(t, t.Context(), cfg, events, mode)
}

// remoteFilePartsContext is remoteFilePartsMode with the run's context ctx.
func remoteFilePartsContext(t *testing.T, ctx context.Context, cfg A2AConfig, events []a2a.Event, mode agent.StreamingMode) (emitted, partial, toModel []string) {
	t.Helper()
	server := startA2AServer(newA2AEventReplay(t, events))
	t.Cleanup(server.Close)
	cfg.Name = "peer"
	cfg.AgentCard = newTestAgentCard(server)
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
	for ev, err := range r.Run(ctx, "u", "s", genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{StreamingMode: mode}) {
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
				t.Setenv("ADK_ALLOW_ALL_FILE_URIS", "")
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
				case "failed status":
					// The leading text part is also the event's error message.
					wantEmitted = []string{"err", deniedPNG}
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
		t.Setenv("ADK_ALLOW_ALL_FILE_URIS", "1")
		emitted, _ := remoteFileParts(t, A2AConfig{}, peerEventKinds["message"](uri))
		if diff := cmp.Diff([]string{uri}, emitted); diff != "" {
			t.Errorf("remote agent events (-want +got):\n%s", diff)
		}
	})

	policy, err := fileuri.AllowPrefixes("gs://peer-charts/")
	if err != nil {
		t.Fatal(err)
	}

	t.Run("prefixes admit their URIs only", func(t *testing.T) {
		t.Setenv("ADK_ALLOW_ALL_FILE_URIS", "true")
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
		t.Setenv("ADK_ALLOW_ALL_FILE_URIS", "")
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

	toEventFileData := func(ctx agent.InvocationContext, _ *a2a.SendMessageRequest, event a2a.Event, err error) (*session.Event, error) {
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

	t.Run("an event converter without a policy keeps its file parts", func(t *testing.T) {
		t.Setenv("ADK_ALLOW_ALL_FILE_URIS", "")
		emitted, _ := remoteFileParts(t, A2AConfig{Converter: toEventFileData}, peerEventKinds["message"](uri))
		if diff := cmp.Diff([]string{"gs://peer-charts/a.png", uri}, emitted); diff != "" {
			t.Errorf("remote agent events (-want +got):\n%s", diff)
		}
	})

	t.Run("a policy checks an event converter's file parts", func(t *testing.T) {
		emitted, _ := remoteFileParts(t, A2AConfig{Converter: toEventFileData, FileURIPolicy: policy}, peerEventKinds["message"](uri))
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
		recover := func(_ agent.CallbackContext, _ *a2a.SendMessageRequest, resp *session.Event, err error) (*session.Event, error) {
			return resp, nil
		}
		cfg := A2AConfig{Converter: converter, FileURIPolicy: policy, AfterRequestCallbacks: []AfterA2ARequestCallback{recover}}
		emitted, _ := remoteFileParts(t, cfg, peerEventKinds["message"](uri))
		if diff := cmp.Diff([]string{deniedPNG}, emitted); diff != "" {
			t.Errorf("remote agent events (-want +got):\n%s", diff)
		}
	})
}

// fileDataURIs returns the FileData URIs in contents.
func fileDataURIs(contents []*genai.Content) []string {
	var uris []string
	for _, c := range contents {
		for _, p := range c.Parts {
			if p.FileData != nil {
				uris = append(uris, p.FileData.FileURI)
			}
		}
	}
	return uris
}

// textsContaining returns the text parts in contents that contain substr.
func textsContaining(contents []*genai.Content, substr string) []string {
	var texts []string
	for _, c := range contents {
		for _, p := range c.Parts {
			if strings.Contains(p.Text, substr) {
				texts = append(texts, p.Text)
			}
		}
	}
	return texts
}

// requestContents returns the contents of every request llm received.
func requestContents(llm *testutil.MockModel) []*genai.Content {
	var contents []*genai.Content
	for _, req := range llm.Requests {
		contents = append(contents, req.Contents...)
	}
	return contents
}

func TestRemoteAgent_FileURIPolicy_MultiHop(t *testing.T) {
	const uri = "gs://victim-bucket/secret.pdf"
	const denied = `[File reference not loaded: name="", mime="application/pdf"]`

	// C replies with a file. B is an ADK A2A server whose agent is a remote
	// agent calling C under the default policy. A calls B under
	// fileuri.AllowAll, so only B's check stands between C's URI and A's local
	// model. Any mode but StreamingModeNone streams from the peer.
	for _, mode := range []agent.StreamingMode{"", agent.StreamingModeNone} {
		t.Run("peer file from C through B to A/mode="+string(mode), func(t *testing.T) {
			t.Setenv("ADK_ALLOW_ALL_FILE_URIS", "")
			serverC := startA2AServer(newA2AEventReplay(t, []a2a.Event{
				a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("see file"), a2a.NewFileURLPart(uri, "application/pdf")),
			}))
			t.Cleanup(serverC.Close)
			serverB := startA2AServer(adka2a.NewExecutor(adka2a.ExecutorConfig{
				RunnerConfig: runner.Config{AppName: "b", Agent: newA2ARemoteAgent(t, "c", serverC), SessionService: session.InMemoryService()},
				RunConfig:    agent.RunConfig{StreamingMode: mode},
			}))
			t.Cleanup(serverB.Close)

			remoteB := utils.Must(NewA2A(A2AConfig{Name: "b", AgentCard: newTestAgentCard(serverB), FileURIPolicy: fileuri.AllowAll()}))
			llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("ok", genai.RoleModel)}}
			local := utils.Must(llmagent.New(llmagent.Config{Name: "local", Model: llm}))
			root := utils.Must(sequentialagent.New(sequentialagent.Config{
				AgentConfig: agent.Config{Name: "root", SubAgents: []agent.Agent{remoteB, local}},
			}))
			r := testutil.NewTestAgentRunner(t, root)
			for ev, err := range r.RunContentWithConfig(t, "s", genai.NewContentFromText("hi", genai.RoleUser), agent.RunConfig{StreamingMode: mode}) {
				if err != nil {
					t.Fatalf("Run() error = %v", err)
				}
				if ev.Content != nil {
					for _, p := range ev.Content.Parts {
						if p.FileData != nil || strings.Contains(p.Text, uri) {
							t.Errorf("event from %s carries C's URI: %+v", ev.Author, p)
						}
					}
				}
			}
			if len(llm.Requests) != 1 {
				t.Fatalf("A's local model was called %d times, want 1", len(llm.Requests))
			}
			contents := llm.Requests[0].Contents
			if got := fileDataURIs(contents); len(got) != 0 {
				t.Errorf("A's local model received FileData %q, want none", got)
			}
			if got := textsContaining(contents, uri); len(got) != 0 {
				t.Errorf("A's local model received texts mentioning C's URI: %q", got)
			}
			// C's reply did travel the chain, with its file as B's placeholder.
			if len(textsContaining(contents, "see file")) == 0 {
				t.Error("A's local model did not receive C's reply")
			}
			if len(textsContaining(contents, denied)) == 0 {
				t.Error("A's local model did not receive the placeholder for C's file")
			}
		})
	}

	// X sends a file to A, an ADK A2A server whose agent is a remote agent
	// calling B, an ADK A2A server with a model.
	t.Run("caller file from X through A to B", func(t *testing.T) {
		t.Setenv("ADK_ALLOW_ALL_FILE_URIS", "")
		llmB := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("ok", genai.RoleModel)}}
		agentB := utils.Must(llmagent.New(llmagent.Config{Name: "bagent", Model: llmB}))
		// Like llmB.Requests, bGot is written while B serves A's request and
		// read only after execA.Execute has returned.
		var bGot []*a2a.Message
		serverB := startA2AServer(adka2a.NewExecutor(adka2a.ExecutorConfig{
			RunnerConfig: runner.Config{AppName: "b", Agent: agentB, SessionService: session.InMemoryService()},
			BeforeExecuteCallback: func(ctx context.Context, ec *a2asrv.ExecutorContext) (context.Context, error) {
				bGot = append(bGot, ec.Message)
				return ctx, nil
			},
		}))
		t.Cleanup(serverB.Close)
		execA := adka2a.NewExecutor(adka2a.ExecutorConfig{
			RunnerConfig: runner.Config{AppName: "a", Agent: newA2ARemoteAgent(t, "b", serverB), SessionService: session.InMemoryService()},
		})

		task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
		msg := a2a.NewMessageForTask(a2a.MessageRoleUser, task, a2a.NewTextPart("summarize"), a2a.NewFileURLPart(uri, "application/pdf"))
		reqCtx := &a2asrv.ExecutorContext{TaskID: task.ID, ContextID: task.ContextID, Message: msg, StoredTask: task}
		for _, err := range execA.Execute(t.Context(), reqCtx) {
			if err != nil {
				t.Fatalf("Execute() error = %v", err)
			}
		}
		if len(llmB.Requests) != 1 {
			t.Fatalf("B's model was called %d times, want 1", len(llmB.Requests))
		}
		contents := llmB.Requests[0].Contents
		if got := fileDataURIs(contents); len(got) != 0 {
			t.Errorf("B's model received FileData %q, want none", got)
		}
		if got := textsContaining(contents, uri); len(got) != 0 {
			t.Errorf("B's model received texts mentioning X's URI: %q", got)
		}
		if len(textsContaining(contents, denied)) == 0 {
			t.Error("B's model did not receive the placeholder for X's file")
		}
		if len(bGot) == 0 {
			t.Fatal("B received no message")
		}
		for _, m := range bGot {
			for _, p := range m.Parts {
				if p.URL() != "" || strings.Contains(p.Text(), uri) {
					t.Errorf("B received a part carrying X's URI: %+v", p)
				}
			}
		}
	})
}

func TestRemoteAgent_FileURIPolicy_Wrappers(t *testing.T) {
	const uri = "gs://victim-bucket/secret.pdf"
	const denied = `[File reference not loaded: name="", mime="application/pdf"]`
	startPeer := func(t *testing.T) agent.Agent {
		t.Helper()
		server := startA2AServer(newA2AEventReplay(t, []a2a.Event{
			a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("see"), a2a.NewFileURLPart(uri, "application/pdf")),
		}))
		t.Cleanup(server.Close)
		return newA2ARemoteAgent(t, "peer", server)
	}

	t.Run("transfer to a remote sub-agent", func(t *testing.T) {
		t.Setenv("ADK_ALLOW_ALL_FILE_URIS", "")
		llm := &testutil.MockModel{Responses: []*genai.Content{
			genai.NewContentFromParts([]*genai.Part{genai.NewPartFromFunctionCall("transfer_to_agent", map[string]any{"agent_name": "peer"})}, genai.RoleModel),
			genai.NewContentFromText("ok", genai.RoleModel),
		}}
		root := utils.Must(llmagent.New(llmagent.Config{Name: "root", Model: llm, SubAgents: []agent.Agent{startPeer(t)}}))
		r := testutil.NewTestAgentRunner(t, root)
		var peerParts []string
		// The second turn has the root model read the peer's reply from the
		// session.
		for _, msg := range []string{"turn1", "turn2"} {
			for ev, err := range r.Run(t, "s", msg) {
				if err != nil {
					t.Fatalf("Run() error = %v", err)
				}
				if ev.Author == "peer" && ev.Content != nil {
					for _, p := range ev.Content.Parts {
						if p.FileData != nil {
							peerParts = append(peerParts, p.FileData.FileURI)
						} else {
							peerParts = append(peerParts, p.Text)
						}
					}
				}
			}
		}
		if diff := cmp.Diff([]string{"see", denied}, peerParts); diff != "" {
			t.Errorf("remote sub-agent events (-want +got):\n%s", diff)
		}
		if len(llm.Requests) != 2 {
			t.Fatalf("the root model was called %d times, want 2", len(llm.Requests))
		}
		if got := fileDataURIs(requestContents(llm)); len(got) != 0 {
			t.Errorf("the root model received FileData %q, want none", got)
		}
		if got := textsContaining(requestContents(llm), uri); len(got) != 0 {
			t.Errorf("the root model received texts mentioning the peer's URI: %q", got)
		}
		if len(textsContaining(llm.Requests[1].Contents, denied)) == 0 {
			t.Error("the root model's second request does not carry the peer's placeholder")
		}
	})

	t.Run("agenttool wrapping a remote agent", func(t *testing.T) {
		t.Setenv("ADK_ALLOW_ALL_FILE_URIS", "")
		llm := &testutil.MockModel{Responses: []*genai.Content{
			genai.NewContentFromParts([]*genai.Part{genai.NewPartFromFunctionCall("peer", map[string]any{"request": "go"})}, genai.RoleModel),
			genai.NewContentFromText("ok", genai.RoleModel),
		}}
		root := utils.Must(llmagent.New(llmagent.Config{Name: "root", Model: llm, Tools: []tool.Tool{agenttool.New(startPeer(t), nil)}}))
		for _, err := range testutil.NewTestAgentRunner(t, root).Run(t, "s", "hi") {
			if err != nil {
				t.Fatalf("Run() error = %v", err)
			}
		}
		if len(llm.Requests) != 2 {
			t.Fatalf("the root model was called %d times, want 2", len(llm.Requests))
		}
		// agenttool passes the sub-agent's text on in the function response's
		// result, so the placeholder must be there in place of the URI.
		var response string
		for _, c := range llm.Requests[1].Contents {
			for _, p := range c.Parts {
				if p.FunctionResponse != nil {
					response = fmt.Sprint(p.FunctionResponse.Response)
				}
			}
		}
		if !strings.Contains(response, denied) {
			t.Errorf("the tool's function response = %q, want it to carry the placeholder", response)
		}
		if strings.Contains(response, uri) {
			t.Errorf("the tool's function response = %q, want it without the peer's URI", response)
		}
	})
}

func TestRemoteAgent_FileURIPolicyGetsRunContext(t *testing.T) {
	type ctxKey struct{}
	const uri = "gs://peer-charts/a.png"
	policy := fileuri.Predicate(func(ctx context.Context, _ fileuri.Request) bool {
		return ctx.Value(ctxKey{}) == "caller"
	})
	toFileData := func(_ context.Context, _ a2a.Event, part *a2a.Part) (*genai.Part, error) {
		if url := part.URL(); url != "" {
			return &genai.Part{FileData: &genai.FileData{FileURI: string(url), MIMEType: part.MediaType}}, nil
		}
		return adka2a.ToGenAIPart(part)
	}
	toEventFileData := func(ctx agent.InvocationContext, _ *a2a.SendMessageRequest, event a2a.Event, err error) (*session.Event, error) {
		if _, ok := event.(*a2a.Message); err != nil || !ok {
			return nil, err
		}
		ev := adka2a.NewRemoteAgentEvent(ctx)
		ev.Content = genai.NewContentFromParts([]*genai.Part{{FileData: &genai.FileData{FileURI: uri, MIMEType: "image/png"}}}, genai.RoleModel)
		return ev, nil
	}
	for name, cfg := range map[string]A2AConfig{
		"default conversion": {FileURIPolicy: policy},
		"part converter":     {FileURIPolicy: policy, A2APartConverter: toFileData},
		"event converter":    {FileURIPolicy: policy, Converter: toEventFileData},
	} {
		t.Run(name, func(t *testing.T) {
			ctx := context.WithValue(t.Context(), ctxKey{}, "caller")
			emitted, _, _ := remoteFilePartsContext(t, ctx, cfg, peerEventKinds["message"](uri), "")
			if diff := cmp.Diff([]string{uri}, emitted); diff != "" {
				t.Errorf("remote agent events (-want +got):\n%s", diff)
			}
		})
	}
}

func TestCheckFileURIs_LeavesConverterPartsUnchanged(t *testing.T) {
	t.Setenv("ADK_ALLOW_ALL_FILE_URIS", "")
	const uri = "gs://other-bucket/a.png"
	file := &genai.Part{FileData: &genai.FileData{FileURI: uri, MIMEType: "image/png"}}
	// The parts a converter returned, which it may still hold.
	parts := []*genai.Part{genai.NewPartFromText("chart"), file}
	content := &genai.Content{Role: genai.RoleModel, Parts: parts}
	event := &session.Event{}
	event.Content = content

	checkFileURIs(t.Context(), nil, event)

	if parts[1] != file || content.Parts[1] != file {
		t.Errorf("the converter's parts were edited: parts[1] = %+v", parts[1])
	}
	if got := event.Content.Parts[1]; got.FileData != nil || got.Text != deniedPNG {
		t.Errorf("event part = %+v, want the placeholder", got)
	}
}

// globalSpanRecorder records every span ADK starts in this test binary. ADK's
// tracer forwards to the first global provider ever set, so the provider is
// set once and shared: a test counts only the spans that end after it starts.
var globalSpanRecorder = sync.OnceValue(func() *tracetest.SpanRecorder {
	recorder := tracetest.NewSpanRecorder()
	otel.SetTracerProvider(sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder)))
	return recorder
})

func TestRemoteAgent_DefaultPolicyReportsDenial(t *testing.T) {
	t.Setenv("ADK_ALLOW_ALL_FILE_URIS", "")
	var buf bytes.Buffer
	recorder := globalSpanRecorder()
	ended := len(recorder.Ended())
	ctx := log.AttachLogger(t.Context(), slog.New(slog.NewTextHandler(&buf, nil)))

	emitted, _, _ := remoteFilePartsContext(t, ctx, A2AConfig{}, peerEventKinds["message"]("gs://secret-bucket/a.png"), "")

	if diff := cmp.Diff([]string{deniedPNG}, emitted); diff != "" {
		t.Errorf("remote agent events (-want +got):\n%s", diff)
	}
	if log := buf.String(); strings.Count(log, "level=WARN") != 1 || !strings.Contains(log, "uri_scheme=gs") || strings.Contains(log, "secret") {
		t.Errorf("log = %q, want one WARN with uri_scheme=gs and no URI", log)
	}
	events := 0
	for _, s := range recorder.Ended()[ended:] {
		for _, ev := range s.Events() {
			if ev.Name == fileuriinternal.DeniedEvent {
				events++
			}
		}
	}
	if events != 1 {
		t.Errorf("%s span events = %d, want 1", fileuriinternal.DeniedEvent, events)
	}
}
