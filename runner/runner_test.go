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

package runner

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"iter"
	"strings"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/agent/parentmap"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
)

type sessionWithNilEvent struct{ session.Session }

func (s sessionWithNilEvent) Events() session.Events {
	return eventsWithNil{Events: s.Session.Events()}
}

type eventsWithNil struct{ session.Events }

func (e eventsWithNil) Len() int { return e.Events.Len() + 1 }

func (e eventsWithNil) At(i int) *session.Event {
	if i == e.Events.Len() {
		return nil
	}
	return e.Events.At(i)
}

func TestFindAgentToRun_TransferableDelegator(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name            string
		mode            llmagent.Mode
		parentDisallows bool
		want            string
	}{
		{name: "single turn", mode: llmagent.ModeSingleTurn, want: "peer"},
		{name: "task live", mode: llmagent.ModeTask, want: "peer"},
		{name: "parent disallows transfer", mode: llmagent.ModeSingleTurn, parentDisallows: true, want: "root"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			child := must(llmagent.New(llmagent.Config{Name: "child", Mode: tc.mode, DisallowTransferToParent: true}))
			peer := must(llmagent.New(llmagent.Config{Name: "peer", DisallowTransferToParent: tc.parentDisallows, SubAgents: []agent.Agent{child}}))
			root := must(llmagent.New(llmagent.Config{Name: "root", SubAgents: []agent.Agent{peer}}))
			parents, err := parentmap.New(root)
			if err != nil {
				t.Fatal(err)
			}
			r := &Runner{rootAgent: root, parents: parents}
			sess := createSession(t, t.Context(), "app", "user", "session", []*session.Event{{Author: "child"}})
			got, err := r.findAgentToRun(sess, nil)
			if err != nil || got.Name() != tc.want {
				t.Errorf("got agent %v, error %v, want %s", got, err, tc.want)
			}
		})
	}
}

func TestFindAgentToRun_SkipsNilEvents(t *testing.T) {
	t.Parallel()
	root := must(llmagent.New(llmagent.Config{Name: "root"}))
	parents, err := parentmap.New(root)
	if err != nil {
		t.Fatal(err)
	}
	r := &Runner{rootAgent: root, parents: parents}
	sess := sessionWithNilEvent{createSession(t, t.Context(), "app", "user", "session", []*session.Event{{Author: "root"}})}
	messages := []*genai.Content{
		genai.NewContentFromText("hello", genai.RoleUser),
		genai.NewContentFromParts([]*genai.Part{{FunctionResponse: &genai.FunctionResponse{Name: "tool", ID: "missing"}}}, genai.RoleUser),
	}
	for _, message := range messages {
		got, err := r.findAgentToRun(sess, message)
		if err != nil || got != root {
			t.Errorf("got agent %v, error %v, want root", got, err)
		}
	}
}

func TestRunner_findAgentToRun(t *testing.T) {
	t.Parallel()

	appName, userID, sessionID := "test", "userID", "sessionID"

	agentTree := agentTree(t)
	taskTree := taskTree(t)

	says := func(author, scope string) *session.Event {
		return &session.Event{Author: author, IsolationScope: scope, LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("hi", genai.RoleModel)}}
	}
	calls := func(author, scope, id string) *session.Event {
		return &session.Event{Author: author, IsolationScope: scope, LLMResponse: model.LLMResponse{Content: &genai.Content{
			Role: genai.RoleModel, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "fn_name", ID: id}}},
		}}}
	}
	text := genai.NewContentFromText("hi", genai.RoleUser)
	answer := func(id string) *genai.Content {
		return &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{Name: "fn_name", ID: id}}}}
	}

	tests := []struct {
		name        string
		rootAgent   agent.Agent
		session     session.Session
		userMessage *genai.Content
		wantAgent   agent.Agent
		wantErr     bool
	}{
		{
			name: "last event from agent allowing transfer",
			session: createSession(t, t.Context(), appName, userID, sessionID, []*session.Event{
				{
					Author: "allows_transfer_agent",
				},
			}),
			rootAgent: agentTree.root,
			wantAgent: agentTree.allowsTransferAgent,
		},
		{
			name: "last event from agent not allowing transfer",
			session: createSession(t, t.Context(), appName, userID, sessionID, []*session.Event{
				{
					Author: "no_transfer_agent",
				},
			}),
			rootAgent: agentTree.root,
			wantAgent: agentTree.root,
		},
		{
			name:      "no events from agents, call root",
			session:   createSession(t, t.Context(), appName, userID, sessionID, []*session.Event{}),
			rootAgent: agentTree.root,
			wantAgent: agentTree.root,
		},
		{
			name: "last event from user with function response",
			session: createSession(t, t.Context(), appName, userID, sessionID, []*session.Event{
				{
					Author: agentTree.noTransferAgent.Name(),
					LLMResponse: model.LLMResponse{
						Content: &genai.Content{
							Parts: []*genai.Part{
								{
									FunctionCall: &genai.FunctionCall{
										Name: "fn_name",
										ID:   "fn_id",
									},
								},
							},
						},
					},
				},
				{
					Author: agentTree.root.Name(),
				},
			}),
			userMessage: genai.NewContentFromParts([]*genai.Part{{
				FunctionResponse: &genai.FunctionResponse{
					Name: "fn_name",
					ID:   "fn_id",
				},
			}}, genai.RoleUser),
			rootAgent: agentTree.root,
			wantAgent: agentTree.noTransferAgent,
		},
		{
			name:        "text after another agent asked something, next to a task agent",
			session:     createSession(t, t.Context(), appName, userID, sessionID, []*session.Event{says("peer", "")}),
			userMessage: text,
			rootAgent:   taskTree.root,
			wantAgent:   taskTree.peer,
		},
		{
			name:        "answer to a call, next to a task agent",
			session:     createSession(t, t.Context(), appName, userID, sessionID, []*session.Event{calls("peer", "", "fn_id")}),
			userMessage: answer("fn_id"),
			rootAgent:   taskTree.root,
			wantAgent:   taskTree.peer,
		},
		{
			name: "answer to a call of a task agent",
			session: createSession(t, t.Context(), appName, userID, sessionID, []*session.Event{
				calls("peer", "", "task_id"), calls("peer_task", "task_id", "fn_id"),
			}),
			userMessage: answer("fn_id"),
			rootAgent:   taskTree.root,
			wantAgent:   taskTree.peer,
		},
		{
			name: "answer to a call of a nested task agent",
			session: createSession(t, t.Context(), appName, userID, sessionID, []*session.Event{
				calls("peer", "", "task_id"), calls("peer_task", "task_id", "nested_id"), calls("nested_task", "nested_id", "fn_id"),
			}),
			userMessage: answer("fn_id"),
			rootAgent:   taskTree.root,
			wantAgent:   taskTree.peer,
		},
		{
			// Its parent would start over from the first agent.
			name:        "answer to a call of a task agent in a sequential agent",
			session:     createSession(t, t.Context(), appName, userID, sessionID, []*session.Event{calls("step_task", "", "fn_id")}),
			userMessage: answer("fn_id"),
			rootAgent:   taskTree.root,
			wantAgent:   taskTree.stepTask,
		},
		{
			// The call that started the agent has returned already.
			name: "answer to a call of a single_turn agent",
			session: createSession(t, t.Context(), appName, userID, sessionID, []*session.Event{
				calls("peer", "", "single_id"), calls("peer_single", "", "fn_id"),
			}),
			userMessage: answer("fn_id"),
			rootAgent:   taskTree.root,
			wantAgent:   taskTree.peerSingle,
		},
		{
			name: "text after a task agent asked something",
			session: createSession(t, t.Context(), appName, userID, sessionID, []*session.Event{
				calls("peer", "", "task_id"), says("peer_task", "task_id"),
			}),
			userMessage: text,
			rootAgent:   taskTree.root,
			wantAgent:   taskTree.peer,
		},
		{
			name: "text after a nested task agent asked something",
			session: createSession(t, t.Context(), appName, userID, sessionID, []*session.Event{
				calls("peer", "", "task_id"), calls("peer_task", "task_id", "nested_id"), says("nested_task", "nested_id"),
			}),
			userMessage: text,
			rootAgent:   taskTree.root,
			wantAgent:   taskTree.peer,
		},
		{
			// The next message goes to the task that is still open.
			name: "text after an agent spoke over the question of a task agent",
			session: createSession(t, t.Context(), appName, userID, sessionID, []*session.Event{
				calls("root", "", "task_id"), says("root_task", "task_id"), says("peer", ""),
			}),
			userMessage: text,
			rootAgent:   taskTree.root,
			wantAgent:   taskTree.root,
		},
		{
			name: "live session after an agent spoke over the question of a task agent",
			session: createSession(t, t.Context(), appName, userID, sessionID, []*session.Event{
				calls("root", "", "task_id"), says("root_task", "task_id"), says("peer", ""),
			}),
			rootAgent: taskTree.root,
			wantAgent: taskTree.peer,
		},
		{
			name: "text after a task agent stopped halfway",
			session: createSession(t, t.Context(), appName, userID, sessionID, []*session.Event{
				calls("peer", "", "task_id"), says("peer_task", ""),
			}),
			userMessage: text,
			rootAgent:   taskTree.root,
			wantAgent:   taskTree.peer,
		},
		{
			name:        "text after a single_turn agent",
			session:     createSession(t, t.Context(), appName, userID, sessionID, []*session.Event{says("peer_single", "")}),
			userMessage: text,
			rootAgent:   taskTree.root,
			wantAgent:   taskTree.peer,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			parents, err := parentmap.New(tt.rootAgent)
			if err != nil {
				t.Fatal(err)
			}
			r := &Runner{
				rootAgent: tt.rootAgent,
				parents:   parents,
			}
			gotAgent, err := r.findAgentToRun(tt.session, tt.userMessage)
			if (err != nil) != tt.wantErr {
				t.Errorf("Runner.findAgentToRun() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if tt.wantAgent != gotAgent {
				t.Errorf("Runner.findAgentToRun() = %+v, want %+v", gotAgent.Name(), tt.wantAgent.Name())
			}
		})
	}
}

func Test_isTransferrableAcrossAgentTree(t *testing.T) {
	tests := []struct {
		name  string
		agent agent.Agent
		want  bool
	}{
		{
			name: "disallow for agent with DisallowTransferToParent",
			agent: must(llmagent.New(llmagent.Config{
				Name:                     "test",
				DisallowTransferToParent: true,
			})),
			want: false,
		},
		{
			name: "disallow for non-LLM agent",
			agent: must(agent.New(agent.Config{
				Name: "test",
			})),
			want: false,
		},
		{
			name: "allow for the default LLM agent",
			agent: must(llmagent.New(llmagent.Config{
				Name: "test",
			})),
			want: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			runner, err := New(Config{
				AppName:        "testApp",
				Agent:          tt.agent,
				SessionService: session.InMemoryService(),
			})
			if err != nil {
				t.Fatal(err)
			}
			if got := runner.isTransferableAcrossAgentTree(tt.agent); got != tt.want {
				t.Errorf("isTransferrableAcrossAgentTree() = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestRunner_SaveInputBlobsAsArtifacts(t *testing.T) {
	ctx := t.Context()
	appName := "testApp"
	userID := "testUser"
	sessionID := "testSession"

	sessionService := session.InMemoryService()
	artifactService := artifact.InMemoryService()

	testAgent := must(agent.New(agent.Config{
		Name: "test_agent",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				// no-op, we are testing logic before agent run.
			}
		},
	}))

	r, err := New(Config{
		AppName:        appName,
		Agent:          testAgent,
		SessionService: sessionService,
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	r.artifactService = artifactService

	_, err = sessionService.Create(ctx, &session.CreateRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	})
	if err != nil {
		t.Fatalf("sessionService.Create() error = %v", err)
	}

	// Blob data, the message is saved only when inline data is present.
	blobData := []byte("this is not blob data - René Magritte")
	msg := &genai.Content{
		Parts: []*genai.Part{
			genai.NewPartFromText("here is a file"),
			{InlineData: &genai.Blob{MIMEType: "application/octet-stream", Data: blobData}},
		},
		Role: genai.RoleUser,
	}

	cfg := agent.RunConfig{
		SaveInputBlobsAsArtifacts: true,
	}

	// Consume the iterator from Run. The agent itself does nothing, but the runner
	// will save the artifact before calling the agent.
	for _, err := range r.Run(ctx, userID, sessionID, msg, cfg) {
		if err != nil {
			t.Fatalf("r.Run() returned an error: %v", err)
		}
	}

	listResp, err := artifactService.List(ctx, &artifact.ListRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	})
	if err != nil {
		t.Fatalf("artifactService.List() error = %v", err)
	}
	if len(listResp.FileNames) != 1 {
		t.Fatalf("expected 1 artifact, got %d", len(listResp.FileNames))
	}
	savedFileName := listResp.FileNames[0]

	if !strings.HasPrefix(savedFileName, "artifact_") {
		t.Errorf("saved file name should start with 'artifact_', got %q", savedFileName)
	}

	loadResp, err := artifactService.Load(ctx, &artifact.LoadRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
		FileName:  savedFileName,
	})
	if err != nil {
		t.Fatalf("artifactService.Load() error = %v", err)
	}

	if !bytes.Equal(loadResp.Part.InlineData.Data, blobData) {
		t.Errorf("loaded artifact data does not match original blob data")
	}

	getResponse, err := sessionService.Get(ctx, &session.GetRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	})
	if err != nil {
		t.Fatalf("sessionService.Get() error = %v", err)
	}

	events := getResponse.Session.Events()
	if events.Len() == 0 {
		t.Fatal("no events in session")
	}
	userEvent := events.At(0)
	if userEvent.Author != "user" {
		t.Fatalf("expected first event to be from user, got %s", userEvent.Author)
	}

	// The part with InlineData should be replaced.
	if len(userEvent.LLMResponse.Content.Parts) != 2 {
		t.Fatalf("expected 2 parts in user message event, got %d", len(userEvent.LLMResponse.Content.Parts))
	}
	partWithBlob := userEvent.LLMResponse.Content.Parts[1]
	if partWithBlob.InlineData != nil {
		t.Errorf("InlineData was not removed from the message part in the session")
	}
	expectedText := fmt.Sprintf("Uploaded file: %s. It has been saved to the artifacts", savedFileName)
	if partWithBlob.Text != expectedText {
		t.Errorf("unexpected text in placeholder part. got %q, want %q", partWithBlob.Text, expectedText)
	}
}

// TestRunner_PluginModifiesUserMessage guards that a plugin modifying the
// user message still yields a full run context.
func TestRunner_PluginModifiesUserMessage(t *testing.T) {
	ctx := t.Context()
	appName := "testApp"
	userID := "testUser"
	sessionID := "testSession"

	var gotMessage *genai.Content
	testAgent := must(agent.New(agent.Config{
		Name: "test_agent",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				// Accessors that nil-deref on a callback-only context.
				_ = ctx.Agent().Name()
				_ = ctx.Session().ID()
				gotMessage = ctx.UserContent()
			}
		},
	}))

	modifierPlugin, err := plugin.New(plugin.Config{
		Name: "message_modifier",
		OnUserMessageCallback: func(_ agent.InvocationContext, _ *genai.Content) (*genai.Content, error) {
			return &genai.Content{
				Role:  genai.RoleUser,
				Parts: []*genai.Part{genai.NewPartFromText("modified")},
			}, nil
		},
	})
	if err != nil {
		t.Fatalf("plugin.New() error = %v", err)
	}

	sessionService := session.InMemoryService()
	r, err := New(Config{
		AppName:        appName,
		Agent:          testAgent,
		SessionService: sessionService,
		PluginConfig:   PluginConfig{Plugins: []*plugin.Plugin{modifierPlugin}},
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}

	if _, err := sessionService.Create(ctx, &session.CreateRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	}); err != nil {
		t.Fatalf("sessionService.Create() error = %v", err)
	}

	msg := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{genai.NewPartFromText("original")}}
	for _, err := range r.Run(ctx, userID, sessionID, msg, agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("r.Run() returned an error: %v", err)
		}
	}

	if gotMessage == nil {
		t.Fatal("agent did not observe a user message")
	}
	if len(gotMessage.Parts) != 1 || gotMessage.Parts[0].Text != "modified" {
		t.Errorf("agent saw %v, want the plugin-modified message", gotMessage)
	}
}

// recordingModel records each request it receives and replies with a fixed
// text.
type recordingModel struct{ reqs []*model.LLMRequest }

func (*recordingModel) Name() string { return "recording" }

func (*recordingModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *recordingModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	m.reqs = append(m.reqs, req)
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(&model.LLMResponse{Content: genai.NewContentFromText("ok", genai.RoleModel)}, nil)
	}
}

// TestRunner_InboundMessageIsUserTurn guards that the inbound message is
// stored and sent to the model as a user turn, whatever Role the caller set.
// An empty Role used to be dropped when the request was built, and a "model"
// Role made the caller's text look like the model's own earlier turn.
func TestRunner_InboundMessageIsUserTurn(t *testing.T) {
	for _, tc := range []struct {
		name string
		role string
	}{
		{name: "empty role", role: ""},
		{name: "model role", role: genai.RoleModel},
		{name: "user role", role: genai.RoleUser},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			m := &recordingModel{}
			a := must(llmagent.New(llmagent.Config{Name: "a", Model: m}))
			sessionService := session.InMemoryService()
			r, err := New(Config{AppName: "app", Agent: a, SessionService: sessionService})
			if err != nil {
				t.Fatalf("New() error = %v", err)
			}
			if _, err := sessionService.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
				t.Fatalf("sessionService.Create() error = %v", err)
			}

			msg := &genai.Content{Role: tc.role, Parts: []*genai.Part{genai.NewPartFromText("hello model")}}
			for _, err := range r.Run(ctx, "u", "s", msg, agent.RunConfig{}) {
				if err != nil {
					t.Fatalf("r.Run() returned an error: %v", err)
				}
			}

			// The caller's struct is left alone.
			if msg.Role != tc.role {
				t.Errorf("caller's msg.Role = %q, want it unchanged (%q)", msg.Role, tc.role)
			}

			// The model sees the message as a user turn.
			if len(m.reqs) != 1 {
				t.Fatalf("model got %d requests, want 1", len(m.reqs))
			}
			var sent []string
			for _, c := range m.reqs[0].Contents {
				for _, p := range c.Parts {
					if p.Text == "hello model" {
						sent = append(sent, c.Role)
					}
				}
			}
			if len(sent) != 1 || sent[0] != genai.RoleUser {
				t.Errorf("model saw the inbound text with roles %q, want exactly [%q]", sent, genai.RoleUser)
			}

			// The stored event is a user turn too.
			got, err := sessionService.Get(ctx, &session.GetRequest{AppName: "app", UserID: "u", SessionID: "s"})
			if err != nil {
				t.Fatalf("sessionService.Get() error = %v", err)
			}
			first := got.Session.Events().At(0)
			if first.Author != "user" || first.Content == nil || first.Content.Role != genai.RoleUser {
				t.Errorf("stored inbound event = author %q content %+v, want author user and role %q", first.Author, first.Content, genai.RoleUser)
			}
		})
	}
}

// TestRunner_SaveInputBlobsDoesNotMutateCallerMessage guards that replacing
// inline blobs with placeholders edits the stored copy, not the caller's Parts.
func TestRunner_SaveInputBlobsDoesNotMutateCallerMessage(t *testing.T) {
	ctx := t.Context()
	testAgent := must(agent.New(agent.Config{
		Name: "test_agent",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) {}
		},
	}))
	sessionService := session.InMemoryService()
	r, err := New(Config{AppName: "app", Agent: testAgent, SessionService: sessionService})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	r.artifactService = artifact.InMemoryService()
	if _, err := sessionService.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
		t.Fatalf("sessionService.Create() error = %v", err)
	}

	blob := &genai.Part{InlineData: &genai.Blob{MIMEType: "application/octet-stream", Data: []byte("data")}}
	msg := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{genai.NewPartFromText("file"), blob}}
	for _, err := range r.Run(ctx, "u", "s", msg, agent.RunConfig{SaveInputBlobsAsArtifacts: true}) {
		if err != nil {
			t.Fatalf("r.Run() returned an error: %v", err)
		}
	}
	if msg.Parts[1] != blob || blob.InlineData == nil {
		t.Errorf("caller's message was modified: Parts[1] = %+v, want the original blob part", msg.Parts[1])
	}
}

// TestRunner_InboundRoleNormalizedForContextAndPlugin guards the two other
// places the inbound message flows: the invocation context's UserContent, and
// a message returned by an OnUserMessageCallback plugin.
func TestRunner_InboundRoleNormalizedForContextAndPlugin(t *testing.T) {
	ctx := t.Context()
	var gotUserContent *genai.Content
	testAgent := must(agent.New(agent.Config{
		Name: "test_agent",
		Run: func(ic agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) { gotUserContent = ic.UserContent() }
		},
	}))
	sessionService := session.InMemoryService()
	r, err := New(Config{AppName: "app", Agent: testAgent, SessionService: sessionService})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	if _, err := sessionService.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
		t.Fatalf("sessionService.Create() error = %v", err)
	}
	msg := &genai.Content{Parts: []*genai.Part{genai.NewPartFromText("hi")}}
	for _, err := range r.Run(ctx, "u", "s", msg, agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("r.Run() returned an error: %v", err)
		}
	}
	if gotUserContent == nil || gotUserContent.Role != genai.RoleUser {
		t.Errorf("ctx.UserContent() = %+v, want Role %q", gotUserContent, genai.RoleUser)
	}

	// A plugin that returns a message with no Role still yields a user turn.
	roleless, err := plugin.New(plugin.Config{
		Name: "roleless",
		OnUserMessageCallback: func(agent.InvocationContext, *genai.Content) (*genai.Content, error) {
			return &genai.Content{Parts: []*genai.Part{genai.NewPartFromText("from plugin")}}, nil
		},
	})
	if err != nil {
		t.Fatalf("plugin.New() error = %v", err)
	}
	r2, err := New(Config{AppName: "app", Agent: testAgent, SessionService: sessionService, PluginConfig: PluginConfig{Plugins: []*plugin.Plugin{roleless}}})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	if _, err := sessionService.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s2"}); err != nil {
		t.Fatalf("sessionService.Create() error = %v", err)
	}
	gotUserContent = nil
	for _, err := range r2.Run(ctx, "u", "s2", msg, agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("r2.Run() returned an error: %v", err)
		}
	}
	if gotUserContent == nil || gotUserContent.Role != genai.RoleUser || gotUserContent.Parts[0].Text != "from plugin" {
		t.Errorf("ctx.UserContent() with plugin = %+v, want the plugin message with Role %q", gotUserContent, genai.RoleUser)
	}
	got, err := sessionService.Get(ctx, &session.GetRequest{AppName: "app", UserID: "u", SessionID: "s2"})
	if err != nil {
		t.Fatalf("sessionService.Get() error = %v", err)
	}
	first := got.Session.Events().At(0)
	if first.Content == nil || first.Content.Role != genai.RoleUser || first.Content.Parts[0].Text != "from plugin" {
		t.Errorf("stored event content = %+v, want the plugin message with Role %q", first.Content, genai.RoleUser)
	}
}

// TestRunner_RejectsUserFunctionCall guards that a user message carrying a
// function call ends the run with an error before the message or its input
// blobs are stored or any agent runs, on both the legacy agent path and the
// node path.
func TestRunner_RejectsUserFunctionCall(t *testing.T) {
	functionCall := &genai.Part{FunctionCall: &genai.FunctionCall{Name: "some_tool", Args: map[string]any{"key": "value"}}}
	inlineData := &genai.Part{InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{0x89, 0x50}}}
	for _, tc := range []struct {
		name  string
		llm   bool
		parts []*genai.Part
	}{
		{name: "legacy path", parts: []*genai.Part{functionCall}},
		{name: "node path", llm: true, parts: []*genai.Part{functionCall}},
		{name: "node path, call after text", llm: true, parts: []*genai.Part{genai.NewPartFromText("hi"), functionCall}},
		{name: "legacy path, call after inline data", parts: []*genai.Part{inlineData, functionCall}},
		{name: "node path, call after inline data", llm: true, parts: []*genai.Part{inlineData, functionCall}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			ran := false
			m := &recordingModel{}
			var a agent.Agent
			if tc.llm {
				a = must(llmagent.New(llmagent.Config{Name: "test_agent", Model: m}))
			} else {
				a = must(agent.New(agent.Config{
					Name: "test_agent",
					Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
						return func(func(*session.Event, error) bool) { ran = true }
					},
				}))
			}
			sessionService := session.InMemoryService()
			artifactService := artifact.InMemoryService()
			r, err := New(Config{AppName: "app", Agent: a, SessionService: sessionService, ArtifactService: artifactService})
			if err != nil {
				t.Fatalf("New() error = %v", err)
			}
			if _, err := sessionService.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
				t.Fatalf("sessionService.Create() error = %v", err)
			}

			msg := &genai.Content{Role: genai.RoleUser, Parts: tc.parts}
			var runErr error
			for _, err := range r.Run(ctx, "u", "s", msg, agent.RunConfig{SaveInputBlobsAsArtifacts: true}) {
				if err != nil {
					runErr = err
				}
			}

			if runErr == nil || runErr.Error() != "user message cannot contain function calls" {
				t.Errorf("r.Run() error = %v, want %q", runErr, "user message cannot contain function calls")
			}
			if ran || len(m.reqs) != 0 {
				t.Errorf("agent ran = %t, model requests = %d, want no agent run and no model request", ran, len(m.reqs))
			}
			got, err := sessionService.Get(ctx, &session.GetRequest{AppName: "app", UserID: "u", SessionID: "s"})
			if err != nil {
				t.Fatalf("sessionService.Get() error = %v", err)
			}
			if n := got.Session.Events().Len(); n != 0 {
				t.Errorf("session has %d events, want 0", n)
			}
			saved, err := artifactService.List(ctx, &artifact.ListRequest{AppName: "app", UserID: "u", SessionID: "s"})
			if err != nil {
				t.Fatalf("artifactService.List() error = %v", err)
			}
			if len(saved.FileNames) != 0 {
				t.Errorf("saved artifacts = %v, want none", saved.FileNames)
			}
		})
	}
}

// TestRunner_UserFunctionCallCheckedAfterPlugin guards that the function call
// check applies to the message an OnUserMessageCallback plugin returns, not to
// the message the caller sent.
func TestRunner_UserFunctionCallCheckedAfterPlugin(t *testing.T) {
	functionCall := &genai.Part{FunctionCall: &genai.FunctionCall{Name: "some_tool"}}
	for _, tc := range []struct {
		name     string
		sent     []*genai.Part
		returned []*genai.Part
		wantErr  bool
	}{
		{
			name:     "plugin removes the call",
			sent:     []*genai.Part{functionCall},
			returned: []*genai.Part{genai.NewPartFromText("from plugin")},
		},
		{
			name:     "plugin adds a call",
			sent:     []*genai.Part{genai.NewPartFromText("hi")},
			returned: []*genai.Part{functionCall},
			wantErr:  true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			ran := false
			testAgent := must(agent.New(agent.Config{
				Name: "test_agent",
				Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
					return func(func(*session.Event, error) bool) { ran = true }
				},
			}))
			replacer, err := plugin.New(plugin.Config{
				Name: "replacer",
				OnUserMessageCallback: func(agent.InvocationContext, *genai.Content) (*genai.Content, error) {
					return &genai.Content{Role: genai.RoleUser, Parts: tc.returned}, nil
				},
			})
			if err != nil {
				t.Fatalf("plugin.New() error = %v", err)
			}
			sessionService := session.InMemoryService()
			r, err := New(Config{AppName: "app", Agent: testAgent, SessionService: sessionService, PluginConfig: PluginConfig{Plugins: []*plugin.Plugin{replacer}}})
			if err != nil {
				t.Fatalf("New() error = %v", err)
			}
			if _, err := sessionService.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
				t.Fatalf("sessionService.Create() error = %v", err)
			}

			var runErr error
			for _, err := range r.Run(ctx, "u", "s", &genai.Content{Role: genai.RoleUser, Parts: tc.sent}, agent.RunConfig{}) {
				if err != nil {
					runErr = err
				}
			}

			if gotErr := errors.Is(runErr, errUserFunctionCall); gotErr != tc.wantErr {
				t.Errorf("r.Run() error = %v, want errUserFunctionCall %t", runErr, tc.wantErr)
			}
			if ran == tc.wantErr {
				t.Errorf("agent ran = %t, want %t", ran, !tc.wantErr)
			}
		})
	}
}

// TestRunner_UserMessageWithNilPartRuns guards that the function call check
// skips a nil part instead of dereferencing it.
func TestRunner_UserMessageWithNilPartRuns(t *testing.T) {
	ctx := t.Context()
	ran := false
	testAgent := must(agent.New(agent.Config{
		Name: "test_agent",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) { ran = true }
		},
	}))
	sessionService := session.InMemoryService()
	r, err := New(Config{AppName: "app", Agent: testAgent, SessionService: sessionService})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	if _, err := sessionService.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
		t.Fatalf("sessionService.Create() error = %v", err)
	}

	msg := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{nil, genai.NewPartFromText("hi")}}
	for _, err := range r.Run(ctx, "u", "s", msg, agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("r.Run() returned an error: %v", err)
		}
	}
	if !ran {
		t.Error("agent did not run")
	}
}

// TestRunner_UserMessageWithNilPartAndArtifacts guards that saveInputBlobsAsArtifacts
// skips a nil part instead of dereferencing its InlineData, and still saves subsequent
// blob parts as artifacts.
func TestRunner_UserMessageWithNilPartAndArtifacts(t *testing.T) {
	ctx := t.Context()
	ran := false
	testAgent := must(agent.New(agent.Config{
		Name: "test_agent",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) { ran = true }
		},
	}))
	sessionService := session.InMemoryService()
	artifactService := artifact.InMemoryService()
	r, err := New(Config{
		AppName:         "app",
		Agent:           testAgent,
		SessionService:  sessionService,
		ArtifactService: artifactService,
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	if _, err := sessionService.Create(ctx, &session.CreateRequest{AppName: "app", UserID: "u", SessionID: "s"}); err != nil {
		t.Fatalf("sessionService.Create() error = %v", err)
	}

	blobPart := genai.NewPartFromBytes([]byte("test blob data"), "text/plain")
	msg := &genai.Content{
		Role:  genai.RoleUser,
		Parts: []*genai.Part{nil, blobPart, genai.NewPartFromText("hi")},
	}
	for _, err := range r.Run(ctx, "u", "s", msg, agent.RunConfig{SaveInputBlobsAsArtifacts: true}) {
		if err != nil {
			t.Fatalf("r.Run() returned an error: %v", err)
		}
	}
	if !ran {
		t.Error("agent did not run")
	}

	listResp, err := artifactService.List(ctx, &artifact.ListRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if err != nil {
		t.Fatalf("artifactService.List() error = %v", err)
	}
	if len(listResp.FileNames) != 1 {
		t.Errorf("got %d artifacts, want 1", len(listResp.FileNames))
	}
}

// creates agentTree for tests and returns references to the agents
func agentTree(t *testing.T) agentTreeStruct {
	t.Helper()

	sub1 := must(llmagent.New(llmagent.Config{
		Name:                     "no_transfer_agent",
		DisallowTransferToParent: true,
	}))
	sub2 := must(llmagent.New(llmagent.Config{
		Name: "allows_transfer_agent",
	}))
	parent := must(llmagent.New(llmagent.Config{
		Name:      "root",
		SubAgents: []agent.Agent{sub1, sub2},
	}))

	return agentTreeStruct{
		root:                parent,
		noTransferAgent:     sub1,
		allowsTransferAgent: sub2,
	}
}

type agentTreeStruct struct {
	root, noTransferAgent, allowsTransferAgent agent.Agent
}

// taskTree returns a tree in which both the root and the agent "peer" below it
// have a task sub-agent. The one of "peer" has a task sub-agent itself. The root
// also has a sequential agent with a task agent as its step.
func taskTree(t *testing.T) taskTreeStruct {
	t.Helper()

	newAgent := func(name string, mode llmagent.Mode, subAgents ...agent.Agent) agent.Agent {
		return must(llmagent.New(llmagent.Config{Name: name, Mode: mode, SubAgents: subAgents}))
	}
	nestedTask := newAgent("nested_task", llmagent.ModeTask)
	peerTask := newAgent("peer_task", llmagent.ModeTask, nestedTask)
	peerSingle := newAgent("peer_single", llmagent.ModeSingleTurn)
	peer := newAgent("peer", llmagent.ModeChat, peerTask, peerSingle)
	stepTask := newAgent("step_task", llmagent.ModeTask)
	pipeline := must(sequentialagent.New(sequentialagent.Config{AgentConfig: agent.Config{Name: "pipeline", SubAgents: []agent.Agent{stepTask}}}))
	root := newAgent("root", llmagent.ModeChat, newAgent("root_task", llmagent.ModeTask), peer, pipeline)

	return taskTreeStruct{root: root, peer: peer, peerSingle: peerSingle, stepTask: stepTask}
}

type taskTreeStruct struct {
	root, peer, peerSingle, stepTask agent.Agent
}

func must[T agent.Agent](a T, err error) T {
	if err != nil {
		panic(err)
	}
	return a
}

// TestBuildRunnerNode_AllAgentKinds verifies buildRunnerNode wraps every
// agent kind (not just LlmAgent) and names the node after the agent.
func TestBuildRunnerNode_AllAgentKinds(t *testing.T) {
	t.Parallel()

	noop := func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
		return func(yield func(*session.Event, error) bool) {}
	}

	tests := []struct {
		name  string
		agent agent.Agent
	}{
		{
			name:  "llm_agent",
			agent: must(llmagent.New(llmagent.Config{Name: "llm_agent", Model: &noopModel{}})),
		},
		{
			name:  "custom_agent",
			agent: must(agent.New(agent.Config{Name: "custom_agent", Run: noop})),
		},
		{
			name: "agent_with_subagents",
			agent: must(agent.New(agent.Config{
				Name: "agent_with_subagents",
				Run:  noop,
				SubAgents: []agent.Agent{
					must(agent.New(agent.Config{Name: "child", Run: noop})),
				},
			})),
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			node, err := buildRunnerNode(tc.agent)
			if err != nil {
				t.Fatalf("buildRunnerNode(%T) error = %v, want nil", tc.agent, err)
			}
			if node == nil {
				t.Fatalf("buildRunnerNode(%T) returned nil node", tc.agent)
			}
			if got, want := node.Name(), tc.agent.Name(); got != want {
				t.Errorf("node.Name() = %q, want %q", got, want)
			}
		})
	}
}

// TestBuildRunnerNode_NilAgent verifies buildRunnerNode rejects a nil
// agent instead of panicking later in the node runtime.
func TestBuildRunnerNode_NilAgent(t *testing.T) {
	t.Parallel()

	if _, err := buildRunnerNode(nil); err == nil {
		t.Error("buildRunnerNode(nil) error = nil, want non-nil")
	}
}

// noopModel is a minimal model.LLM used to construct LlmAgents in tests
// that never call the model.
type noopModel struct{}

func (noopModel) Name() string { return "noop" }

func (noopModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (noopModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {}
}

func createSession(t *testing.T, ctx context.Context, sessionID, appName, userID string, events []*session.Event) session.Session {
	t.Helper()

	service := session.InMemoryService()

	resp, err := service.Create(ctx, &session.CreateRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	})
	if err != nil {
		t.Fatal(err)
	}

	for _, event := range events {
		if err := service.AppendEvent(ctx, resp.Session, event); err != nil {
			t.Fatal(err)
		}
	}

	return resp.Session
}

// TestNewInMemory verifies the convenience constructor wires all three
// in-memory services, enables session auto-creation, and runs end to end
// without any manual service or session setup.
func TestNewInMemory(t *testing.T) {
	t.Parallel()

	appName := "testApp"
	userID := "testUser"
	sessionID := "testSession"

	testAgent := must(agent.New(agent.Config{
		Name: "test_agent",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {}
		},
	}))

	r, err := NewInMemory(appName, testAgent)
	if err != nil {
		t.Fatalf("NewInMemory() error = %v", err)
	}

	if r.sessionService == nil {
		t.Error("NewInMemory() sessionService = nil, want in-memory service")
	}
	if r.artifactService == nil {
		t.Error("NewInMemory() artifactService = nil, want in-memory service")
	}
	if r.memoryService == nil {
		t.Error("NewInMemory() memoryService = nil, want in-memory service")
	}
	if !r.autoCreateSession {
		t.Error("NewInMemory() autoCreateSession = false, want true")
	}

	// A run must succeed without pre-creating the session (auto-create on).
	ctx := t.Context()
	msg := &genai.Content{Parts: []*genai.Part{{Text: "hello"}}}
	for _, err := range r.Run(ctx, userID, sessionID, msg, agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("r.Run() error = %v", err)
		}
	}

	if _, err := r.sessionService.Get(ctx, &session.GetRequest{
		AppName:   appName,
		UserID:    userID,
		SessionID: sessionID,
	}); err != nil {
		t.Errorf("expected auto-created session to exist, got error: %v", err)
	}
}

func TestRunner_AutoCreateSession(t *testing.T) {
	t.Parallel()

	appName := "testApp"
	userID := "testUser"
	sessionID := "testSession"

	testAgent := must(agent.New(agent.Config{
		Name: "test_agent",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				// no-op, we are testing logic before agent run.
			}
		},
	}))

	tests := []struct {
		name              string
		autoCreateSession bool
		setupSession      bool
		wantErr           bool
	}{
		{
			name:              "auto_create_true_session_missing",
			autoCreateSession: true,
			setupSession:      false,
			wantErr:           false,
		},
		{
			name:              "auto_create_false_session_missing",
			autoCreateSession: false,
			setupSession:      false,
			wantErr:           true,
		},
		{
			name:              "auto_create_false_session_exists",
			autoCreateSession: false,
			setupSession:      true,
			wantErr:           false,
		},
		{
			name:              "auto_create_true_session_exists",
			autoCreateSession: true,
			setupSession:      true,
			wantErr:           false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := t.Context()
			sessionService := session.InMemoryService()

			if tt.setupSession {
				_, err := sessionService.Create(ctx, &session.CreateRequest{
					AppName:   appName,
					UserID:    userID,
					SessionID: sessionID,
				})
				if err != nil {
					t.Fatalf("failed to setup session: %v", err)
				}
			}

			r, err := New(Config{
				AppName:           appName,
				Agent:             testAgent,
				SessionService:    sessionService,
				AutoCreateSession: tt.autoCreateSession,
			})
			if err != nil {
				t.Fatalf("New() error = %v", err)
			}

			msg := &genai.Content{Parts: []*genai.Part{{Text: "hello"}}}
			gotError := false
			for _, err := range r.Run(ctx, userID, sessionID, msg, agent.RunConfig{}) {
				if err != nil {
					gotError = true
				}
			}

			if gotError != tt.wantErr {
				t.Errorf("Runner.Run() error = %v, wantErr %v", gotError, tt.wantErr)
			}

			// If we expected success, verify session exists/persists
			if !tt.wantErr {
				_, err = sessionService.Get(ctx, &session.GetRequest{
					AppName:   appName,
					UserID:    userID,
					SessionID: sessionID,
				})
				if err != nil {
					t.Errorf("expected session to exist, but got error: %v", err)
				}
			}
		})
	}
}

// getErrSessionService fails Get with getErr and counts Create calls.
type getErrSessionService struct {
	session.Service
	getErr  error
	creates int
}

func (s *getErrSessionService) Get(context.Context, *session.GetRequest) (*session.GetResponse, error) {
	return nil, s.getErr
}

func (s *getErrSessionService) Create(ctx context.Context, req *session.CreateRequest) (*session.CreateResponse, error) {
	s.creates++
	return s.Service.Create(ctx, req)
}

func TestRunner_AutoCreateSession_GetError(t *testing.T) {
	t.Parallel()

	testAgent := must(agent.New(agent.Config{
		Name: "test_agent",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {}
		},
	}))
	errTransient := errors.New("connection refused")
	// A third-party service that returns its own "not found" without wrapping
	// session.ErrNotFound.
	errPlainNotFound := errors.New("not found")

	tests := []struct {
		name              string
		autoCreateSession bool
		getErr            error
		wantCreates       int
		wantErr           error
	}{
		{
			name:              "transient_error_is_returned_without_create",
			autoCreateSession: true,
			getErr:            errTransient,
			wantCreates:       0,
			wantErr:           errTransient,
		},
		{
			name:              "unwrapped_not_found_is_returned_without_create",
			autoCreateSession: true,
			getErr:            errPlainNotFound,
			wantCreates:       0,
			wantErr:           errPlainNotFound,
		},
		{
			name:              "wrapped_not_found_creates_once",
			autoCreateSession: true,
			getErr:            fmt.Errorf("%w: %q", session.ErrNotFound, "testSession"),
			wantCreates:       1,
		},
		{
			name:              "auto_create_false_returns_not_found",
			autoCreateSession: false,
			getErr:            session.ErrNotFound,
			wantCreates:       0,
			wantErr:           session.ErrNotFound,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			svc := &getErrSessionService{Service: session.InMemoryService(), getErr: tt.getErr}
			r, err := New(Config{
				AppName:           "testApp",
				Agent:             testAgent,
				SessionService:    svc,
				AutoCreateSession: tt.autoCreateSession,
			})
			if err != nil {
				t.Fatalf("New() error = %v", err)
			}

			var gotErr error
			msg := &genai.Content{Parts: []*genai.Part{{Text: "hello"}}}
			for _, err := range r.Run(t.Context(), "testUser", "testSession", msg, agent.RunConfig{}) {
				if err != nil {
					gotErr = err
				}
			}

			if !errors.Is(gotErr, tt.wantErr) {
				t.Errorf("Runner.Run() error = %v, want %v", gotErr, tt.wantErr)
			}
			if svc.creates != tt.wantCreates {
				t.Errorf("Create calls = %d, want %d", svc.creates, tt.wantCreates)
			}
		})
	}
}

// TestRunner_AutoCreateSession_EmptySessionID checks that an empty session ID
// still creates a session with a generated ID. Get rejects the empty ID with a
// validation error rather than session.ErrNotFound.
func TestRunner_AutoCreateSession_EmptySessionID(t *testing.T) {
	t.Parallel()

	testAgent := must(agent.New(agent.Config{
		Name: "test_agent",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {}
		},
	}))
	svc := session.InMemoryService()
	r, err := New(Config{
		AppName:           "testApp",
		Agent:             testAgent,
		SessionService:    svc,
		AutoCreateSession: true,
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}

	msg := &genai.Content{Parts: []*genai.Part{{Text: "hello"}}}
	for _, err := range r.Run(t.Context(), "testUser", "", msg, agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Runner.Run() with an empty session ID error = %v", err)
		}
	}

	resp, err := svc.List(t.Context(), &session.ListRequest{AppName: "testApp", UserID: "testUser"})
	if err != nil {
		t.Fatalf("List() error = %v", err)
	}
	if len(resp.Sessions) != 1 {
		t.Fatalf("List() returned %d sessions, want 1", len(resp.Sessions))
	}
	if resp.Sessions[0].ID() == "" {
		t.Error("created session has an empty ID, want a generated one")
	}
}

func TestRunner_NilEventYieldedTerminatesRun(t *testing.T) {
	nilAgent, err := agent.New(agent.Config{
		Name: "nil_flood",
		Run: func(ctx agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				for {
					if !yield(nil, nil) {
						return
					}
				}
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}

	sessionService := session.InMemoryService()
	_, err = sessionService.Create(context.Background(), &session.CreateRequest{
		AppName:   "test_app",
		UserID:    "user1",
		SessionID: "session1",
	})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}

	r, err := New(Config{
		AppName:        "test_app",
		Agent:          nilAgent,
		SessionService: sessionService,
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}

	type result struct {
		err        error
		iterations int
	}
	done := make(chan result, 1)
	go func() {
		got := result{}
		for _, err := range r.Run(context.Background(), "user1", "session1", genai.NewContentFromText("hello", genai.RoleUser), agent.RunConfig{}) {
			got.err = err
			got.iterations++
			break
		}
		done <- got
	}()

	select {
	case got := <-done:
		if got.iterations != 1 {
			t.Fatalf("Run() iterations = %d, want 1", got.iterations)
		}
		if got.err == nil {
			t.Fatal("Run() yielded no error for a nil event")
		}
		if !strings.Contains(got.err.Error(), "nil_flood") {
			t.Fatalf("Run() error = %v, want the agent name", got.err)
		}
	case <-time.After(time.Second):
		t.Fatal("Run() did not terminate after a nil event")
	}
}
