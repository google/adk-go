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
	"math"
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
)

const resumeAgentName = "remote-agent"

// errRequestCaptured is what the capturing before-request callback returns,
// so that a resume run stops before anything is sent.
var errRequestCaptured = errors.New("request captured")

// runResume runs a remote agent named resumeAgentName over events and returns
// the message it would send to the peer, captured by a before-request
// callback, and the invocation context the run used. The error is the run's.
func runResume(t *testing.T, cfg A2AConfig, events ...*session.Event) (*a2a.Message, agent.InvocationContext, error) {
	t.Helper()
	server := startA2AServer(newA2AEventReplay(t, nil))
	t.Cleanup(server.Close)
	var got *a2a.Message
	cfg.Name = resumeAgentName
	cfg.AgentCard = &a2a.AgentCard{SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(server.URL, a2a.TransportProtocolJSONRPC)}, Capabilities: a2a.AgentCapabilities{Streaming: true}}
	cfg.BeforeRequestCallbacks = []BeforeA2ARequestCallback{
		func(ctx agent.Context, req *a2a.SendMessageRequest) (*session.Event, error) {
			got = req.Message
			return nil, errRequestCaptured
		},
	}
	remote, err := NewA2A(cfg)
	if err != nil {
		t.Fatalf("NewA2A() error = %v", err)
	}
	ictx := newInvocationContext(t, events)
	_, err = runAndCollect(ictx, remote)
	return got, ictx, err
}

// mustRunResume is runResume for a run that must reach the before-request
// callback.
func mustRunResume(t *testing.T, events ...*session.Event) (*a2a.Message, agent.InvocationContext) {
	t.Helper()
	got, ictx, err := runResume(t, A2AConfig{}, events...)
	if !errors.Is(err, errRequestCaptured) {
		t.Fatalf("agent.Run() error = %v, want %v", err, errRequestCaptured)
	}
	return got, ictx
}

// relayedMeta is the custom metadata of a pause this agent copied from its
// peer: the task and context ids and a truthy a2a:response.
func relayedMeta() map[string]any {
	return map[string]any{
		"a2a:task_id":    "task-123",
		"a2a:context_id": "ctx-123",
		"a2a:response":   map[string]any{"id": "task-123"},
	}
}

// localMeta is the custom metadata of a pause with task and context ids and
// no a2a:response.
func localMeta() map[string]any {
	return map[string]any{"a2a:task_id": "task-123", "a2a:context_id": "ctx-123"}
}

func pauseEvent(author string, meta map[string]any, calls ...*genai.FunctionCall) *session.Event {
	parts := make([]*genai.Part, 0, len(calls))
	ids := make([]string, 0, len(calls))
	for _, c := range calls {
		parts = append(parts, &genai.Part{FunctionCall: c})
		if c.ID != "" {
			ids = append(ids, c.ID)
		}
	}
	event := newEventFromParts(author, parts...)
	event.CustomMetadata = meta
	event.LongRunningToolIDs = ids
	return event
}

func call(id, name string) *genai.FunctionCall {
	return &genai.FunctionCall{ID: id, Name: name}
}

func respPart(id, name string, response map[string]any) *genai.Part {
	return &genai.Part{FunctionResponse: &genai.FunctionResponse{ID: id, Name: name, Response: response}}
}

// respDataPart is the A2A data part of a function response on the resume
// path.
func respDataPart(id, name string, response map[string]any) *a2a.Part {
	data := map[string]any{"name": name, "response": response}
	if id != "" {
		data["id"] = id
	}
	p := a2a.NewDataPart(data)
	p.SetMeta("adk_type", "function_response")
	return p
}

// resumeMessage is the message that resumes task-123 in ctx-123 with parts.
func resumeMessage(parts ...*a2a.Part) *a2a.Message {
	return &a2a.Message{Role: a2a.MessageRoleUser, TaskID: "task-123", ContextID: "ctx-123", Parts: parts}
}

func diffMessage(want, got *a2a.Message) string {
	return cmp.Diff(want, got, cmpopts.IgnoreFields(a2a.Message{}, "ID"))
}

const mockInputName = "mock_function_call_for_required_user_input"

func TestRemoteAgent_ResumeRelayedMockAnswerRendering(t *testing.T) {
	testCases := []struct {
		name   string
		answer []*genai.Part
		want   *a2a.Message
	}{
		{
			name:   "lone string result under another response name, with sibling text",
			answer: []*genai.Part{respPart("fc-1", "custom_reply", map[string]any{"result": "Okta"}), genai.NewPartFromText("extra")},
			want:   resumeMessage(a2a.NewTextPart("Okta"), a2a.NewTextPart("extra")),
		},
		{
			name:   "lone empty string result",
			answer: []*genai.Part{respPart("fc-1", mockInputName, map[string]any{"result": ""})},
			want:   resumeMessage(a2a.NewTextPart("")),
		},
		{
			name:   "lone integer result",
			answer: []*genai.Part{respPart("fc-1", mockInputName, map[string]any{"result": 5})},
			want:   resumeMessage(a2a.NewTextPart("5")),
		},
		{
			name:   "lone boolean result",
			answer: []*genai.Part{respPart("fc-1", mockInputName, map[string]any{"result": true})},
			want:   resumeMessage(a2a.NewTextPart("true")),
		},
		{
			name:   "lone object result",
			answer: []*genai.Part{respPart("fc-1", mockInputName, map[string]any{"result": map[string]any{"a": 1, "tag": "<x>&y"}})},
			want:   resumeMessage(a2a.NewTextPart(`{"a":1,"tag":"<x>&y"}`)),
		},
		{
			name:   "multi-key map containing result",
			answer: []*genai.Part{respPart("fc-1", mockInputName, map[string]any{"company_name": "Okta", "result": "ignored"})},
			want:   resumeMessage(a2a.NewTextPart(`{"company_name":"Okta","result":"ignored"}`)),
		},
		{
			name:   "map without result, with HTML characters",
			answer: []*genai.Part{respPart("fc-1", mockInputName, map[string]any{"company_name": "<Okta>&Co"})},
			want:   resumeMessage(a2a.NewTextPart(`{"company_name":"<Okta>&Co"}`)),
		},
		{
			name:   "unserializable lone result",
			answer: []*genai.Part{respPart("fc-1", mockInputName, map[string]any{"result": math.NaN()})},
			want:   resumeMessage(a2a.NewTextPart("<unserializable>")),
		},
		{
			name:   "unserializable map",
			answer: []*genai.Part{respPart("fc-1", mockInputName, map[string]any{"bad": math.NaN()})},
			want:   resumeMessage(a2a.NewTextPart("<unserializable>")),
		},
		{
			name:   "empty map beside text",
			answer: []*genai.Part{respPart("fc-1", mockInputName, map[string]any{}), genai.NewPartFromText("keep me")},
			want:   resumeMessage(a2a.NewTextPart("keep me")),
		},
		{
			name:   "nil map beside text",
			answer: []*genai.Part{respPart("fc-1", mockInputName, nil), genai.NewPartFromText("keep me")},
			want:   resumeMessage(a2a.NewTextPart("keep me")),
		},
		{
			name:   "lone nil result beside text",
			answer: []*genai.Part{respPart("fc-1", mockInputName, map[string]any{"result": nil}), genai.NewPartFromText("keep me")},
			want:   resumeMessage(a2a.NewTextPart("keep me")),
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			pause := pauseEvent(resumeAgentName, relayedMeta(), call("fc-1", mockInputName))
			got, _ := mustRunResume(t, pause, newEventFromParts("user", tc.answer...))
			if diff := diffMessage(tc.want, got); diff != "" {
				t.Errorf("message sent to the peer mismatch (-want +got):\n%s", diff)
			}
		})
	}

	historyCases := []struct {
		name     string
		response map[string]any
	}{
		{name: "empty map alone falls back to history", response: map[string]any{}},
		{name: "lone nil result alone falls back to history", response: map[string]any{"result": nil}},
	}
	for _, tc := range historyCases {
		t.Run(tc.name, func(t *testing.T) {
			pause := pauseEvent(resumeAgentName, relayedMeta(), call("fc-1", mockInputName))
			got, ictx := mustRunResume(t, pause, newEventFromParts("user", respPart("fc-1", mockInputName, tc.response)))

			wantPart := respDataPart("fc-1", mockInputName, tc.response)
			wantPart.SetMeta("is_user_input", true)
			want := &a2a.Message{Role: a2a.MessageRoleUser, ContextID: "ctx-123", Parts: a2a.ContentParts{wantPart}}
			if diff := diffMessage(want, got); diff != "" {
				t.Errorf("message sent to the peer mismatch (-want +got):\n%s", diff)
			}
			events := ictx.Session().Events()
			stored := events.At(events.Len() - 1)
			if len(stored.Content.Parts) != 1 || stored.Content.Parts[0].FunctionResponse == nil {
				t.Errorf("stored user event parts = %+v, want the one function response unchanged", stored.Content.Parts)
			}
		})
	}
}

func TestRemoteAgent_ResumeRelayedNonMockKeepsDataAndDropsOnlyText(t *testing.T) {
	fileRef := &genai.Part{FileData: &genai.FileData{FileURI: "gs://bucket/doc.pdf", MIMEType: "application/pdf", DisplayName: "doc.pdf"}}
	blob := &genai.Part{InlineData: &genai.Blob{Data: []byte("png"), MIMEType: "image/png", DisplayName: "pic.png"}}
	wantFile := a2a.NewFileURLPart("gs://bucket/doc.pdf", "application/pdf")
	wantFile.Filename = "doc.pdf"
	wantBlob := a2a.NewRawPart([]byte("png"))
	wantBlob.MediaType = "image/png"
	wantBlob.Filename = "pic.png"
	inputAnswer := func() *genai.Part {
		return respPart("fc-1", "adk_request_input", map[string]any{"company_name": "Okta"})
	}

	testCases := []struct {
		name     string
		callName string
		answer   []*genai.Part
		want     *a2a.Message
	}{
		{
			name:     "adk_request_confirmation answer stays data and text is dropped",
			callName: "adk_request_confirmation",
			answer:   []*genai.Part{respPart("fc-1", "adk_request_confirmation", map[string]any{"confirmed": true}), genai.NewPartFromText("yes")},
			want:     resumeMessage(respDataPart("fc-1", "adk_request_confirmation", map[string]any{"confirmed": true})),
		},
		{
			name:     "real tool answered under the mock name keeps files and drops text",
			callName: "ask_for_approval",
			answer:   []*genai.Part{respPart("fc-1", mockInputName, map[string]any{"result": "approved"}), genai.NewPartFromText("drop me"), fileRef, blob},
			want:     resumeMessage(respDataPart("fc-1", mockInputName, map[string]any{"result": "approved"}), wantFile, wantBlob),
		},
		{
			name:     "empty text part",
			callName: "adk_request_input",
			answer:   []*genai.Part{inputAnswer(), genai.NewPartFromText("")},
			want:     resumeMessage(respDataPart("fc-1", "adk_request_input", map[string]any{"company_name": "Okta"})),
		},
		{
			name:     "contentless part",
			callName: "adk_request_input",
			answer:   []*genai.Part{{}, inputAnswer(), {Thought: true}},
			want:     resumeMessage(respDataPart("fc-1", "adk_request_input", map[string]any{"company_name": "Okta"})),
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			pause := pauseEvent(resumeAgentName, relayedMeta(), call("fc-1", tc.callName))
			got, _ := mustRunResume(t, pause, newEventFromParts("user", tc.answer...))
			if diff := diffMessage(tc.want, got); diff != "" {
				t.Errorf("message sent to the peer mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestRemoteAgent_ResumeLocalHumanInputFlattenedBesideUserText(t *testing.T) {
	withResponse := func(v any) map[string]any {
		m := localMeta()
		m["a2a:response"] = v
		return m
	}
	inputAnswer := func() *session.Event {
		return newEventFromParts("user", respPart("fc-1", "flow_request_input", map[string]any{"company_name": "Okta"}), genai.NewPartFromText("Okta"))
	}
	flattenedInput := resumeMessage(a2a.NewTextPart(`{"company_name":"Okta"}`), a2a.NewTextPart("Okta"))
	keptAsData := resumeMessage(respDataPart("fc-1", "flow_request_input", map[string]any{"company_name": "Okta"}))

	testCases := []struct {
		name   string
		meta   map[string]any
		call   string
		answer *session.Event
		want   *a2a.Message
	}{
		{
			// Without metadata the pause names no task, so the message resumes
			// none, but the answer is still flattened.
			name:   "nil custom metadata",
			meta:   nil,
			call:   "adk_request_input",
			answer: inputAnswer(),
			want:   &a2a.Message{Role: a2a.MessageRoleUser, Parts: a2a.ContentParts{a2a.NewTextPart(`{"company_name":"Okta"}`), a2a.NewTextPart("Okta")}},
		},
		{name: "missing a2a:response", meta: localMeta(), call: "adk_request_input", answer: inputAnswer(), want: flattenedInput},
		{name: "nil a2a:response", meta: withResponse(nil), call: "adk_request_input", answer: inputAnswer(), want: flattenedInput},
		{name: "false a2a:response", meta: withResponse(false), call: "adk_request_input", answer: inputAnswer(), want: flattenedInput},
		{name: "empty string a2a:response", meta: withResponse(""), call: "adk_request_input", answer: inputAnswer(), want: flattenedInput},
		{name: "zero a2a:response", meta: withResponse(0), call: "adk_request_input", answer: inputAnswer(), want: flattenedInput},
		{name: "zero float a2a:response", meta: withResponse(0.0), call: "adk_request_input", answer: inputAnswer(), want: flattenedInput},
		{name: "empty map a2a:response", meta: withResponse(map[string]any{}), call: "adk_request_input", answer: inputAnswer(), want: flattenedInput},
		{name: "empty slice a2a:response", meta: withResponse([]any{}), call: "adk_request_input", answer: inputAnswer(), want: flattenedInput},
		{
			name:   "adk_request_confirmation",
			meta:   localMeta(),
			call:   "adk_request_confirmation",
			answer: newEventFromParts("user", respPart("fc-1", "adk_request_confirmation", map[string]any{"confirmed": true}), genai.NewPartFromText("approved")),
			want:   resumeMessage(a2a.NewTextPart(`{"confirmed":true}`), a2a.NewTextPart("approved")),
		},
		{
			name:   "mock input call",
			meta:   localMeta(),
			call:   mockInputName,
			answer: newEventFromParts("user", respPart("fc-1", mockInputName, map[string]any{"result": "Okta"}), genai.NewPartFromText("note")),
			want:   resumeMessage(a2a.NewTextPart("Okta"), a2a.NewTextPart("note")),
		},
		{name: "true a2a:response is relayed", meta: withResponse(true), call: "adk_request_input", answer: inputAnswer(), want: keptAsData},
		{name: "non-empty string a2a:response is relayed", meta: withResponse("yes"), call: "adk_request_input", answer: inputAnswer(), want: keptAsData},
		{name: "one a2a:response is relayed", meta: withResponse(1), call: "adk_request_input", answer: inputAnswer(), want: keptAsData},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			pause := pauseEvent(resumeAgentName, tc.meta, call("fc-1", tc.call))
			got, _ := mustRunResume(t, pause, tc.answer)
			if diff := diffMessage(tc.want, got); diff != "" {
				t.Errorf("message sent to the peer mismatch (-want +got):\n%s", diff)
			}
		})
	}

	t.Run("anonymous agent and another author's relayed pause", func(t *testing.T) {
		pause := pauseEvent("other-agent", relayedMeta(), call("fc-1", "adk_request_confirmation"))
		answer := newEventFromParts("user", respPart("fc-1", "adk_request_confirmation", map[string]any{"confirmed": true}))
		ictx := newTestInvocationContext(t, "", pause, answer)

		got, err := newMessage(ictx, A2AConfig{})
		if err != nil {
			t.Fatalf("newMessage() error = %v", err)
		}
		want := resumeMessage(a2a.NewTextPart(`{"confirmed":true}`))
		if diff := diffMessage(want, got); diff != "" {
			t.Errorf("newMessage() mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestRemoteAgent_ResumePreserveAsResumeKeepsAllResponsesAsData(t *testing.T) {
	t.Run("relayed pause with a real tool and a mock call drops text", func(t *testing.T) {
		pause := pauseEvent(resumeAgentName, relayedMeta(), call("fc-real", "ask_for_approval"), call("fc-1", mockInputName))
		answer := newEventFromParts("user",
			respPart("fc-real", "ask_for_approval", map[string]any{"status": "approved"}),
			respPart("fc-1", mockInputName, map[string]any{"result": "Okta"}),
			genai.NewPartFromText("Okta"),
		)
		got, _ := mustRunResume(t, pause, answer)
		want := resumeMessage(
			respDataPart("fc-real", "ask_for_approval", map[string]any{"status": "approved"}),
			respDataPart("fc-1", mockInputName, map[string]any{"result": "Okta"}),
		)
		if diff := diffMessage(want, got); diff != "" {
			t.Errorf("message sent to the peer mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("local pause with real tools and human input keeps text", func(t *testing.T) {
		pause := pauseEvent(resumeAgentName, localMeta(),
			call("fc-real-1", "ask_for_approval_1"),
			call("fc-real-2", "ask_for_approval_2"),
			call("fc-1", "adk_request_input"),
			call("fc-2", "adk_request_confirmation"),
		)
		answer := newEventFromParts("user",
			respPart("fc-real-1", "ask_for_approval_1", map[string]any{"status": "approved"}),
			respPart("fc-real-2", "ask_for_approval_2", map[string]any{"status": "denied"}),
			respPart("fc-1", "adk_request_input", map[string]any{"company_name": "Okta"}),
			respPart("fc-2", "adk_request_confirmation", map[string]any{"confirmed": true}),
			genai.NewPartFromText("Okta"),
		)
		got, _ := mustRunResume(t, pause, answer)
		want := resumeMessage(
			respDataPart("fc-real-1", "ask_for_approval_1", map[string]any{"status": "approved"}),
			respDataPart("fc-real-2", "ask_for_approval_2", map[string]any{"status": "denied"}),
			respDataPart("fc-1", "adk_request_input", map[string]any{"company_name": "Okta"}),
			respDataPart("fc-2", "adk_request_confirmation", map[string]any{"confirmed": true}),
			a2a.NewTextPart("Okta"),
		)
		if diff := diffMessage(want, got); diff != "" {
			t.Errorf("message sent to the peer mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("call names come from the matched pause event only", func(t *testing.T) {
		earlier := pauseEvent(resumeAgentName, nil, call("fc-earlier", mockInputName))
		pause := pauseEvent(resumeAgentName, relayedMeta(), call("fc-pause", mockInputName))
		answer := newEventFromParts("user",
			respPart("fc-pause", mockInputName, map[string]any{"result": "Okta"}),
			respPart("fc-earlier", mockInputName, map[string]any{"result": "Earlier"}),
			genai.NewPartFromText("drop me"),
		)
		got, _ := mustRunResume(t, earlier, pause, answer)
		want := resumeMessage(
			respDataPart("fc-pause", mockInputName, map[string]any{"result": "Okta"}),
			respDataPart("fc-earlier", mockInputName, map[string]any{"result": "Earlier"}),
		)
		if diff := diffMessage(want, got); diff != "" {
			t.Errorf("message sent to the peer mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestRemoteAgent_ResumeIDLessAmbiguity(t *testing.T) {
	confirmation := func() *genai.Part {
		return respPart("fc-1", "adk_request_confirmation", map[string]any{"confirmed": true})
	}
	testCases := []struct {
		name   string
		meta   map[string]any
		calls  []*genai.FunctionCall
		answer []*genai.Part
		want   *a2a.Message
	}{
		{
			name:   "ambiguous id-less bucket with id-less response first",
			meta:   localMeta(),
			calls:  []*genai.FunctionCall{call("", "adk_request_input"), call("", "ask_for_approval"), call("fc-1", "adk_request_confirmation")},
			answer: []*genai.Part{respPart("", "ask_for_approval", map[string]any{"status": "approved"}), confirmation()},
			want: resumeMessage(
				respDataPart("", "ask_for_approval", map[string]any{"status": "approved"}),
				respDataPart("fc-1", "adk_request_confirmation", map[string]any{"confirmed": true}),
			),
		},
		{
			name:   "ambiguous id-less bucket and a human-input response name",
			meta:   localMeta(),
			calls:  []*genai.FunctionCall{call("", "adk_request_input"), call("", "ask_for_approval"), call("fc-1", "adk_request_confirmation")},
			answer: []*genai.Part{confirmation(), respPart("", "adk_request_input", map[string]any{"company_name": "Okta"})},
			want:   resumeMessage(a2a.NewTextPart(`{"confirmed":true}`), a2a.NewTextPart(`{"company_name":"Okta"}`)),
		},
		{
			name:   "unambiguous id-less bucket with an unnamed call",
			meta:   localMeta(),
			calls:  []*genai.FunctionCall{call("", "adk_request_input"), call("", ""), call("fc-1", "adk_request_confirmation")},
			answer: []*genai.Part{confirmation(), respPart("", "flow_request_input", map[string]any{"company_name": "Okta"})},
			want:   resumeMessage(a2a.NewTextPart(`{"confirmed":true}`), a2a.NewTextPart(`{"company_name":"Okta"}`)),
		},
		{
			name:   "ambiguous id-less bucket and an id-bearing response under another name",
			meta:   localMeta(),
			calls:  []*genai.FunctionCall{call("", "adk_request_input"), call("", "ask_for_approval"), call("fc-1", "adk_request_confirmation")},
			answer: []*genai.Part{respPart("fc-1", "custom_name", map[string]any{"confirmed": true})},
			want:   resumeMessage(a2a.NewTextPart(`{"confirmed":true}`)),
		},
		{
			name:  "relayed pause whose id-less bucket holds a client call name",
			meta:  relayedMeta(),
			calls: []*genai.FunctionCall{call("fc-1", mockInputName), call("", mockInputName), call("", "adk_request_input")},
			answer: []*genai.Part{
				respPart("fc-1", mockInputName, map[string]any{"result": "A"}),
				respPart("", "custom", map[string]any{"result": "B"}),
				genai.NewPartFromText("t"),
			},
			want: resumeMessage(
				respDataPart("fc-1", mockInputName, map[string]any{"result": "A"}),
				respDataPart("", "custom", map[string]any{"result": "B"}),
			),
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			pause := pauseEvent(resumeAgentName, tc.meta, tc.calls...)
			got, _ := mustRunResume(t, pause, newEventFromParts("user", tc.answer...))
			if diff := diffMessage(tc.want, got); diff != "" {
				t.Errorf("message sent to the peer mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestRemoteAgent_ResumeDropsCredentialsBeforeSanitizing(t *testing.T) {
	t.Run("credential answers beside a human-input answer", func(t *testing.T) {
		pause := pauseEvent(resumeAgentName, localMeta(),
			call("fc-input", "adk_request_input"),
			call("fc-cred", "adk_request_credential"),
			call("fc-shaped", "adk_request_input"),
		)
		answer := newEventFromParts("user",
			nil,
			respPart("fc-input", "flow_request_input", map[string]any{"company_name": "Okta"}),
			respPart("fc-cred", "custom_auth", map[string]any{"token": testCredentialToken}),
			respPart("fc-shaped", "flow_request_input", map[string]any{"auth_scheme": map[string]any{"type": "oauth2", "secret": testCredentialToken}}),
			genai.NewPartFromText("hi"),
		)
		got, _ := mustRunResume(t, pause, answer)
		want := resumeMessage(a2a.NewTextPart(`{"company_name":"Okta"}`), a2a.NewTextPart("hi"))
		if diff := diffMessage(want, got); diff != "" {
			t.Errorf("message sent to the peer mismatch (-want +got):\n%s", diff)
		}
		checkNoCredentialToken(t, got.Parts)
	})

	t.Run("custom part converter receives the flattened text", func(t *testing.T) {
		var converted []*genai.Part
		cfg := A2AConfig{GenAIPartConverter: func(ctx context.Context, event *session.Event, part *genai.Part) ([]*a2a.Part, error) {
			converted = append(converted, part)
			return []*a2a.Part{a2a.NewTextPart("converted:" + part.Text)}, nil
		}}
		pause := pauseEvent(resumeAgentName, relayedMeta(), call("fc-1", mockInputName))
		answer := newEventFromParts("user", respPart("fc-1", mockInputName, map[string]any{"result": "Okta"}))

		got, _, err := runResume(t, cfg, pause, answer)
		if !errors.Is(err, errRequestCaptured) {
			t.Fatalf("agent.Run() error = %v, want %v", err, errRequestCaptured)
		}
		if diff := cmp.Diff([]*genai.Part{{Text: "Okta"}}, converted); diff != "" {
			t.Errorf("GenAIPartConverter parts mismatch (-want +got):\n%s", diff)
		}
		if diff := diffMessage(resumeMessage(a2a.NewTextPart("converted:Okta")), got); diff != "" {
			t.Errorf("message sent to the peer mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("custom part converter error fails the run", func(t *testing.T) {
		errBoom := errors.New("boom")
		cfg := A2AConfig{GenAIPartConverter: func(ctx context.Context, event *session.Event, part *genai.Part) ([]*a2a.Part, error) {
			return nil, errBoom
		}}
		pause := pauseEvent(resumeAgentName, relayedMeta(), call("fc-1", mockInputName))
		answer := newEventFromParts("user", respPart("fc-1", mockInputName, map[string]any{"result": "Okta"}))

		_, _, err := runResume(t, cfg, pause, answer)
		if !errors.Is(err, errBoom) || !strings.Contains(err.Error(), "event part conversion failed:") {
			t.Errorf("agent.Run() error = %v, want %v wrapped with \"event part conversion failed:\"", err, errBoom)
		}
	})
}

// Fails if: the run error for a converter result that holds a nil part names
// another part of the answer than the one the result was returned for.
func TestRemoteAgent_ResumeNilConverterElementNamesAnswerPart(t *testing.T) {
	cfg := A2AConfig{GenAIPartConverter: func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
		if part.Text == "hi" {
			return []*a2a.Part{nil}, nil
		}
		return []*a2a.Part{a2a.NewTextPart("answer")}, nil
	}}
	pause := pauseEvent(resumeAgentName, localMeta(), call("fc-1", "do_thing"))
	answer := newEventFromParts("user", respPart("fc-1", "do_thing", map[string]any{"result": "ok"}), genai.NewPartFromText("hi"))

	_, _, err := runResume(t, cfg, pause, answer)

	want := "event part conversion failed: part 1: part converter returned a nil part at index 0"
	if err == nil || !strings.Contains(err.Error(), want) {
		t.Errorf("agent.Run() error = %v, want it to contain %q", err, want)
	}
}
