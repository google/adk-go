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
	"errors"
	"strings"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/a2ainternal"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/session"
)

func TestRelayedFailureOutputContract(t *testing.T) {
	const diagnostic = "report unavailable"
	ordinaryData := map[string]any{"result": "incomplete"}
	peer := &a2a.Task{
		ID: a2a.NewTaskID(), ContextID: a2a.NewContextID(),
		Status: a2a.TaskStatus{
			State: a2a.TaskStateFailed,
			Message: a2a.NewMessage(a2a.MessageRoleAgent,
				a2a.NewTextPart(diagnostic),
				a2a.NewDataPart(ordinaryData),
			),
		},
		Artifacts: []*a2a.Artifact{{Parts: []*a2a.Part{a2a.NewTextPart(diagnostic)}}},
		Metadata:  map[string]any{metadataErrorCodeKey: "report-incomplete"},
	}
	a, err := agent.New(agent.Config{Name: "reporter"})
	if err != nil {
		t.Fatal(err)
	}
	ctx := a2ainternal.WithFailureTracking(t.Context())
	ic := icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{Agent: a})
	converter := func(_ context.Context, _ a2a.Event, part *a2a.Part) (*genai.Part, error) {
		if part.Text() != "" {
			return genai.NewPartFromText(strings.ToUpper(part.Text())), nil
		}
		return ToGenAIPart(part)
	}
	for _, test := range []struct {
		name   string
		expose bool
	}{
		{name: "default"},
		{name: "explicit opt in", expose: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			event, err := ToSessionEventWithParts(ic, peer, converter)
			if err != nil {
				t.Fatal(err)
			}
			event.CustomMetadata[ToADKMetaKey("response")] = map[string]any{"status": diagnostic}
			event.CustomMetadata["report_annotation"] = "local diagnostics"
			wantOriginalParts := append([]*genai.Part(nil), event.Content.Parts...)
			wantOriginalMeta := ToCustomMetadata(peer.ID, peer.ContextID)
			wantOriginalMeta[ToADKMetaKey("response")] = map[string]any{"status": diagnostic}
			wantOriginalMeta["report_annotation"] = "local diagnostics"
			req := &a2asrv.ExecutorContext{TaskID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
			processor := newEventProcessor(req, invocationMeta{}, nil, newArtifactMaker(req), test.expose)
			artifact, err := processor.process(ctx, event)
			if err != nil || artifact == nil {
				t.Fatalf("process() = %v, %v; want output artifact", artifact, err)
			}
			status := processor.makeFinalStatusUpdate()
			wantParts := []*a2a.Part{a2a.NewTextPart(strings.ToUpper(diagnostic)), a2a.NewDataPart(ordinaryData)}
			wantStatus := defaultFailedTaskMessage
			wantMeta := ToCustomMetadata(peer.ID, peer.ContextID)
			var wantCode any
			if test.expose {
				wantParts = []*a2a.Part{
					a2a.NewTextPart(strings.ToUpper(diagnostic)),
					a2a.NewTextPart(strings.ToUpper(diagnostic)),
					a2a.NewDataPart(ordinaryData),
				}
				wantStatus = errorFromResponse(&event.LLMResponse).Error()
				wantMeta = wantOriginalMeta
				wantCode = event.ErrorCode
			}
			if diff := cmp.Diff(wantParts, []*a2a.Part(artifact.Artifact.Parts)); diff != "" {
				t.Errorf("artifact parts (-want +got):\n%s", diff)
			}
			if got := status.Status.Message.Parts[0].Text(); got != wantStatus {
				t.Errorf("status = %q, want %q", got, wantStatus)
			}
			if diff := cmp.Diff(wantParts, []*a2a.Part(status.Status.Message.Parts[1:])); diff != "" {
				t.Errorf("status output parts (-want +got):\n%s", diff)
			}
			for _, meta := range []map[string]any{artifact.Artifact.Metadata, status.Metadata} {
				if got := meta[metadataErrorCodeKey]; got != wantCode {
					t.Errorf("error code = %v, want %v", got, wantCode)
				}
				if diff := cmp.Diff(wantMeta, meta[metadataCustomMetaKey]); diff != "" {
					t.Errorf("outgoing custom metadata (-want +got):\n%s", diff)
				}
			}
			if got := processor.failedCause.Error(); got != errorFromResponse(&event.LLMResponse).Error() {
				t.Errorf("internal failure cause = %q", got)
			}
			if diff := cmp.Diff(wantOriginalParts, event.Content.Parts); diff != "" {
				t.Errorf("original parts changed (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(wantOriginalMeta, event.CustomMetadata); diff != "" {
				t.Errorf("original metadata changed (-want +got):\n%s", diff)
			}
		})
	}
}

func TestTasklessFailureAndMetadataContract(t *testing.T) {
	a, err := agent.New(agent.Config{Name: "reporter"})
	if err != nil {
		t.Fatal(err)
	}
	ctx := a2ainternal.WithFailureTracking(t.Context())
	ictx := icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{Agent: a})
	peer := a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("report unavailable"))
	peer.Metadata = map[string]any{metadataErrorCodeKey: "report-incomplete"}
	event, err := ToSessionEvent(ictx, peer)
	if err != nil {
		t.Fatal(err)
	}
	req := &a2asrv.ExecutorContext{TaskID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	processor := newEventProcessor(req, invocationMeta{}, nil, newArtifactMaker(req), false)
	artifact, err := processor.process(ctx, event)
	if err != nil || artifact != nil {
		t.Fatalf("process() = %v, %v; want no artifact", artifact, err)
	}
	status := processor.makeFinalStatusUpdate()
	if got := status.Status.Message.Parts; len(got) != 1 || got[0].Text() != defaultFailedTaskMessage {
		t.Errorf("status parts = %v; want generic failure only", got)
	}
}

func TestRemoteFailureFallbackMetadataContract(t *testing.T) {
	for _, tc := range []struct {
		name, code, detail string
	}{
		{name: "successful output"},
		{name: "code only", code: "incomplete"},
		{name: "message only", detail: "report unavailable"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := &a2asrv.ExecutorContext{TaskID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
			processor := newEventProcessor(req, invocationMeta{}, nil, newArtifactMaker(req), false)
			part := genai.NewPartFromText("report output")
			originalMeta := map[string]any{ToADKMetaKey("response"): map[string]any{"phase": "report"}}
			event := &session.Event{LLMResponse: modelResponseFromParts(part)}
			event.CustomMetadata = originalMeta
			event.ErrorCode, event.ErrorMessage = tc.code, tc.detail
			cause := errors.New("processing stopped")
			status := processor.makeTaskFailedEvent(t.Context(), cause, event)
			wantResponse := tc.code == "" && tc.detail == ""
			custom, _ := status.Metadata[metadataCustomMetaKey].(map[string]any)
			if _, ok := custom[ToADKMetaKey("response")]; ok != wantResponse {
				t.Errorf("fallback response presence = %v, want %v", ok, wantResponse)
			}
			if got := status.Metadata[metadataErrorCodeKey]; got != nil {
				t.Errorf("fallback contains an error code: %v", got)
			}
			if processor.failedCause != cause {
				t.Error("fallback did not keep the original processing error")
			}
			if wantResponse {
				artifact, err := processor.process(t.Context(), event)
				if err != nil || artifact == nil {
					t.Fatalf("process() = %v, %v; want successful artifact", artifact, err)
				}
				if diff := cmp.Diff(originalMeta, artifact.Artifact.Metadata[metadataCustomMetaKey]); diff != "" {
					t.Errorf("successful custom metadata (-want +got):\n%s", diff)
				}
			}
		})
	}
}

func TestA2ACustomMetadataNamespace(t *testing.T) {
	task := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	update := a2a.NewArtifactEvent(task, a2a.NewTextPart("report output"))
	descriptiveMeta := map[string]any{
		ToADKMetaKey("context_id"): "previous-context",
		"label":                    "daily report",
	}
	update.Artifact.Metadata = map[string]any{metadataCustomMetaKey: descriptiveMeta}
	update.Metadata = map[string]any{"source": "reporter"}
	event := &session.Event{}
	if err := processA2AMeta(update, event); err != nil {
		t.Fatal(err)
	}
	wantMeta := ToCustomMetadata(task.ID, task.ContextID)
	wantMeta["label"] = "daily report"
	if diff := cmp.Diff(wantMeta, event.CustomMetadata); diff != "" {
		t.Errorf("session metadata (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string]any{"source": "reporter"}, update.Metadata); diff != "" {
		t.Errorf("original update metadata changed (-want +got):\n%s", diff)
	}
}

func TestRelayedStreamingStatusOutputContract(t *testing.T) {
	a, err := agent.New(agent.Config{Name: "reporter"})
	if err != nil {
		t.Fatal(err)
	}
	ctx := a2ainternal.WithFailureTracking(t.Context())
	ictx := icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{Agent: a})
	peer := &a2a.Task{ID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
	message := a2a.NewMessageForTask(a2a.MessageRoleAgent, peer,
		a2a.NewTextPart("report unavailable"),
		a2a.NewDataPart(map[string]any{"result": "incomplete"}),
	)
	update := a2a.NewStatusUpdateEvent(peer, a2a.TaskStateFailed, message)
	event, err := ToSessionEvent(ictx, update)
	if err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		name     string
		expose   bool
		wantText string
		wantSize int
	}{
		{name: "default", wantText: defaultFailedTaskMessage, wantSize: 2},
		{name: "explicit opt in", expose: true, wantText: errorFromResponse(&event.LLMResponse).Error(), wantSize: 3},
	} {
		t.Run(test.name, func(t *testing.T) {
			req := &a2asrv.ExecutorContext{TaskID: a2a.NewTaskID(), ContextID: a2a.NewContextID()}
			processor := newEventProcessor(req, invocationMeta{}, nil, newLegacyArtifactMaker(req), test.expose)
			artifact, err := processor.process(ctx, event)
			if err != nil || artifact == nil {
				t.Fatalf("process() = %v, %v; want output artifact", artifact, err)
			}
			status := processor.makeFinalStatusUpdate()
			if parts := status.Status.Message.Parts; len(parts) != test.wantSize || parts[0].Text() != test.wantText {
				t.Errorf("status parts = %v; want %d parts with status %q", parts, test.wantSize, test.wantText)
			}
			if parts := artifact.Artifact.Parts; len(parts) != test.wantSize-1 || parts[len(parts)-1].Data() == nil {
				t.Errorf("artifact parts = %v; want %d parts ending in structured status", parts, test.wantSize-1)
			}
		})
	}
}
