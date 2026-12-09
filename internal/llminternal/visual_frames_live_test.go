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

package llminternal

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"iter"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	artifactinternal "google.golang.org/adk/v2/internal/artifact"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

type recordingLiveArtifactService struct {
	artifact.Service
	mu       sync.Mutex
	saveReqs []*artifact.SaveRequest
}

func (s *recordingLiveArtifactService) Save(ctx context.Context, req *artifact.SaveRequest) (*artifact.SaveResponse, error) {
	s.mu.Lock()
	s.saveReqs = append(s.saveReqs, req)
	s.mu.Unlock()
	return s.Service.Save(ctx, req)
}

func (s *recordingLiveArtifactService) requests() []*artifact.SaveRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := make([]*artifact.SaveRequest, len(s.saveReqs))
	copy(out, s.saveReqs)
	return out
}

func newLiveVisualInvocationContext(t *testing.T, ctx context.Context, arts agent.Artifacts, saveLiveBlob bool) agent.InvocationContext {
	t.Helper()
	sessSvc := session.InMemoryService()
	created, err := sessSvc.Create(ctx, &session.CreateRequest{
		AppName:   "test_app",
		UserID:    "test_user",
		SessionID: "test_sess",
	})
	if err != nil {
		t.Fatalf("session.Create failed: %v", err)
	}
	ctx = runconfig.ToContext(ctx, &runconfig.RunConfig{
		StreamingMode: runconfig.StreamingModeBidi,
		Live: &agent.LiveRunConfig{
			SaveLiveBlob: saveLiveBlob,
		},
	})
	return icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{
		Agent:        &audioMockAgent{name: "test_agent"},
		Session:      created.Session,
		Artifacts:    arts,
		InvocationID: "inv-live-visual",
	})
}

// runLiveVisualScenario runs Flow.RunLive against a fake live server, sends
// blobs, replays serverFrames after the server receives every blob, and stops
// once wantEvents events have been yielded (or the test deadline expires).
func runLiveVisualScenario(
	t *testing.T,
	saveLiveBlob bool,
	withArtifactSvc bool,
	blobs []*genai.Blob,
	serverFrames []string,
	wantEvents int,
) ([]*session.Event, []*artifact.SaveRequest, *liveSessionImpl) {
	t.Helper()

	client, _ := startFakeLiveServer(t, func(_ int, conn *websocket.Conn) {
		for range blobs {
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
		}
		for _, frame := range serverFrames {
			if err := conn.WriteMessage(websocket.TextMessage, []byte(frame)); err != nil {
				return
			}
		}
		blockUntilClientCloses(conn)
	})

	var (
		recSvc *recordingLiveArtifactService
		arts   agent.Artifacts
	)
	if withArtifactSvc {
		recSvc = &recordingLiveArtifactService{Service: artifact.InMemoryService()}
		arts = &artifactinternal.Artifacts{
			Service:   recSvc,
			AppName:   "test_app",
			UserID:    "test_user",
			SessionID: "test_sess",
		}
	}

	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	ic := newLiveVisualInvocationContext(t, ctx, arts, saveLiveBlob)

	flow := &Flow{
		Model:             &fakeLiveModel{client: client},
		RequestProcessors: []func(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error]{liveConfigProcessor},
	}
	liveSess, stream, err := flow.RunLive(ic)
	if err != nil {
		t.Fatalf("Flow.RunLive failed: %v", err)
	}
	defer func() { _ = liveSess.Close() }()

	for _, b := range blobs {
		if err := liveSess.Send(agent.LiveRequest{RealtimeInput: b}); err != nil {
			t.Fatalf("liveSess.Send failed: %v", err)
		}
	}

	var events []*session.Event
	for ev, err := range stream {
		if err != nil {
			t.Fatalf("unexpected live stream error: %v", err)
		}
		events = append(events, ev)
		if len(events) >= wantEvents {
			_ = liveSess.Close()
			break
		}
	}

	var reqs []*artifact.SaveRequest
	if recSvc != nil {
		reqs = recSvc.requests()
	}
	return events, reqs, liveSess.(*liveSessionImpl)
}

func fileDataEvents(events []*session.Event) []*session.Event {
	var out []*session.Event
	for _, ev := range events {
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p != nil && p.FileData != nil {
				out = append(out, ev)
				break
			}
		}
	}
	return out
}

func TestFlowRunLive_VisualFramesArchivedOnTurnComplete(t *testing.T) {
	events, reqs, _ := runLiveVisualScenario(
		t,
		true,
		true,
		[]*genai.Blob{
			{Data: []byte("frame_1"), MIMEType: "image/jpeg"},
			{Data: []byte{}, MIMEType: "image/jpeg"},
			{Data: []byte("frame_2"), MIMEType: "image/png"},
			{Data: []byte("video_skip"), MIMEType: "video/mp4"},
		},
		[]string{`{"serverContent":{"turnComplete":true}}`},
		2, // flushed visual zip event + turnComplete
	)

	fdEvents := fileDataEvents(events)
	if len(fdEvents) != 1 {
		t.Fatalf("len(fileDataEvents) = %d, want 1", len(fdEvents))
	}
	ev := fdEvents[0]
	if ev.Author != "user" || ev.Content.Role != "user" {
		t.Errorf("visual event author/role = %q/%q, want user/user", ev.Author, ev.Content.Role)
	}
	fd := ev.Content.Parts[0].FileData
	if fd.MIMEType != "application/zip" {
		t.Errorf("FileData.MIMEType = %q, want application/zip", fd.MIMEType)
	}

	if len(reqs) != 1 {
		t.Fatalf("len(saveReqs) = %d, want 1", len(reqs))
	}
	saveReq := reqs[0]
	if !strings.HasPrefix(saveReq.FileName, "adk_live_visual_storage_input_visual_") || !strings.HasSuffix(saveReq.FileName, ".zip") {
		t.Errorf("saved FileName = %q, want adk_live_visual_storage_input_visual_*.zip", saveReq.FileName)
	}
	wantURI := fmt.Sprintf("artifact://test_app/test_user/test_sess/_adk_live/%s#0", saveReq.FileName)
	if fd.FileURI != wantURI {
		t.Errorf("FileURI = %q, want %q", fd.FileURI, wantURI)
	}

	manifest, members := decodeVisualArchive(t, saveReq.Part.InlineData.Data)
	if manifest.FrameCount != 2 {
		t.Fatalf("manifest.FrameCount = %d, want 2", manifest.FrameCount)
	}
	if !bytes.Equal(members["frames/frame_0000.jpeg"], []byte("frame_1")) || !bytes.Equal(members["frames/frame_0001.png"], []byte("frame_2")) {
		t.Errorf("archived frames = (%q, %q), want (frame_1, frame_2)", members["frames/frame_0000.jpeg"], members["frames/frame_0001.png"])
	}
	if saveReq.CustomMetadata["frameCount"] != 2 || saveReq.CustomMetadata["type"] != "video_frame_sequence" {
		t.Errorf("SaveRequest.CustomMetadata = %v, want frameCount=2 and type=video_frame_sequence", saveReq.CustomMetadata)
	}
}

func TestFlowRunLive_VisualFlushTimingAndModelImageIgnored(t *testing.T) {
	modelAudioB64 := base64.StdEncoding.EncodeToString([]byte("model_audio"))
	modelAudioFrame := fmt.Sprintf(`{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"audio/pcm","data":%q}}],"role":"model"}}}`, modelAudioB64)
	modelImageB64 := base64.StdEncoding.EncodeToString([]byte("model_image"))
	modelImageFrame := fmt.Sprintf(`{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"image/png","data":%q}}],"role":"model"}}}`, modelImageB64)

	t.Run("interrupted_keeps_visual_frames_until_turn_complete", func(t *testing.T) {
		events, reqs, _ := runLiveVisualScenario(
			t,
			true,
			true,
			[]*genai.Blob{
				{Data: []byte("frame_1"), MIMEType: "image/jpeg"},
				{Data: []byte("frame_2"), MIMEType: "image/jpeg"},
			},
			[]string{
				`{"serverContent":{"interrupted":true}}`,
				modelAudioFrame,
				`{"serverContent":{"turnComplete":true}}`,
			},
			5, // interrupted, modelAudio, flushed model audio, flushed visual zip, turnComplete
		)

		fdEvents := fileDataEvents(events)
		if len(fdEvents) != 2 {
			t.Fatalf("len(fileDataEvents) = %d, want 2", len(fdEvents))
		}
		gotMIMEs := []string{
			fdEvents[0].Content.Parts[0].FileData.MIMEType,
			fdEvents[1].Content.Parts[0].FileData.MIMEType,
		}
		if diff := cmp.Diff([]string{"audio/pcm", "application/zip"}, gotMIMEs); diff != "" {
			t.Errorf("fileData MIME order mismatch (-want +got):\n%s", diff)
		}
		if len(reqs) != 2 {
			t.Fatalf("len(saveReqs) = %d, want 2", len(reqs))
		}
		manifest, _ := decodeVisualArchive(t, reqs[1].Part.InlineData.Data)
		if manifest.FrameCount != 2 {
			t.Fatalf("manifest.FrameCount = %d, want 2", manifest.FrameCount)
		}
	})

	t.Run("user_audio_model_audio_then_visual_archive", func(t *testing.T) {
		events, _, _ := runLiveVisualScenario(
			t,
			true,
			true,
			[]*genai.Blob{
				{Data: []byte("user_frame"), MIMEType: "image/jpeg"},
				{Data: []byte("user_audio"), MIMEType: "audio/pcm"},
			},
			[]string{
				modelAudioFrame,
				`{"serverContent":{"turnComplete":true}}`,
			},
			5, // modelAudio, user audio, model audio, user visual zip, turnComplete
		)

		fdEvents := fileDataEvents(events)
		if len(fdEvents) != 3 {
			t.Fatalf("len(fileDataEvents) = %d, want 3", len(fdEvents))
		}
		type summary struct {
			Author, Role, MIME string
		}
		var got []summary
		for _, ev := range fdEvents {
			got = append(got, summary{
				Author: ev.Author,
				Role:   ev.Content.Role,
				MIME:   ev.Content.Parts[0].FileData.MIMEType,
			})
		}
		want := []summary{
			{Author: "user", Role: "user", MIME: "audio/pcm"},
			{Author: "test_agent", Role: "model", MIME: "audio/pcm"},
			{Author: "user", Role: "user", MIME: "application/zip"},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("fileData events mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("model_image_inline_data_not_archived", func(t *testing.T) {
		events, reqs, _ := runLiveVisualScenario(
			t,
			true,
			true,
			nil,
			[]string{
				modelImageFrame,
				`{"serverContent":{"turnComplete":true}}`,
				serverContentPong,
			},
			3, // modelImage, turnComplete, pong (no visual archive emitted after turnComplete)
		)

		if len(fileDataEvents(events)) != 0 {
			t.Errorf("got %d fileData events, want 0 for model image inline data", len(fileDataEvents(events)))
		}
		if len(reqs) != 0 {
			t.Errorf("got %d artifact saves, want 0 for model image inline data", len(reqs))
		}
	})
}

func TestFlowRunLive_VisualFramesDisabledAndMissingArtifactService(t *testing.T) {
	t.Run("save_live_blob_false_skips_caching_and_archiving", func(t *testing.T) {
		events, reqs, liveSess := runLiveVisualScenario(
			t,
			false,
			true,
			[]*genai.Blob{
				{Data: []byte("frame_1"), MIMEType: "image/jpeg"},
			},
			[]string{
				`{"serverContent":{"turnComplete":true}}`,
				serverContentPong,
			},
			2, // turnComplete + pong proves no visual archive was emitted after turnComplete
		)
		if len(fileDataEvents(events)) != 0 {
			t.Errorf("got %d fileData events, want 0 when SaveLiveBlob=false", len(fileDataEvents(events)))
		}
		if len(reqs) != 0 {
			t.Errorf("got %d artifact saves, want 0 when SaveLiveBlob=false", len(reqs))
		}
		liveSess.audioMgr.mu.Lock()
		cached := len(liveSess.audioMgr.visualInput)
		liveSess.audioMgr.mu.Unlock()
		if cached != 0 {
			t.Errorf("visualInput len = %d, want 0 when SaveLiveBlob=false", cached)
		}
	})

	t.Run("missing_artifact_service_skips_visual_archive_without_error", func(t *testing.T) {
		events, _, liveSess := runLiveVisualScenario(
			t,
			true,
			false,
			[]*genai.Blob{
				{Data: []byte("frame_1"), MIMEType: "image/jpeg"},
			},
			[]string{
				`{"serverContent":{"turnComplete":true}}`,
				serverContentPong,
			},
			2, // turnComplete + pong proves the turnComplete flush ran cleanly before pong
		)
		if len(fileDataEvents(events)) != 0 {
			t.Errorf("got %d fileData events, want 0 when artifact service is nil", len(fileDataEvents(events)))
		}
		liveSess.audioMgr.mu.Lock()
		cached := len(liveSess.audioMgr.visualInput)
		liveSess.audioMgr.mu.Unlock()
		if cached != 0 {
			t.Errorf("visualInput len = %d, want 0 after detached flush with nil artifact service", cached)
		}
	})
}
