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
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	artifactinternal "google.golang.org/adk/v2/internal/artifact"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

type audioMockArtifacts struct {
	savedName string
	savedPart *genai.Part
}

func (m *audioMockArtifacts) Save(ctx context.Context, name string, data *genai.Part) (*artifact.SaveResponse, error) {
	m.savedName = name
	m.savedPart = data
	return &artifact.SaveResponse{Version: 1}, nil
}

func (m *audioMockArtifacts) List(context.Context) (*artifact.ListResponse, error) { return nil, nil }

func (m *audioMockArtifacts) Load(ctx context.Context, name string) (*artifact.LoadResponse, error) {
	return nil, nil
}

func (m *audioMockArtifacts) LoadVersion(ctx context.Context, name string, version *int64) (*artifact.LoadResponse, error) {
	return nil, nil
}

type audioMockSession struct {
	session.Session
	id      string
	appName string
	userID  string
}

func (m *audioMockSession) ID() string      { return m.id }
func (m *audioMockSession) AppName() string { return m.appName }
func (m *audioMockSession) UserID() string  { return m.userID }

type audioMockInvocationContext struct {
	agent.InvocationContext
	artifacts    agent.Artifacts
	session      session.Session
	invocationID string
	agentObj     agent.Agent
	branch       string
}

func (m *audioMockInvocationContext) Artifacts() agent.Artifacts { return m.artifacts }
func (m *audioMockInvocationContext) Session() session.Session   { return m.session }
func (m *audioMockInvocationContext) InvocationID() string       { return m.invocationID }
func (m *audioMockInvocationContext) Agent() agent.Agent         { return m.agentObj }
func (m *audioMockInvocationContext) Branch() string             { return m.branch }

func (m *audioMockInvocationContext) Deadline() (time.Time, bool) { return time.Time{}, false }
func (m *audioMockInvocationContext) Done() <-chan struct{}       { return nil }
func (m *audioMockInvocationContext) Err() error                  { return nil }
func (m *audioMockInvocationContext) Value(any) any               { return nil }

type audioMockAgent struct {
	agent.Agent
	name string
}

func (m *audioMockAgent) Name() string { return m.name }

func TestAudioCacheManager(t *testing.T) {
	type chunk struct {
		data []byte
		mime string
	}
	tests := []struct {
		name                string
		inputs              []chunk
		outputs             []chunk
		flushUser           bool
		flushModel          bool
		expectedEventsCount int
		verify              func(t *testing.T, events []*session.Event, mockArt *audioMockArtifacts)
	}{
		{
			name: "FlushBoth_PCM",
			inputs: []chunk{
				{[]byte("input1"), "audio/pcm"},
				{[]byte("input2"), "audio/pcm"},
			},
			outputs: []chunk{
				{[]byte("output1"), "audio/pcm"},
				{[]byte("output2"), "audio/pcm"},
			},
			flushUser:           true,
			flushModel:          true,
			expectedEventsCount: 2,
			verify: func(t *testing.T, events []*session.Event, mockArt *audioMockArtifacts) {
				// Verify input event
				ev1 := events[0]
				if ev1.Author != "user" || ev1.Content.Role != "user" {
					t.Errorf("ev1 author/role mismatch: author=%q, role=%q", ev1.Author, ev1.Content.Role)
				}
				if ev1.Content.Parts[0].FileData.MIMEType != "audio/pcm" {
					t.Errorf("ev1 mimeType mismatch: got %s", ev1.Content.Parts[0].FileData.MIMEType)
				}

				// Verify output event
				ev2 := events[1]
				if ev2.Author != "agent1" || ev2.Content.Role != "model" {
					t.Errorf("ev2 author/role mismatch: author=%q, role=%q", ev2.Author, ev2.Content.Role)
				}
				if ev2.Content.Parts[0].FileData.MIMEType != "audio/pcm" {
					t.Errorf("ev2 mimeType mismatch: got %s", ev2.Content.Parts[0].FileData.MIMEType)
				}
			},
		},
		{
			name: "FlushSelective_InputOnly",
			inputs: []chunk{
				{[]byte("input1"), "audio/pcm"},
			},
			outputs: []chunk{
				{[]byte("output1"), "audio/pcm"},
			},
			flushUser:           true,
			flushModel:          false,
			expectedEventsCount: 1,
			verify: func(t *testing.T, events []*session.Event, mockArt *audioMockArtifacts) {
				if events[0].Author != "user" {
					t.Errorf("Expected author user, got %s", events[0].Author)
				}
			},
		},
		{
			name: "FlushSelective_OutputOnly",
			inputs: []chunk{
				{[]byte("input1"), "audio/pcm"},
			},
			outputs: []chunk{
				{[]byte("output1"), "audio/pcm"},
			},
			flushUser:           false,
			flushModel:          true,
			expectedEventsCount: 1,
			verify: func(t *testing.T, events []*session.Event, mockArt *audioMockArtifacts) {
				if events[0].Author != "agent1" {
					t.Errorf("Expected author agent1, got %s", events[0].Author)
				}
			},
		},
		{
			name:                "FlushEmpty",
			flushUser:           true,
			flushModel:          true,
			expectedEventsCount: 0,
		},
		{
			name: "VerifyCombinedData",
			inputs: []chunk{
				{[]byte("chunk1"), "audio/pcm"},
				{[]byte("chunk2"), "audio/pcm"},
			},
			flushUser:           true,
			flushModel:          false,
			expectedEventsCount: 1,
			verify: func(t *testing.T, events []*session.Event, mockArt *audioMockArtifacts) {
				if mockArt.savedPart == nil {
					t.Fatal("Expected savedPart, got nil")
				}
				expectedData := []byte("chunk1chunk2")
				if !bytes.Equal(mockArt.savedPart.InlineData.Data, expectedData) {
					t.Errorf("Expected combined data %s, got %s", expectedData, mockArt.savedPart.InlineData.Data)
				}
			},
		},
		{
			name: "MimeTypeFallback",
			inputs: []chunk{
				{[]byte("input1"), ""},
			},
			flushUser:           true,
			flushModel:          false,
			expectedEventsCount: 1,
			verify: func(t *testing.T, events []*session.Event, mockArt *audioMockArtifacts) {
				if mockArt.savedPart.InlineData.MIMEType != "audio/pcm" {
					t.Errorf("Expected fallback MIMEType audio/pcm, got %s", mockArt.savedPart.InlineData.MIMEType)
				}
			},
		},
		{
			name: "DifferentMimeTypes",
			inputs: []chunk{
				{[]byte("input1"), "audio/pcm"},
			},
			outputs: []chunk{
				{[]byte("output1"), "audio/mp3"},
			},
			flushUser:           true,
			flushModel:          true,
			expectedEventsCount: 2,
			verify: func(t *testing.T, events []*session.Event, mockArt *audioMockArtifacts) {
				if events[0].Content.Parts[0].FileData.MIMEType != "audio/pcm" {
					t.Errorf("Expected input MIMEType audio/pcm, got %s", events[0].Content.Parts[0].FileData.MIMEType)
				}
				if events[1].Content.Parts[0].FileData.MIMEType != "audio/mp3" {
					t.Errorf("Expected output MIMEType audio/mp3, got %s", events[1].Content.Parts[0].FileData.MIMEType)
				}
			},
		},
		{
			name: "FiltersNonAudio",
			inputs: []chunk{
				{[]byte("input1"), "video/mp4"},
				{[]byte("input2"), "image/png"},
				{[]byte("audio_input"), "audio/pcm"},
			},
			outputs: []chunk{
				{[]byte("output1"), "video/h264"},
			},
			flushUser:           true,
			flushModel:          true,
			expectedEventsCount: 1,
			verify: func(t *testing.T, events []*session.Event, mockArt *audioMockArtifacts) {
				ev := events[0]
				if ev.Author != "user" {
					t.Errorf("Expected author user, got %s", ev.Author)
				}
				if mockArt.savedPart == nil {
					t.Fatal("Expected savedPart, got nil")
				}
				if !bytes.Equal(mockArt.savedPart.InlineData.Data, []byte("audio_input")) {
					t.Errorf("Expected only 'audio_input' to be saved, got %s", mockArt.savedPart.InlineData.Data)
				}
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mgr := NewAudioCacheManager()

			for _, in := range tt.inputs {
				mgr.CacheInput(t.Context(), in.data, in.mime)
			}
			for _, out := range tt.outputs {
				mgr.CacheOutput(t.Context(), out.data, out.mime)
			}

			mockArt := &audioMockArtifacts{}
			mockSess := &audioMockSession{id: "sess1", appName: "app1", userID: "user1"}
			mockAg := &audioMockAgent{name: "agent1"}
			mockCtx := &audioMockInvocationContext{
				artifacts:    mockArt,
				session:      mockSess,
				invocationID: "inv1",
				agentObj:     mockAg,
			}

			events, err := mgr.FlushCaches(mockCtx, tt.flushUser, tt.flushModel)
			if err != nil {
				t.Fatalf("FlushCaches failed: %v", err)
			}

			if len(events) != tt.expectedEventsCount {
				t.Fatalf("Expected %d events, got %d", tt.expectedEventsCount, len(events))
			}

			if tt.verify != nil {
				tt.verify(t, events, mockArt)
			}
		})
	}
}

type missingServiceStandInArtifacts struct {
	agent.Artifacts
}

func (missingServiceStandInArtifacts) ArtifactServiceErr() error {
	return errors.New("artifact service is not initialized")
}

type failingAudioArtifacts struct {
	audioMockArtifacts
	saveErr   error
	saveCalls int
}

func (m *failingAudioArtifacts) Save(ctx context.Context, name string, data *genai.Part) (*artifact.SaveResponse, error) {
	m.saveCalls++
	if m.saveErr != nil {
		return nil, m.saveErr
	}
	return m.audioMockArtifacts.Save(ctx, name, data)
}

func TestAudioCacheManager_MimeSubtypeExtensions(t *testing.T) {
	fixedTime := time.UnixMilli(1700000000000)

	extTests := []struct {
		name         string
		isOutput     bool
		mimeType     string
		wantFileName string
		wantMIMEType string
	}{
		{
			name:         "audio/wav subtype",
			mimeType:     "audio/wav",
			wantFileName: "adk_live_audio_storage_input_audio_1700000000000.wav",
			wantMIMEType: "audio/wav",
		},
		{
			name:         "audio/ogg strips codec parameter",
			mimeType:     "audio/ogg;codecs=opus",
			wantFileName: "adk_live_audio_storage_input_audio_1700000000000.ogg",
			wantMIMEType: "audio/ogg;codecs=opus",
		},
		{
			name:         "audio/L16 output strips multiple parameters",
			isOutput:     true,
			mimeType:     "audio/L16;rate=16000;channels=1",
			wantFileName: "adk_live_audio_storage_output_audio_1700000000000.L16",
			wantMIMEType: "audio/L16;rate=16000;channels=1",
		},
		{
			name:         "empty subtype before parameter falls back to pcm",
			mimeType:     "audio/;rate=16000",
			wantFileName: "adk_live_audio_storage_input_audio_1700000000000.pcm",
			wantMIMEType: "audio/;rate=16000",
		},
		{
			name:         "whitespace-only subtype before parameter falls back to pcm",
			mimeType:     "audio/ ;rate=16000",
			wantFileName: "adk_live_audio_storage_input_audio_1700000000000.pcm",
			wantMIMEType: "audio/ ;rate=16000",
		},
		{
			name:         "subtype with trailing space before parameter trims space",
			mimeType:     "audio/wav ;rate=16000",
			wantFileName: "adk_live_audio_storage_input_audio_1700000000000.wav",
			wantMIMEType: "audio/wav ;rate=16000",
		},
		{
			name:         "empty mimeType falls back to audio/pcm and pcm extension",
			mimeType:     "",
			wantFileName: "adk_live_audio_storage_input_audio_1700000000000.pcm",
			wantMIMEType: "audio/pcm",
		},
		{
			name:         "slash in subtype keeps final segment",
			mimeType:     "audio/L16/16000;rate=16000",
			wantFileName: "adk_live_audio_storage_input_audio_1700000000000.16000",
			wantMIMEType: "audio/L16/16000;rate=16000",
		},
		{
			name:         "trailing slash in subtype falls back to pcm",
			mimeType:     "audio/x-foo/",
			wantFileName: "adk_live_audio_storage_input_audio_1700000000000.pcm",
			wantMIMEType: "audio/x-foo/",
		},
		{
			name:         "backslash in subtype falls back to pcm",
			mimeType:     `audio/x\bar`,
			wantFileName: "adk_live_audio_storage_input_audio_1700000000000.pcm",
			wantMIMEType: `audio/x\bar`,
		},
		{
			name:         "dotdot final segment falls back to pcm",
			mimeType:     "audio/x-wav/..",
			wantFileName: "adk_live_audio_storage_input_audio_1700000000000.pcm",
			wantMIMEType: "audio/x-wav/..",
		},
	}

	for _, tc := range extTests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return fixedTime })
			mgr := NewAudioCacheManager()
			if tc.isOutput {
				mgr.CacheOutput(ctx, []byte("payload"), tc.mimeType)
			} else {
				mgr.CacheInput(ctx, []byte("payload"), tc.mimeType)
			}

			realSvc := artifact.InMemoryService()
			realArt := &artifactinternal.Artifacts{
				Service:   realSvc,
				AppName:   "app1",
				UserID:    "user1",
				SessionID: "sess1",
			}
			realCtx := &audioMockInvocationContext{
				artifacts:    realArt,
				session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
				invocationID: "inv1",
				agentObj:     &audioMockAgent{name: "agent1"},
			}
			if _, err := mgr.FlushCaches(realCtx, !tc.isOutput, tc.isOutput); err != nil {
				t.Fatalf("FlushCaches() with InMemoryService failed: %v", err)
			}

			if tc.isOutput {
				mgr.CacheOutput(ctx, []byte("payload"), tc.mimeType)
			} else {
				mgr.CacheInput(ctx, []byte("payload"), tc.mimeType)
			}

			mockArt := &audioMockArtifacts{}
			mockCtx := &audioMockInvocationContext{
				artifacts:    mockArt,
				session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
				invocationID: "inv1",
				agentObj:     &audioMockAgent{name: "agent1"},
			}

			events, err := mgr.FlushCaches(mockCtx, !tc.isOutput, tc.isOutput)
			if err != nil {
				t.Fatalf("FlushCaches() unexpected error: %v", err)
			}
			if len(events) != 1 {
				t.Fatalf("len(events) = %d, want 1", len(events))
			}
			if mockArt.savedName != tc.wantFileName {
				t.Errorf("savedName = %q, want %q", mockArt.savedName, tc.wantFileName)
			}
			if mockArt.savedPart == nil || mockArt.savedPart.InlineData == nil {
				t.Fatalf("savedPart = %v, want InlineData", mockArt.savedPart)
			}
			if mockArt.savedPart.InlineData.MIMEType != tc.wantMIMEType {
				t.Errorf("savedPart InlineData.MIMEType = %q, want %q", mockArt.savedPart.InlineData.MIMEType, tc.wantMIMEType)
			}
			gotFileData := events[0].Content.Parts[0].FileData
			if gotFileData == nil {
				t.Fatalf("event FileData = nil, want non-nil")
			}
			if gotFileData.MIMEType != tc.wantMIMEType {
				t.Errorf("FileData.MIMEType = %q, want %q", gotFileData.MIMEType, tc.wantMIMEType)
			}
		})
	}

	t.Run("missing_artifacts_or_session_detaches_caches_without_panic", func(t *testing.T) {
		mockSess := &audioMockSession{id: "sess1", appName: "app1", userID: "user1"}
		mockAg := &audioMockAgent{name: "agent1"}
		noSvcCtx := agent.NewContext(icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:   mockAg,
			Session: mockSess,
		}))

		cases := []struct {
			name string
			ctx  agent.InvocationContext
		}{
			{
				name: "nil_artifacts_and_nil_session",
				ctx: &audioMockInvocationContext{
					artifacts:    nil,
					session:      nil,
					invocationID: "inv1",
					agentObj:     mockAg,
				},
			},
			{
				name: "no_service_artifacts_stand_in",
				ctx: &audioMockInvocationContext{
					artifacts:    noSvcCtx.Artifacts(),
					session:      mockSess,
					invocationID: "inv1",
					agentObj:     mockAg,
				},
			},
			{
				name: "artifact_service_err_stand_in",
				ctx: &audioMockInvocationContext{
					artifacts:    missingServiceStandInArtifacts{},
					session:      mockSess,
					invocationID: "inv1",
					agentObj:     mockAg,
				},
			},
			{
				name: "valid_artifacts_with_nil_session",
				ctx: &audioMockInvocationContext{
					artifacts:    &audioMockArtifacts{},
					session:      nil,
					invocationID: "inv1",
					agentObj:     mockAg,
				},
			},
		}

		for _, sc := range cases {
			t.Run(sc.name, func(t *testing.T) {
				mgr := NewAudioCacheManager()
				mgr.CacheInput(t.Context(), []byte("in-bytes"), "audio/pcm")
				mgr.CacheOutput(t.Context(), []byte("out-bytes"), "audio/pcm")

				events, err := mgr.FlushCaches(sc.ctx, true, true)
				if err != nil {
					t.Fatalf("FlushCaches() error = %v, want nil", err)
				}
				if len(events) != 0 {
					t.Fatalf("len(events) = %d, want 0", len(events))
				}

				validArt := &failingAudioArtifacts{}
				validCtx := &audioMockInvocationContext{
					artifacts:    validArt,
					session:      mockSess,
					invocationID: "inv1",
					agentObj:     mockAg,
				}
				followUp, err := mgr.FlushCaches(validCtx, true, true)
				if err != nil {
					t.Fatalf("follow-up FlushCaches() error = %v, want nil", err)
				}
				if len(followUp) != 0 {
					t.Errorf("follow-up len(events) = %d, want 0 (caches must be cleared on skipped flush)", len(followUp))
				}
				if validArt.saveCalls != 0 {
					t.Errorf("follow-up Save calls = %d, want 0", validArt.saveCalls)
				}
			})
		}
	})

	t.Run("save_error_still_detaches_flushed_cache", func(t *testing.T) {
		mgr := NewAudioCacheManager()
		mgr.CacheInput(t.Context(), []byte("in-bytes"), "audio/pcm")

		failArt := &failingAudioArtifacts{saveErr: errors.New("storage unavailable")}
		mockCtx := &audioMockInvocationContext{
			artifacts:    failArt,
			session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
			invocationID: "inv1",
			agentObj:     &audioMockAgent{name: "agent1"},
		}

		if _, err := mgr.FlushCaches(mockCtx, true, false); err == nil {
			t.Fatal("FlushCaches() error = nil, want non-nil save error")
		}

		failArt.saveErr = nil
		followUp, err := mgr.FlushCaches(mockCtx, true, false)
		if err != nil {
			t.Fatalf("follow-up FlushCaches() error = %v, want nil", err)
		}
		if len(followUp) != 0 {
			t.Errorf("follow-up len(events) = %d, want 0 (failed flush must detach inputCache)", len(followUp))
		}
	})
}

type savedAudioArtifact struct {
	name     string
	data     []byte
	mimeType string
}

type scriptedAudioArtifacts struct {
	audioMockArtifacts
	saveFn    func(ctx context.Context, name string, data *genai.Part) (*artifact.SaveResponse, error)
	saveCalls int
	saved     []savedAudioArtifact
}

func (m *scriptedAudioArtifacts) Save(ctx context.Context, name string, data *genai.Part) (*artifact.SaveResponse, error) {
	m.saveCalls++
	var (
		resp *artifact.SaveResponse
		err  error
	)
	if m.saveFn != nil {
		resp, err = m.saveFn(ctx, name, data)
	} else {
		resp = &artifact.SaveResponse{Version: 1}
	}
	if err != nil {
		return nil, err
	}
	var payload []byte
	var mimeType string
	if data != nil && data.InlineData != nil {
		payload = append([]byte(nil), data.InlineData.Data...)
		mimeType = data.InlineData.MIMEType
	}
	m.saved = append(m.saved, savedAudioArtifact{
		name:     name,
		data:     payload,
		mimeType: mimeType,
	})
	return resp, nil
}

func TestAudioCacheManager_FlushCachesIndependentCaches(t *testing.T) {
	errInputFail := errors.New("input save failed")
	errOutputFail := errors.New("output save failed")

	t.Run("input_save_error_still_flushes_output", func(t *testing.T) {
		mgr := NewAudioCacheManager()
		mgr.CacheInput(t.Context(), []byte("user-turn-1"), "audio/pcm")
		mgr.CacheOutput(t.Context(), []byte("model-turn-1"), "audio/pcm")

		art := &scriptedAudioArtifacts{
			saveFn: func(_ context.Context, name string, _ *genai.Part) (*artifact.SaveResponse, error) {
				if strings.Contains(name, "input_audio") {
					return nil, errInputFail
				}
				return &artifact.SaveResponse{Version: 1}, nil
			},
		}
		mockCtx := &audioMockInvocationContext{
			artifacts:    art,
			session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
			invocationID: "inv1",
			agentObj:     &audioMockAgent{name: "agent1"},
		}

		events, err := mgr.FlushCaches(mockCtx, true, true)
		if !errors.Is(err, errInputFail) {
			t.Fatalf("FlushCaches() error = %v, want %v", err, errInputFail)
		}
		if len(events) != 1 {
			t.Fatalf("len(events) = %d, want 1", len(events))
		}
		if events[0].Author != "agent1" {
			t.Errorf("events[0].Author = %q, want %q", events[0].Author, "agent1")
		}
		if events[0].Content == nil || events[0].Content.Role != "model" {
			t.Fatalf("events[0].Content = %+v, want role model", events[0].Content)
		}
		if len(events[0].Content.Parts) != 1 || events[0].Content.Parts[0].FileData == nil || events[0].Content.Parts[0].FileData.MIMEType != "audio/pcm" {
			t.Errorf("events[0].Content.Parts = %+v, want FileData with audio/pcm", events[0].Content.Parts)
		}
		if art.saveCalls != 2 {
			t.Errorf("saveCalls = %d, want 2", art.saveCalls)
		}
		if len(art.saved) != 1 || !bytes.Equal(art.saved[0].data, []byte("model-turn-1")) {
			t.Errorf("saved = %+v, want 1 artifact with payload model-turn-1", art.saved)
		}

		art.saveFn = nil
		art.saveCalls = 0
		followUp, err := mgr.FlushCaches(mockCtx, true, true)
		if err != nil {
			t.Fatalf("follow-up FlushCaches() error = %v, want nil", err)
		}
		if len(followUp) != 0 || art.saveCalls != 0 {
			t.Errorf("follow-up len(events) = %d, saveCalls = %d, want 0 and 0", len(followUp), art.saveCalls)
		}
	})

	t.Run("output_save_error_still_returns_input_event", func(t *testing.T) {
		mgr := NewAudioCacheManager()
		mgr.CacheInput(t.Context(), []byte("user-turn-1"), "audio/pcm")
		mgr.CacheOutput(t.Context(), []byte("model-turn-1"), "audio/pcm")

		art := &scriptedAudioArtifacts{
			saveFn: func(_ context.Context, name string, _ *genai.Part) (*artifact.SaveResponse, error) {
				if strings.Contains(name, "output_audio") {
					return nil, errOutputFail
				}
				return &artifact.SaveResponse{Version: 1}, nil
			},
		}
		mockCtx := &audioMockInvocationContext{
			artifacts:    art,
			session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
			invocationID: "inv1",
			agentObj:     &audioMockAgent{name: "agent1"},
		}

		events, err := mgr.FlushCaches(mockCtx, true, true)
		if !errors.Is(err, errOutputFail) {
			t.Fatalf("FlushCaches() error = %v, want %v", err, errOutputFail)
		}
		if len(events) != 1 {
			t.Fatalf("len(events) = %d, want 1", len(events))
		}
		if events[0].Author != "user" {
			t.Errorf("events[0].Author = %q, want %q", events[0].Author, "user")
		}
		if events[0].Content == nil || events[0].Content.Role != "user" {
			t.Fatalf("events[0].Content = %+v, want role user", events[0].Content)
		}
		if len(events[0].Content.Parts) != 1 || events[0].Content.Parts[0].FileData == nil || events[0].Content.Parts[0].FileData.MIMEType != "audio/pcm" {
			t.Errorf("events[0].Content.Parts = %+v, want FileData with audio/pcm", events[0].Content.Parts)
		}
		if art.saveCalls != 2 {
			t.Errorf("saveCalls = %d, want 2", art.saveCalls)
		}
		if len(art.saved) != 1 || !bytes.Equal(art.saved[0].data, []byte("user-turn-1")) {
			t.Errorf("saved = %+v, want 1 artifact with payload user-turn-1", art.saved)
		}

		art.saveFn = nil
		art.saveCalls = 0
		followUp, err := mgr.FlushCaches(mockCtx, true, true)
		if err != nil {
			t.Fatalf("follow-up FlushCaches() error = %v, want nil", err)
		}
		if len(followUp) != 0 || art.saveCalls != 0 {
			t.Errorf("follow-up len(events) = %d, saveCalls = %d, want 0 and 0", len(followUp), art.saveCalls)
		}
	})

	t.Run("both_caches_fail_joins_both_errors_and_detaches_both", func(t *testing.T) {
		mgr := NewAudioCacheManager()
		mgr.CacheInput(t.Context(), []byte("user-turn-1"), "audio/pcm")
		mgr.CacheOutput(t.Context(), []byte("model-turn-1"), "audio/pcm")

		art := &scriptedAudioArtifacts{
			saveFn: func(_ context.Context, name string, _ *genai.Part) (*artifact.SaveResponse, error) {
				if strings.Contains(name, "input_audio") {
					return nil, errInputFail
				}
				return nil, errOutputFail
			},
		}
		mockCtx := &audioMockInvocationContext{
			artifacts:    art,
			session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
			invocationID: "inv1",
			agentObj:     &audioMockAgent{name: "agent1"},
		}

		events, err := mgr.FlushCaches(mockCtx, true, true)
		if len(events) != 0 {
			t.Fatalf("len(events) = %d, want 0", len(events))
		}
		if !errors.Is(err, errInputFail) || !errors.Is(err, errOutputFail) {
			t.Fatalf("FlushCaches() error = %v, want both %v and %v", err, errInputFail, errOutputFail)
		}
		if art.saveCalls != 2 {
			t.Errorf("saveCalls = %d, want 2", art.saveCalls)
		}

		art.saveFn = nil
		art.saveCalls = 0
		followUp, err := mgr.FlushCaches(mockCtx, true, true)
		if err != nil {
			t.Fatalf("follow-up FlushCaches() error = %v, want nil", err)
		}
		if len(followUp) != 0 || art.saveCalls != 0 {
			t.Errorf("follow-up len(events) = %d, saveCalls = %d, want 0 and 0", len(followUp), art.saveCalls)
		}
	})

	t.Run("context_canceled_during_first_save_skips_second_save", func(t *testing.T) {
		mgr := NewAudioCacheManager()
		mgr.CacheInput(t.Context(), []byte("user-turn-1"), "audio/pcm")
		mgr.CacheOutput(t.Context(), []byte("model-turn-1"), "audio/pcm")

		baseCtx, cancel := context.WithCancel(t.Context())
		defer cancel()

		art := &scriptedAudioArtifacts{
			saveFn: func(ctx context.Context, _ string, _ *genai.Part) (*artifact.SaveResponse, error) {
				cancel()
				return nil, ctx.Err()
			},
		}
		ic := icontext.NewInvocationContext(baseCtx, icontext.InvocationContextParams{
			Agent:        &audioMockAgent{name: "agent1"},
			Session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
			Artifacts:    art,
			InvocationID: "inv1",
		})

		events, err := mgr.FlushCaches(ic, true, true)
		if art.saveCalls != 1 {
			t.Errorf("saveCalls = %d, want 1 (second cache save must be skipped after cancellation)", art.saveCalls)
		}
		if len(events) != 0 {
			t.Errorf("len(events) = %d, want 0", len(events))
		}
		if !errors.Is(err, context.Canceled) {
			t.Errorf("FlushCaches() error = %v, want context.Canceled", err)
		}

		art.saveFn = nil
		art.saveCalls = 0
		freshCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:        &audioMockAgent{name: "agent1"},
			Session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
			Artifacts:    art,
			InvocationID: "inv2",
		})
		followUp, err := mgr.FlushCaches(freshCtx, true, true)
		if err != nil {
			t.Fatalf("follow-up FlushCaches() error = %v, want nil", err)
		}
		if len(followUp) != 0 || art.saveCalls != 0 {
			t.Errorf("follow-up len(events) = %d, saveCalls = %d, want 0 and 0", len(followUp), art.saveCalls)
		}
	})
}

func TestAudioCacheManager_AudioCachedDuringSaveGoesToNextFlush(t *testing.T) {
	transientErr := errors.New("transient save error")
	cases := []struct {
		name     string
		firstErr error
	}{
		{name: "first_save_fails", firstErr: transientErr},
		{name: "first_save_succeeds", firstErr: nil},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mgr := NewAudioCacheManager()
			mgr.CacheOutput(t.Context(), []byte("turn-1"), "audio/pcm")

			art := &scriptedAudioArtifacts{}
			art.saveFn = func(_ context.Context, _ string, _ *genai.Part) (*artifact.SaveResponse, error) {
				if art.saveCalls == 1 {
					mgr.CacheOutput(t.Context(), []byte("mid-save-turn-2"), "audio/pcm")
					if tc.firstErr != nil {
						return nil, tc.firstErr
					}
				}
				return &artifact.SaveResponse{Version: 1}, nil
			}
			mockCtx := &audioMockInvocationContext{
				artifacts:    art,
				session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
				invocationID: "inv1",
				agentObj:     &audioMockAgent{name: "agent1"},
			}

			firstEvents, err := mgr.FlushCaches(mockCtx, false, true)
			if tc.firstErr != nil {
				if !errors.Is(err, tc.firstErr) {
					t.Fatalf("first FlushCaches() error = %v, want %v", err, tc.firstErr)
				}
				if len(firstEvents) != 0 {
					t.Fatalf("first len(events) = %d, want 0", len(firstEvents))
				}
			} else {
				if err != nil {
					t.Fatalf("first FlushCaches() error = %v, want nil", err)
				}
				if len(firstEvents) != 1 {
					t.Fatalf("first len(events) = %d, want 1", len(firstEvents))
				}
				if len(art.saved) != 1 || !bytes.Equal(art.saved[0].data, []byte("turn-1")) {
					t.Fatalf("first saved = %+v, want turn-1", art.saved)
				}
			}

			secondEvents, err := mgr.FlushCaches(mockCtx, false, true)
			if err != nil {
				t.Fatalf("second FlushCaches() error = %v, want nil", err)
			}
			if len(secondEvents) != 1 {
				t.Fatalf("second len(events) = %d, want 1", len(secondEvents))
			}
			lastSaved := art.saved[len(art.saved)-1]
			if !bytes.Equal(lastSaved.data, []byte("mid-save-turn-2")) {
				t.Errorf("second saved payload = %q, want %q", lastSaved.data, "mid-save-turn-2")
			}
		})
	}
}

type metadataCapturingArtifacts struct {
	audioMockArtifacts
	saveFn                func(ctx context.Context, name string, data *genai.Part, customMetadata map[string]any) (*artifact.SaveResponse, error)
	saveCalls             int
	saveWithMetadataCalls int
	saved                 []savedMetadataArtifact
}

type savedMetadataArtifact struct {
	name           string
	data           []byte
	mimeType       string
	customMetadata map[string]any
}

func (m *metadataCapturingArtifacts) Save(ctx context.Context, name string, data *genai.Part) (*artifact.SaveResponse, error) {
	return m.saveInternal(ctx, name, data, nil, false)
}

func (m *metadataCapturingArtifacts) SaveWithMetadata(ctx context.Context, name string, data *genai.Part, customMetadata map[string]any) (*artifact.SaveResponse, error) {
	return m.saveInternal(ctx, name, data, customMetadata, true)
}

func (m *metadataCapturingArtifacts) saveInternal(ctx context.Context, name string, data *genai.Part, customMetadata map[string]any, withMeta bool) (*artifact.SaveResponse, error) {
	m.saveCalls++
	if withMeta {
		m.saveWithMetadataCalls++
	}
	var (
		resp *artifact.SaveResponse
		err  error
	)
	if m.saveFn != nil {
		resp, err = m.saveFn(ctx, name, data, customMetadata)
	} else {
		resp = &artifact.SaveResponse{Version: 1}
	}
	if err != nil {
		return nil, err
	}
	var payload []byte
	var mimeType string
	if data != nil && data.InlineData != nil {
		payload = append([]byte(nil), data.InlineData.Data...)
		mimeType = data.InlineData.MIMEType
	}
	m.saved = append(m.saved, savedMetadataArtifact{
		name:           name,
		data:           payload,
		mimeType:       mimeType,
		customMetadata: customMetadata,
	})
	return resp, nil
}

func decodeVisualArchive(t *testing.T, archiveBytes []byte) (visualFrameManifest, map[string][]byte) {
	t.Helper()
	zr, err := zip.NewReader(bytes.NewReader(archiveBytes), int64(len(archiveBytes)))
	if err != nil {
		t.Fatalf("zip.NewReader failed: %v", err)
	}
	members := make(map[string][]byte, len(zr.File))
	for _, f := range zr.File {
		if f.Method != zip.Store {
			t.Errorf("zip member %q Method = %d, want zip.Store (%d)", f.Name, f.Method, zip.Store)
		}
		if f.Flags&0x61 != 0 {
			t.Errorf("zip member %q Flags = 0x%x, want 0x61 clear", f.Name, f.Flags)
		}
		members[f.Name] = readZipMember(t, f)
	}
	metaRaw, ok := members[visualFramesMetadataFile]
	if !ok {
		t.Fatalf("archive missing %s", visualFramesMetadataFile)
	}
	var manifest visualFrameManifest
	if err := json.Unmarshal(metaRaw, &manifest); err != nil {
		t.Fatalf("unmarshal %s: %v", visualFramesMetadataFile, err)
	}
	return manifest, members
}

func TestAudioCacheManager_VisualFrameCaching(t *testing.T) {
	t.Run("skips_empty_payloads_non_image_and_uppercase_mime", func(t *testing.T) {
		mgr := NewAudioCacheManager()
		fixed := time.UnixMilli(1700000001000).UTC()
		ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return fixed })

		mgr.CacheVisualFrame(ctx, nil, "image/jpeg")
		mgr.CacheVisualFrame(ctx, []byte{}, "image/png")
		mgr.CacheVisualFrame(ctx, []byte("vid"), "video/mp4")
		mgr.CacheVisualFrame(ctx, []byte("empty-mime"), "")
		mgr.CacheVisualFrame(ctx, []byte("upper"), "IMAGE/JPEG")
		mgr.CacheVisualFrame(ctx, []byte("valid-frame"), "image/png")

		art := &metadataCapturingArtifacts{}
		mockCtx := &audioMockInvocationContext{
			artifacts:    art,
			session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
			invocationID: "inv1",
			agentObj:     &audioMockAgent{name: "agent1"},
		}
		events, err := mgr.FlushCaches(mockCtx, true, false)
		if err != nil {
			t.Fatalf("FlushCaches() error = %v", err)
		}
		if len(events) != 1 || len(art.saved) != 1 {
			t.Fatalf("got %d events and %d artifacts, want 1 and 1", len(events), len(art.saved))
		}
		manifest, members := decodeVisualArchive(t, art.saved[0].data)
		if manifest.FrameCount != 1 {
			t.Fatalf("manifest.FrameCount = %d, want 1", manifest.FrameCount)
		}
		if got := members["frames/frame_0000.png"]; !bytes.Equal(got, []byte("valid-frame")) {
			t.Errorf("frame 0 bytes = %q, want %q", got, "valid-frame")
		}
	})

	t.Run("defensive_copy_isolates_caller_mutation", func(t *testing.T) {
		mgr := NewAudioCacheManager()
		fixed := time.UnixMilli(1700000002000).UTC()
		ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return fixed })

		buf := []byte("original-frame")
		mgr.CacheVisualFrame(ctx, buf, "image/jpeg")
		copy(buf, "mutated!-frame")

		art := &metadataCapturingArtifacts{}
		mockCtx := &audioMockInvocationContext{
			artifacts:    art,
			session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
			invocationID: "inv1",
			agentObj:     &audioMockAgent{name: "agent1"},
		}
		events, err := mgr.FlushCaches(mockCtx, true, false)
		if err != nil {
			t.Fatalf("FlushCaches() error = %v", err)
		}
		if len(events) != 1 || len(art.saved) != 1 {
			t.Fatalf("got %d events and %d artifacts, want 1 and 1", len(events), len(art.saved))
		}
		_, members := decodeVisualArchive(t, art.saved[0].data)
		if got := members["frames/frame_0000.jpeg"]; !bytes.Equal(got, []byte("original-frame")) {
			t.Errorf("archived frame bytes = %q, want %q", got, "original-frame")
		}
	})

	t.Run("bounded_fifo_drops_oldest_frames_and_rejects_invalid_limit", func(t *testing.T) {
		if _, err := newAudioCacheManagerWithMaxVisualFrames(0); err == nil {
			t.Fatal("newAudioCacheManagerWithMaxVisualFrames(0) error = nil, want non-nil")
		}
		if _, err := newAudioCacheManagerWithMaxVisualFrames(-1); err == nil {
			t.Fatal("newAudioCacheManagerWithMaxVisualFrames(-1) error = nil, want non-nil")
		}

		mgr, err := newAudioCacheManagerWithMaxVisualFrames(3)
		if err != nil {
			t.Fatalf("newAudioCacheManagerWithMaxVisualFrames(3) error = %v", err)
		}
		for i := range 5 {
			ts := time.UnixMilli(1700000003000 + int64(i)*100).UTC()
			ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return ts })
			mgr.CacheVisualFrame(ctx, []byte(fmt.Sprintf("frame-%d", i)), "image/jpeg")
		}

		art := &metadataCapturingArtifacts{}
		mockCtx := &audioMockInvocationContext{
			artifacts:    art,
			session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
			invocationID: "inv1",
			agentObj:     &audioMockAgent{name: "agent1"},
		}
		events, err := mgr.FlushCaches(mockCtx, true, false)
		if err != nil {
			t.Fatalf("FlushCaches() error = %v", err)
		}
		if len(events) != 1 || len(art.saved) != 1 {
			t.Fatalf("got %d events and %d artifacts, want 1 and 1", len(events), len(art.saved))
		}
		manifest, members := decodeVisualArchive(t, art.saved[0].data)
		if manifest.FrameCount != 3 {
			t.Fatalf("manifest.FrameCount = %d, want 3", manifest.FrameCount)
		}
		wantFrames := []string{"frame-2", "frame-3", "frame-4"}
		for i, want := range wantFrames {
			member := fmt.Sprintf("frames/frame_%04d.jpeg", i)
			if got := string(members[member]); got != want {
				t.Errorf("%s = %q, want %q", member, got, want)
			}
		}
		if manifest.StartTimestampMs != 1700000003200 {
			t.Errorf("StartTimestampMs = %d, want 1700000003200", manifest.StartTimestampMs)
		}
	})

	t.Run("strips_monotonic_clock_on_cache_entry", func(t *testing.T) {
		mgr := NewAudioCacheManager()
		now := time.Now()
		ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return now })
		mgr.CacheVisualFrame(ctx, []byte("f0"), "image/jpeg")

		mgr.mu.Lock()
		gotTS := mgr.visualInput[0].timestamp
		mgr.mu.Unlock()
		if gotTS != gotTS.Round(0) {
			t.Errorf("cached visual frame timestamp still carries monotonic reading: %v", gotTS)
		}
	})

	t.Run("clamps_backwards_wall_clock_timestamps_on_flush", func(t *testing.T) {
		mgr := NewAudioCacheManager()
		t200 := time.UnixMilli(1700000004200).UTC()
		t150 := time.UnixMilli(1700000004150).UTC()
		mgr.CacheVisualFrame(platform.WithTimeProvider(t.Context(), func() time.Time { return t200 }), []byte("f0"), "image/jpeg")
		mgr.CacheVisualFrame(platform.WithTimeProvider(t.Context(), func() time.Time { return t150 }), []byte("f1"), "image/jpeg")

		art := &metadataCapturingArtifacts{}
		mockCtx := &audioMockInvocationContext{
			artifacts:    art,
			session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
			invocationID: "inv1",
			agentObj:     &audioMockAgent{name: "agent1"},
		}
		events, err := mgr.FlushCaches(mockCtx, true, false)
		if err != nil {
			t.Fatalf("FlushCaches() error = %v", err)
		}
		if len(events) != 1 || len(art.saved) != 1 {
			t.Fatalf("got %d events and %d artifacts, want 1 and 1", len(events), len(art.saved))
		}
		manifest, _ := decodeVisualArchive(t, art.saved[0].data)
		if manifest.DurationMs != 0 || len(manifest.Frames) != 2 || manifest.Frames[1].OffsetMs != 0 {
			t.Errorf("manifest = %+v, want DurationMs=0 and Frames[1].OffsetMs=0", manifest)
		}
	})

	t.Run("concurrent_cache_and_flush_race_safe", func(t *testing.T) {
		mgr := NewAudioCacheManager()
		realArt := &artifactinternal.Artifacts{
			Service:   artifact.InMemoryService(),
			AppName:   "app1",
			UserID:    "user1",
			SessionID: "sess1",
		}
		mockCtx := &audioMockInvocationContext{
			artifacts:    realArt,
			session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
			invocationID: "inv1",
			agentObj:     &audioMockAgent{name: "agent1"},
		}

		var wg sync.WaitGroup
		wg.Go(func() {
			for range 64 {
				mgr.CacheInput(t.Context(), []byte("in"), "audio/pcm")
			}
		})
		wg.Go(func() {
			for range 64 {
				mgr.CacheOutput(t.Context(), []byte("out"), "audio/pcm")
			}
		})
		wg.Go(func() {
			for range 64 {
				mgr.CacheVisualFrame(t.Context(), []byte("img"), "image/jpeg")
			}
		})
		wg.Go(func() {
			for range 32 {
				if _, err := mgr.FlushCaches(mockCtx, true, true); err != nil {
					t.Errorf("concurrent FlushCaches() failed: %v", err)
				}
			}
		})
		wg.Wait()
		if _, err := mgr.FlushCaches(mockCtx, true, true); err != nil {
			t.Fatalf("final FlushCaches() failed: %v", err)
		}
	})
}

func TestAudioCacheManager_FlushVisualAndAudioOrder(t *testing.T) {
	mgr := NewAudioCacheManager()
	tVisual := time.Unix(1700000010, 400_000).UTC()
	tVisual2 := time.Unix(1700000010, 500_000_000).UTC()
	tUserAudio := time.UnixMilli(1700000010100).UTC()
	tModelAudio := time.UnixMilli(1700000010200).UTC()

	// Cache visual frames BEFORE user audio and model audio to verify fixed flush order.
	mgr.CacheVisualFrame(platform.WithTimeProvider(t.Context(), func() time.Time { return tVisual }), []byte("img0"), "image/jpeg")
	mgr.CacheVisualFrame(platform.WithTimeProvider(t.Context(), func() time.Time { return tVisual2 }), []byte("img1"), "image/png")
	mgr.CacheInput(platform.WithTimeProvider(t.Context(), func() time.Time { return tUserAudio }), []byte("user-pcm"), "audio/pcm")
	mgr.CacheOutput(platform.WithTimeProvider(t.Context(), func() time.Time { return tModelAudio }), []byte("model-pcm"), "audio/pcm")

	art := &metadataCapturingArtifacts{}
	mockCtx := &audioMockInvocationContext{
		artifacts:    art,
		session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
		invocationID: "inv1",
		agentObj:     &audioMockAgent{name: "agent1"},
		branch:       "parent.agent1",
	}

	events, err := mgr.FlushCaches(mockCtx, true, true)
	if err != nil {
		t.Fatalf("FlushCaches() error = %v", err)
	}
	if len(events) != 3 {
		t.Fatalf("len(events) = %d, want 3", len(events))
	}

	wantOrder := []struct {
		author   string
		role     string
		mimeType string
		prefix   string
	}{
		{author: "user", role: "user", mimeType: "audio/pcm", prefix: "adk_live_audio_storage_input_audio_"},
		{author: "agent1", role: "model", mimeType: "audio/pcm", prefix: "adk_live_audio_storage_output_audio_"},
		{author: "user", role: "user", mimeType: "application/zip", prefix: "adk_live_visual_storage_input_visual_1700000010000.zip"},
	}
	for i, want := range wantOrder {
		ev := events[i]
		if ev.Branch != "parent.agent1" {
			t.Errorf("events[%d].Branch = %q, want %q", i, ev.Branch, "parent.agent1")
		}
		if ev.Author != want.author || ev.Content == nil || ev.Content.Role != want.role {
			t.Errorf("events[%d] author/role = %q/%v, want %q/%q", i, ev.Author, ev.Content, want.author, want.role)
			continue
		}
		fd := ev.Content.Parts[0].FileData
		if fd == nil || fd.MIMEType != want.mimeType {
			t.Errorf("events[%d] FileData = %+v, want mimeType %q", i, fd, want.mimeType)
		}
		if !strings.Contains(fd.FileURI, want.prefix) {
			t.Errorf("events[%d] FileURI = %q, want to contain %q", i, fd.FileURI, want.prefix)
		}
	}

	if !events[2].Timestamp.Equal(tVisual) {
		t.Errorf("visual event Timestamp = %v, want %v", events[2].Timestamp, tVisual)
	}
	if art.saveWithMetadataCalls != 1 {
		t.Errorf("saveWithMetadataCalls = %d, want 1", art.saveWithMetadataCalls)
	}
	visualArt := art.saved[2]
	if visualArt.name != "adk_live_visual_storage_input_visual_1700000010000.zip" {
		t.Errorf("visual artifact name = %q, want %q", visualArt.name, "adk_live_visual_storage_input_visual_1700000010000.zip")
	}
	manifest, _ := decodeVisualArchive(t, visualArt.data)
	wantSummary := map[string]any{
		"formatVersion":    1,
		"type":             "video_frame_sequence",
		"frameCount":       2,
		"startTimestampMs": int64(1700000010000),
		"endTimestampMs":   int64(1700000010500),
		"durationMs":       int64(500),
		"estimatedFps":     2.0,
	}
	if diff := cmp.Diff(wantSummary, visualArt.customMetadata); diff != "" {
		t.Errorf("SaveWithMetadata customMetadata mismatch (-want +got):\n%s", diff)
	}
	if manifest.StartTimestampMs != 1700000010000 {
		t.Errorf("manifest.StartTimestampMs = %d, want 1700000010000", manifest.StartTimestampMs)
	}
}

func TestAudioCacheManager_VisualFlushSelectiveAndOncePerTurn(t *testing.T) {
	mgr := NewAudioCacheManager()
	mgr.CacheVisualFrame(t.Context(), []byte("frame-1"), "image/jpeg")
	mgr.CacheOutput(t.Context(), []byte("model-audio"), "audio/pcm")

	art := &metadataCapturingArtifacts{}
	mockCtx := &audioMockInvocationContext{
		artifacts:    art,
		session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
		invocationID: "inv1",
		agentObj:     &audioMockAgent{name: "agent1"},
	}

	// flushUser=false keeps visual frames cached while flushing model audio.
	ev1, err := mgr.FlushCaches(mockCtx, false, true)
	if err != nil {
		t.Fatalf("first FlushCaches() error = %v", err)
	}
	if len(ev1) != 1 || ev1[0].Author != "agent1" {
		t.Fatalf("first FlushCaches() events = %+v, want 1 model audio event", ev1)
	}

	// Subsequent flushUser=true flushes visual frames once.
	ev2, err := mgr.FlushCaches(mockCtx, true, true)
	if err != nil {
		t.Fatalf("second FlushCaches() error = %v", err)
	}
	if len(ev2) != 1 || ev2[0].Content.Parts[0].FileData.MIMEType != "application/zip" {
		t.Fatalf("second FlushCaches() events = %+v, want 1 visual zip event", ev2)
	}

	// Third flush makes 0 Save calls and yields 0 events.
	art.saveCalls = 0
	ev3, err := mgr.FlushCaches(mockCtx, true, true)
	if err != nil {
		t.Fatalf("third FlushCaches() error = %v", err)
	}
	if len(ev3) != 0 || art.saveCalls != 0 {
		t.Errorf("third FlushCaches() len(events)=%d, saveCalls=%d, want 0 and 0", len(ev3), art.saveCalls)
	}
}

func TestAudioCacheManager_VisualCachedDuringSaveGoesToNextFlush(t *testing.T) {
	transientErr := errors.New("transient visual save error")
	for _, tc := range []struct {
		name     string
		firstErr error
	}{
		{name: "first_save_fails", firstErr: transientErr},
		{name: "first_save_succeeds", firstErr: nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mgr := NewAudioCacheManager()
			mgr.CacheVisualFrame(t.Context(), []byte("turn-1-frame"), "image/jpeg")

			art := &metadataCapturingArtifacts{}
			art.saveFn = func(_ context.Context, _ string, _ *genai.Part, _ map[string]any) (*artifact.SaveResponse, error) {
				if art.saveCalls == 1 {
					mgr.CacheVisualFrame(t.Context(), []byte("mid-save-frame"), "image/png")
					if tc.firstErr != nil {
						return nil, tc.firstErr
					}
				}
				return &artifact.SaveResponse{Version: 1}, nil
			}
			mockCtx := &audioMockInvocationContext{
				artifacts:    art,
				session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
				invocationID: "inv1",
				agentObj:     &audioMockAgent{name: "agent1"},
			}

			firstEvents, err := mgr.FlushCaches(mockCtx, true, false)
			if tc.firstErr != nil {
				if !errors.Is(err, tc.firstErr) {
					t.Fatalf("first FlushCaches() error = %v, want %v", err, tc.firstErr)
				}
				if len(firstEvents) != 0 {
					t.Fatalf("first len(events) = %d, want 0", len(firstEvents))
				}
			} else {
				if err != nil {
					t.Fatalf("first FlushCaches() error = %v, want nil", err)
				}
				if len(firstEvents) != 1 {
					t.Fatalf("first len(events) = %d, want 1", len(firstEvents))
				}
			}

			secondEvents, err := mgr.FlushCaches(mockCtx, true, false)
			if err != nil {
				t.Fatalf("second FlushCaches() error = %v, want nil", err)
			}
			if len(secondEvents) != 1 {
				t.Fatalf("second len(events) = %d, want 1", len(secondEvents))
			}
			lastSaved := art.saved[len(art.saved)-1]
			manifest, members := decodeVisualArchive(t, lastSaved.data)
			if manifest.FrameCount != 1 {
				t.Fatalf("second archive FrameCount = %d, want 1", manifest.FrameCount)
			}
			if got := members["frames/frame_0000.png"]; !bytes.Equal(got, []byte("mid-save-frame")) {
				t.Errorf("second archive frame 0 = %q, want %q", got, "mid-save-frame")
			}
		})
	}
}

func TestAudioCacheManager_VisualFlushIndependentFailureAndCancel(t *testing.T) {
	errVisualFail := errors.New("visual save failed")
	errAudioFail := errors.New("audio save failed")

	t.Run("visual_save_fails_audio_succeeds", func(t *testing.T) {
		mgr := NewAudioCacheManager()
		mgr.CacheInput(t.Context(), []byte("user-audio"), "audio/pcm")
		mgr.CacheVisualFrame(t.Context(), []byte("user-frame"), "image/jpeg")

		art := &metadataCapturingArtifacts{
			saveFn: func(_ context.Context, name string, _ *genai.Part, _ map[string]any) (*artifact.SaveResponse, error) {
				if strings.HasSuffix(name, ".zip") {
					return nil, errVisualFail
				}
				return &artifact.SaveResponse{Version: 1}, nil
			},
		}
		mockCtx := &audioMockInvocationContext{
			artifacts:    art,
			session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
			invocationID: "inv1",
			agentObj:     &audioMockAgent{name: "agent1"},
		}
		events, err := mgr.FlushCaches(mockCtx, true, false)
		if !errors.Is(err, errVisualFail) {
			t.Fatalf("FlushCaches() error = %v, want %v", err, errVisualFail)
		}
		if len(events) != 1 || events[0].Content.Parts[0].FileData.MIMEType != "audio/pcm" {
			t.Fatalf("events = %+v, want 1 surviving audio/pcm event", events)
		}
		art.saveFn = nil
		art.saveCalls = 0
		if followUp, err := mgr.FlushCaches(mockCtx, true, false); err != nil || len(followUp) != 0 || art.saveCalls != 0 {
			t.Errorf("follow-up returned (%d events, %v, %d saves), want (0, nil, 0)", len(followUp), err, art.saveCalls)
		}
	})

	t.Run("audio_save_fails_visual_succeeds", func(t *testing.T) {
		mgr := NewAudioCacheManager()
		mgr.CacheInput(t.Context(), []byte("user-audio"), "audio/pcm")
		mgr.CacheVisualFrame(t.Context(), []byte("user-frame"), "image/jpeg")

		art := &metadataCapturingArtifacts{
			saveFn: func(_ context.Context, name string, _ *genai.Part, _ map[string]any) (*artifact.SaveResponse, error) {
				if strings.Contains(name, "input_audio") {
					return nil, errAudioFail
				}
				return &artifact.SaveResponse{Version: 1}, nil
			},
		}
		mockCtx := &audioMockInvocationContext{
			artifacts:    art,
			session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
			invocationID: "inv1",
			agentObj:     &audioMockAgent{name: "agent1"},
		}
		events, err := mgr.FlushCaches(mockCtx, true, false)
		if !errors.Is(err, errAudioFail) {
			t.Fatalf("FlushCaches() error = %v, want %v", err, errAudioFail)
		}
		if len(events) != 1 || events[0].Content.Parts[0].FileData.MIMEType != "application/zip" {
			t.Fatalf("events = %+v, want 1 surviving application/zip event", events)
		}
		art.saveFn = nil
		art.saveCalls = 0
		if followUp, err := mgr.FlushCaches(mockCtx, true, false); err != nil || len(followUp) != 0 || art.saveCalls != 0 {
			t.Errorf("follow-up returned (%d events, %v, %d saves), want (0, nil, 0)", len(followUp), err, art.saveCalls)
		}
	})

	t.Run("context_canceled_during_audio_save_skips_visual_save", func(t *testing.T) {
		mgr := NewAudioCacheManager()
		mgr.CacheInput(t.Context(), []byte("user-audio"), "audio/pcm")
		mgr.CacheVisualFrame(t.Context(), []byte("user-frame"), "image/jpeg")

		baseCtx, cancel := context.WithCancel(t.Context())
		defer cancel()

		art := &metadataCapturingArtifacts{
			saveFn: func(ctx context.Context, _ string, _ *genai.Part, _ map[string]any) (*artifact.SaveResponse, error) {
				cancel()
				return nil, ctx.Err()
			},
		}
		ic := icontext.NewInvocationContext(baseCtx, icontext.InvocationContextParams{
			Agent:        &audioMockAgent{name: "agent1"},
			Session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
			Artifacts:    art,
			InvocationID: "inv1",
		})
		events, err := mgr.FlushCaches(ic, true, false)
		if art.saveCalls != 1 {
			t.Errorf("saveCalls = %d, want 1 (visual save must be skipped after cancel)", art.saveCalls)
		}
		if len(events) != 0 {
			t.Errorf("len(events) = %d, want 0", len(events))
		}
		if !errors.Is(err, context.Canceled) {
			t.Errorf("FlushCaches() error = %v, want context.Canceled", err)
		}

		art.saveFn = nil
		art.saveCalls = 0
		freshCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:        &audioMockAgent{name: "agent1"},
			Session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
			Artifacts:    art,
			InvocationID: "inv2",
		})
		if followUp, err := mgr.FlushCaches(freshCtx, true, false); err != nil || len(followUp) != 0 || art.saveCalls != 0 {
			t.Errorf("follow-up returned (%d events, %v, %d saves), want (0, nil, 0)", len(followUp), err, art.saveCalls)
		}
	})

	t.Run("missing_artifacts_or_session_detaches_visual_cache", func(t *testing.T) {
		mockSess := &audioMockSession{id: "sess1", appName: "app1", userID: "user1"}
		mockAg := &audioMockAgent{name: "agent1"}
		noSvcCtx := agent.NewContext(icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
			Agent:   mockAg,
			Session: mockSess,
		}))

		for _, tc := range []struct {
			name string
			ctx  agent.InvocationContext
		}{
			{
				name: "no_service_artifacts",
				ctx: &audioMockInvocationContext{
					artifacts:    noSvcCtx.Artifacts(),
					session:      mockSess,
					invocationID: "inv1",
					agentObj:     mockAg,
				},
			},
			{
				name: "nil_session",
				ctx: &audioMockInvocationContext{
					artifacts:    &metadataCapturingArtifacts{},
					session:      nil,
					invocationID: "inv1",
					agentObj:     mockAg,
				},
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				mgr := NewAudioCacheManager()
				mgr.CacheVisualFrame(t.Context(), []byte("user-frame"), "image/jpeg")

				events, err := mgr.FlushCaches(tc.ctx, true, false)
				if err != nil || len(events) != 0 {
					t.Fatalf("FlushCaches() = (%d events, %v), want (0, nil)", len(events), err)
				}

				validArt := &metadataCapturingArtifacts{}
				validCtx := &audioMockInvocationContext{
					artifacts:    validArt,
					session:      mockSess,
					invocationID: "inv1",
					agentObj:     mockAg,
				}
				if followUp, err := mgr.FlushCaches(validCtx, true, false); err != nil || len(followUp) != 0 || validArt.saveCalls != 0 {
					t.Errorf("follow-up = (%d events, %v, %d saves), want (0, nil, 0)", len(followUp), err, validArt.saveCalls)
				}
			})
		}
	})

	t.Run("saveArtifactWithMetadata_does_not_bypass_wrapper_via_unwrap", func(t *testing.T) {
		inner := &metadataCapturingArtifacts{}
		wrapper := &unwrappingSaveOnlyArtifacts{inner: inner}
		part := genai.NewPartFromBytes([]byte("zip"), visualFramesZipMIMEType)
		_, err := saveArtifactWithMetadata(t.Context(), wrapper, "frames.zip", part, map[string]any{"frameCount": 1})
		if err != nil {
			t.Fatalf("saveArtifactWithMetadata() error = %v", err)
		}
		if wrapper.saveCalls != 1 {
			t.Errorf("wrapper.saveCalls = %d, want 1 (must not bypass wrapper via Unwrap)", wrapper.saveCalls)
		}
		if inner.saveWithMetadataCalls != 0 {
			t.Errorf("inner.saveWithMetadataCalls = %d, want 0", inner.saveWithMetadataCalls)
		}
	})
}

type unwrappingSaveOnlyArtifacts struct {
	inner     agent.Artifacts
	saveCalls int
}

func (u *unwrappingSaveOnlyArtifacts) Unwrap() agent.Artifacts { return u.inner }

func (u *unwrappingSaveOnlyArtifacts) Save(ctx context.Context, name string, data *genai.Part) (*artifact.SaveResponse, error) {
	u.saveCalls++
	return u.inner.Save(ctx, name, data)
}

func (u *unwrappingSaveOnlyArtifacts) List(ctx context.Context) (*artifact.ListResponse, error) {
	return u.inner.List(ctx)
}

func (u *unwrappingSaveOnlyArtifacts) Load(ctx context.Context, name string) (*artifact.LoadResponse, error) {
	return u.inner.Load(ctx, name)
}

func (u *unwrappingSaveOnlyArtifacts) LoadVersion(ctx context.Context, name string, version *int64) (*artifact.LoadResponse, error) {
	return u.inner.LoadVersion(ctx, name, version)
}
