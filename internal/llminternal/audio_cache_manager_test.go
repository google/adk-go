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
	"errors"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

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
		payload = bytes.Clone(data.InlineData.Data)
		mimeType = data.InlineData.MIMEType
	}
	m.saved = append(m.saved, savedAudioArtifact{
		name:     name,
		data:     payload,
		mimeType: mimeType,
	})
	return resp, nil
}

func TestAudioFileExtension(t *testing.T) {
	tests := []struct {
		name     string
		mimeType string
		want     string
	}{
		{name: "audio/pcm", mimeType: "audio/pcm", want: "pcm"},
		{name: "audio/mp3", mimeType: "audio/mp3", want: "mp3"},
		{name: "audio/wav", mimeType: "audio/wav", want: "wav"},
		{name: "uppercase AUDIO/WAV", mimeType: "AUDIO/WAV", want: "WAV"},
		{name: "audio/x-wav", mimeType: "audio/x-wav", want: "x-wav"},
		{name: "audio/vnd.wave", mimeType: "audio/vnd.wave", want: "vnd.wave"},
		{name: "audio/mp4+aac", mimeType: "audio/mp4+aac", want: "mp4+aac"},
		{name: "audio/g711_ulaw", mimeType: "audio/g711_ulaw", want: "g711_ulaw"},
		{name: "audio/pcm strips rate parameter", mimeType: "audio/pcm;rate=24000", want: "pcm"},
		{name: "audio/ogg strips codec parameter", mimeType: "audio/ogg;codecs=opus", want: "ogg"},
		{name: "audio/L16 strips multiple parameters", mimeType: "audio/L16;rate=16000;channels=1", want: "L16"},
		{name: "trailing space before parameter", mimeType: "audio/wav ;rate=16000", want: "wav"},
		{name: "empty subtype before parameter", mimeType: "audio/;rate=16000", want: "pcm"},
		{name: "whitespace subtype before parameter", mimeType: "audio/ ;rate=16000", want: "pcm"},
		{name: "dot subtype falls back to pcm", mimeType: "audio/.", want: "pcm"},
		{name: "dotdot subtype falls back to pcm", mimeType: "audio/..", want: "pcm"},
		{name: "trailing dot falls back to pcm", mimeType: "audio/pcm.", want: "pcm"},
		{name: "embedded dotdot falls back to pcm", mimeType: "audio/a..b", want: "pcm"},
		{name: "leading hyphen falls back to pcm", mimeType: "audio/-pcm", want: "pcm"},
		{name: "hash fragment falls back to pcm", mimeType: "audio/pcm#99", want: "pcm"},
		{name: "query char falls back to pcm", mimeType: "audio/pcm?v=1", want: "pcm"},
		{name: "newline falls back to pcm", mimeType: "audio/pcm\nfoo", want: "pcm"},
		{name: "internal space falls back to pcm", mimeType: "audio/pcm foo", want: "pcm"},
		{name: "control char falls back to pcm", mimeType: "audio/pcm\x00", want: "pcm"},
		{name: "path traversal falls back to pcm", mimeType: "audio/../../etc/passwd", want: "pcm"},
		{name: "slash in subtype falls back to pcm", mimeType: "audio/L16/16000;rate=16000", want: "pcm"},
		{name: "trailing slash falls back to pcm", mimeType: "audio/x-foo/", want: "pcm"},
		{name: "backslash in subtype falls back to pcm", mimeType: `audio/x\bar`, want: "pcm"},
		{name: "empty mime falls back to pcm", mimeType: "", want: "pcm"},
		{name: "non-audio mime falls back to pcm", mimeType: "video/mp4", want: "pcm"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := audioFileExtension(tc.mimeType); got != tc.want {
				t.Errorf("audioFileExtension(%q) = %q, want %q", tc.mimeType, got, tc.want)
			}
		})
	}
}

func TestAudioCacheManager_MimeSubtypeExtensionsAndBranch(t *testing.T) {
	fixedTime := time.UnixMilli(1700000000000)

	tests := []struct {
		name         string
		isOutput     bool
		mimeType     string
		wantFileName string
		wantMIMEType string
		wantAuthor   string
		wantRole     string
	}{
		{
			name:         "audio/wav input",
			mimeType:     "audio/wav",
			wantFileName: "adk_live_audio_storage_input_audio_1700000000000.wav",
			wantMIMEType: "audio/wav",
			wantAuthor:   "user",
			wantRole:     "user",
		},
		{
			name:         "audio/ogg strips codec parameter",
			mimeType:     "audio/ogg;codecs=opus",
			wantFileName: "adk_live_audio_storage_input_audio_1700000000000.ogg",
			wantMIMEType: "audio/ogg;codecs=opus",
			wantAuthor:   "user",
			wantRole:     "user",
		},
		{
			name:         "audio/L16 output strips multiple parameters",
			isOutput:     true,
			mimeType:     "audio/L16;rate=16000;channels=1",
			wantFileName: "adk_live_audio_storage_output_audio_1700000000000.L16",
			wantMIMEType: "audio/L16;rate=16000;channels=1",
			wantAuthor:   "agent1",
			wantRole:     "model",
		},
		{
			name:         "audio/pcm output keeps rate parameter on artifact",
			isOutput:     true,
			mimeType:     "audio/pcm;rate=24000",
			wantFileName: "adk_live_audio_storage_output_audio_1700000000000.pcm",
			wantMIMEType: "audio/pcm;rate=24000",
			wantAuthor:   "agent1",
			wantRole:     "model",
		},
		{
			name:         "empty mimeType falls back to audio/pcm",
			mimeType:     "",
			wantFileName: "adk_live_audio_storage_input_audio_1700000000000.pcm",
			wantMIMEType: "audio/pcm",
			wantAuthor:   "user",
			wantRole:     "user",
		},
		{
			name:         "dotdot RFC subtype falls back to pcm filename",
			mimeType:     "audio/..",
			wantFileName: "adk_live_audio_storage_input_audio_1700000000000.pcm",
			wantMIMEType: "audio/..",
			wantAuthor:   "user",
			wantRole:     "user",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return fixedTime })
			mgr := NewAudioCacheManager()
			if tc.isOutput {
				mgr.CacheOutput(ctx, []byte("payload"), tc.mimeType)
			} else {
				mgr.CacheInput(ctx, []byte("payload"), tc.mimeType)
			}

			// Verify InMemoryService accepts the generated filename.
			realArt := &artifactinternal.Artifacts{
				Service:   artifact.InMemoryService(),
				AppName:   "app1",
				UserID:    "user1",
				SessionID: "sess1",
			}
			realCtx := &audioMockInvocationContext{
				artifacts:    realArt,
				session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
				invocationID: "inv1",
				agentObj:     &audioMockAgent{name: "agent1"},
				branch:       "parent.agent1",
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
				branch:       "parent.agent1",
			}

			events, err := mgr.FlushCaches(mockCtx, !tc.isOutput, tc.isOutput)
			if err != nil {
				t.Fatalf("FlushCaches() unexpected error: %v", err)
			}
			if len(events) != 1 {
				t.Fatalf("len(events) = %d, want 1", len(events))
			}
			ev := events[0]
			if ev.Branch != "parent.agent1" {
				t.Errorf("ev.Branch = %q, want %q", ev.Branch, "parent.agent1")
			}
			if ev.Author != tc.wantAuthor || ev.Content == nil || ev.Content.Role != tc.wantRole {
				t.Errorf("ev author/role = %q/%v, want %q/%q", ev.Author, ev.Content, tc.wantAuthor, tc.wantRole)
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
			gotFileData := ev.Content.Parts[0].FileData
			if gotFileData == nil {
				t.Fatal("event FileData = nil, want non-nil")
			}
			if gotFileData.MIMEType != tc.wantMIMEType {
				t.Errorf("FileData.MIMEType = %q, want %q", gotFileData.MIMEType, tc.wantMIMEType)
			}
			wantURI := "artifact://app1/user1/sess1/_adk_live/" + tc.wantFileName + "#1"
			if gotFileData.FileURI != wantURI {
				t.Errorf("FileData.FileURI = %q, want %q", gotFileData.FileURI, wantURI)
			}
		})
	}
}

func TestAudioCacheManager_DefensiveCopyAndMimeReset(t *testing.T) {
	tests := []struct {
		name     string
		isOutput bool
	}{
		{name: "input", isOutput: false},
		{name: "output", isOutput: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			mgr := NewAudioCacheManager()
			art := &scriptedAudioArtifacts{}
			mockCtx := &audioMockInvocationContext{
				artifacts:    art,
				session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
				invocationID: "inv1",
				agentObj:     &audioMockAgent{name: "agent1"},
			}

			buf := []byte("original-wav")
			if tc.isOutput {
				mgr.CacheOutput(t.Context(), buf, "audio/wav")
			} else {
				mgr.CacheInput(t.Context(), buf, "audio/wav")
			}
			copy(buf, "mutated!-wav")

			events, err := mgr.FlushCaches(mockCtx, !tc.isOutput, tc.isOutput)
			if err != nil {
				t.Fatalf("first FlushCaches() error = %v", err)
			}
			if len(events) != 1 || len(art.saved) != 1 {
				t.Fatalf("first flush got (%d events, %d saved), want (1, 1)", len(events), len(art.saved))
			}
			if !bytes.Equal(art.saved[0].data, []byte("original-wav")) {
				t.Errorf("saved payload = %q, want %q (caller mutation leaked into cache)", art.saved[0].data, "original-wav")
			}
			if art.saved[0].mimeType != "audio/wav" {
				t.Errorf("first saved mimeType = %q, want %q", art.saved[0].mimeType, "audio/wav")
			}

			// A subsequent cache with empty MIME must reset to audio/pcm rather
			// than inheriting the previous turn's audio/wav.
			if tc.isOutput {
				mgr.CacheOutput(t.Context(), []byte("second-turn"), "")
			} else {
				mgr.CacheInput(t.Context(), []byte("second-turn"), "")
			}
			events, err = mgr.FlushCaches(mockCtx, !tc.isOutput, tc.isOutput)
			if err != nil {
				t.Fatalf("second FlushCaches() error = %v", err)
			}
			if len(events) != 1 || len(art.saved) != 2 {
				t.Fatalf("second flush got (%d events, %d saved), want (1, 2)", len(events), len(art.saved))
			}
			if art.saved[1].mimeType != "audio/pcm" {
				t.Errorf("second saved mimeType = %q, want %q", art.saved[1].mimeType, "audio/pcm")
			}
			if !strings.HasSuffix(art.saved[1].name, ".pcm") {
				t.Errorf("second saved name = %q, want .pcm suffix", art.saved[1].name)
			}
		})
	}
}

func TestAudioCacheManager_MissingContextDepsDetachesCaches(t *testing.T) {
	mockSess := &audioMockSession{id: "sess1", appName: "app1", userID: "user1"}
	mockAg := &audioMockAgent{name: "agent1"}

	cases := []struct {
		name string
		ctx  agent.InvocationContext
	}{
		{
			name: "nil_ctx",
			ctx:  nil,
		},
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
			name: "nil_artifacts_with_valid_session",
			ctx: &audioMockInvocationContext{
				artifacts:    nil,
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

			validArt := &scriptedAudioArtifacts{}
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
			if len(followUp) != 0 || validArt.saveCalls != 0 {
				t.Errorf("follow-up got (%d events, %d saves), want (0, 0) because caches must be detached on skipped flush", len(followUp), validArt.saveCalls)
			}
		})
	}

	t.Run("input_audio_does_not_require_agent", func(t *testing.T) {
		mgr := NewAudioCacheManager()
		mgr.CacheInput(t.Context(), []byte("in-bytes"), "audio/pcm")

		art := &scriptedAudioArtifacts{}
		ctxNoAgent := &audioMockInvocationContext{
			artifacts:    art,
			session:      mockSess,
			invocationID: "inv1",
			agentObj:     nil,
		}
		events, err := mgr.FlushCaches(ctxNoAgent, true, false)
		if err != nil {
			t.Fatalf("FlushCaches() error = %v, want nil", err)
		}
		if len(events) != 1 || events[0].Author != "user" {
			t.Fatalf("FlushCaches() events = %+v, want 1 user event", events)
		}
	})

	t.Run("output_audio_with_nil_agent_errors_before_saving", func(t *testing.T) {
		mgr := NewAudioCacheManager()
		mgr.CacheInput(t.Context(), []byte("in-bytes"), "audio/pcm")
		mgr.CacheOutput(t.Context(), []byte("out-bytes"), "audio/pcm")

		art := &scriptedAudioArtifacts{}
		ctxNoAgent := &audioMockInvocationContext{
			artifacts:    art,
			session:      mockSess,
			invocationID: "inv1",
			agentObj:     nil,
		}
		events, err := mgr.FlushCaches(ctxNoAgent, true, true)
		if err == nil || !strings.Contains(err.Error(), "agent is nil") {
			t.Fatalf("FlushCaches() error = %v, want nil-agent error", err)
		}
		if len(events) != 1 || events[0].Author != "user" {
			t.Fatalf("FlushCaches() events = %+v, want 1 surviving user event", events)
		}
		if art.saveCalls != 1 {
			t.Errorf("saveCalls = %d, want 1 (must not save orphaned output artifact when agent is nil)", art.saveCalls)
		}
	})
}

func TestAudioCacheManager_FlushCachesIndependentAndErrors(t *testing.T) {
	errInputFail := errors.New("input save failed")
	errOutputFail := errors.New("output save failed")

	tests := []struct {
		name          string
		failInput     bool
		failOutput    bool
		wantErrs      []error
		wantAuthors   []string
		wantSavedData [][]byte
		wantSaveCalls int
		flushUser     bool
		flushModel    bool
		cacheInput    bool
		cacheOutput   bool
	}{
		{
			name:          "input_only_save_error_detaches_cache",
			failInput:     true,
			wantErrs:      []error{errInputFail},
			wantSaveCalls: 1,
			flushUser:     true,
			flushModel:    false,
			cacheInput:    true,
		},
		{
			name:          "input_save_error_still_flushes_output",
			failInput:     true,
			wantErrs:      []error{errInputFail},
			wantAuthors:   []string{"agent1"},
			wantSavedData: [][]byte{[]byte("model-turn-1")},
			wantSaveCalls: 2,
			flushUser:     true,
			flushModel:    true,
			cacheInput:    true,
			cacheOutput:   true,
		},
		{
			name:          "output_save_error_still_returns_input_event",
			failOutput:    true,
			wantErrs:      []error{errOutputFail},
			wantAuthors:   []string{"user"},
			wantSavedData: [][]byte{[]byte("user-turn-1")},
			wantSaveCalls: 2,
			flushUser:     true,
			flushModel:    true,
			cacheInput:    true,
			cacheOutput:   true,
		},
		{
			name:          "both_caches_fail_joins_both_errors_and_detaches_both",
			failInput:     true,
			failOutput:    true,
			wantErrs:      []error{errInputFail, errOutputFail},
			wantSaveCalls: 2,
			flushUser:     true,
			flushModel:    true,
			cacheInput:    true,
			cacheOutput:   true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			mgr := NewAudioCacheManager()
			if tc.cacheInput {
				mgr.CacheInput(t.Context(), []byte("user-turn-1"), "audio/pcm")
			}
			if tc.cacheOutput {
				mgr.CacheOutput(t.Context(), []byte("model-turn-1"), "audio/pcm")
			}

			art := &scriptedAudioArtifacts{
				saveFn: func(_ context.Context, name string, _ *genai.Part) (*artifact.SaveResponse, error) {
					if tc.failInput && strings.Contains(name, "input_audio") {
						return nil, errInputFail
					}
					if tc.failOutput && strings.Contains(name, "output_audio") {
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

			events, err := mgr.FlushCaches(mockCtx, tc.flushUser, tc.flushModel)
			for _, wantErr := range tc.wantErrs {
				if !errors.Is(err, wantErr) {
					t.Fatalf("FlushCaches() error = %v, want %v", err, wantErr)
				}
			}
			if art.saveCalls != tc.wantSaveCalls {
				t.Errorf("saveCalls = %d, want %d", art.saveCalls, tc.wantSaveCalls)
			}
			if len(events) != len(tc.wantAuthors) {
				t.Fatalf("len(events) = %d, want %d", len(events), len(tc.wantAuthors))
			}
			for i, wantAuthor := range tc.wantAuthors {
				if events[i].Author != wantAuthor {
					t.Errorf("events[%d].Author = %q, want %q", i, events[i].Author, wantAuthor)
				}
			}
			if len(art.saved) != len(tc.wantSavedData) {
				t.Fatalf("len(saved) = %d, want %d", len(art.saved), len(tc.wantSavedData))
			}
			for i, wantData := range tc.wantSavedData {
				if !bytes.Equal(art.saved[i].data, wantData) {
					t.Errorf("saved[%d].data = %q, want %q", i, art.saved[i].data, wantData)
				}
			}

			art.saveFn = nil
			art.saveCalls = 0
			followUp, err := mgr.FlushCaches(mockCtx, tc.flushUser, tc.flushModel)
			if err != nil {
				t.Fatalf("follow-up FlushCaches() error = %v, want nil", err)
			}
			if len(followUp) != 0 || art.saveCalls != 0 {
				t.Errorf("follow-up got (%d events, %d saves), want (0, 0)", len(followUp), art.saveCalls)
			}
		})
	}

	cancelCases := []struct {
		name              string
		cancelBeforeFlush bool
		firstSaveSucceeds bool
		wantSaveCalls     int
		wantEvents        int
	}{
		{
			name:              "context_canceled_before_flush_skips_all_saves",
			cancelBeforeFlush: true,
			wantSaveCalls:     0,
			wantEvents:        0,
		},
		{
			name:              "context_canceled_during_failed_first_save_skips_second",
			firstSaveSucceeds: false,
			wantSaveCalls:     1,
			wantEvents:        0,
		},
		{
			name:              "context_canceled_during_succeeded_first_save_returns_first_event_and_skips_second",
			firstSaveSucceeds: true,
			wantSaveCalls:     1,
			wantEvents:        1,
		},
	}

	for _, tc := range cancelCases {
		t.Run(tc.name, func(t *testing.T) {
			mgr := NewAudioCacheManager()
			mgr.CacheInput(t.Context(), []byte("user-turn-1"), "audio/pcm")
			mgr.CacheOutput(t.Context(), []byte("model-turn-1"), "audio/pcm")

			baseCtx, cancel := context.WithCancel(t.Context())
			defer cancel()
			if tc.cancelBeforeFlush {
				cancel()
			}

			art := &scriptedAudioArtifacts{
				saveFn: func(ctx context.Context, _ string, _ *genai.Part) (*artifact.SaveResponse, error) {
					cancel()
					if tc.firstSaveSucceeds {
						return &artifact.SaveResponse{Version: 1}, nil
					}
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
			if art.saveCalls != tc.wantSaveCalls {
				t.Errorf("saveCalls = %d, want %d", art.saveCalls, tc.wantSaveCalls)
			}
			if len(events) != tc.wantEvents {
				t.Errorf("len(events) = %d, want %d", len(events), tc.wantEvents)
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
				t.Errorf("follow-up got (%d events, %d saves), want (0, 0)", len(followUp), art.saveCalls)
			}
		})
	}
}

func TestAudioCacheManager_AudioCachedDuringSaveGoesToNextFlush(t *testing.T) {
	transientErr := errors.New("transient save error")
	cases := []struct {
		name     string
		isOutput bool
		firstErr error
	}{
		{name: "input_first_save_fails", isOutput: false, firstErr: transientErr},
		{name: "input_first_save_succeeds", isOutput: false, firstErr: nil},
		{name: "output_first_save_fails", isOutput: true, firstErr: transientErr},
		{name: "output_first_save_succeeds", isOutput: true, firstErr: nil},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			mgr := NewAudioCacheManager()
			cache := func(data []byte) {
				if tc.isOutput {
					mgr.CacheOutput(t.Context(), data, "audio/pcm")
				} else {
					mgr.CacheInput(t.Context(), data, "audio/pcm")
				}
			}
			cache([]byte("turn-1"))

			art := &scriptedAudioArtifacts{}
			art.saveFn = func(_ context.Context, _ string, _ *genai.Part) (*artifact.SaveResponse, error) {
				if art.saveCalls == 1 {
					cache([]byte("mid-save-turn-2"))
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

			firstEvents, err := mgr.FlushCaches(mockCtx, !tc.isOutput, tc.isOutput)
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

			secondEvents, err := mgr.FlushCaches(mockCtx, !tc.isOutput, tc.isOutput)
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

func TestAudioCacheManager_ConcurrentCacheAndFlush(t *testing.T) {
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
}

type concurrentAudioArtifacts struct {
	audioMockArtifacts
	mu          sync.Mutex
	inFlight    atomic.Int32
	maxInFlight atomic.Int32
	saveOrder   []string
	saveHook    func(payload string)
}

func (a *concurrentAudioArtifacts) Save(_ context.Context, _ string, data *genai.Part) (*artifact.SaveResponse, error) {
	cur := a.inFlight.Add(1)
	for {
		prev := a.maxInFlight.Load()
		if cur <= prev || a.maxInFlight.CompareAndSwap(prev, cur) {
			break
		}
	}
	defer a.inFlight.Add(-1)

	payload := string(data.InlineData.Data)
	if a.saveHook != nil {
		a.saveHook(payload)
	}
	a.mu.Lock()
	a.saveOrder = append(a.saveOrder, payload)
	a.mu.Unlock()
	return &artifact.SaveResponse{Version: 1}, nil
}

func TestAudioCacheManager_ConcurrentFlushCachesSerialized(t *testing.T) {
	mgr := NewAudioCacheManager()
	mgr.CacheInput(t.Context(), []byte("turn-1"), "audio/pcm")

	firstEntered := make(chan struct{})
	releaseFirst := make(chan struct{})
	secondEntered := make(chan struct{})

	art := &concurrentAudioArtifacts{
		saveHook: func(payload string) {
			switch payload {
			case "turn-1":
				close(firstEntered)
				<-releaseFirst
			case "turn-2":
				close(secondEntered)
			}
		},
	}
	mockCtx := &audioMockInvocationContext{
		artifacts:    art,
		session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
		invocationID: "inv1",
		agentObj:     &audioMockAgent{name: "agent1"},
	}

	var wg sync.WaitGroup
	firstDone := make(chan struct{})
	var firstEvents, secondEvents []*session.Event
	var firstErr, secondErr error

	wg.Go(func() {
		defer close(firstDone)
		firstEvents, firstErr = mgr.FlushCaches(mockCtx, true, false)
	})

	<-firstEntered
	// CacheInput must not block on flushMu while Save is in flight.
	mgr.CacheInput(t.Context(), []byte("turn-2"), "audio/pcm")

	wg.Go(func() {
		secondEvents, secondErr = mgr.FlushCaches(mockCtx, true, false)
	})

	// Second flush must wait for the first flush instead of overtaking it.
	select {
	case <-secondEntered:
		close(releaseFirst)
		t.Fatal("second FlushCaches entered Save while first FlushCaches was still in flight")
	case <-time.After(30 * time.Millisecond):
	}

	close(releaseFirst)
	<-firstDone
	wg.Wait()

	if firstErr != nil || secondErr != nil {
		t.Fatalf("FlushCaches errors = (%v, %v), want (nil, nil)", firstErr, secondErr)
	}
	if len(firstEvents) != 1 || len(secondEvents) != 1 {
		t.Fatalf("event counts = (%d, %d), want (1, 1)", len(firstEvents), len(secondEvents))
	}
	if got := art.maxInFlight.Load(); got != 1 {
		t.Errorf("max concurrent Save calls = %d, want 1", got)
	}
	wantOrder := []string{"turn-1", "turn-2"}
	if !slices.Equal(art.saveOrder, wantOrder) {
		t.Errorf("save order = %v, want %v", art.saveOrder, wantOrder)
	}
}

func TestAudioCacheManager_RejectsInvalidMIMETypes(t *testing.T) {
	invalid := []string{
		"audio/",
		"audio/pcm\nX-Injected: 1",
		"audio/pcm;rate=16000\r\n",
		"audio/pcm\x00",
		"audio/x-wav/..",
		"audio/../../etc/passwd",
		"audio/pcm foo",
		"audio/pcm;badparam",
		"image/png",
		"text/plain",
	}

	for _, mimeType := range invalid {
		t.Run(mimeType, func(t *testing.T) {
			mgr := NewAudioCacheManager()
			mgr.CacheInput(t.Context(), []byte("in"), mimeType)
			mgr.CacheOutput(t.Context(), []byte("out"), mimeType)

			art := &scriptedAudioArtifacts{}
			mockCtx := &audioMockInvocationContext{
				artifacts:    art,
				session:      &audioMockSession{id: "sess1", appName: "app1", userID: "user1"},
				invocationID: "inv1",
				agentObj:     &audioMockAgent{name: "agent1"},
			}
			events, err := mgr.FlushCaches(mockCtx, true, true)
			if err != nil {
				t.Fatalf("FlushCaches(%q) unexpected error: %v", mimeType, err)
			}
			if len(events) != 0 || art.saveCalls != 0 {
				t.Errorf("invalid MIME %q was cached: events=%d, saveCalls=%d", mimeType, len(events), art.saveCalls)
			}
		})
	}
}

func TestAudioCacheManager_EscapesSessionIdentifiersInArtifactURI(t *testing.T) {
	fixedTime := time.UnixMilli(1700000000000)
	ctx := platform.WithTimeProvider(t.Context(), func() time.Time { return fixedTime })

	mgr := NewAudioCacheManager()
	mgr.CacheInput(ctx, []byte("audio"), "audio/pcm")

	art := &audioMockArtifacts{}
	mockCtx := &audioMockInvocationContext{
		artifacts: art,
		session: &audioMockSession{
			appName: "my/app",
			userID:  "alice#1?x=2",
			id:      "sess/../other",
		},
		invocationID: "inv1",
		agentObj:     &audioMockAgent{name: "agent1"},
	}

	events, err := mgr.FlushCaches(mockCtx, true, false)
	if err != nil {
		t.Fatalf("FlushCaches() unexpected error: %v", err)
	}
	if len(events) != 1 {
		t.Fatalf("len(events) = %d, want 1", len(events))
	}
	gotURI := events[0].Content.Parts[0].FileData.FileURI
	wantURI := "artifact://my%2Fapp/alice%231%3Fx=2/sess%2F..%2Fother/_adk_live/adk_live_audio_storage_input_audio_1700000000000.pcm#1"
	if gotURI != wantURI {
		t.Errorf("FileURI = %q, want %q", gotURI, wantURI)
	}
}
