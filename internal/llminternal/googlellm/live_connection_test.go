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

package googlellm_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
)

// connectFakeLive returns a LiveConnection for model on a fake Live API server,
// and a channel that yields the first frame the server reads after the setup
// exchange.
func connectFakeLive(t *testing.T, backend genai.Backend, model string) (*googlellm.LiveConnection, <-chan []byte) {
	t.Helper()
	frames := make(chan []byte, 1)
	var upgrader websocket.Upgrader
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer close(frames)
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		if _, _, err := conn.ReadMessage(); err != nil {
			return
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
			return
		}
		if _, frame, err := conn.ReadMessage(); err == nil {
			frames <- frame
		}
	}))
	t.Cleanup(ts.Close)

	client, err := genai.NewClient(t.Context(), &genai.ClientConfig{
		Backend:     backend,
		APIKey:      "test-api-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
	})
	if err != nil {
		t.Fatalf("NewClient failed: %v", err)
	}
	session, err := client.Live.Connect(t.Context(), model, &genai.LiveConnectConfig{})
	if err != nil {
		t.Fatalf("Live.Connect failed: %v", err)
	}
	t.Cleanup(func() { _ = session.Close() })
	return googlellm.NewLiveConnection(session, model), frames
}

func TestLiveConnectionRoutesInputByModel(t *testing.T) {
	audio := &genai.Blob{MIMEType: "audio/pcm;rate=16000", Data: []byte{1}}
	image := &genai.Blob{MIMEType: "image/jpeg", Data: []byte{2}}
	text := genai.NewContentFromText("hi", genai.RoleUser)
	twoTexts := genai.NewContentFromParts([]*genai.Part{genai.NewPartFromText("a"), genai.NewPartFromText("b")}, genai.RoleUser)
	inlineImage := genai.NewContentFromParts([]*genai.Part{genai.NewPartFromBytes([]byte{2}, "image/jpeg")}, genai.RoleUser)
	gemini, vertex := genai.BackendGeminiAPI, genai.BackendVertexAI
	testCases := []struct {
		name    string
		backend genai.Backend
		model   string
		input   any
		want    string
	}{
		{"3.x audio", gemini, "gemini-3.8-live", audio, `{"realtimeInput":{"audio":{"data":"AQ==","mimeType":"audio/pcm;rate=16000"}}}`},
		{"3.x image", gemini, "gemini-3.8-live", image, `{"realtimeInput":{"video":{"data":"Ag==","mimeType":"image/jpeg"}}}`},
		{"3.x text", gemini, "gemini-3.8-live", text, `{"realtimeInput":{"text":"hi"}}`},
		{"live translate audio", gemini, "gemini-3.5-live-translate-preview", audio, `{"realtimeInput":{"audio":{"data":"AQ==","mimeType":"audio/pcm;rate=16000"}}}`},
		{"live translate text", gemini, "gemini-3.5-live-translate-preview", text, `{"clientContent":{"turns":[{"parts":[{"text":"hi"}],"role":"user"}],"turnComplete":true}}`},
		{"2.5 audio", gemini, "gemini-2.5-flash-native-audio-latest", audio, `{"realtimeInput":{"mediaChunks":[{"data":"AQ==","mimeType":"audio/pcm;rate=16000"}]}}`},
		{"2.5 image", gemini, "gemini-2.5-flash-native-audio-latest", image, `{"realtimeInput":{"mediaChunks":[{"data":"Ag==","mimeType":"image/jpeg"}]}}`},
		{"2.5 text", gemini, "gemini-2.5-flash-native-audio-latest", text, `{"clientContent":{"turns":[{"parts":[{"text":"hi"}],"role":"user"}],"turnComplete":true}}`},
		{"3.x two text parts", gemini, "gemini-3.8-live", twoTexts, `{"clientContent":{"turns":[{"parts":[{"text":"a"},{"text":"b"}],"role":"user"}],"turnComplete":true}}`},
		{"3.x inline image part", gemini, "gemini-3.8-live", inlineImage, `{"clientContent":{"turns":[{"parts":[{"inlineData":{"data":"Ag==","mimeType":"image/jpeg"}}],"role":"user"}],"turnComplete":true}}`},
		{"3.1 audio", gemini, "gemini-3.1-flash-live-preview", audio, `{"realtimeInput":{"audio":{"data":"AQ==","mimeType":"audio/pcm;rate=16000"}}}`},
		{"3.1 text", gemini, "gemini-3.1-flash-live-preview", text, `{"realtimeInput":{"text":"hi"}}`},
		{"3.1 audio on Vertex AI", vertex, "gemini-3.1-flash-live-preview", audio, `{"realtimeInput":{"audio":{"data":"AQ==","mimeType":"audio/pcm;rate=16000"}}}`},
		{"3.1 text on Vertex AI", vertex, "gemini-3.1-flash-live-preview", text, `{"realtimeInput":{"text":"hi"}}`},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			conn, frames := connectFakeLive(t, tc.backend, tc.model)
			var err error
			if content, ok := tc.input.(*genai.Content); ok {
				err = conn.SendContent(t.Context(), content, false)
			} else {
				err = conn.SendRealtime(t.Context(), tc.input)
			}
			if err != nil {
				t.Fatalf("send failed: %v", err)
			}

			var got, want any
			if err := json.Unmarshal(testutil.AwaitValue(t, frames, "input frame"), &got); err != nil {
				t.Fatalf("decoding the input frame failed: %v", err)
			}
			if err := json.Unmarshal([]byte(tc.want), &want); err != nil {
				t.Fatalf("decoding the wanted frame failed: %v", err)
			}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("sent frame mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Gemini 3.x Live takes realtime blobs on the audio and video fields, which
// carry audio/* and image/* only, so a blob of another type is an error rather
// than a send on the media field.
func TestLiveConnectionRejectsOtherMIMETypesOn3xLive(t *testing.T) {
	conn, frames := connectFakeLive(t, genai.BackendGeminiAPI, "gemini-3.8-live")
	if err := conn.SendRealtime(t.Context(), &genai.Blob{MIMEType: "video/mp4", Data: []byte{3}}); err == nil {
		t.Error("SendRealtime() of a video/mp4 blob succeeded, want an error")
	}
	// The audio blob is the first frame the server reads only if the rejected
	// blob sent nothing and left the connection usable.
	if err := conn.SendRealtime(t.Context(), &genai.Blob{MIMEType: "audio/pcm;rate=16000", Data: []byte{1}}); err != nil {
		t.Fatalf("SendRealtime() of an audio blob after the rejected one failed: %v", err)
	}

	var got, want any
	if err := json.Unmarshal(testutil.AwaitValue(t, frames, "input frame"), &got); err != nil {
		t.Fatalf("decoding the input frame failed: %v", err)
	}
	if err := json.Unmarshal([]byte(`{"realtimeInput":{"audio":{"data":"AQ==","mimeType":"audio/pcm;rate=16000"}}}`), &want); err != nil {
		t.Fatalf("decoding the wanted frame failed: %v", err)
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("first frame after the rejected blob mismatch (-want +got):\n%s", diff)
	}
}

// TestLiveConnectionSendHistoryFiltersInternalParts checks that SendHistory
// strips the parts the live API must not be primed with - internal _adk_live
// artifact references (written by the audio cache manager) and cached audio
// blobs - while leaving text and ordinary file references untouched.
func TestLiveConnectionSendHistoryFiltersInternalParts(t *testing.T) {
	testCases := []struct {
		name string
		// history is what the contents processor hands SendHistory.
		history []*genai.Content
		// want is the turns the live API should be primed with.
		want []*genai.Content
		// wantTurnComplete mirrors whether want ends in a user turn.
		wantTurnComplete bool
		// backend defaults to the Gemini API.
		backend genai.Backend
	}{
		{
			name: "DropsInternalArtifactRefsAndKeepsRest",
			history: []*genai.Content{
				{
					Role: "user",
					Parts: []*genai.Part{
						{Text: "what is in this file?"},
						{FileData: &genai.FileData{FileURI: "artifact://app/user/session/report.pdf#1", MIMEType: "application/pdf"}},
						{FileData: &genai.FileData{FileURI: "artifact://app/user/session/_adk_live/audio_1.pcm#1", MIMEType: "audio/pcm"}},
					},
				},
				{
					Role: "model",
					Parts: []*genai.Part{
						{Text: "a quarterly report"},
					},
				},
			},
			want: []*genai.Content{
				{
					Role: "user",
					Parts: []*genai.Part{
						{Text: "what is in this file?"},
						{FileData: &genai.FileData{FileURI: "artifact://app/user/session/report.pdf#1", MIMEType: "application/pdf"}},
					},
				},
				{
					Role: "model",
					Parts: []*genai.Part{
						{Text: "a quarterly report"},
					},
				},
			},
			wantTurnComplete: false,
		},
		{
			name: "DropsContentLeftEmptyByFiltering",
			history: []*genai.Content{
				{
					Role: "user",
					Parts: []*genai.Part{
						{FileData: &genai.FileData{FileURI: "artifact://app/user/session/_adk_live/audio_1.pcm#1", MIMEType: "audio/pcm"}},
					},
				},
				{
					Role: "user",
					Parts: []*genai.Part{
						{Text: "hello"},
					},
				},
			},
			want: []*genai.Content{
				{
					Role:  "user",
					Parts: []*genai.Part{{Text: "hello"}},
				},
			},
			wantTurnComplete: true,
		},
		{
			// turnComplete has to follow the last surviving turn, not the last
			// turn of the history as it arrived: here the history ends in a
			// model turn that is filtered away, leaving a user turn.
			name: "TurnCompleteFollowsLastSurvivingTurn",
			history: []*genai.Content{
				{
					Role:  "user",
					Parts: []*genai.Part{{Text: "hello"}},
				},
				{
					Role: "model",
					Parts: []*genai.Part{
						{FileData: &genai.FileData{FileURI: "artifact://app/user/session/_adk_live/adk_live_audio_storage_output_audio_1.pcm#0", MIMEType: "audio/pcm"}},
					},
				},
			},
			want: []*genai.Content{
				{
					Role:  "user",
					Parts: []*genai.Part{{Text: "hello"}},
				},
			},
			wantTurnComplete: true,
		},
		{
			name: "DropsInlineAudioButKeepsNonLiveArtifactAudio",
			history: []*genai.Content{
				{
					Role: "user",
					Parts: []*genai.Part{
						{InlineData: &genai.Blob{MIMEType: "audio/pcm", Data: []byte{0x01, 0x02}}},
						{FileData: &genai.FileData{FileURI: "artifact://app/user/session/uploaded.wav#1", MIMEType: "audio/wav"}},
						{Text: "transcribe this"},
					},
				},
			},
			want: []*genai.Content{
				{
					Role: "user",
					Parts: []*genai.Part{
						{FileData: &genai.FileData{FileURI: "artifact://app/user/session/uploaded.wav#1", MIMEType: "audio/wav"}},
						{Text: "transcribe this"},
					},
				},
			},
			wantTurnComplete: true,
		},
		{
			// A text model's thought signatures make the Live API close the
			// connection with 1007, so they are dropped from every part that
			// carries one, while the rest of the part is kept.
			name: "DropsThoughtSignatures",
			history: []*genai.Content{
				{
					Role:  "user",
					Parts: []*genai.Part{{Text: "what is the weather?"}},
				},
				{
					Role: "model",
					Parts: []*genai.Part{
						{Text: "let me check", Thought: true, ThoughtSignature: []byte("sig-thought")},
						{FunctionCall: &genai.FunctionCall{Name: "get_weather", Args: map[string]any{"city": "Paris"}}, ThoughtSignature: []byte("sig-call")},
					},
				},
				{
					Role:  "user",
					Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{Name: "get_weather", Response: map[string]any{"sky": "clear"}}}},
				},
				{
					Role:  "model",
					Parts: []*genai.Part{{Text: "it is clear", ThoughtSignature: []byte("sig-text")}},
				},
			},
			want: []*genai.Content{
				{
					Role:  "user",
					Parts: []*genai.Part{{Text: "what is the weather?"}},
				},
				{
					Role: "model",
					Parts: []*genai.Part{
						{Text: "let me check", Thought: true},
						{FunctionCall: &genai.FunctionCall{Name: "get_weather", Args: map[string]any{"city": "Paris"}}},
					},
				},
				{
					Role:  "user",
					Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{Name: "get_weather", Response: map[string]any{"sky": "clear"}}}},
				},
				{
					Role:  "model",
					Parts: []*genai.Part{{Text: "it is clear"}},
				},
			},
			wantTurnComplete: false,
		},
		{
			// Gemini can put a signature on an empty part of its own, with or
			// without the thought marker. Without the signature it holds
			// nothing, so it is dropped, and so is a turn left empty.
			name: "DropsSignatureOnlyParts",
			history: []*genai.Content{
				{
					Role:  "user",
					Parts: []*genai.Part{{Text: "hello"}},
				},
				{
					Role: "model",
					Parts: []*genai.Part{
						{Text: "hi there"},
						{ThoughtSignature: []byte("sig-trailing")},
					},
				},
				{
					Role:  "model",
					Parts: []*genai.Part{{Thought: true, ThoughtSignature: []byte("sig-marked")}},
				},
				{
					// Metadata that only describes text or media the part
					// does not carry is not content either.
					Role: "model",
					Parts: []*genai.Part{
						{ThoughtSignature: []byte("sig-speech"), SpeechMetadata: &genai.SpeechMetadata{Speaker: "a"}},
						{ThoughtSignature: []byte("sig-video"), VideoMetadata: &genai.VideoMetadata{FPS: new(1.0)}},
						{ThoughtSignature: []byte("sig-media"), MediaResolution: &genai.PartMediaResolution{}, MediaProcessing: genai.MediaProcessingStatic},
					},
				},
			},
			want: []*genai.Content{
				{
					Role:  "user",
					Parts: []*genai.Part{{Text: "hello"}},
				},
				{
					Role:  "model",
					Parts: []*genai.Part{{Text: "hi there"}},
				},
			},
			wantTurnComplete: false,
		},
		{
			// PartMetadata is caller bookkeeping that encodes to nothing when
			// empty, so a signature-only part carrying it is still dropped
			// rather than sent as a bare {} part. With the final model turn
			// gone, the history ends in a user turn and completes it.
			name: "DropsSignatureOnlyPartWithEmptyMetadata",
			history: []*genai.Content{
				{
					Role:  "user",
					Parts: []*genai.Part{{Text: "hello"}},
				},
				{
					Role:  "model",
					Parts: []*genai.Part{{ThoughtSignature: []byte("sig-meta"), PartMetadata: map[string]any{}}},
				},
			},
			want: []*genai.Content{
				{
					Role:  "user",
					Parts: []*genai.Part{{Text: "hello"}},
				},
			},
			wantTurnComplete: true,
		},
		{
			name:    "DropsSignatureOnlyPartWithEmptyMetadataVertex",
			backend: genai.BackendVertexAI,
			history: []*genai.Content{
				{
					Role:  "user",
					Parts: []*genai.Part{{Text: "hello"}},
				},
				{
					Role:  "model",
					Parts: []*genai.Part{{Thought: true, ThoughtSignature: []byte("sig-meta"), PartMetadata: map[string]any{}}},
				},
			},
			want: []*genai.Content{
				{
					Role:  "user",
					Parts: []*genai.Part{{Text: "hello"}},
				},
			},
			wantTurnComplete: true,
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			backend := tc.backend
			if backend == genai.BackendUnspecified {
				backend = genai.BackendGeminiAPI
			}
			conn, frames := connectFakeLive(t, backend, "gemini-2.0-flash-live-001")
			if err := conn.SendHistory(t.Context(), tc.history); err != nil {
				t.Fatalf("SendHistory failed: %v", err)
			}
			msg := &genai.LiveClientMessage{}
			if err := json.Unmarshal(testutil.AwaitValue(t, frames, "history frame"), msg); err != nil {
				t.Fatalf("decoding the history frame failed: %v", err)
			}
			if msg.ClientContent == nil {
				t.Fatalf("SendHistory sent %+v, want a clientContent message", msg)
			}
			if diff := cmp.Diff(tc.want, msg.ClientContent.Turns); diff != "" {
				t.Errorf("SendHistory sent unexpected turns (-want +got):\n%s", diff)
			}
			if got := msg.ClientContent.TurnComplete; got != tc.wantTurnComplete {
				t.Errorf("SendHistory sent turnComplete=%t, want %t", got, tc.wantTurnComplete)
			}
		})
	}
}

// TestLiveConnectionSendHistoryKeepsSessionSignatures checks that dropping
// thought signatures from the live history leaves the caller's contents alone:
// they are the session's events, and later text turns still need the
// signatures. It also checks the wire frame, not only the decoded turns, so a
// signature cannot reach the Live API under another encoding.
func TestLiveConnectionSendHistoryKeepsSessionSignatures(t *testing.T) {
	conn, frames := connectFakeLive(t, genai.BackendGeminiAPI, "gemini-2.0-flash-live-001")
	callPart := &genai.Part{
		FunctionCall:     &genai.FunctionCall{Name: "get_weather"},
		ThoughtSignature: []byte("sig-call"),
	}
	history := []*genai.Content{
		{Role: "user", Parts: []*genai.Part{{Text: "weather?"}}},
		{Role: "model", Parts: []*genai.Part{callPart}},
	}
	if err := conn.SendHistory(t.Context(), history); err != nil {
		t.Fatalf("SendHistory failed: %v", err)
	}
	raw := testutil.AwaitValue(t, frames, "history frame")
	if strings.Contains(string(raw), "thoughtSignature") || strings.Contains(string(raw), "thought_signature") {
		t.Errorf("SendHistory sent a thought signature to the Live API: %s", raw)
	}
	if got := string(callPart.ThoughtSignature); got != "sig-call" {
		t.Errorf("SendHistory changed the caller's part: ThoughtSignature = %q, want %q", got, "sig-call")
	}
	if history[1].Parts[0] != callPart {
		t.Error("SendHistory replaced a part in the caller's history")
	}
}

// TestLiveConnectionSendHistoryAllFiltered checks that a history made up
// entirely of internal parts sends nothing at all, rather than an empty turn.
func TestLiveConnectionSendHistoryAllFiltered(t *testing.T) {
	conn, frames := connectFakeLive(t, genai.BackendGeminiAPI, "gemini-2.0-flash-live-001")
	history := []*genai.Content{
		nil,
		{
			Role: "user",
			Parts: []*genai.Part{
				nil,
				{FileData: &genai.FileData{FileURI: "artifact://app/user/session/_adk_live/audio_1.pcm#1", MIMEType: "audio/pcm"}},
				{InlineData: &genai.Blob{MIMEType: "audio/pcm", Data: []byte{0x01}}},
			},
		},
	}
	if err := conn.SendHistory(t.Context(), history); err != nil {
		t.Fatalf("SendHistory failed: %v", err)
	}
	select {
	case raw, ok := <-frames:
		if ok {
			t.Errorf("SendHistory sent %s, want no frame", raw)
		}
	case <-time.After(500 * time.Millisecond):
	}
}

// connectFakeLiveServing returns a LiveConnection on a fake Live API server
// that sends messages, in order, right after the setup exchange. The
// setupComplete response has already been received.
func connectFakeLiveServing(t *testing.T, messages ...string) *googlellm.LiveConnection {
	t.Helper()
	return connectFakeLiveServingWithSetupComplete(t, `{"setupComplete":{}}`, messages...)
}

// connectFakeLiveServingWithSetupComplete is connectFakeLiveServing with the
// server's answer to the setup message given as setupComplete.
func connectFakeLiveServingWithSetupComplete(t *testing.T, setupComplete string, messages ...string) *googlellm.LiveConnection {
	t.Helper()
	var upgrader websocket.Upgrader
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		if _, _, err := conn.ReadMessage(); err != nil {
			return
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(setupComplete)); err != nil {
			return
		}
		for _, m := range messages {
			if err := conn.WriteMessage(websocket.TextMessage, []byte(m)); err != nil {
				return
			}
		}
		// Keep the socket open until the client goes away.
		_, _, _ = conn.ReadMessage()
	}))
	t.Cleanup(ts.Close)

	client, err := genai.NewClient(t.Context(), &genai.ClientConfig{
		Backend:     genai.BackendGeminiAPI,
		APIKey:      "test-api-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
	})
	if err != nil {
		t.Fatalf("NewClient failed: %v", err)
	}
	session, err := client.Live.Connect(t.Context(), "gemini-live-2.5-flash-preview", &genai.LiveConnectConfig{})
	if err != nil {
		t.Fatalf("Live.Connect failed: %v", err)
	}
	t.Cleanup(func() { _ = session.Close() })
	conn := googlellm.NewLiveConnection(session, "gemini-live-2.5-flash-preview")
	// Connect does not consume setupComplete, so Recv returns it first as an
	// empty response.
	if _, err := conn.Recv(t.Context()); err != nil {
		t.Fatalf("Recv of setupComplete failed: %v", err)
	}
	return conn
}

const liveUsageJSON = `"usageMetadata":{` +
	`"promptTokenCount":174,"cachedContentTokenCount":20,"responseTokenCount":146,` +
	`"toolUsePromptTokenCount":7,"thoughtsTokenCount":31,"totalTokenCount":358,` +
	`"promptTokensDetails":[{"modality":"AUDIO","tokenCount":174}],` +
	`"cacheTokensDetails":[{"modality":"TEXT","tokenCount":20}],` +
	`"responseTokensDetails":[{"modality":"AUDIO","tokenCount":146}],` +
	`"toolUsePromptTokensDetails":[{"modality":"TEXT","tokenCount":7}],` +
	`"trafficType":"ON_DEMAND"}`

// wantLiveUsage is liveUsageJSON as GenerateContent usage: the Live API's
// response* fields become candidates*.
var wantLiveUsage = &genai.GenerateContentResponseUsageMetadata{
	PromptTokenCount:           174,
	CachedContentTokenCount:    20,
	CandidatesTokenCount:       146,
	ToolUsePromptTokenCount:    7,
	ThoughtsTokenCount:         31,
	TotalTokenCount:            358,
	PromptTokensDetails:        []*genai.ModalityTokenCount{{Modality: genai.MediaModalityAudio, TokenCount: 174}},
	CacheTokensDetails:         []*genai.ModalityTokenCount{{Modality: genai.MediaModalityText, TokenCount: 20}},
	CandidatesTokensDetails:    []*genai.ModalityTokenCount{{Modality: genai.MediaModalityAudio, TokenCount: 146}},
	ToolUsePromptTokensDetails: []*genai.ModalityTokenCount{{Modality: genai.MediaModalityText, TokenCount: 7}},
	TrafficType:                genai.TrafficTypeOnDemand,
}

func TestLiveConnectionRecvCarriesUsageMetadata(t *testing.T) {
	tests := []struct {
		name    string
		message string
		// want is the response Recv returns for message, UsageMetadata aside.
		want *model.LLMResponse
	}{
		{
			name:    "usage only",
			message: `{` + liveUsageJSON + `}`,
			want:    &model.LLMResponse{},
		},
		{
			name:    "usage with turn complete",
			message: `{"serverContent":{"turnComplete":true},` + liveUsageJSON + `}`,
			want:    &model.LLMResponse{TurnComplete: true},
		},
		{
			name:    "usage with session resumption update",
			message: `{"sessionResumptionUpdate":{"newHandle":"h1","resumable":true},` + liveUsageJSON + `}`,
			want:    &model.LLMResponse{SessionResumptionHandle: "h1"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			conn := connectFakeLiveServing(t, tc.message)
			got, err := conn.Recv(t.Context())
			if err != nil {
				t.Fatalf("Recv failed: %v", err)
			}
			want := *tc.want
			want.UsageMetadata = wantLiveUsage
			if diff := cmp.Diff(&want, got); diff != "" {
				t.Errorf("Recv mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// When a turn ends with buffered transcriptions, the usage stays on the
// turn-complete response, which Recv delivers after the transcriptions.
func TestLiveConnectionRecvKeepsUsageOnBufferedTurnComplete(t *testing.T) {
	conn := connectFakeLiveServing(t,
		`{"serverContent":{"outputTranscription":{"text":"hello"}}}`,
		`{"serverContent":{"turnComplete":true},`+liveUsageJSON+`}`,
	)
	var got []*model.LLMResponse
	for range 3 {
		resp, err := conn.Recv(t.Context())
		if err != nil {
			t.Fatalf("Recv failed: %v", err)
		}
		got = append(got, resp)
	}
	want := []*model.LLMResponse{
		{OutputTranscription: &genai.Transcription{Text: "hello"}, Partial: true},
		{OutputTranscription: &genai.Transcription{Text: "hello", Finished: true}},
		{TurnComplete: true, UsageMetadata: wantLiveUsage},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Recv sequence mismatch (-want +got):\n%s", diff)
	}
}

// Recv stamps the identifier from the connection's setupComplete on every
// response, including the ones it buffers when a turn ends. The test fails if
// the stamp is dropped from Recv, or moved before the return of a buffered
// response.
func TestLiveConnectionRecvStampsLiveSessionID(t *testing.T) {
	t.Run("session id from setupComplete stamped on every response kind", func(t *testing.T) {
		conn := connectFakeLiveServingWithSetupComplete(t,
			`{"setupComplete":{"sessionId":"live-sess-42"}}`,
			`{"sessionResumptionUpdate":{"newHandle":"h-1","resumable":true}}`,
			`{"toolCall":{"functionCalls":[{"id":"c-1","name":"fn","args":{}}]}}`,
			`{"serverContent":{"inputTranscription":{"text":"in-txt"},"outputTranscription":{"text":"out-txt"}}}`,
			`{"serverContent":{"turnComplete":true}}`,
		)
		var got []*model.LLMResponse
		for range 6 {
			resp, err := conn.Recv(t.Context())
			if err != nil {
				t.Fatalf("Recv failed: %v", err)
			}
			got = append(got, resp)
		}
		want := []*model.LLMResponse{
			{SessionResumptionHandle: "h-1", LiveSessionID: "live-sess-42"},
			{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{
					{FunctionCall: &genai.FunctionCall{ID: "c-1", Name: "fn", Args: map[string]any{}}},
				}},
				LiveSessionID: "live-sess-42",
			},
			{
				InputTranscription:  &genai.Transcription{Text: "in-txt"},
				OutputTranscription: &genai.Transcription{Text: "out-txt"},
				Partial:             true,
				LiveSessionID:       "live-sess-42",
			},
			{InputTranscription: &genai.Transcription{Text: "in-txt", Finished: true}, LiveSessionID: "live-sess-42"},
			{OutputTranscription: &genai.Transcription{Text: "out-txt", Finished: true}, LiveSessionID: "live-sess-42"},
			{TurnComplete: true, LiveSessionID: "live-sess-42"},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Recv sequence mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("empty setupComplete leaves LiveSessionID empty", func(t *testing.T) {
		conn := connectFakeLiveServingWithSetupComplete(t,
			`{"setupComplete":{}}`,
			`{"serverContent":{"modelTurn":{"parts":[{"text":"hi"}],"role":"model"},"turnComplete":true}}`,
		)
		got, err := conn.Recv(t.Context())
		if err != nil {
			t.Fatalf("Recv failed: %v", err)
		}
		if got.LiveSessionID != "" {
			t.Errorf("Recv LiveSessionID = %q, want \"\"", got.LiveSessionID)
		}
	})
}

func TestLiveConnectionSendAudioStreamEnd(t *testing.T) {
	conn, frames := connectFakeLive(t, genai.BackendGeminiAPI, "gemini-2.5-flash-native-audio-latest")
	if err := conn.SendAudioStreamEnd(t.Context()); err != nil {
		t.Fatalf("SendAudioStreamEnd() failed: %v", err)
	}

	var raw []byte
	select {
	case raw = <-frames:
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for audioStreamEnd frame")
	}

	var got map[string]any
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatalf("decoding sent frame failed: %v", err)
	}
	want := map[string]any{
		"realtimeInput": map[string]any{
			"audioStreamEnd": true,
		},
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("sent frame mismatch (-want +got):\n%s", diff)
	}
}

func TestLiveConnectionRecvGoAway(t *testing.T) {
	const setupWithSessionID = `{"setupComplete":{"sessionId":"live-s1"}}`
	const trailingGuardFrame = `{"serverContent":{"turnComplete":true}}`

	tests := []struct {
		name     string
		messages []string
		want     []*model.LLMResponse
	}{
		{
			name:     "standalone goAway",
			messages: []string{`{"goAway":{"timeLeft":"5s"}}`},
			want: []*model.LLMResponse{
				{
					GoAway:        &genai.LiveServerGoAway{TimeLeft: 5 * time.Second},
					LiveSessionID: "live-s1",
				},
			},
		},
		{
			name:     "co-occurring sessionResumptionUpdate and goAway",
			messages: []string{`{"sessionResumptionUpdate":{"newHandle":"h-co","resumable":true},"goAway":{"timeLeft":"3s"}}`},
			want: []*model.LLMResponse{
				{
					SessionResumptionHandle: "h-co",
					LiveSessionID:           "live-s1",
				},
				{
					GoAway:        &genai.LiveServerGoAway{TimeLeft: 3 * time.Second},
					LiveSessionID: "live-s1",
				},
			},
		},
		{
			name: "co-occurring serverContent with transcription turnComplete and goAway",
			messages: []string{
				`{"serverContent":{"outputTranscription":{"text":"bye"}}}`,
				`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"bye"}]},"turnComplete":true},"goAway":{"timeLeft":"2s"}}`,
			},
			want: []*model.LLMResponse{
				{
					OutputTranscription: &genai.Transcription{Text: "bye"},
					Partial:             true,
					LiveSessionID:       "live-s1",
				},
				{
					OutputTranscription: &genai.Transcription{Text: "bye", Finished: true},
					LiveSessionID:       "live-s1",
				},
				{
					Content: &genai.Content{
						Role:  "model",
						Parts: []*genai.Part{{Text: "bye"}},
					},
					LiveSessionID: "live-s1",
				},
				{
					TurnComplete:  true,
					LiveSessionID: "live-s1",
				},
				{
					GoAway:        &genai.LiveServerGoAway{TimeLeft: 2 * time.Second},
					LiveSessionID: "live-s1",
				},
			},
		},
		{
			name:     "co-occurring serverContent and goAway",
			messages: []string{`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"hello"}]},"turnComplete":true},"goAway":{"timeLeft":"2s"}}`},
			want: []*model.LLMResponse{
				{
					Content: &genai.Content{
						Role:  "model",
						Parts: []*genai.Part{{Text: "hello"}},
					},
					LiveSessionID: "live-s1",
				},
				{
					TurnComplete:  true,
					LiveSessionID: "live-s1",
				},
				{
					GoAway:        &genai.LiveServerGoAway{TimeLeft: 2 * time.Second},
					LiveSessionID: "live-s1",
				},
			},
		},
		{
			name:     "co-occurring toolCall and goAway",
			messages: []string{`{"toolCall":{"functionCalls":[{"id":"fc-1","name":"fn","args":{}}]},"goAway":{"timeLeft":"1s"}}`},
			want: []*model.LLMResponse{
				{
					Content: &genai.Content{
						Role: "model",
						Parts: []*genai.Part{
							{FunctionCall: &genai.FunctionCall{ID: "fc-1", Name: "fn", Args: map[string]any{}}},
						},
					},
					LiveSessionID: "live-s1",
				},
				{
					GoAway:        &genai.LiveServerGoAway{TimeLeft: 1 * time.Second},
					LiveSessionID: "live-s1",
				},
			},
		},
		{
			name:     "co-occurring usageMetadata and goAway",
			messages: []string{`{"usageMetadata":{"promptTokenCount":4,"responseTokenCount":2,"totalTokenCount":6},"goAway":{"timeLeft":"4s"}}`},
			want: []*model.LLMResponse{
				{
					UsageMetadata: &genai.GenerateContentResponseUsageMetadata{
						PromptTokenCount:     4,
						CandidatesTokenCount: 2,
						TotalTokenCount:      6,
					},
					LiveSessionID: "live-s1",
				},
				{
					GoAway:        &genai.LiveServerGoAway{TimeLeft: 4 * time.Second},
					LiveSessionID: "live-s1",
				},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			frames := append(append([]string(nil), tc.messages...), trailingGuardFrame)
			conn := connectFakeLiveServingWithSetupComplete(t, setupWithSessionID, frames...)
			got := make([]*model.LLMResponse, 0, len(tc.want))
			for i := range len(tc.want) {
				resp, err := conn.Recv(t.Context())
				if err != nil {
					t.Fatalf("Recv(%d) failed: %v", i, err)
				}
				got = append(got, resp)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("Recv sequence mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func connectFakeLiveServingBackendModel(t *testing.T, backend genai.Backend, modelName, setupComplete string, messages ...string) *googlellm.LiveConnection {
	t.Helper()
	const eofFrame = `{"sessionResumptionUpdate":{"newHandle":"__eof__"}}`
	const guardFrame = `{"sessionResumptionUpdate":{"newHandle":"__guard__"}}`
	wireFrames := make([]string, 0, len(messages)+5)
	wireFrames = append(wireFrames, messages...)
	wireFrames = append(wireFrames, eofFrame, guardFrame, guardFrame, guardFrame, guardFrame)

	var upgrader websocket.Upgrader
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		if _, _, err := conn.ReadMessage(); err != nil {
			return
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(setupComplete)); err != nil {
			return
		}
		for _, m := range wireFrames {
			if err := conn.WriteMessage(websocket.TextMessage, []byte(m)); err != nil {
				return
			}
		}
		_, _, _ = conn.ReadMessage()
	}))
	t.Cleanup(ts.Close)

	client, err := genai.NewClient(t.Context(), &genai.ClientConfig{
		Backend:     backend,
		APIKey:      "test-api-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
	})
	if err != nil {
		t.Fatalf("NewClient failed: %v", err)
	}
	session, err := client.Live.Connect(t.Context(), modelName, &genai.LiveConnectConfig{})
	if err != nil {
		t.Fatalf("Live.Connect failed: %v", err)
	}
	t.Cleanup(func() { _ = session.Close() })
	conn := googlellm.NewLiveConnection(session, modelName)
	if _, err := conn.Recv(t.Context()); err != nil {
		t.Fatalf("Recv of setupComplete failed: %v", err)
	}
	return conn
}

func assertRecvSequence(t *testing.T, conn *googlellm.LiveConnection, sessionID string, want []*model.LLMResponse) {
	t.Helper()
	wantWithEOF := make([]*model.LLMResponse, 0, len(want)+1)
	wantWithEOF = append(wantWithEOF, want...)
	wantWithEOF = append(wantWithEOF, &model.LLMResponse{
		SessionResumptionHandle: "__eof__",
		LiveSessionID:           sessionID,
	})
	got := make([]*model.LLMResponse, 0, len(wantWithEOF))
	for i := range wantWithEOF {
		resp, err := conn.Recv(t.Context())
		if err != nil {
			t.Fatalf("Recv(%d) failed: %v", i, err)
		}
		got = append(got, resp)
	}
	if diff := cmp.Diff(wantWithEOF, got); diff != "" {
		t.Errorf("Recv sequence mismatch (-want +got):\n%s", diff)
	}
}

func TestLiveConnectionRecvVoiceActivityAndCoOccurrence(t *testing.T) {
	const setupWithSessionID = `{"setupComplete":{"sessionId":"live-s1"}}`

	tests := []struct {
		name     string
		backend  genai.Backend
		messages []string
		want     []*model.LLMResponse
	}{
		{
			name:     "standalone Gemini API voiceActivityType",
			backend:  genai.BackendGeminiAPI,
			messages: []string{`{"voiceActivity":{"voiceActivityType":"ACTIVITY_END","audioOffset":"2s"}}`},
			want: []*model.LLMResponse{
				{
					VoiceActivity: &genai.VoiceActivity{
						VoiceActivityType: genai.VoiceActivityTypeActivityEnd,
						AudioOffset:       2 * time.Second,
					},
					LiveSessionID: "live-s1",
				},
			},
		},
		{
			name:     "standalone Vertex AI type",
			backend:  genai.BackendVertexAI,
			messages: []string{`{"voiceActivity":{"type":"ACTIVITY_END","audioOffset":"2s"}}`},
			want: []*model.LLMResponse{
				{
					VoiceActivity: &genai.VoiceActivity{
						VoiceActivityType: genai.VoiceActivityTypeActivityEnd,
						AudioOffset:       2 * time.Second,
					},
					LiveSessionID: "live-s1",
				},
			},
		},
		{
			name:     "empty voiceActivity",
			backend:  genai.BackendGeminiAPI,
			messages: []string{`{"voiceActivity":{}}`},
			want: []*model.LLMResponse{
				{
					VoiceActivity: &genai.VoiceActivity{},
					LiveSessionID: "live-s1",
				},
			},
		},
		{
			name:    "co-occurring sessionResumptionUpdate voiceActivity and goAway",
			backend: genai.BackendGeminiAPI,
			messages: []string{
				`{"sessionResumptionUpdate":{"newHandle":"h-1","resumable":true},"voiceActivity":{"voiceActivityType":"ACTIVITY_START","audioOffset":"0.5s"},"goAway":{"timeLeft":"3s"}}`,
			},
			want: []*model.LLMResponse{
				{
					SessionResumptionHandle: "h-1",
					LiveSessionID:           "live-s1",
				},
				{
					VoiceActivity: &genai.VoiceActivity{
						VoiceActivityType: genai.VoiceActivityTypeActivityStart,
						AudioOffset:       500 * time.Millisecond,
					},
					LiveSessionID: "live-s1",
				},
				{
					GoAway:        &genai.LiveServerGoAway{TimeLeft: 3 * time.Second},
					LiveSessionID: "live-s1",
				},
			},
		},
		{
			name:    "co-occurring serverContent with flushed transcription voiceActivity and goAway",
			backend: genai.BackendGeminiAPI,
			messages: []string{
				`{"serverContent":{"outputTranscription":{"text":"hi"}}}`,
				`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"ok"}]},"turnComplete":true},"voiceActivity":{"voiceActivityType":"ACTIVITY_END","audioOffset":"1.5s"},"goAway":{"timeLeft":"1s"}}`,
			},
			want: []*model.LLMResponse{
				{
					OutputTranscription: &genai.Transcription{Text: "hi"},
					Partial:             true,
					LiveSessionID:       "live-s1",
				},
				{
					OutputTranscription: &genai.Transcription{Text: "hi", Finished: true},
					LiveSessionID:       "live-s1",
				},
				{
					Content: &genai.Content{
						Role:  "model",
						Parts: []*genai.Part{{Text: "ok"}},
					},
					LiveSessionID: "live-s1",
				},
				{
					TurnComplete:  true,
					LiveSessionID: "live-s1",
				},
				{
					VoiceActivity: &genai.VoiceActivity{
						VoiceActivityType: genai.VoiceActivityTypeActivityEnd,
						AudioOffset:       1500 * time.Millisecond,
					},
					LiveSessionID: "live-s1",
				},
				{
					GoAway:        &genai.LiveServerGoAway{TimeLeft: time.Second},
					LiveSessionID: "live-s1",
				},
			},
		},
		{
			name:    "co-occurring toolCall voiceActivity and goAway",
			backend: genai.BackendGeminiAPI,
			messages: []string{
				`{"toolCall":{"functionCalls":[{"id":"fc-1","name":"fn","args":{}}]},"voiceActivity":{"voiceActivityType":"ACTIVITY_START","audioOffset":"0.5s"},"goAway":{"timeLeft":"2s"}}`,
			},
			want: []*model.LLMResponse{
				{
					Content: &genai.Content{
						Role: "model",
						Parts: []*genai.Part{
							{FunctionCall: &genai.FunctionCall{ID: "fc-1", Name: "fn", Args: map[string]any{}}},
						},
					},
					LiveSessionID: "live-s1",
				},
				{
					VoiceActivity: &genai.VoiceActivity{
						VoiceActivityType: genai.VoiceActivityTypeActivityStart,
						AudioOffset:       500 * time.Millisecond,
					},
					LiveSessionID: "live-s1",
				},
				{
					GoAway:        &genai.LiveServerGoAway{TimeLeft: 2 * time.Second},
					LiveSessionID: "live-s1",
				},
			},
		},
		{
			name:    "co-occurring usageMetadata voiceActivity and goAway",
			backend: genai.BackendGeminiAPI,
			messages: []string{
				`{` + liveUsageJSON + `,"voiceActivity":{"voiceActivityType":"ACTIVITY_END","audioOffset":"1s"},"goAway":{"timeLeft":"4s"}}`,
			},
			want: []*model.LLMResponse{
				{
					UsageMetadata: wantLiveUsage,
					LiveSessionID: "live-s1",
				},
				{
					VoiceActivity: &genai.VoiceActivity{
						VoiceActivityType: genai.VoiceActivityTypeActivityEnd,
						AudioOffset:       time.Second,
					},
					LiveSessionID: "live-s1",
				},
				{
					GoAway:        &genai.LiveServerGoAway{TimeLeft: 4 * time.Second},
					LiveSessionID: "live-s1",
				},
			},
		},
		{
			name:    "co-occurring non-terminal serverContent and sessionResumptionUpdate",
			backend: genai.BackendGeminiAPI,
			messages: []string{
				`{"serverContent":{"inputTranscription":{"text":"hi"}},"sessionResumptionUpdate":{"newHandle":"h-nonterm"}}`,
			},
			want: []*model.LLMResponse{
				{
					SessionResumptionHandle: "h-nonterm",
					LiveSessionID:           "live-s1",
				},
				{
					InputTranscription: &genai.Transcription{Text: "hi"},
					Partial:            true,
					LiveSessionID:      "live-s1",
				},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			conn := connectFakeLiveServingBackendModel(t, tc.backend, "gemini-live-2.5-flash-preview", setupWithSessionID, tc.messages...)
			assertRecvSequence(t, conn, "live-s1", tc.want)
		})
	}
}

func TestLiveConnectionRecvTranscriptionLifecycleAndEdges(t *testing.T) {
	const setupWithSessionID = `{"setupComplete":{"sessionId":"live-s1"}}`
	connect25 := func(t *testing.T, messages ...string) *googlellm.LiveConnection {
		t.Helper()
		return connectFakeLiveServingBackendModel(t, genai.BackendGeminiAPI, "gemini-live-2.5-flash-preview", setupWithSessionID, messages...)
	}

	t.Run("unfinished empty transcriptions ignored and leave accumulators empty", func(t *testing.T) {
		conn := connect25(t,
			`{"serverContent":{"inputTranscription":{"text":""},"outputTranscription":{"text":""}}}`,
			`{"serverContent":{"turnComplete":true}}`,
		)
		want := []*model.LLMResponse{
			{LiveSessionID: "live-s1"},
			{TurnComplete: true, LiveSessionID: "live-s1"},
		}
		assertRecvSequence(t, conn, "live-s1", want)
	})

	t.Run("finished with empty incoming text returns accumulated and resets", func(t *testing.T) {
		conn := connect25(t,
			`{"serverContent":{"inputTranscription":{"text":"hel"}}}`,
			`{"serverContent":{"inputTranscription":{"text":"lo"}}}`,
			`{"serverContent":{"inputTranscription":{"text":"","finished":true}}}`,
			`{"serverContent":{"turnComplete":true}}`,
		)
		want := []*model.LLMResponse{
			{InputTranscription: &genai.Transcription{Text: "hel"}, Partial: true, LiveSessionID: "live-s1"},
			{InputTranscription: &genai.Transcription{Text: "lo"}, Partial: true, LiveSessionID: "live-s1"},
			{InputTranscription: &genai.Transcription{Text: "hello", Finished: true}, LiveSessionID: "live-s1"},
			{TurnComplete: true, LiveSessionID: "live-s1"},
		}
		assertRecvSequence(t, conn, "live-s1", want)
	})

	t.Run("finished with incoming equal to accumulated deduplicates", func(t *testing.T) {
		conn := connect25(t,
			`{"serverContent":{"inputTranscription":{"text":"hello"}}}`,
			`{"serverContent":{"inputTranscription":{"text":" there"}}}`,
			`{"serverContent":{"inputTranscription":{"text":"hello there","finished":true}}}`,
			`{"serverContent":{"outputTranscription":{"text":"hello"}}}`,
			`{"serverContent":{"outputTranscription":{"text":" there"}}}`,
			`{"serverContent":{"outputTranscription":{"text":"hello there","finished":true}}}`,
			`{"serverContent":{"turnComplete":true}}`,
		)
		want := []*model.LLMResponse{
			{InputTranscription: &genai.Transcription{Text: "hello"}, Partial: true, LiveSessionID: "live-s1"},
			{InputTranscription: &genai.Transcription{Text: " there"}, Partial: true, LiveSessionID: "live-s1"},
			{InputTranscription: &genai.Transcription{Text: "hello there", Finished: true}, LiveSessionID: "live-s1"},
			{OutputTranscription: &genai.Transcription{Text: "hello"}, Partial: true, LiveSessionID: "live-s1"},
			{OutputTranscription: &genai.Transcription{Text: " there"}, Partial: true, LiveSessionID: "live-s1"},
			{OutputTranscription: &genai.Transcription{Text: "hello there", Finished: true}, LiveSessionID: "live-s1"},
			{TurnComplete: true, LiveSessionID: "live-s1"},
		}
		assertRecvSequence(t, conn, "live-s1", want)
	})

	t.Run("finished with new incoming suffix appends to accumulated", func(t *testing.T) {
		conn := connect25(t,
			`{"serverContent":{"outputTranscription":{"text":"hello "}}}`,
			`{"serverContent":{"outputTranscription":{"text":"world","finished":true}}}`,
			`{"serverContent":{"turnComplete":true}}`,
		)
		want := []*model.LLMResponse{
			{OutputTranscription: &genai.Transcription{Text: "hello "}, Partial: true, LiveSessionID: "live-s1"},
			{OutputTranscription: &genai.Transcription{Text: "hello world", Finished: true}, LiveSessionID: "live-s1"},
			{TurnComplete: true, LiveSessionID: "live-s1"},
		}
		assertRecvSequence(t, conn, "live-s1", want)
	})

	t.Run("finished with empty accumulators emits empty finished transcription", func(t *testing.T) {
		conn := connect25(t,
			`{"serverContent":{"inputTranscription":{"finished":true}}}`,
			`{"serverContent":{"outputTranscription":{"finished":true}}}`,
		)
		want := []*model.LLMResponse{
			{InputTranscription: &genai.Transcription{Text: "", Finished: true}, LiveSessionID: "live-s1"},
			{OutputTranscription: &genai.Transcription{Text: "", Finished: true}, LiveSessionID: "live-s1"},
		}
		assertRecvSequence(t, conn, "live-s1", want)
	})

	t.Run("generationComplete flushes accumulators and omits trailing empty response", func(t *testing.T) {
		conn := connect25(t,
			`{"serverContent":{"inputTranscription":{"text":"in-1"}}}`,
			`{"serverContent":{"outputTranscription":{"text":"out-1"}}}`,
			`{"serverContent":{"generationComplete":true}}`,
			`{"serverContent":{"turnComplete":true}}`,
		)
		want := []*model.LLMResponse{
			{InputTranscription: &genai.Transcription{Text: "in-1"}, Partial: true, LiveSessionID: "live-s1"},
			{OutputTranscription: &genai.Transcription{Text: "out-1"}, Partial: true, LiveSessionID: "live-s1"},
			{InputTranscription: &genai.Transcription{Text: "in-1", Finished: true}, LiveSessionID: "live-s1"},
			{OutputTranscription: &genai.Transcription{Text: "out-1", Finished: true}, LiveSessionID: "live-s1"},
			{TurnComplete: true, LiveSessionID: "live-s1"},
		}
		assertRecvSequence(t, conn, "live-s1", want)
	})

	t.Run("generationComplete with empty accumulators returns single empty response", func(t *testing.T) {
		conn := connect25(t,
			`{"serverContent":{"generationComplete":true}}`,
		)
		want := []*model.LLMResponse{
			{LiveSessionID: "live-s1"},
		}
		assertRecvSequence(t, conn, "live-s1", want)
	})

	t.Run("generationComplete with usageMetadata yields flushed transcriptions then usage", func(t *testing.T) {
		conn := connect25(t,
			`{"serverContent":{"inputTranscription":{"text":"in-u"}}}`,
			`{"serverContent":{"generationComplete":true},`+liveUsageJSON+`}`,
		)
		want := []*model.LLMResponse{
			{InputTranscription: &genai.Transcription{Text: "in-u"}, Partial: true, LiveSessionID: "live-s1"},
			{InputTranscription: &genai.Transcription{Text: "in-u", Finished: true}, LiveSessionID: "live-s1"},
			{UsageMetadata: wantLiveUsage, LiveSessionID: "live-s1"},
		}
		assertRecvSequence(t, conn, "live-s1", want)
	})

	t.Run("multi-field serverContent isolates transcriptions", func(t *testing.T) {
		conn := connect25(t,
			`{"serverContent":{"inputTranscription":{"text":"hi"},"turnComplete":true}}`,
			`{"serverContent":{"inputTranscription":{"text":"u","finished":true},"outputTranscription":{"text":"m","finished":true}}}`,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"inlineData":{"mimeType":"audio/pcm","data":"AAAA"}}]},"inputTranscription":{"text":"u2"}}}`,
			`{"serverContent":{"turnComplete":true}}`,
		)
		want := []*model.LLMResponse{
			{InputTranscription: &genai.Transcription{Text: "hi"}, Partial: true, LiveSessionID: "live-s1"},
			{InputTranscription: &genai.Transcription{Text: "hi", Finished: true}, LiveSessionID: "live-s1"},
			{TurnComplete: true, LiveSessionID: "live-s1"},
			{InputTranscription: &genai.Transcription{Text: "u", Finished: true}, LiveSessionID: "live-s1"},
			{OutputTranscription: &genai.Transcription{Text: "m", Finished: true}, LiveSessionID: "live-s1"},
			{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{InlineData: &genai.Blob{MIMEType: "audio/pcm", Data: []byte{0, 0, 0}}}},
				},
				LiveSessionID: "live-s1",
			},
			{InputTranscription: &genai.Transcription{Text: "u2"}, Partial: true, LiveSessionID: "live-s1"},
			{InputTranscription: &genai.Transcription{Text: "u2", Finished: true}, LiveSessionID: "live-s1"},
			{TurnComplete: true, LiveSessionID: "live-s1"},
		}
		assertRecvSequence(t, conn, "live-s1", want)
	})

	t.Run("gemini 3.x splits single-frame input and output transcriptions", func(t *testing.T) {
		conn := connectFakeLiveServingBackendModel(t, genai.BackendGeminiAPI, "gemini-3.1-flash-live-preview", setupWithSessionID,
			`{"serverContent":{"inputTranscription":{"text":"hi"},"outputTranscription":{"text":"hello"}}}`,
		)
		want := []*model.LLMResponse{
			{InputTranscription: &genai.Transcription{Text: "hi", Finished: true}, LiveSessionID: "live-s1"},
			{OutputTranscription: &genai.Transcription{Text: "hello"}, Partial: true, LiveSessionID: "live-s1"},
		}
		assertRecvSequence(t, conn, "live-s1", want)
	})

	t.Run("partless modelTurn and empty toolCall preserve Content nil and grounding", func(t *testing.T) {
		conn := connect25(t,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[]}}}`,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[]},"groundingMetadata":{"webSearchQueries":["q-partless"]}}}`,
			`{"toolCall":{"functionCalls":[]}}`,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[]},"inputTranscription":{"text":"in-p"},"outputTranscription":{"text":"out-p"}}}`,
			`{"serverContent":{"turnComplete":true}}`,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"thinking"}]},"groundingMetadata":{"webSearchQueries":["q-combo"]}},"toolCall":{"functionCalls":[null,{"id":"fc-c","name":"act","args":{}}]}}`,
			`{"serverContent":{"turnComplete":true}}`,
		)
		want := []*model.LLMResponse{
			{LiveSessionID: "live-s1"},
			{
				GroundingMetadata: &genai.GroundingMetadata{WebSearchQueries: []string{"q-partless"}},
				LiveSessionID:     "live-s1",
			},
			{LiveSessionID: "live-s1"},
			{
				InputTranscription:  &genai.Transcription{Text: "in-p"},
				OutputTranscription: &genai.Transcription{Text: "out-p"},
				Partial:             true,
				LiveSessionID:       "live-s1",
			},
			{InputTranscription: &genai.Transcription{Text: "in-p", Finished: true}, LiveSessionID: "live-s1"},
			{OutputTranscription: &genai.Transcription{Text: "out-p", Finished: true}, LiveSessionID: "live-s1"},
			{
				TurnComplete:      true,
				GroundingMetadata: &genai.GroundingMetadata{WebSearchQueries: []string{"q-partless"}},
				LiveSessionID:     "live-s1",
			},
			{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{Text: "thinking"}},
				},
				GroundingMetadata: &genai.GroundingMetadata{WebSearchQueries: []string{"q-combo"}},
				LiveSessionID:     "live-s1",
			},
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{
						{FunctionCall: &genai.FunctionCall{ID: "fc-c", Name: "act", Args: map[string]any{}}},
					},
				},
				LiveSessionID: "live-s1",
			},
			{
				TurnComplete:  true,
				LiveSessionID: "live-s1",
			},
		}
		assertRecvSequence(t, conn, "live-s1", want)
	})

	t.Run("serverContent toolCall without modelTurn, non-terminal usage, grounding with dual transcriptions, and empty toolCall with usage", func(t *testing.T) {
		conn := connect25(t,
			`{"serverContent":{"groundingMetadata":{"webSearchQueries":["q-sc"]}},"toolCall":{"functionCalls":[{"id":"fc-sc","name":"do","args":{}}]}}`,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"hi"}]}},`+liveUsageJSON+`}`,
			`{"serverContent":{"groundingMetadata":{"webSearchQueries":["q-dual"]},"inputTranscription":{"text":"in-d"},"outputTranscription":{"text":"out-d"}}}`,
			`{"toolCall":{"functionCalls":[]},`+liveUsageJSON+`}`,
			`{"serverContent":{"turnComplete":true}}`,
		)
		want := []*model.LLMResponse{
			{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "fc-sc", Name: "do", Args: map[string]any{}}}},
				},
				GroundingMetadata: &genai.GroundingMetadata{WebSearchQueries: []string{"q-sc"}},
				LiveSessionID:     "live-s1",
			},
			{
				Content:       &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "hi"}}},
				Partial:       true,
				UsageMetadata: wantLiveUsage,
				LiveSessionID: "live-s1",
			},
			{
				GroundingMetadata: &genai.GroundingMetadata{WebSearchQueries: []string{"q-dual"}},
				LiveSessionID:     "live-s1",
			},
			{
				InputTranscription: &genai.Transcription{Text: "in-d"},
				Partial:            true,
				LiveSessionID:      "live-s1",
			},
			{
				OutputTranscription: &genai.Transcription{Text: "out-d"},
				Partial:             true,
				LiveSessionID:       "live-s1",
			},
			{
				Content:           &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "hi"}}},
				GroundingMetadata: &genai.GroundingMetadata{WebSearchQueries: []string{"q-dual"}},
				LiveSessionID:     "live-s1",
			},
			{
				UsageMetadata: wantLiveUsage,
				LiveSessionID: "live-s1",
			},
			{InputTranscription: &genai.Transcription{Text: "in-d", Finished: true}, LiveSessionID: "live-s1"},
			{OutputTranscription: &genai.Transcription{Text: "out-d", Finished: true}, LiveSessionID: "live-s1"},
			{
				TurnComplete:  true,
				LiveSessionID: "live-s1",
			},
		}
		assertRecvSequence(t, conn, "live-s1", want)
	})
}

func TestLiveConnectionRecvGemini3xTranscriptionAndGroundingDefault(t *testing.T) {
	const setupWithSessionID = `{"setupComplete":{"sessionId":"live-s3"}}`
	conn := connectFakeLiveServingBackendModel(t, genai.BackendGeminiAPI, "gemini-3.1-flash-live-preview", setupWithSessionID,
		`{"serverContent":{"inputTranscription":{"text":""}}}`,
		`{"serverContent":{"inputTranscription":{"text":"","finished":true}}}`,
		`{"serverContent":{"inputTranscription":{"text":"ask 3.1"}}}`,
		`{"serverContent":{"outputTranscription":{"text":"ans"}}}`,
		`{"serverContent":{"outputTranscription":{"text":"wer"}}}`,
		`{"serverContent":{"turnComplete":true}}`,
		`{"serverContent":{"interrupted":true}}`,
	)

	want := []*model.LLMResponse{
		{LiveSessionID: "live-s3"},
		{LiveSessionID: "live-s3"},
		{
			InputTranscription: &genai.Transcription{Text: "ask 3.1", Finished: true},
			LiveSessionID:      "live-s3",
		},
		{
			OutputTranscription: &genai.Transcription{Text: "ans"},
			Partial:             true,
			LiveSessionID:       "live-s3",
		},
		{
			OutputTranscription: &genai.Transcription{Text: "wer"},
			Partial:             true,
			LiveSessionID:       "live-s3",
		},
		{
			OutputTranscription: &genai.Transcription{Text: "answer", Finished: true},
			LiveSessionID:       "live-s3",
		},
		{
			TurnComplete:      true,
			GroundingMetadata: &genai.GroundingMetadata{},
			LiveSessionID:     "live-s3",
		},
		{
			Interrupted:   true,
			LiveSessionID: "live-s3",
		},
	}
	assertRecvSequence(t, conn, "live-s3", want)
}

func TestLiveConnectionRecvGroundingMetadataMergeLifecycleAndConcurrentRead(t *testing.T) {
	const setupWithSessionID = `{"setupComplete":{"sessionId":"live-s4"}}`

	t.Run("all 9 fields index shifting deduplication singleton preservation reset and concurrent reads", func(t *testing.T) {
		frame1 := `{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"p1"}]},"groundingMetadata":{` +
			`"webSearchQueries":["q1","q2"],` +
			`"retrievalQueries":["rq1"],` +
			`"imageSearchQueries":["iq1"],` +
			`"groundingChunks":[{"web":{"uri":"https://1.example"}}],` +
			`"groundingSupports":[null,{"segment":{"startIndex":0,"endIndex":2,"text":"p1"},"groundingChunkIndices":[0],"confidenceScores":[0.75]}],` +
			`"searchEntryPoint":{"renderedContent":"<p>1</p>"},` +
			`"retrievalMetadata":{"googleSearchDynamicRetrievalScore":0.5},` +
			`"googleMapsWidgetContextToken":"tok-1",` +
			`"sourceFlaggingUris":[{"sourceId":"s1","flagContentUri":"https://flag/1"}]` +
			`}}}`
		frame2 := `{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"p2"}]},"groundingMetadata":{` +
			`"webSearchQueries":["q2","q3"],` +
			`"retrievalQueries":["rq1","rq2"],` +
			`"imageSearchQueries":["iq1","iq2"],` +
			`"groundingChunks":[{"web":{"uri":"https://2.example"}}],` +
			`"groundingSupports":[{"segment":{"startIndex":2,"endIndex":4,"text":"p2"},"groundingChunkIndices":[0]},{"segment":{"text":"none"}}]` +
			`}}}`
		conn := connectFakeLiveServingWithSetupComplete(t, setupWithSessionID,
			frame1,
			frame2,
			`{"serverContent":{"turnComplete":true}}`,
			`{"serverContent":{"turnComplete":true}}`,
		)

		stopReaders := make(chan struct{})
		var wg sync.WaitGroup
		startReader := func(gm *genai.GroundingMetadata) {
			if gm == nil {
				return
			}
			wg.Go(func() {
				for {
					select {
					case <-stopReaders:
						return
					default:
						for _, q := range gm.WebSearchQueries {
							_ = q
						}
						for _, c := range gm.GroundingChunks {
							if c != nil && c.Web != nil {
								_ = c.Web.URI
							}
						}
						for _, s := range gm.GroundingSupports {
							if s != nil {
								for _, idx := range s.GroundingChunkIndices {
									_ = idx
								}
								for _, sc := range s.ConfidenceScores {
									_ = sc
								}
							}
						}
						for _, u := range gm.SourceFlaggingUris {
							if u != nil {
								_ = u.SourceID
							}
						}
					}
				}
			})
		}

		got1, err := conn.Recv(t.Context())
		if err != nil {
			t.Fatalf("Recv(0) failed: %v", err)
		}
		startReader(got1.GroundingMetadata)

		got2, err := conn.Recv(t.Context())
		if err != nil {
			t.Fatalf("Recv(1) failed: %v", err)
		}
		startReader(got2.GroundingMetadata)

		got3, err := conn.Recv(t.Context())
		if err != nil {
			t.Fatalf("Recv(2) failed: %v", err)
		}
		startReader(got3.GroundingMetadata)

		got4, err := conn.Recv(t.Context())
		if err != nil {
			t.Fatalf("Recv(3) failed: %v", err)
		}
		got5, err := conn.Recv(t.Context())
		if err != nil {
			t.Fatalf("Recv(4) failed: %v", err)
		}
		close(stopReaders)
		wg.Wait()

		got := []*model.LLMResponse{got1, got2, got3, got4, got5}
		want := []*model.LLMResponse{
			{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "p1"}}},
				Partial: true,
				GroundingMetadata: &genai.GroundingMetadata{
					WebSearchQueries:   []string{"q1", "q2"},
					RetrievalQueries:   []string{"rq1"},
					ImageSearchQueries: []string{"iq1"},
					GroundingChunks:    []*genai.GroundingChunk{{Web: &genai.GroundingChunkWeb{URI: "https://1.example"}}},
					GroundingSupports: []*genai.GroundingSupport{
						nil,
						{
							Segment:               &genai.Segment{StartIndex: 0, EndIndex: 2, Text: "p1"},
							GroundingChunkIndices: []int32{0},
							ConfidenceScores:      []float32{0.75},
						},
					},
					SearchEntryPoint:             &genai.SearchEntryPoint{RenderedContent: "<p>1</p>"},
					RetrievalMetadata:            &genai.RetrievalMetadata{GoogleSearchDynamicRetrievalScore: 0.5},
					GoogleMapsWidgetContextToken: "tok-1",
					SourceFlaggingUris:           []*genai.GroundingMetadataSourceFlaggingURI{{SourceID: "s1", FlagContentURI: "https://flag/1"}},
				},
				LiveSessionID: "live-s4",
			},
			{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "p2"}}},
				Partial: true,
				GroundingMetadata: &genai.GroundingMetadata{
					WebSearchQueries:   []string{"q2", "q3"},
					RetrievalQueries:   []string{"rq1", "rq2"},
					ImageSearchQueries: []string{"iq1", "iq2"},
					GroundingChunks:    []*genai.GroundingChunk{{Web: &genai.GroundingChunkWeb{URI: "https://2.example"}}},
					GroundingSupports: []*genai.GroundingSupport{
						{
							Segment:               &genai.Segment{StartIndex: 2, EndIndex: 4, Text: "p2"},
							GroundingChunkIndices: []int32{0},
						},
						{
							Segment: &genai.Segment{Text: "none"},
						},
					},
				},
				LiveSessionID: "live-s4",
			},
			{
				Content: &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "p1p2"}}},
				GroundingMetadata: &genai.GroundingMetadata{
					WebSearchQueries:   []string{"q1", "q2", "q3"},
					RetrievalQueries:   []string{"rq1", "rq2"},
					ImageSearchQueries: []string{"iq1", "iq2"},
					GroundingChunks: []*genai.GroundingChunk{
						{Web: &genai.GroundingChunkWeb{URI: "https://1.example"}},
						{Web: &genai.GroundingChunkWeb{URI: "https://2.example"}},
					},
					GroundingSupports: []*genai.GroundingSupport{
						nil,
						{
							Segment:               &genai.Segment{StartIndex: 0, EndIndex: 2, Text: "p1"},
							GroundingChunkIndices: []int32{0},
							ConfidenceScores:      []float32{0.75},
						},
						{
							Segment:               &genai.Segment{StartIndex: 2, EndIndex: 4, Text: "p2"},
							GroundingChunkIndices: []int32{1},
						},
						{
							Segment: &genai.Segment{Text: "none"},
						},
					},
					SearchEntryPoint:             &genai.SearchEntryPoint{RenderedContent: "<p>1</p>"},
					RetrievalMetadata:            &genai.RetrievalMetadata{GoogleSearchDynamicRetrievalScore: 0.5},
					GoogleMapsWidgetContextToken: "tok-1",
					SourceFlaggingUris:           []*genai.GroundingMetadataSourceFlaggingURI{{SourceID: "s1", FlagContentURI: "https://flag/1"}},
				},
				LiveSessionID: "live-s4",
			},
			{
				TurnComplete:  true,
				LiveSessionID: "live-s4",
			},
			{
				TurnComplete:  true,
				LiveSessionID: "live-s4",
			},
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Recv sequence mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("toolCall modelTurn interrupted and singleton overwrite consumption", func(t *testing.T) {
		conn := connectFakeLiveServingBackendModel(t, genai.BackendGeminiAPI, "gemini-live-2.5-flash-preview", setupWithSessionID,
			`{"serverContent":{"groundingMetadata":{"retrievalQueries":["q-tc"],"searchEntryPoint":{"renderedContent":"<p>old</p>"},"retrievalMetadata":{"googleSearchDynamicRetrievalScore":0.25},"googleMapsWidgetContextToken":"tok-old","sourceFlaggingUris":[{"sourceId":"old","flagContentUri":"https://flag/old"}]}}}`,
			`{"serverContent":{"groundingMetadata":{"searchEntryPoint":{"renderedContent":"<p>new</p>"},"retrievalMetadata":{"googleSearchDynamicRetrievalScore":0.75},"googleMapsWidgetContextToken":"tok-new","sourceFlaggingUris":[{"sourceId":"new","flagContentUri":"https://flag/new"}]}}}`,
			`{"toolCall":{"functionCalls":[{"id":"fc-1","name":"search","args":{}}]}}`,
			`{"serverContent":{"turnComplete":true}}`,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"a"}]},"groundingMetadata":{"webSearchQueries":["q-int"]}}}`,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"b"}]},"interrupted":true}}`,
			`{"serverContent":{"turnComplete":true}}`,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"c"}]},"groundingMetadata":{"webSearchQueries":["q-mt-tc"]},"turnComplete":true}}`,
			`{"serverContent":{"turnComplete":true}}`,
		)

		want := []*model.LLMResponse{
			{
				GroundingMetadata: &genai.GroundingMetadata{
					RetrievalQueries:             []string{"q-tc"},
					SearchEntryPoint:             &genai.SearchEntryPoint{RenderedContent: "<p>old</p>"},
					RetrievalMetadata:            &genai.RetrievalMetadata{GoogleSearchDynamicRetrievalScore: 0.25},
					GoogleMapsWidgetContextToken: "tok-old",
					SourceFlaggingUris:           []*genai.GroundingMetadataSourceFlaggingURI{{SourceID: "old", FlagContentURI: "https://flag/old"}},
				},
				LiveSessionID: "live-s4",
			},
			{
				GroundingMetadata: &genai.GroundingMetadata{
					SearchEntryPoint:             &genai.SearchEntryPoint{RenderedContent: "<p>new</p>"},
					RetrievalMetadata:            &genai.RetrievalMetadata{GoogleSearchDynamicRetrievalScore: 0.75},
					GoogleMapsWidgetContextToken: "tok-new",
					SourceFlaggingUris:           []*genai.GroundingMetadataSourceFlaggingURI{{SourceID: "new", FlagContentURI: "https://flag/new"}},
				},
				LiveSessionID: "live-s4",
			},
			{
				Content: &genai.Content{
					Role: "model",
					Parts: []*genai.Part{
						{FunctionCall: &genai.FunctionCall{ID: "fc-1", Name: "search", Args: map[string]any{}}},
					},
				},
				GroundingMetadata: &genai.GroundingMetadata{
					RetrievalQueries:             []string{"q-tc"},
					SearchEntryPoint:             &genai.SearchEntryPoint{RenderedContent: "<p>new</p>"},
					RetrievalMetadata:            &genai.RetrievalMetadata{GoogleSearchDynamicRetrievalScore: 0.75},
					GoogleMapsWidgetContextToken: "tok-new",
					SourceFlaggingUris:           []*genai.GroundingMetadataSourceFlaggingURI{{SourceID: "new", FlagContentURI: "https://flag/new"}},
				},
				LiveSessionID: "live-s4",
			},
			{
				TurnComplete:  true,
				LiveSessionID: "live-s4",
			},
			{
				Content:           &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "a"}}},
				Partial:           true,
				GroundingMetadata: &genai.GroundingMetadata{WebSearchQueries: []string{"q-int"}},
				LiveSessionID:     "live-s4",
			},
			{
				Content:           &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "ab"}}},
				Interrupted:       true,
				GroundingMetadata: &genai.GroundingMetadata{WebSearchQueries: []string{"q-int"}},
				LiveSessionID:     "live-s4",
			},
			{
				TurnComplete:  true,
				LiveSessionID: "live-s4",
			},
			{
				Content:           &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "c"}}},
				GroundingMetadata: &genai.GroundingMetadata{WebSearchQueries: []string{"q-mt-tc"}},
				LiveSessionID:     "live-s4",
			},
			{
				TurnComplete:      true,
				GroundingMetadata: &genai.GroundingMetadata{WebSearchQueries: []string{"q-mt-tc"}},
				LiveSessionID:     "live-s4",
			},
			{
				TurnComplete:  true,
				LiveSessionID: "live-s4",
			},
		}
		assertRecvSequence(t, conn, "live-s4", want)
	})
}

func TestLiveConnectionSendContent_PartialAndMixedFunctionResponse(t *testing.T) {
	textHi := genai.NewContentFromText("hi", genai.RoleUser)
	pureToolResp := &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{
			{FunctionResponse: &genai.FunctionResponse{ID: "c1", Name: "fn", Response: map[string]any{"ok": true}}},
		},
	}
	mixedToolAndText := &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{
			{FunctionResponse: &genai.FunctionResponse{ID: "c1", Name: "fn", Response: map[string]any{"ok": true}}},
			{Text: "extra"},
		},
	}

	testCases := []struct {
		name                 string
		model                string
		content              *genai.Content
		partial              bool
		wantJSON             string
		wantClientContent    bool
		wantTurnComplete     bool
		wantTurnCompleteJSON bool
	}{
		{
			name:                 "3.8_live_single_text_partial_uses_client_content",
			model:                "gemini-3.8-live",
			content:              textHi,
			partial:              true,
			wantJSON:             `{"clientContent":{"turns":[{"parts":[{"text":"hi"}],"role":"user"}]}}`,
			wantClientContent:    true,
			wantTurnComplete:     false,
			wantTurnCompleteJSON: false,
		},
		{
			name:                 "3.1_live_single_text_partial_uses_client_content",
			model:                "gemini-3.1-flash-live-preview",
			content:              textHi,
			partial:              true,
			wantJSON:             `{"clientContent":{"turns":[{"parts":[{"text":"hi"}],"role":"user"}]}}`,
			wantClientContent:    true,
			wantTurnComplete:     false,
			wantTurnCompleteJSON: false,
		},
		{
			name:                 "2.5_live_single_text_partial_omits_turn_complete",
			model:                "gemini-2.5-flash-native-audio-latest",
			content:              textHi,
			partial:              true,
			wantJSON:             `{"clientContent":{"turns":[{"parts":[{"text":"hi"}],"role":"user"}]}}`,
			wantClientContent:    true,
			wantTurnComplete:     false,
			wantTurnCompleteJSON: false,
		},
		{
			name:                 "mixed_function_response_and_text_full_turn",
			model:                "gemini-3.8-live",
			content:              mixedToolAndText,
			partial:              false,
			wantJSON:             `{"clientContent":{"turns":[{"parts":[{"functionResponse":{"id":"c1","name":"fn","response":{"ok":true}}},{"text":"extra"}],"role":"user"}],"turnComplete":true}}`,
			wantClientContent:    true,
			wantTurnComplete:     true,
			wantTurnCompleteJSON: true,
		},
		{
			name:                 "mixed_function_response_and_text_partial_turn",
			model:                "gemini-3.8-live",
			content:              mixedToolAndText,
			partial:              true,
			wantJSON:             `{"clientContent":{"turns":[{"parts":[{"functionResponse":{"id":"c1","name":"fn","response":{"ok":true}}},{"text":"extra"}],"role":"user"}]}}`,
			wantClientContent:    true,
			wantTurnComplete:     false,
			wantTurnCompleteJSON: false,
		},
		{
			name:     "pure_function_response_ignores_partial",
			model:    "gemini-3.8-live",
			content:  pureToolResp,
			partial:  true,
			wantJSON: `{"toolResponse":{"functionResponses":[{"id":"c1","name":"fn","response":{"ok":true}}]}}`,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			conn, frames := connectFakeLive(t, genai.BackendGeminiAPI, tc.model)
			if err := conn.SendContent(t.Context(), tc.content, tc.partial); err != nil {
				t.Fatalf("SendContent() error = %v", err)
			}

			raw := testutil.AwaitValue(t, frames, "input frame")
			if gotHasTC := strings.Contains(string(raw), `"turnComplete"`); gotHasTC != tc.wantTurnCompleteJSON {
				t.Errorf("raw JSON %s has \"turnComplete\" = %v, want %v", raw, gotHasTC, tc.wantTurnCompleteJSON)
			}

			var got, want any
			if err := json.Unmarshal(raw, &got); err != nil {
				t.Fatalf("decoding raw frame failed: %v", err)
			}
			if err := json.Unmarshal([]byte(tc.wantJSON), &want); err != nil {
				t.Fatalf("decoding wantJSON failed: %v", err)
			}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("sent frame mismatch (-want +got):\n%s", diff)
			}

			if tc.wantClientContent {
				msg := &genai.LiveClientMessage{}
				if err := json.Unmarshal(raw, msg); err != nil {
					t.Fatalf("decoding LiveClientMessage failed: %v", err)
				}
				if msg.ClientContent == nil {
					t.Fatalf("msg.ClientContent = nil, want non-nil (raw=%s)", raw)
				}
				if msg.ClientContent.TurnComplete != tc.wantTurnComplete {
					t.Errorf("msg.ClientContent.TurnComplete = %v, want %v", msg.ClientContent.TurnComplete, tc.wantTurnComplete)
				}
			}
		})
	}

	t.Run("empty_content_returns_error", func(t *testing.T) {
		conn, frames := connectFakeLive(t, genai.BackendGeminiAPI, "gemini-3.8-live")
		for _, empty := range []*genai.Content{nil, {Role: genai.RoleUser}} {
			err := conn.SendContent(t.Context(), empty, false)
			if err == nil || !strings.Contains(err.Error(), "empty content") {
				t.Errorf("SendContent(%+v) error = %v, want containing \"empty content\"", empty, err)
			}
		}
		select {
		case raw, ok := <-frames:
			if ok {
				t.Errorf("unexpected frame sent on empty content: %s", raw)
			}
		default:
		}
	})
}

func TestLiveConnectionRecv_ModelTurnBufferingAndFlushBoundaries(t *testing.T) {
	const setupWithSessionID = `{"setupComplete":{"sessionId":"live-buf"}}`
	connect25 := func(t *testing.T, messages ...string) *googlellm.LiveConnection {
		t.Helper()
		return connectFakeLiveServingBackendModel(t, genai.BackendGeminiAPI, "gemini-live-2.5-flash-preview", setupWithSessionID, messages...)
	}

	t.Run("thought_and_text_polarity_switch_flushes_and_joins", func(t *testing.T) {
		conn := connect25(t,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"t1","thought":true}]}}}`,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":" t2","thought":true},{"text":"ans"}]}}}`,
			`{"serverContent":{"turnComplete":true}}`,
		)
		want := []*model.LLMResponse{
			{
				Content:       &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "t1", Thought: true}}},
				Partial:       true,
				LiveSessionID: "live-buf",
			},
			{
				Content:       &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "t1 t2", Thought: true}}},
				LiveSessionID: "live-buf",
			},
			{
				Content:       &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "ans"}}},
				Partial:       true,
				LiveSessionID: "live-buf",
			},
			{
				Content:       &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "ans"}}},
				LiveSessionID: "live-buf",
			},
			{
				TurnComplete:  true,
				LiveSessionID: "live-buf",
			},
		}
		assertRecvSequence(t, conn, "live-buf", want)
	})

	t.Run("interleaved_inline_data_empty_tool_call_flush_and_standalone_tool_call", func(t *testing.T) {
		conn := connect25(t,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"he"}]},"groundingMetadata":{"webSearchQueries":["q1"]}}}`,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"inlineData":{"mimeType":"audio/pcm","data":"AAAA"}}]}}}`,
			`{"toolCall":{"functionCalls":[]}}`,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"llo"}]}}}`,
			`{"toolCall":{"functionCalls":[{"id":"c1","name":"fn","args":{}}]}}`,
		)
		g1 := &genai.GroundingMetadata{WebSearchQueries: []string{"q1"}}
		want := []*model.LLMResponse{
			{
				Content:           &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "he"}}},
				Partial:           true,
				GroundingMetadata: g1,
				LiveSessionID:     "live-buf",
			},
			{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{InlineData: &genai.Blob{MIMEType: "audio/pcm", Data: []byte{0, 0, 0}}}},
				},
				LiveSessionID: "live-buf",
			},
			{
				Content:           &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "he"}}},
				GroundingMetadata: g1,
				LiveSessionID:     "live-buf",
			},
			{
				Content:       &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "llo"}}},
				Partial:       true,
				LiveSessionID: "live-buf",
			},
			{
				Content:       &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "llo"}}},
				LiveSessionID: "live-buf",
			},
			{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "fn", Args: map[string]any{}}}},
				},
				LiveSessionID: "live-buf",
			},
		}
		assertRecvSequence(t, conn, "live-buf", want)
	})

	t.Run("remaining_parts_keep_partial_true_when_frame_contained_text", func(t *testing.T) {
		t.Run("text_followed_by_executable_code", func(t *testing.T) {
			conn := connect25(t,
				`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"a"},{"executableCode":{"code":"print(1)","language":"\u0050YTHON"}}]}}}`,
			)
			want := []*model.LLMResponse{
				{
					Content:       &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "a"}}},
					LiveSessionID: "live-buf",
				},
				{
					Content: &genai.Content{
						Role: "model",
						Parts: []*genai.Part{{
							ExecutableCode: &genai.ExecutableCode{Code: "print(1)", Language: genai.LanguagePython},
						}},
					},
					Partial:       true,
					LiveSessionID: "live-buf",
				},
			}
			assertRecvSequence(t, conn, "live-buf", want)
		})

		t.Run("text_and_inline_data_with_turn_complete", func(t *testing.T) {
			conn := connect25(t,
				`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"a"},{"inlineData":{"mimeType":"audio/pcm","data":"AAAA"}}]},"turnComplete":true}}`,
			)
			want := []*model.LLMResponse{
				{
					Content: &genai.Content{
						Role:  "model",
						Parts: []*genai.Part{{InlineData: &genai.Blob{MIMEType: "audio/pcm", Data: []byte{0, 0, 0}}}},
					},
					Partial:       true,
					LiveSessionID: "live-buf",
				},
				{
					Content:       &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "a"}}},
					LiveSessionID: "live-buf",
				},
				{
					TurnComplete:  true,
					LiveSessionID: "live-buf",
				},
			}
			assertRecvSequence(t, conn, "live-buf", want)
		})
	})

	t.Run("interrupted_with_pending_text_flushes_once_without_trailing_empty_interrupted", func(t *testing.T) {
		conn := connect25(t,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"hel"}]},"groundingMetadata":{"webSearchQueries":["q1"]}}}`,
			`{"serverContent":{"interrupted":true}}`,
		)
		g1 := &genai.GroundingMetadata{WebSearchQueries: []string{"q1"}}
		want := []*model.LLMResponse{
			{
				Content:           &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "hel"}}},
				Partial:           true,
				GroundingMetadata: g1,
				LiveSessionID:     "live-buf",
			},
			{
				Content:           &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "hel"}}},
				Interrupted:       true,
				GroundingMetadata: g1,
				LiveSessionID:     "live-buf",
			},
		}
		assertRecvSequence(t, conn, "live-buf", want)
	})

	t.Run("interrupted_inline_data_with_empty_pending_text_emits_standalone_interrupted_and_resets_grounding", func(t *testing.T) {
		conn := connect25(t,
			`{"serverContent":{"groundingMetadata":{"webSearchQueries":["q1"]}}}`,
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"inlineData":{"mimeType":"audio/pcm","data":"AAAA"}}]},"interrupted":true}}`,
			`{"serverContent":{"turnComplete":true}}`,
		)
		g1 := &genai.GroundingMetadata{WebSearchQueries: []string{"q1"}}
		want := []*model.LLMResponse{
			{
				GroundingMetadata: g1,
				LiveSessionID:     "live-buf",
			},
			{
				Content: &genai.Content{
					Role:  "model",
					Parts: []*genai.Part{{InlineData: &genai.Blob{MIMEType: "audio/pcm", Data: []byte{0, 0, 0}}}},
				},
				Interrupted:   true,
				LiveSessionID: "live-buf",
			},
			{
				Interrupted:       true,
				GroundingMetadata: g1,
				LiveSessionID:     "live-buf",
			},
			{
				TurnComplete:  true,
				LiveSessionID: "live-buf",
			},
		}
		assertRecvSequence(t, conn, "live-buf", want)
	})

	t.Run("normal_websocket_close_wraps_ErrLiveConnectionClosed", func(t *testing.T) {
		var upgrader websocket.Upgrader
		ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			conn, err := upgrader.Upgrade(w, r, nil)
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			if _, _, err := conn.ReadMessage(); err != nil {
				return
			}
			if err := conn.WriteMessage(websocket.TextMessage, []byte(setupWithSessionID)); err != nil {
				return
			}
			conn.SetCloseHandler(func(int, string) error { return nil })
			if err := conn.WriteMessage(websocket.CloseMessage, websocket.FormatCloseMessage(websocket.CloseNormalClosure, "done")); err != nil {
				return
			}
			for {
				if _, _, err := conn.ReadMessage(); err != nil {
					return
				}
			}
		}))
		t.Cleanup(ts.Close)

		client, err := genai.NewClient(t.Context(), &genai.ClientConfig{
			Backend:     genai.BackendGeminiAPI,
			APIKey:      "test-api-key",
			HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
		})
		if err != nil {
			t.Fatalf("NewClient() error = %v", err)
		}
		sess, err := client.Live.Connect(t.Context(), "gemini-live-2.5-flash-preview", &genai.LiveConnectConfig{})
		if err != nil {
			t.Fatalf("Live.Connect() error = %v", err)
		}
		t.Cleanup(func() { _ = sess.Close() })
		conn := googlellm.NewLiveConnection(sess, "gemini-live-2.5-flash-preview")

		// First Recv consumes setupComplete.
		if _, err := conn.Recv(t.Context()); err != nil {
			t.Fatalf("Recv(setupComplete) error = %v", err)
		}

		_, err = conn.Recv(t.Context())
		if !errors.Is(err, model.ErrLiveConnectionClosed) {
			t.Fatalf("Recv() error = %v, want errors.Is(_, model.ErrLiveConnectionClosed)", err)
		}
		if closeErr, ok := errors.AsType[*websocket.CloseError](err); !ok || closeErr.Code != websocket.CloseNormalClosure {
			t.Errorf("Recv() error = %v, want wrapped *websocket.CloseError with code 1000", err)
		}
	})
}

func connectFakeLiveWithConnModel(t *testing.T, backend genai.Backend, dialModel, connModel string) (*googlellm.LiveConnection, <-chan []byte) {
	t.Helper()
	frames := make(chan []byte, 1)
	var upgrader websocket.Upgrader
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer close(frames)
		conn, err := upgrader.Upgrade(w, r, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		if _, _, err := conn.ReadMessage(); err != nil {
			return
		}
		if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
			return
		}
		if _, frame, err := conn.ReadMessage(); err == nil {
			frames <- frame
		}
	}))
	t.Cleanup(ts.Close)

	client, err := genai.NewClient(t.Context(), &genai.ClientConfig{
		Backend:     backend,
		APIKey:      "test-api-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: strings.Replace(ts.URL, "http", "ws", 1)},
	})
	if err != nil {
		t.Fatalf("NewClient failed: %v", err)
	}
	session, err := client.Live.Connect(t.Context(), dialModel, &genai.LiveConnectConfig{})
	if err != nil {
		t.Fatalf("Live.Connect(%q) failed: %v", dialModel, err)
	}
	t.Cleanup(func() { _ = session.Close() })
	return googlellm.NewLiveConnection(session, connModel), frames
}

func TestLiveConnectionSendContextUpdate_WireFrames(t *testing.T) {
	weatherTool := &genai.Tool{
		FunctionDeclarations: []*genai.FunctionDeclaration{{Name: "get_weather"}},
	}

	testCases := []struct {
		name    string
		backend genai.Backend
		model   string
		update  model.LiveContextUpdate
		want    string
	}{
		{
			name:    "instruction_only_gemini_api",
			backend: genai.BackendGeminiAPI,
			model:   "gemini-3.8-live",
			update:  model.LiveContextUpdate{SystemInstruction: "Be brief."},
			want:    `{"contextUpdate":{"systemInstruction":{"parts":[{"text":"Be brief."}],"role":"system"}}}`,
		},
		{
			name:    "instruction_only_vertex_ai_full_resource",
			backend: genai.BackendVertexAI,
			model:   "projects/p/locations/l/publishers/google/models/gemini-3.1-flash-live-preview",
			update:  model.LiveContextUpdate{SystemInstruction: "Be concise."},
			want:    `{"contextUpdate":{"systemInstruction":{"parts":[{"text":"Be concise."}],"role":"system"}}}`,
		},
		{
			name:    "replace_tools_only_gemini_api",
			backend: genai.BackendGeminiAPI,
			model:   "models/gemini-3.8-live",
			update:  model.LiveContextUpdate{Tools: []*genai.Tool{weatherTool}},
			want:    `{"contextUpdate":{"tools":{"tools":[{"functionDeclarations":[{"name":"get_weather"}]}]}}}`,
		},
		{
			name:    "replace_tools_only_vertex_ai",
			backend: genai.BackendVertexAI,
			model:   "gemini-3.1-flash-live-preview",
			update:  model.LiveContextUpdate{Tools: []*genai.Tool{weatherTool}},
			want:    `{"contextUpdate":{"tools":{"tools":[{"functionDeclarations":[{"name":"get_weather"}]}]}}}`,
		},
		{
			name:    "clear_all_tools_gemini_api",
			backend: genai.BackendGeminiAPI,
			model:   "gemini-3.8-live",
			update:  model.LiveContextUpdate{Tools: []*genai.Tool{}},
			want:    `{"contextUpdate":{"tools":{}}}`,
		},
		{
			name:    "clear_all_tools_vertex_ai",
			backend: genai.BackendVertexAI,
			model:   "gemini-3.1-flash-live-preview",
			update:  model.LiveContextUpdate{Tools: []*genai.Tool{}},
			want:    `{"contextUpdate":{"tools":{}}}`,
		},
		{
			name:    "nil_elements_in_tools_filtered",
			backend: genai.BackendGeminiAPI,
			model:   "gemini-3.8-live",
			update:  model.LiveContextUpdate{Tools: []*genai.Tool{nil, weatherTool, nil}},
			want:    `{"contextUpdate":{"tools":{"tools":[{"functionDeclarations":[{"name":"get_weather"}]}]}}}`,
		},
		{
			name:    "only_nil_elements_in_tools_clears_all",
			backend: genai.BackendGeminiAPI,
			model:   "gemini-3.8-live",
			update:  model.LiveContextUpdate{Tools: []*genai.Tool{nil}},
			want:    `{"contextUpdate":{"tools":{}}}`,
		},
		{
			name:    "both_instruction_and_tools",
			backend: genai.BackendGeminiAPI,
			model:   "gemini-3.8-live",
			update: model.LiveContextUpdate{
				SystemInstruction: "Updated.",
				Tools:             []*genai.Tool{weatherTool},
			},
			want: `{"contextUpdate":{"systemInstruction":{"parts":[{"text":"Updated."}],"role":"system"},"tools":{"tools":[{"functionDeclarations":[{"name":"get_weather"}]}]}}}`,
		},
		{
			name:    "zero_value_update",
			backend: genai.BackendGeminiAPI,
			model:   "gemini-3.8-live",
			update:  model.LiveContextUpdate{},
			want:    `{"contextUpdate":{}}`,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			conn, frames := connectFakeLive(t, tc.backend, tc.model)
			if err := conn.SendContextUpdate(t.Context(), tc.update); err != nil {
				t.Fatalf("SendContextUpdate() error = %v, want nil", err)
			}

			var got, want any
			if err := json.Unmarshal(testutil.AwaitValue(t, frames, "contextUpdate frame"), &got); err != nil {
				t.Fatalf("decoding sent frame failed: %v", err)
			}
			if err := json.Unmarshal([]byte(tc.want), &want); err != nil {
				t.Fatalf("decoding expected frame failed: %v", err)
			}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("contextUpdate frame mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestLiveConnectionSendContextUpdate_ErrorsAndCancellation(t *testing.T) {
	t.Run("canceled_context_writes_no_frame", func(t *testing.T) {
		conn, frames := connectFakeLive(t, genai.BackendGeminiAPI, "gemini-3.8-live")
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		err := conn.SendContextUpdate(ctx, model.LiveContextUpdate{SystemInstruction: "Be brief."})
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("SendContextUpdate() error = %v, want errors.Is(_, context.Canceled)", err)
		}
		if closeErr := conn.Close(); closeErr != nil {
			t.Fatalf("Close() error = %v", closeErr)
		}
		if frame, ok := <-frames; ok {
			t.Errorf("unexpected WebSocket frame written on canceled context: %s", string(frame))
		}
	})

	t.Run("transport_error_on_closed_session", func(t *testing.T) {
		conn, _ := connectFakeLive(t, genai.BackendGeminiAPI, "gemini-3.8-live")
		if err := conn.Close(); err != nil {
			t.Fatalf("Close() error = %v", err)
		}

		err := conn.SendContextUpdate(t.Context(), model.LiveContextUpdate{SystemInstruction: "Be brief."})
		if err == nil {
			t.Fatal("SendContextUpdate() after Close() succeeded, want transport error")
		}
		if errors.Is(err, errors.ErrUnsupported) {
			t.Errorf("SendContextUpdate() after Close() error = %v, must not match errors.ErrUnsupported", err)
		}
		if !strings.Contains(err.Error(), "failed to send context update") {
			t.Errorf("SendContextUpdate() error = %q, want substring %q", err.Error(), "failed to send context update")
		}
	})

	t.Run("nil_underlying_session_returns_closed_error", func(t *testing.T) {
		conn := googlellm.NewLiveConnection(nil, "gemini-3.8-live")
		err := conn.SendContextUpdate(t.Context(), model.LiveContextUpdate{SystemInstruction: "Be brief."})
		if !errors.Is(err, model.ErrLiveConnectionClosed) {
			t.Fatalf("SendContextUpdate() error = %v, want errors.Is(_, model.ErrLiveConnectionClosed)", err)
		}
	})
}

func TestLiveConnectionSendContextUpdate_RejectsUnsupportedModels(t *testing.T) {
	unsupportedModels := []string{
		"gemini-2.5-flash-native-audio",
		"gemini-2.0-flash-live-001",
		"gemini-3.5-live-translate",
		"models/gemini-3.5-live-translate-preview",
		"gemini-3.1-pro-preview",
		"",
	}
	updates := []struct {
		name   string
		update model.LiveContextUpdate
	}{
		{name: "with_instruction", update: model.LiveContextUpdate{SystemInstruction: "Be brief."}},
		{name: "zero_value", update: model.LiveContextUpdate{}},
	}

	for _, modelName := range unsupportedModels {
		for _, u := range updates {
			subName := modelName
			if subName == "" {
				subName = "empty"
			}
			t.Run(subName+"/"+u.name, func(t *testing.T) {
				dialModel := modelName
				if dialModel == "" {
					dialModel = "gemini-2.5-flash-native-audio"
				}
				conn, frames := connectFakeLiveWithConnModel(t, genai.BackendGeminiAPI, dialModel, modelName)

				err := conn.SendContextUpdate(t.Context(), u.update)
				if !errors.Is(err, errors.ErrUnsupported) {
					t.Fatalf("SendContextUpdate() error = %v, want errors.Is(_, errors.ErrUnsupported)", err)
				}
				if modelName != "" && !strings.Contains(err.Error(), modelName) {
					t.Errorf("SendContextUpdate() error = %q, want model name %q", err.Error(), modelName)
				}

				if closeErr := conn.Close(); closeErr != nil {
					t.Fatalf("Close() error = %v", closeErr)
				}
				if frame, ok := <-frames; ok {
					t.Errorf("unexpected WebSocket frame written for unsupported model %q: %s", modelName, string(frame))
				}
			})
		}
	}

	t.Run("nil_receiver", func(t *testing.T) {
		var conn *googlellm.LiveConnection
		for _, u := range updates {
			err := conn.SendContextUpdate(t.Context(), u.update)
			if !errors.Is(err, errors.ErrUnsupported) {
				t.Errorf("nil.SendContextUpdate(%s) error = %v, want errors.Is(_, errors.ErrUnsupported)", u.name, err)
			}
		}
	})
}

func TestLiveConnectionSendRealtimeEmptyMIMETypeDoesNotMutateCallerBlob(t *testing.T) {
	testCases := []struct {
		name     string
		data     []byte
		wantMIME string
	}{
		{
			name:     "pcm_default",
			data:     []byte{1, 2, 3, 4},
			wantMIME: "audio/pcm",
		},
		{
			name:     "png_signature",
			data:     []byte{0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00},
			wantMIME: "image/png",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			conn, frames := connectFakeLive(t, genai.BackendGeminiAPI, "gemini-2.5-flash")
			blob := &genai.Blob{Data: tc.data}
			if err := conn.SendRealtime(t.Context(), blob); err != nil {
				t.Fatalf("SendRealtime() error = %v", err)
			}
			if blob.MIMEType != "" {
				t.Errorf("caller blob.MIMEType = %q after SendRealtime, want empty string", blob.MIMEType)
			}

			var frame struct {
				RealtimeInput struct {
					MediaChunks []struct {
						MIMEType string `json:"mimeType"`
					} `json:"mediaChunks"`
				} `json:"realtimeInput"`
			}
			raw := testutil.AwaitValue(t, frames, "realtime input frame")
			if err := json.Unmarshal(raw, &frame); err != nil {
				t.Fatalf("json.Unmarshal(frame) error = %v", err)
			}
			if len(frame.RealtimeInput.MediaChunks) != 1 || frame.RealtimeInput.MediaChunks[0].MIMEType != tc.wantMIME {
				t.Errorf("wire mediaChunks = %+v, want single chunk with mimeType %q", frame.RealtimeInput.MediaChunks, tc.wantMIME)
			}
		})
	}
}

func TestLiveConnectionSendRealtimeTypedNilBlobReturnsError(t *testing.T) {
	conn, frames := connectFakeLive(t, genai.BackendGeminiAPI, "gemini-2.5-flash")
	if err := conn.SendRealtime(t.Context(), (*genai.Blob)(nil)); err == nil {
		t.Fatal("SendRealtime((*genai.Blob)(nil)) error = nil, want non-nil error")
	}
	// A subsequent valid send proves the connection stays usable and nothing
	// was written for the nil blob.
	if err := conn.SendRealtime(t.Context(), &genai.Blob{MIMEType: "audio/pcm", Data: []byte{7}}); err != nil {
		t.Fatalf("SendRealtime(valid blob) error = %v", err)
	}
	var got, want any
	if err := json.Unmarshal(testutil.AwaitValue(t, frames, "input frame"), &got); err != nil {
		t.Fatalf("decoding frame error = %v", err)
	}
	if err := json.Unmarshal([]byte(`{"realtimeInput":{"mediaChunks":[{"data":"Bw==","mimeType":"audio/pcm"}]}}`), &want); err != nil {
		t.Fatalf("decoding want error = %v", err)
	}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("first wire frame mismatch (-want +got):\n%s", diff)
	}
}

func TestLiveConnectionSendRealtimeClosedAndCanceled(t *testing.T) {
	t.Run("nil_receiver", func(t *testing.T) {
		var conn *googlellm.LiveConnection
		err := conn.SendRealtime(t.Context(), &genai.Blob{Data: []byte{1, 2, 3}})
		if !errors.Is(err, model.ErrLiveConnectionClosed) {
			t.Errorf("nil.SendRealtime() error = %v, want errors.Is(_, model.ErrLiveConnectionClosed)", err)
		}
	})

	t.Run("nil_sdk_session", func(t *testing.T) {
		conn := &googlellm.LiveConnection{}
		err := conn.SendRealtime(t.Context(), &genai.Blob{Data: []byte{1, 2, 3}})
		if !errors.Is(err, model.ErrLiveConnectionClosed) {
			t.Errorf("zero.SendRealtime() error = %v, want errors.Is(_, model.ErrLiveConnectionClosed)", err)
		}
	})

	t.Run("canceled_context", func(t *testing.T) {
		conn, frames := connectFakeLive(t, genai.BackendGeminiAPI, "gemini-2.5-flash")
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		blob := &genai.Blob{Data: []byte{1, 2, 3, 4}}
		err := conn.SendRealtime(ctx, blob)
		if !errors.Is(err, context.Canceled) {
			t.Errorf("SendRealtime(canceled) error = %v, want errors.Is(_, context.Canceled)", err)
		}
		if blob.MIMEType != "" {
			t.Errorf("caller blob.MIMEType = %q after canceled SendRealtime, want empty string", blob.MIMEType)
		}

		// A subsequent send with an active context confirms nothing was written
		// for the canceled call.
		if err := conn.SendRealtime(t.Context(), &genai.Blob{MIMEType: "audio/pcm", Data: []byte{9}}); err != nil {
			t.Fatalf("SendRealtime(active) error = %v", err)
		}
		var got, want any
		if err := json.Unmarshal(testutil.AwaitValue(t, frames, "input frame"), &got); err != nil {
			t.Fatalf("decoding frame error = %v", err)
		}
		if err := json.Unmarshal([]byte(`{"realtimeInput":{"mediaChunks":[{"data":"CQ==","mimeType":"audio/pcm"}]}}`), &want); err != nil {
			t.Fatalf("decoding want error = %v", err)
		}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("first wire frame mismatch (-want +got):\n%s", diff)
		}
	})
}

func TestLiveConnectionClosedAndCanceledGuards(t *testing.T) {
	userContent := genai.NewContentFromText("hello", genai.RoleUser)
	fnRespContent := &genai.Content{
		Role: genai.RoleUser,
		Parts: []*genai.Part{
			{FunctionResponse: &genai.FunctionResponse{ID: "call-1", Name: "fn", Response: map[string]any{"ok": true}}},
		},
	}

	closedConns := []struct {
		name string
		conn *googlellm.LiveConnection
	}{
		{name: "nil_receiver", conn: nil},
		{name: "nil_sdk_session_gemini25", conn: googlellm.NewLiveConnection(nil, "gemini-2.5-flash")},
		{name: "nil_sdk_session_gemini31", conn: googlellm.NewLiveConnection(nil, "gemini-3.1-pro-preview")},
	}

	for _, tc := range closedConns {
		t.Run(tc.name, func(t *testing.T) {
			if err := tc.conn.SendHistory(t.Context(), []*genai.Content{userContent}); !errors.Is(err, model.ErrLiveConnectionClosed) {
				t.Errorf("SendHistory() error = %v, want errors.Is(_, model.ErrLiveConnectionClosed)", err)
			}
			if err := tc.conn.SendContent(t.Context(), userContent, false); !errors.Is(err, model.ErrLiveConnectionClosed) {
				t.Errorf("SendContent() error = %v, want errors.Is(_, model.ErrLiveConnectionClosed)", err)
			}
			if err := tc.conn.SendContent(t.Context(), nil, false); !errors.Is(err, model.ErrLiveConnectionClosed) {
				t.Errorf("SendContent(nil) error = %v, want errors.Is(_, model.ErrLiveConnectionClosed)", err)
			}
			if err := tc.conn.SendAudioStreamEnd(t.Context()); !errors.Is(err, model.ErrLiveConnectionClosed) {
				t.Errorf("SendAudioStreamEnd() error = %v, want errors.Is(_, model.ErrLiveConnectionClosed)", err)
			}
			if resp, err := tc.conn.Recv(t.Context()); resp != nil || !errors.Is(err, model.ErrLiveConnectionClosed) {
				t.Errorf("Recv() = (%v, %v), want (nil, errors.Is(_, model.ErrLiveConnectionClosed))", resp, err)
			}
			if err := tc.conn.Close(); err != nil {
				t.Errorf("Close() error = %v, want nil", err)
			}
		})
	}

	t.Run("canceled_context_writes_no_frames_and_returns_context_canceled", func(t *testing.T) {
		for _, modelName := range []string{"gemini-2.5-flash", "gemini-3.1-pro-preview", "gemini-3.8-live"} {
			t.Run(modelName, func(t *testing.T) {
				conn, frames := connectFakeLive(t, genai.BackendGeminiAPI, modelName)
				canceledCtx, cancel := context.WithCancel(t.Context())
				cancel()

				if err := conn.SendHistory(canceledCtx, []*genai.Content{userContent}); !errors.Is(err, context.Canceled) {
					t.Errorf("SendHistory(canceled) error = %v, want context.Canceled", err)
				}
				if err := conn.SendContent(canceledCtx, userContent, false); !errors.Is(err, context.Canceled) {
					t.Errorf("SendContent(text, canceled) error = %v, want context.Canceled", err)
				}
				if err := conn.SendContent(canceledCtx, fnRespContent, false); !errors.Is(err, context.Canceled) {
					t.Errorf("SendContent(fnResp, canceled) error = %v, want context.Canceled", err)
				}
				if err := conn.SendAudioStreamEnd(canceledCtx); !errors.Is(err, context.Canceled) {
					t.Errorf("SendAudioStreamEnd(canceled) error = %v, want context.Canceled", err)
				}
				if resp, err := conn.Recv(canceledCtx); resp != nil || !errors.Is(err, context.Canceled) {
					t.Errorf("Recv(canceled) = (%v, %v), want (nil, context.Canceled)", resp, err)
				}

				// A subsequent active send must be the first frame received by
				// the server, proving none of the canceled calls wrote anything.
				if err := conn.SendRealtime(t.Context(), &genai.Blob{MIMEType: "audio/pcm", Data: []byte{7}}); err != nil {
					t.Fatalf("SendRealtime(active) error = %v", err)
				}
				raw := testutil.AwaitValue(t, frames, "active realtime frame")
				if !strings.Contains(string(raw), `"realtimeInput"`) || !strings.Contains(string(raw), `"Bw=="`) {
					t.Errorf("first wire frame = %s, want active realtimeInput frame with payload Bw==", string(raw))
				}
			})
		}
	})
}
