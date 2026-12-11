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
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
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
				err = conn.SendContent(t.Context(), content)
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
// that sends messages, in order, right after the setup exchange, then sends a
// normal WebSocket close frame. The setupComplete response has already been
// received.
func connectFakeLiveServing(t *testing.T, messages ...string) *googlellm.LiveConnection {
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
		if err := conn.WriteMessage(websocket.TextMessage, []byte(`{"setupComplete":{}}`)); err != nil {
			return
		}
		for _, m := range messages {
			if err := conn.WriteMessage(websocket.TextMessage, []byte(m)); err != nil {
				return
			}
		}
		_ = conn.WriteControl(
			websocket.CloseMessage,
			websocket.FormatCloseMessage(websocket.CloseNormalClosure, ""),
			time.Now().Add(time.Second),
		)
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

func TestLiveConnectionRecvGoAwayAndCoOccurrence(t *testing.T) {
	tests := []struct {
		name     string
		messages []string
		want     []*model.LLMResponse
	}{
		{
			name:     "standalone goAway with timeLeft",
			messages: []string{`{"goAway":{"timeLeft":"5s"}}`},
			want: []*model.LLMResponse{
				{GoAway: &genai.LiveServerGoAway{TimeLeft: 5 * time.Second}},
			},
		},
		{
			name:     "standalone empty goAway",
			messages: []string{`{"goAway":{}}`},
			want: []*model.LLMResponse{
				{GoAway: &genai.LiveServerGoAway{}},
			},
		},
		{
			name: "co-occurring sessionResumptionUpdate and goAway",
			messages: []string{
				`{"sessionResumptionUpdate":{"newHandle":"h-1","resumable":true},"goAway":{"timeLeft":"3s"}}`,
			},
			want: []*model.LLMResponse{
				{SessionResumptionHandle: "h-1"},
				{GoAway: &genai.LiveServerGoAway{TimeLeft: 3 * time.Second}},
			},
		},
		{
			name: "co-occurring serverContent with flushed transcription and goAway",
			messages: []string{
				`{"serverContent":{"outputTranscription":{"text":"hello"}}}`,
				`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"ok"}]},"turnComplete":true},"goAway":{"timeLeft":"1s"}}`,
			},
			want: []*model.LLMResponse{
				{OutputTranscription: &genai.Transcription{Text: "hello"}, Partial: true},
				{OutputTranscription: &genai.Transcription{Text: "hello", Finished: true}},
				{
					Content:      &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "ok"}}},
					TurnComplete: true,
				},
				{GoAway: &genai.LiveServerGoAway{TimeLeft: time.Second}},
			},
		},
		{
			name: "co-occurring usageMetadata and goAway",
			messages: []string{
				`{` + liveUsageJSON + `,"goAway":{"timeLeft":"2s"}}`,
			},
			want: []*model.LLMResponse{
				{UsageMetadata: wantLiveUsage},
				{GoAway: &genai.LiveServerGoAway{TimeLeft: 2 * time.Second}},
			},
		},
		{
			name: "co-occurring serverContent sessionResumptionUpdate and usageMetadata",
			messages: []string{
				`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"hi"}]}},"sessionResumptionUpdate":{"newHandle":"h-u","resumable":true},` + liveUsageJSON + `}`,
			},
			want: []*model.LLMResponse{
				{
					Content:       &genai.Content{Role: "model", Parts: []*genai.Part{{Text: "hi"}}},
					UsageMetadata: wantLiveUsage,
				},
				{SessionResumptionHandle: "h-u"},
			},
		},
		{
			name: "co-occurring sessionResumptionUpdate usageMetadata and goAway",
			messages: []string{
				`{"sessionResumptionUpdate":{"newHandle":"h-g","resumable":true},` + liveUsageJSON + `,"goAway":{"timeLeft":"2s"}}`,
			},
			want: []*model.LLMResponse{
				{
					SessionResumptionHandle: "h-g",
					UsageMetadata:           wantLiveUsage,
				},
				{GoAway: &genai.LiveServerGoAway{TimeLeft: 2 * time.Second}},
			},
		},
		{
			name: "co-occurring toolCall and goAway",
			messages: []string{
				`{"toolCall":{"functionCalls":[{"id":"c1","name":"ping","args":{}}]},"goAway":{"timeLeft":"2s"}}`,
			},
			want: []*model.LLMResponse{
				{
					Content: &genai.Content{
						Role:  "model",
						Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "ping", Args: map[string]any{}}}},
					},
				},
				{GoAway: &genai.LiveServerGoAway{TimeLeft: 2 * time.Second}},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			conn := connectFakeLiveServing(t, tc.messages...)
			var got []*model.LLMResponse
			for range len(tc.want) {
				resp, err := conn.Recv(t.Context())
				if err != nil {
					t.Fatalf("Recv failed: %v", err)
				}
				got = append(got, resp)
			}
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("Recv sequence mismatch (-want +got):\n%s", diff)
			}
			extra, err := conn.Recv(t.Context())
			if closeErr, ok := errors.AsType[*websocket.CloseError](err); !ok || closeErr.Code != websocket.CloseNormalClosure {
				t.Errorf("trailing Recv = (%+v, %v), want websocket close 1000", extra, err)
			}
		})
	}
}
