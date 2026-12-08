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

package cascadelive

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"iter"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/version"
)

func TestGeminiTTS_ConfigValidationDefaultsAndCloning(t *testing.T) {
	t.Run("defaults", func(t *testing.T) {
		tts, err := NewGeminiTTS(GeminiTTSConfig{})
		if err != nil {
			t.Fatalf("NewGeminiTTS(default) failed: %v", err)
		}
		if tts.modelName != "gemini-3.8-flash-lite-tts" {
			t.Errorf("modelName = %q, want gemini-3.8-flash-lite-tts", tts.modelName)
		}
		if tts.minSegmentChars != 50 {
			t.Errorf("minSegmentChars = %d, want 50", tts.minSegmentChars)
		}
		if tts.maxSegmentChars != 240 {
			t.Errorf("maxSegmentChars = %d, want 240", tts.maxSegmentChars)
		}
		if tts.prefetchSegments != 1 {
			t.Errorf("prefetchSegments = %d, want 1", tts.prefetchSegments)
		}
		if !slices.Equal(tts.genConfig.ResponseModalities, []string{"AUDIO"}) {
			t.Errorf("ResponseModalities = %v, want [AUDIO]", tts.genConfig.ResponseModalities)
		}
		voice := tts.genConfig.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig.VoiceName
		if voice != "Kore" {
			t.Errorf("default voice = %q, want Kore", voice)
		}
	})

	t.Run("explicit boundary values accepted", func(t *testing.T) {
		zero := 0
		one := 1
		tts, err := NewGeminiTTS(GeminiTTSConfig{
			MinSegmentChars:  &zero,
			MaxSegmentChars:  &one,
			PrefetchSegments: &zero,
			VoiceName:        "Puck",
		})
		if err != nil {
			t.Fatalf("NewGeminiTTS failed: %v", err)
		}
		if tts.minSegmentChars != 0 || tts.maxSegmentChars != 1 || tts.prefetchSegments != 0 {
			t.Errorf("got min=%d max=%d prefetch=%d, want 0/1/0", tts.minSegmentChars, tts.maxSegmentChars, tts.prefetchSegments)
		}
		if got := tts.genConfig.SpeechConfig.VoiceConfig.PrebuiltVoiceConfig.VoiceName; got != "Puck" {
			t.Errorf("voice = %q, want Puck", got)
		}
	})

	t.Run("invalid configs rejected with ErrInvalidConfig", func(t *testing.T) {
		neg := -1
		zero := 0
		c := newDummyGenAIClient(t)
		cases := []struct {
			name string
			cfg  GeminiTTSConfig
		}{
			{"negative prefetch", GeminiTTSConfig{PrefetchSegments: &neg}},
			{"zero max chars", GeminiTTSConfig{MaxSegmentChars: &zero}},
			{"negative min chars", GeminiTTSConfig{MinSegmentChars: &neg}},
			{"client and clientConfig", GeminiTTSConfig{Client: c, ClientConfig: &genai.ClientConfig{APIKey: "k"}}},
			{"voice and speechConfig", GeminiTTSConfig{VoiceName: "Kore", SpeechConfig: &genai.SpeechConfig{LanguageCode: "en-US"}}},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				if _, err := NewGeminiTTS(tc.cfg); !errors.Is(err, ErrInvalidConfig) {
					t.Fatalf("err = %v, want wrapping ErrInvalidConfig", err)
				}
			})
		}
	})

	t.Run("zero value and nil return ErrInvalidConfig", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			tts  *GeminiTTS
		}{
			{name: "nil", tts: nil},
			{name: "zero", tts: &GeminiTTS{}},
		} {
			t.Run(tc.name, func(t *testing.T) {
				var gotErr error
				for _, err := range tc.tts.Synthesize(context.Background(), textSeq("Hi.")) {
					gotErr = err
				}
				if !errors.Is(gotErr, ErrInvalidConfig) {
					t.Fatalf("err = %v, want wrapping ErrInvalidConfig", gotErr)
				}
			})
		}
	})

	t.Run("defensive SpeechConfig cloning", func(t *testing.T) {
		sample := []byte{1, 2, 3}
		sc := &genai.SpeechConfig{
			LanguageCode: "en-US",
			VoiceConfig: &genai.VoiceConfig{
				PrebuiltVoiceConfig:   &genai.PrebuiltVoiceConfig{VoiceName: "Aoede"},
				ReplicatedVoiceConfig: &genai.ReplicatedVoiceConfig{VoiceSampleAudio: sample},
			},
		}
		tts, err := NewGeminiTTS(GeminiTTSConfig{SpeechConfig: sc})
		if err != nil {
			t.Fatalf("NewGeminiTTS failed: %v", err)
		}
		sc.LanguageCode = "fr-FR"
		sc.VoiceConfig.PrebuiltVoiceConfig.VoiceName = "MUTATED"
		sample[0] = 99

		got := tts.genConfig.SpeechConfig
		if got.LanguageCode != "en-US" || got.VoiceConfig.PrebuiltVoiceConfig.VoiceName != "Aoede" || got.VoiceConfig.ReplicatedVoiceConfig.VoiceSampleAudio[0] != 1 {
			t.Fatalf("SpeechConfig mutated through caller reference: %+v", got)
		}
	})

	t.Run("projects model infers VertexAI backend on lazy client", func(t *testing.T) {
		tts, err := NewGeminiTTS(GeminiTTSConfig{
			Model: "projects/my-proj/locations/global/publishers/google/models/gemini-3.8-flash-lite-tts",
			ClientConfig: &genai.ClientConfig{
				APIKey: "express-key",
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiTTS failed: %v", err)
		}
		client, err := tts.client.get(context.Background())
		if err != nil {
			t.Fatalf("client.get failed: %v", err)
		}
		if got := client.ClientConfig().Backend; got != genai.BackendVertexAI {
			t.Errorf("Backend = %v, want BackendVertexAI", got)
		}
	})
}

func TestGeminiTTS_SplitSegmentAndAsPCM(t *testing.T) {
	t.Run("splitTTSSegment", func(t *testing.T) {
		cjk22 := "一二三四五六七八九十一二三四五六七八九十一二" // 22 runes, 66 UTF-8 bytes
		cjk20 := "一二三四五六七八九十一二三四五六七八九十"
		cjk2 := "一二"

		tests := []struct {
			name      string
			buf       string
			maxChars  int
			minChars  int
			wantSeg   string
			wantRest  string
			wantSplit bool
		}{
			{
				name:      "latin period with space",
				buf:       "Hello world. Next",
				maxChars:  240,
				minChars:  0,
				wantSeg:   "Hello world. ",
				wantRest:  "Next",
				wantSplit: true,
			},
			{
				name:      "decimal and comma do not split",
				buf:       "Pi is 3.5, roughly",
				maxChars:  240,
				minChars:  0,
				wantSeg:   "",
				wantRest:  "Pi is 3.5, roughly",
				wantSplit: false,
			},
			{
				name:      "devanagari danda and ellipsis with closers",
				buf:       "नमस्ते। आगे",
				maxChars:  240,
				minChars:  0,
				wantSeg:   "नमस्ते। ",
				wantRest:  "आगे",
				wantSplit: true,
			},
			{
				name:      "ellipsis with closing quote",
				buf:       "Wait…” Then",
				maxChars:  240,
				minChars:  0,
				wantSeg:   "Wait…” ",
				wantRest:  "Then",
				wantSplit: true,
			},
			{
				name:      "CJK full-width punctuation with closer and no space",
				buf:       "「こんにちは！」次",
				maxChars:  240,
				minChars:  0,
				wantSeg:   "「こんにちは！」",
				wantRest:  "次",
				wantSplit: true,
			},
			{
				name:      "line breaks split",
				buf:       "First line\n\nSecond",
				maxChars:  240,
				minChars:  0,
				wantSeg:   "First line\n\n",
				wantRest:  "Second",
				wantSplit: true,
			},
			{
				name:      "minChars groups short sentences",
				buf:       "Yellow. Y. E. L. L. O. W. Next one. ",
				maxChars:  240,
				minChars:  20,
				wantSeg:   "Yellow. Y. E. L. L. ",
				wantRest:  "O. W. Next one. ",
				wantSplit: true,
			},
			{
				name:      "abbreviation waits under minChars",
				buf:       "Dr. Smith is in",
				maxChars:  240,
				minChars:  20,
				wantSeg:   "",
				wantRest:  "Dr. Smith is in",
				wantSplit: false,
			},
			{
				name:      "maxChars cuts at last ASCII space",
				buf:       "alpha beta gamma delta",
				maxChars:  12,
				minChars:  0,
				wantSeg:   "alpha beta ",
				wantRest:  "gamma delta",
				wantSplit: true,
			},
			{
				name:      "maxChars ignores leading space at index 0",
				buf:       " abcdef",
				maxChars:  5,
				minChars:  0,
				wantSeg:   " abcd",
				wantRest:  "ef",
				wantSplit: true,
			},
			{
				name:      "maxChars cuts after CJK clause punctuation",
				buf:       "甲乙丙丁，戊己庚辛壬",
				maxChars:  7,
				minChars:  0,
				wantSeg:   "甲乙丙丁，",
				wantRest:  "戊己庚辛壬",
				wantSplit: true,
			},
			{
				name:      "maxChars hard rune cut on 22-rune CJK string",
				buf:       cjk22,
				maxChars:  20,
				minChars:  0,
				wantSeg:   cjk20,
				wantRest:  cjk2,
				wantSplit: true,
			},
		}

		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				gotSeg, gotRest, gotOK := splitTTSSegment(tc.buf, tc.maxChars, tc.minChars)
				if gotOK != tc.wantSplit || gotSeg != tc.wantSeg || gotRest != tc.wantRest {
					t.Errorf("splitTTSSegment(%q) = (%q, %q, %v), want (%q, %q, %v)",
						tc.buf, gotSeg, gotRest, gotOK, tc.wantSeg, tc.wantRest, tc.wantSplit)
				}
			})
		}
	})

	t.Run("asPCM", func(t *testing.T) {
		data := []byte{1, 2, 3, 4}
		tests := []struct {
			in   string
			want string
		}{
			{"audio/l16; rate=24000; channels=1", "audio/pcm;rate=24000"},
			{"audio/L16;codec=pcm;rate=16000", "audio/pcm;rate=16000"},
			{"audio/pcm", "audio/pcm;rate=24000"},
			{"audio/l16;rate=0", "audio/pcm;rate=24000"},
			{"audio/l16;rate=-1", "audio/pcm;rate=24000"},
			{"audio/mpeg", "audio/mpeg"},
		}
		for _, tc := range tests {
			t.Run(tc.in, func(t *testing.T) {
				got := asPCM(&genai.Blob{Data: data, MIMEType: tc.in})
				if got.MIMEType != tc.want {
					t.Errorf("asPCM(%q).MIMEType = %q, want %q", tc.in, got.MIMEType, tc.want)
				}
				if !bytes.Equal(got.Data, data) {
					t.Errorf("asPCM(%q) altered audio bytes", tc.in)
				}
			})
		}
	})
}

type fakeTTSServer struct {
	server *httptest.Server

	mu                    sync.Mutex
	texts                 []string
	closed                []string
	metadataRequests      int
	seenUA                []string
	seenXGoog             []string
	metadataStatus        int
	metadataHold          chan struct{}
	silentTexts           map[string]bool
	preambleEmptyAndText  bool
	requestErrors         map[string][]int
	errorsAfterAudio      map[string]int
	holdUntilNextStarted  string
	nextStreamDone        chan struct{}
	nextStreamDoneOnce    sync.Once
	holdForCancel         string
	heldCancelEntered     chan struct{}
	heldCancelEnteredOnce sync.Once
	inFlight              int
	maxInFlight           int
}

func newFakeTTSServer() *fakeTTSServer {
	s := &fakeTTSServer{
		silentTexts:       make(map[string]bool),
		requestErrors:     make(map[string][]int),
		errorsAfterAudio:  make(map[string]int),
		nextStreamDone:    make(chan struct{}),
		heldCancelEntered: make(chan struct{}),
	}
	s.server = httptest.NewServer(http.HandlerFunc(s.handle))
	return s
}

func (s *fakeTTSServer) close() {
	s.server.Close()
}

func (s *fakeTTSServer) baseURL() string {
	return s.server.URL + "/"
}

func (s *fakeTTSServer) handle(w http.ResponseWriter, r *http.Request) {
	s.mu.Lock()
	s.seenUA = append(s.seenUA, r.Header.Get("User-Agent"))
	s.seenXGoog = append(s.seenXGoog, r.Header.Get("X-Goog-Api-Client"))
	s.mu.Unlock()

	if r.Method == http.MethodGet {
		s.mu.Lock()
		s.metadataRequests++
		hold := s.metadataHold
		status := s.metadataStatus
		s.mu.Unlock()
		if hold != nil {
			select {
			case <-hold:
			case <-r.Context().Done():
				return
			}
		}
		if status >= 400 {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(status)
			_, _ = fmt.Fprintf(w, `{"error":{"code":%d,"message":"warmup error","status":"INTERNAL"}}`, status)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"name":"models/gemini-3.8-flash-lite-tts"}`))
		return
	}

	body, _ := io.ReadAll(r.Body)
	var req struct {
		Contents []struct {
			Parts []struct {
				Text string `json:"text"`
			} `json:"parts"`
		} `json:"contents"`
	}
	_ = json.Unmarshal(body, &req)
	prompt := ""
	if len(req.Contents) > 0 && len(req.Contents[0].Parts) > 0 {
		prompt = req.Contents[0].Parts[0].Text
	}

	s.mu.Lock()
	s.texts = append(s.texts, prompt)
	var preErr int
	if q := s.requestErrors[prompt]; len(q) > 0 {
		preErr = q[0]
		s.requestErrors[prompt] = q[1:]
	}
	silent := s.silentTexts[prompt]
	preamble := s.preambleEmptyAndText
	afterErr := s.errorsAfterAudio[prompt]
	holdNext := s.holdUntilNextStarted
	holdCancel := s.holdForCancel
	s.mu.Unlock()

	if preErr != 0 {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(preErr)
		_, _ = fmt.Fprintf(w, `{"error":{"code":%d,"message":"pre-stream failure","status":"ERROR"}}`, preErr)
		return
	}

	s.mu.Lock()
	s.inFlight++
	if s.inFlight > s.maxInFlight {
		s.maxInFlight = s.inFlight
	}
	s.mu.Unlock()

	defer func() {
		s.mu.Lock()
		s.inFlight--
		s.closed = append(s.closed, prompt)
		s.mu.Unlock()
		if holdNext != "" && prompt != holdNext {
			s.nextStreamDoneOnce.Do(func() { close(s.nextStreamDone) })
		}
	}()

	flusher, _ := w.(http.Flusher)
	w.Header().Set("Content-Type", "text/event-stream")
	w.WriteHeader(http.StatusOK)
	if flusher != nil {
		flusher.Flush()
	}

	if holdNext != "" && prompt == holdNext {
		select {
		case <-s.nextStreamDone:
		case <-r.Context().Done():
			return
		}
	}
	if holdCancel != "" && prompt == holdCancel {
		s.heldCancelEnteredOnce.Do(func() { close(s.heldCancelEntered) })
		<-r.Context().Done()
		return
	}
	if r.Context().Err() != nil {
		return
	}

	if preamble {
		_, _ = w.Write([]byte("data: {\"candidates\":[]}\n\n"))
		_, _ = w.Write([]byte("data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"not audio\"}]}}]}\n\n"))
		if flusher != nil {
			flusher.Flush()
		}
	}
	if !silent {
		encoded := base64.StdEncoding.EncodeToString([]byte(prompt))
		_, _ = fmt.Fprintf(w, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"inlineData\":{\"mimeType\":\"audio/l16; rate=24000; channels=1\",\"data\":%q}}]}}]}\n\n", encoded)
		if flusher != nil {
			flusher.Flush()
		}
	}
	if afterErr != 0 {
		_, _ = fmt.Fprintf(w, "data: {\"error\":{\"code\":%d,\"message\":\"mid-stream error\",\"status\":\"UNAVAILABLE\"}}\n\n", afterErr)
		if flusher != nil {
			flusher.Flush()
		}
	}
}

func textSeq(deltas ...string) iter.Seq2[string, error] {
	return func(yield func(string, error) bool) {
		for _, d := range deltas {
			if !yield(d, nil) {
				return
			}
		}
	}
}

func TestGeminiTTS_PrefetchOrderWarmUpSilentCancelAndRetries(t *testing.T) {
	t.Run("sentence streaming, leading whitespace preserved, warmup once, tracking headers", func(t *testing.T) {
		srv := newFakeTTSServer()
		defer srv.close()

		zero := 0
		tts, err := NewGeminiTTS(GeminiTTSConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:      "test-key",
				Backend:     genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{BaseURL: srv.baseURL()},
			},
			MinSegmentChars: &zero,
		})
		if err != nil {
			t.Fatalf("NewGeminiTTS failed: %v", err)
		}

		// Turn 1: leading newline carried into first segment, trailing whitespace discarded.
		var events1 []EgressEvent
		for ev, err := range tts.Synthesize(context.Background(), textSeq("\n", "One. ", "Two. ", "   ")) {
			if err != nil {
				t.Fatalf("turn 1 failed: %v", err)
			}
			events1 = append(events1, ev)
		}
		var spoken1 []string
		for _, ev := range events1 {
			switch e := ev.(type) {
			case AudioChunk:
				if e.Blob.MIMEType != "audio/pcm;rate=24000" {
					t.Errorf("chunk mime = %q, want audio/pcm;rate=24000", e.Blob.MIMEType)
				}
			case AgentSpokenOutput:
				spoken1 = append(spoken1, e.Text)
			}
		}
		if !slices.Equal(spoken1, []string{"\nOne. ", "Two. "}) {
			t.Fatalf("spoken1 = %q, want [\"\\nOne. \" \"Two. \"]", spoken1)
		}

		// Turn 2: warm-up must NOT run a second time.
		for _, err := range tts.Synthesize(context.Background(), textSeq("Three.")) {
			if err != nil {
				t.Fatalf("turn 2 failed: %v", err)
			}
		}

		srv.mu.Lock()
		defer srv.mu.Unlock()
		if srv.metadataRequests != 1 {
			t.Errorf("metadataRequests = %d, want 1", srv.metadataRequests)
		}
		if !slices.Equal(srv.texts, []string{"One.", "Two.", "Three."}) {
			t.Errorf("texts = %q, want [One. Two. Three.]", srv.texts)
		}
		wantTrack := version.TrackingHeader(nil)
		for i, ua := range srv.seenUA {
			if !strings.Contains(ua, wantTrack) {
				t.Errorf("req[%d] User-Agent = %q, missing %q", i, ua, wantTrack)
			}
		}
		for i, xg := range srv.seenXGoog {
			if !strings.Contains(xg, wantTrack) {
				t.Errorf("req[%d] X-Goog-Api-Client = %q, missing %q", i, xg, wantTrack)
			}
		}
	})

	t.Run("first segment splits immediately while subsequent short sentences group up to MinSegmentChars", func(t *testing.T) {
		srv := newFakeTTSServer()
		defer srv.close()

		minChars := 20
		tts, err := NewGeminiTTS(GeminiTTSConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:      "test-key",
				Backend:     genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{BaseURL: srv.baseURL()},
			},
			MinSegmentChars: &minChars,
		})
		if err != nil {
			t.Fatalf("NewGeminiTTS failed: %v", err)
		}

		var spoken []string
		for ev, err := range tts.Synthesize(context.Background(), textSeq("Hi. ", "A. ", "B. ", "Long enough second sentence. ")) {
			if err != nil {
				t.Fatalf("Synthesize failed: %v", err)
			}
			if out, ok := ev.(AgentSpokenOutput); ok {
				spoken = append(spoken, out.Text)
			}
		}
		if !slices.Equal(spoken, []string{"Hi. ", "A. B. Long enough second sentence. "}) {
			t.Fatalf("spoken = %q, want [\"Hi. \" \"A. B. Long enough second sentence. \"]", spoken)
		}
		srv.mu.Lock()
		texts := slices.Clone(srv.texts)
		srv.mu.Unlock()
		if !slices.Equal(texts, []string{"Hi.", "A. B. Long enough second sentence."}) {
			t.Fatalf("texts = %q, want [\"Hi.\" \"A. B. Long enough second sentence.\"]", texts)
		}
	})

	t.Run("failed warm-up debug-logged and ignored; slow warm-up canceled immediately by barge-in", func(t *testing.T) {
		// Part 1: failed warm-up is logged at DEBUG and synthesis still succeeds.
		srv1 := newFakeTTSServer()
		srv1.metadataStatus = http.StatusInternalServerError
		defer srv1.close()

		var logBuf bytes.Buffer
		tts1, err := NewGeminiTTS(GeminiTTSConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:      "test-key",
				Backend:     genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{BaseURL: srv1.baseURL()},
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiTTS failed: %v", err)
		}
		tts1.logger = slog.New(slog.NewTextHandler(&logBuf, &slog.HandlerOptions{Level: slog.LevelDebug}))
		var spoken []string
		for ev, err := range tts1.Synthesize(context.Background(), textSeq("Hello.")) {
			if err != nil {
				t.Fatalf("Synthesize failed on warmup error: %v", err)
			}
			if s, ok := ev.(AgentSpokenOutput); ok {
				spoken = append(spoken, s.Text)
			}
		}
		if !slices.Equal(spoken, []string{"Hello."}) {
			t.Fatalf("spoken = %v, want [Hello.]", spoken)
		}
		if !strings.Contains(logBuf.String(), "level=DEBUG") {
			t.Errorf("expected DEBUG warm-up failure log, got %q", logBuf.String())
		}

		// Part 2: slow warm-up stops immediately when turnCtx is canceled (barge-in).
		srv2 := newFakeTTSServer()
		srv2.metadataHold = make(chan struct{})
		defer func() {
			close(srv2.metadataHold)
			srv2.close()
		}()
		tts2, err := NewGeminiTTS(GeminiTTSConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:      "test-key",
				Backend:     genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{BaseURL: srv2.baseURL()},
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiTTS failed: %v", err)
		}
		tts2.maxWarmUpWait = 5 * time.Second

		ctx, cancel := context.WithTimeout(context.Background(), 40*time.Millisecond)
		defer cancel()
		start := time.Now()
		for _, err := range tts2.Synthesize(ctx, textSeq("Interrupted.")) {
			if err != nil {
				t.Fatalf("unexpected error on cancel: %v", err)
			}
		}
		if elapsed := time.Since(start); elapsed > 500*time.Millisecond {
			t.Fatalf("Synthesize took %v during slow warmup cancel, want prompt return", elapsed)
		}
		srv2.mu.Lock()
		nTexts := len(srv2.texts)
		srv2.mu.Unlock()
		if nTexts != 0 {
			t.Errorf("texts count = %d, want 0 when canceled during warmup", nTexts)
		}
	})

	t.Run("ordered first-attempt dispatch and strict reply order with prefetch", func(t *testing.T) {
		for iterNum := range 5 {
			srv := newFakeTTSServer()
			srv.holdUntilNextStarted = "One."
			zero := 0
			one := 1
			tts, err := NewGeminiTTS(GeminiTTSConfig{
				ClientConfig: &genai.ClientConfig{
					APIKey:      "test-key",
					Backend:     genai.BackendGeminiAPI,
					HTTPOptions: genai.HTTPOptions{BaseURL: srv.baseURL()},
				},
				MinSegmentChars:  &zero,
				PrefetchSegments: &one,
			})
			if err != nil {
				srv.close()
				t.Fatalf("NewGeminiTTS failed: %v", err)
			}

			var spoken []string
			var audioTexts []string
			for ev, err := range tts.Synthesize(context.Background(), textSeq("One. Two. Three.")) {
				if err != nil {
					srv.close()
					t.Fatalf("iter %d: Synthesize failed: %v", iterNum, err)
				}
				switch e := ev.(type) {
				case AudioChunk:
					audioTexts = append(audioTexts, string(e.Blob.Data))
				case AgentSpokenOutput:
					spoken = append(spoken, e.Text)
				}
			}
			srv.mu.Lock()
			gotTexts := slices.Clone(srv.texts)
			gotClosed := slices.Clone(srv.closed)
			maxInFlight := srv.maxInFlight
			srv.mu.Unlock()
			srv.close()

			if !slices.Equal(gotTexts, []string{"One.", "Two.", "Three."}) {
				t.Fatalf("iter %d: texts = %q, want [One. Two. Three.]", iterNum, gotTexts)
			}
			if len(gotClosed) < 2 || gotClosed[0] != "Two." || gotClosed[1] != "One." {
				t.Fatalf("iter %d: closed = %q, want [Two. One. ...]", iterNum, gotClosed)
			}
			if maxInFlight > 2 {
				t.Fatalf("iter %d: maxInFlight = %d, want <= 2 for PrefetchSegments=1", iterNum, maxInFlight)
			}
			if !slices.Equal(audioTexts, []string{"One.", "Two.", "Three."}) {
				t.Fatalf("iter %d: audioTexts = %q, want [One. Two. Three.]", iterNum, audioTexts)
			}
			if !slices.Equal(spoken, []string{"One. ", "Two. ", "Three."}) {
				t.Fatalf("iter %d: spoken = %q, want [\"One. \" \"Two. \" \"Three.\"]", iterNum, spoken)
			}
		}
	})

	t.Run("prefetch 0 runs strictly one segment at a time", func(t *testing.T) {
		srv := newFakeTTSServer()
		defer srv.close()
		zero := 0
		tts, err := NewGeminiTTS(GeminiTTSConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:      "test-key",
				Backend:     genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{BaseURL: srv.baseURL()},
			},
			MinSegmentChars:  &zero,
			PrefetchSegments: &zero,
		})
		if err != nil {
			t.Fatalf("NewGeminiTTS failed: %v", err)
		}
		for _, err := range tts.Synthesize(context.Background(), textSeq("One. Two. Three.")) {
			if err != nil {
				t.Fatalf("Synthesize failed: %v", err)
			}
		}
		srv.mu.Lock()
		defer srv.mu.Unlock()
		if srv.maxInFlight != 1 {
			t.Fatalf("maxInFlight = %d, want 1", srv.maxInFlight)
		}
	})

	t.Run("preamble skipped, silent segment logged and omitted, pre-canceled ctx makes zero requests", func(t *testing.T) {
		srv := newFakeTTSServer()
		srv.preambleEmptyAndText = true
		srv.silentTexts["Silent."] = true
		defer srv.close()

		var logBuf bytes.Buffer
		zero := 0
		tts, err := NewGeminiTTS(GeminiTTSConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:      "test-key",
				Backend:     genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{BaseURL: srv.baseURL()},
			},
			MinSegmentChars: &zero,
		})
		if err != nil {
			t.Fatalf("NewGeminiTTS failed: %v", err)
		}
		tts.logger = slog.New(slog.NewTextHandler(&logBuf, &slog.HandlerOptions{Level: slog.LevelDebug}))

		// Already-canceled context yields zero events and makes zero requests.
		canceledCtx, cancel := context.WithCancel(context.Background())
		cancel()
		for ev, err := range tts.Synthesize(canceledCtx, textSeq("Should not run.")) {
			t.Fatalf("pre-canceled ctx yielded ev=%#v err=%v", ev, err)
		}
		srv.mu.Lock()
		if len(srv.texts) != 0 || srv.metadataRequests != 0 {
			srv.mu.Unlock()
			t.Fatalf("pre-canceled ctx sent requests: texts=%d meta=%d", len(srv.texts), srv.metadataRequests)
		}
		srv.mu.Unlock()

		var spoken []string
		for ev, err := range tts.Synthesize(context.Background(), textSeq("Silent. Spoken.")) {
			if err != nil {
				t.Fatalf("Synthesize failed: %v", err)
			}
			if s, ok := ev.(AgentSpokenOutput); ok {
				spoken = append(spoken, s.Text)
			}
		}
		if !slices.Equal(spoken, []string{"Spoken."}) {
			t.Fatalf("spoken = %q, want [Spoken.]", spoken)
		}
		if !strings.Contains(logBuf.String(), "level=WARN") {
			t.Errorf("expected WARN log for silent segment, got %q", logBuf.String())
		}
	})

	t.Run("early consumer break and synthesis error do not deadlock on blocked text iterator", func(t *testing.T) {
		srv := newFakeTTSServer()
		srv.requestErrors["Fail."] = []int{http.StatusBadRequest}
		defer srv.close()

		zero := 0
		tts, err := NewGeminiTTS(GeminiTTSConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:      "test-key",
				Backend:     genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{BaseURL: srv.baseURL()},
			},
			MinSegmentChars: &zero,
		})
		if err != nil {
			t.Fatalf("NewGeminiTTS failed: %v", err)
		}

		// Case 1: early consumer break while text blocks with active ctx.
		unblock1 := make(chan struct{})
		defer close(unblock1)
		text1 := func(yield func(string, error) bool) {
			if !yield("First. ", nil) {
				return
			}
			<-unblock1
		}
		done1 := make(chan struct{})
		go func() {
			defer close(done1)
			for ev, err := range tts.Synthesize(context.Background(), text1) {
				if err != nil {
					t.Errorf("unexpected err: %v", err)
				}
				if _, ok := ev.(AgentSpokenOutput); ok {
					break
				}
			}
		}()
		select {
		case <-done1:
		case <-time.After(1 * time.Second):
			t.Fatal("early break deadlocked waiting on blocked text iterator")
		}

		// Case 2: non-transient synthesis error on segment 1 while text blocks with active ctx.
		unblock2 := make(chan struct{})
		defer close(unblock2)
		text2 := func(yield func(string, error) bool) {
			if !yield("Fail. ", nil) {
				return
			}
			<-unblock2
		}
		done2 := make(chan error, 1)
		go func() {
			var gotErr error
			for _, err := range tts.Synthesize(context.Background(), text2) {
				gotErr = err
			}
			done2 <- gotErr
		}()
		select {
		case gotErr := <-done2:
			if gotErr == nil {
				t.Fatal("expected HTTP 400 error, got nil")
			}
		case <-time.After(1 * time.Second):
			t.Fatal("synthesis error deadlocked waiting on blocked text iterator")
		}
	})

	t.Run("reasoner text iterator error propagates", func(t *testing.T) {
		srv := newFakeTTSServer()
		defer srv.close()
		tts, err := NewGeminiTTS(GeminiTTSConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:      "test-key",
				Backend:     genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{BaseURL: srv.baseURL()},
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiTTS failed: %v", err)
		}
		wantErr := errors.New("reasoner failed")
		text := func(yield func(string, error) bool) {
			yield("", wantErr)
		}
		var gotErr error
		for _, err := range tts.Synthesize(context.Background(), text) {
			gotErr = err
		}
		if !errors.Is(gotErr, wantErr) {
			t.Fatalf("err = %v, want %v", gotErr, wantErr)
		}
	})

	t.Run("retries transient pre-audio errors, respects 3-attempt cap, never retries non-transient or post-audio", func(t *testing.T) {
		srv := newFakeTTSServer()
		srv.requestErrors["RetryOnce."] = []int{http.StatusServiceUnavailable}
		srv.requestErrors["AlwaysFail."] = []int{http.StatusTooManyRequests, http.StatusTooManyRequests, http.StatusTooManyRequests}
		srv.requestErrors["BadReq."] = []int{http.StatusBadRequest}
		srv.errorsAfterAudio["MidFail."] = http.StatusServiceUnavailable
		defer srv.close()

		tts, err := NewGeminiTTS(GeminiTTSConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:      "test-key",
				Backend:     genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{BaseURL: srv.baseURL()},
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiTTS failed: %v", err)
		}
		tts.retryDelays = []time.Duration{5 * time.Millisecond, 10 * time.Millisecond}

		countPrompt := func(prompt string) int {
			srv.mu.Lock()
			defer srv.mu.Unlock()
			n := 0
			for _, x := range srv.texts {
				if x == prompt {
					n++
				}
			}
			return n
		}

		// 1. Single 503 before audio -> retried and succeeds (2 attempts).
		var spoken []string
		for ev, err := range tts.Synthesize(context.Background(), textSeq("RetryOnce.")) {
			if err != nil {
				t.Fatalf("RetryOnce failed: %v", err)
			}
			if s, ok := ev.(AgentSpokenOutput); ok {
				spoken = append(spoken, s.Text)
			}
		}
		if !slices.Equal(spoken, []string{"RetryOnce."}) || countPrompt("RetryOnce.") != 2 {
			t.Fatalf("RetryOnce spoken=%v attempts=%d, want [RetryOnce.] and 2", spoken, countPrompt("RetryOnce."))
		}

		// 2. Persistent 429 -> fails after exactly 3 attempts.
		var gotErr error
		for _, err := range tts.Synthesize(context.Background(), textSeq("AlwaysFail.")) {
			gotErr = err
		}
		if gotErr == nil || countPrompt("AlwaysFail.") != 3 {
			t.Fatalf("AlwaysFail err=%v attempts=%d, want non-nil and 3", gotErr, countPrompt("AlwaysFail."))
		}

		// 3. Non-transient 400 -> fails after 1 attempt.
		gotErr = nil
		for _, err := range tts.Synthesize(context.Background(), textSeq("BadReq.")) {
			gotErr = err
		}
		if gotErr == nil || countPrompt("BadReq.") != 1 {
			t.Fatalf("BadReq err=%v attempts=%d, want non-nil and 1", gotErr, countPrompt("BadReq."))
		}

		// 4. 503 after audio -> yields audio, fails after 1 attempt without retry, no AgentSpokenOutput.
		gotErr = nil
		var gotAudio, gotSpoken int
		for ev, err := range tts.Synthesize(context.Background(), textSeq("MidFail.")) {
			if err != nil {
				gotErr = err
				continue
			}
			switch ev.(type) {
			case AudioChunk:
				gotAudio++
			case AgentSpokenOutput:
				gotSpoken++
			}
		}
		if gotErr == nil || gotAudio != 1 || gotSpoken != 0 || countPrompt("MidFail.") != 1 {
			t.Fatalf("MidFail err=%v audio=%d spoken=%d attempts=%d, want err, 1, 0, 1", gotErr, gotAudio, gotSpoken, countPrompt("MidFail."))
		}
	})

	t.Run("barge-in cancels held synthesis stream and retry sleep promptly", func(t *testing.T) {
		srv := newFakeTTSServer()
		srv.holdForCancel = "Two."
		defer srv.close()

		zero := 0
		tts, err := NewGeminiTTS(GeminiTTSConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:      "test-key",
				Backend:     genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{BaseURL: srv.baseURL()},
			},
			MinSegmentChars: &zero,
		})
		if err != nil {
			t.Fatalf("NewGeminiTTS failed: %v", err)
		}

		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		var spoken []string
		for ev, err := range tts.Synthesize(ctx, textSeq("One. Two.")) {
			if err != nil {
				t.Fatalf("unexpected error on barge-in: %v", err)
			}
			if s, ok := ev.(AgentSpokenOutput); ok {
				spoken = append(spoken, s.Text)
				<-srv.heldCancelEntered
				cancel()
			}
		}
		if !slices.Equal(spoken, []string{"One. "}) {
			t.Fatalf("spoken = %q, want [\"One. \"]", spoken)
		}

		// Retry sleep wakes immediately on context cancel.
		srv2 := newFakeTTSServer()
		srv2.requestErrors["SlowRetry."] = []int{http.StatusServiceUnavailable}
		defer srv2.close()
		tts2, err := NewGeminiTTS(GeminiTTSConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:      "test-key",
				Backend:     genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{BaseURL: srv2.baseURL()},
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiTTS failed: %v", err)
		}
		tts2.retryDelays = []time.Duration{5 * time.Second}
		retryCtx, retryCancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
		defer retryCancel()
		start := time.Now()
		for _, err := range tts2.Synthesize(retryCtx, textSeq("SlowRetry.")) {
			if err != nil {
				t.Fatalf("unexpected error during canceled retry sleep: %v", err)
			}
		}
		if elapsed := time.Since(start); elapsed > 500*time.Millisecond {
			t.Fatalf("canceled retry sleep took %v, want prompt exit", elapsed)
		}
	})

	t.Run("transient TTS error classifier matrix", func(t *testing.T) {
		tests := []struct {
			name string
			err  error
			want bool
		}{
			{"nil", nil, false},
			{"canceled", context.Canceled, false},
			{"deadline", context.DeadlineExceeded, true},
			{"408", genai.APIError{Code: 408}, true},
			{"429", genai.APIError{Code: 429}, true},
			{"500", genai.APIError{Code: 500}, true},
			{"502", genai.APIError{Code: 502}, true},
			{"503", genai.APIError{Code: 503}, true},
			{"504", &genai.APIError{Code: 504}, true},
			{"400", genai.APIError{Code: 400}, false},
			{"403", genai.APIError{Code: 403}, false},
			{"net OpError", &net.OpError{Op: "dial", Net: "tcp", Err: syscall.ECONNREFUSED}, true},
			{"url.Error wrapping plain", &url.Error{Op: "Post", URL: "http://x", Err: errors.New("plain")}, false},
			{"url.Error wrapping EOF", &url.Error{Op: "Post", URL: "http://x", Err: io.EOF}, true},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				if got := isTransientTTSError(tc.err); got != tc.want {
					t.Errorf("isTransientTTSError(%v) = %v, want %v", tc.err, got, tc.want)
				}
			})
		}
	})
}

type ttsRoundTripFunc func(*http.Request) (*http.Response, error)

func (f ttsRoundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestGeminiTTS_EnvAPIVersionAndGoogleBaseURLNormalization(t *testing.T) {
	sseAudioBody := func() string {
		audioB64 := base64.StdEncoding.EncodeToString([]byte{1, 2, 3, 4})
		return fmt.Sprintf("data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"inlineData\":{\"mimeType\":\"audio/L16;rate=24000\",\"data\":%q}}]}}]}\n\n", audioB64)
	}

	t.Run("env GOOGLE_GENAI_API_VERSION used in HTTP path", func(t *testing.T) {
		t.Setenv("GOOGLE_GENAI_API_VERSION", "v1alpha")

		var mu sync.Mutex
		var paths []string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			mu.Lock()
			paths = append(paths, r.URL.Path)
			mu.Unlock()
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, sseAudioBody())
		}))
		defer srv.Close()

		tts, err := NewGeminiTTS(GeminiTTSConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:  "test-key",
				Backend: genai.BackendGeminiAPI,
				HTTPOptions: genai.HTTPOptions{
					BaseURL: srv.URL,
				},
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiTTS failed: %v", err)
		}

		for _, err := range tts.Synthesize(t.Context(), textSeq("Hello world.")) {
			if err != nil {
				t.Fatalf("Synthesize failed: %v", err)
			}
		}

		mu.Lock()
		gotPaths := slices.Clone(paths)
		mu.Unlock()
		if len(gotPaths) == 0 {
			t.Fatal("HTTP server received no requests")
		}
		const wantPath = "/v1alpha/models/gemini-3.8-flash-lite-tts:streamGenerateContent"
		if !slices.Contains(gotPaths, wantPath) {
			t.Fatalf("HTTP paths = %v, want %q", gotPaths, wantPath)
		}
	})

	t.Run("googleapis base URL extracts version and beats env GOOGLE_GENAI_API_VERSION", func(t *testing.T) {
		t.Setenv("GOOGLE_GENAI_API_VERSION", "v1")

		var mu sync.Mutex
		var urls []string
		tr := ttsRoundTripFunc(func(req *http.Request) (*http.Response, error) {
			mu.Lock()
			urls = append(urls, req.URL.String())
			mu.Unlock()
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": {"text/event-stream"}},
				Body:       io.NopCloser(strings.NewReader(sseAudioBody())),
			}, nil
		})

		tts, err := NewGeminiTTS(GeminiTTSConfig{
			ClientConfig: &genai.ClientConfig{
				APIKey:     "test-key",
				Backend:    genai.BackendGeminiAPI,
				HTTPClient: &http.Client{Transport: tr},
				HTTPOptions: genai.HTTPOptions{
					BaseURL: "https://generativelanguage.googleapis.com/v1alpha",
				},
			},
		})
		if err != nil {
			t.Fatalf("NewGeminiTTS failed: %v", err)
		}

		for _, err := range tts.Synthesize(t.Context(), textSeq("Hello world.")) {
			if err != nil {
				t.Fatalf("Synthesize failed: %v", err)
			}
		}

		mu.Lock()
		gotURLs := slices.Clone(urls)
		mu.Unlock()
		if len(gotURLs) == 0 {
			t.Fatal("transport received no requests")
		}
		const wantURL = "https://generativelanguage.googleapis.com/v1alpha/models/gemini-3.8-flash-lite-tts:streamGenerateContent?alt=sse"
		if !slices.Contains(gotURLs, wantURL) {
			t.Fatalf("HTTP URLs = %v, want %q", gotURLs, wantURL)
		}
	})
}
