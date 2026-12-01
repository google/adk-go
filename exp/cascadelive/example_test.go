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

package cascadelive_test

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"log"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/exp/cascadelive"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

type exampleIngress struct{}

func (exampleIngress) Transcribe(_ context.Context, audio iter.Seq[*genai.Blob]) iter.Seq2[cascadelive.IngressEvent, error] {
	return func(yield func(cascadelive.IngressEvent, error) bool) {
		for blob := range audio {
			if !yield(cascadelive.UserTurnFinished{Text: string(blob.Data)}, nil) {
				return
			}
		}
	}
}

type exampleEgress struct{}

func (exampleEgress) Synthesize(_ context.Context, text iter.Seq2[string, error]) iter.Seq2[cascadelive.EgressEvent, error] {
	return func(yield func(cascadelive.EgressEvent, error) bool) {
		for chunk, err := range text {
			if err != nil {
				yield(nil, err)
				return
			}
			if !yield(cascadelive.AudioChunk{
				Blob: &genai.Blob{
					MIMEType: "audio/pcm",
					Data:     []byte("<tts>" + chunk),
				},
			}, nil) {
				return
			}
			if !yield(cascadelive.AgentSpokenOutput{Text: chunk}, nil) {
				return
			}
		}
	}
}

type exampleTextLLM struct{}

func (exampleTextLLM) Capabilities() model.Capabilities { return model.Capabilities{} }

func (exampleTextLLM) Name() string { return "gemini-2.5-flash" }

func (exampleTextLLM) GenerateContent(_ context.Context, _ *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(&model.LLMResponse{
			Content: genai.NewContentFromText("Hi there!", genai.RoleModel),
		}, nil)
	}
}

func ExampleNew() {
	cascade, err := cascadelive.New(cascadelive.Config{
		Model:   exampleTextLLM{},
		Ingress: exampleIngress{},
		Egress:  exampleEgress{},
	})
	if err != nil {
		log.Fatal(err)
	}

	a, err := llmagent.New(llmagent.Config{
		Name:  "voice_assistant",
		Model: cascade,
	})
	if err != nil {
		log.Fatal(err)
	}

	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             a,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		log.Fatal(err)
	}

	queue := agent.NewLiveRequestQueue()
	queue.SendRealtime(&genai.Blob{
		MIMEType: "audio/pcm",
		Data:     []byte("hello"),
	})
	queue.SendAudioStreamEnd()

	ctx := context.Background()
	liveSess, events, err := r.RunLive(ctx, "user", "s1", agent.LiveRunConfig{}, runner.WithLiveRequestQueue(queue))
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = liveSess.Close() }()

	for ev, err := range events {
		if err != nil {
			log.Fatal(err)
		}
		if ev.InputTranscription != nil && ev.InputTranscription.Finished {
			fmt.Printf("user: %s\n", ev.InputTranscription.Text)
		}
		if ev.Content != nil {
			for _, part := range ev.Content.Parts {
				if part != nil && part.InlineData != nil {
					fmt.Printf("audio: %s\n", string(part.InlineData.Data))
				}
			}
		}
		if ev.OutputTranscription != nil && ev.OutputTranscription.Finished {
			fmt.Printf("assistant: %s\n", ev.OutputTranscription.Text)
		}
		if ev.TurnComplete {
			break
		}
	}

	// Output:
	// user: hello
	// audio: <tts>Hi there!
	// assistant: Hi there!
}

// NewGeminiSTT validates configuration for Gemini streaming transcription and
// defers client initialization until first use. Negative MaxReplayMs values
// return an error wrapping ErrInvalidConfig.
func ExampleNewGeminiSTT() {
	maxReplay := 5000
	stt, err := cascadelive.NewGeminiSTT(cascadelive.GeminiSTTConfig{
		AudioTranscriptionConfig: &genai.AudioTranscriptionConfig{
			LanguageCodes:    []string{"en-US"},
			CustomVocabulary: []string{"Cymbal Direct", "Altostrat"},
		},
		ActivityDetection: &genai.AutomaticActivityDetection{
			Disabled: true, // Use client-side SendActivityStart/SendActivityEnd.
		},
		MaxReplayMs: &maxReplay,
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("stt configured:", stt != nil)

	negative := -1
	_, err = cascadelive.NewGeminiSTT(cascadelive.GeminiSTTConfig{MaxReplayMs: &negative})
	fmt.Println("negative maxReplay rejected:", errors.Is(err, cascadelive.ErrInvalidConfig))

	// Output:
	// stt configured: true
	// negative maxReplay rejected: true
}

// NewGeminiTTS configures Gemini streaming text-to-speech and composes with
// NewGeminiSTT into CascadeLive using a model name. Client initialization and
// model resolution happen lazily on first use.
func ExampleNewGeminiTTS() {
	stt, err := cascadelive.NewGeminiSTT(cascadelive.GeminiSTTConfig{})
	if err != nil {
		log.Fatal(err)
	}

	minChars := 40
	maxChars := 200
	prefetch := 1
	tts, err := cascadelive.NewGeminiTTS(cascadelive.GeminiTTSConfig{
		VoiceName:        "Kore",
		MinSegmentChars:  &minChars,
		MaxSegmentChars:  &maxChars,
		PrefetchSegments: &prefetch,
	})
	if err != nil {
		log.Fatal(err)
	}

	cascade, err := cascadelive.New(cascadelive.Config{
		ModelName: "gemini-2.5-flash",
		Ingress:   stt,
		Egress:    tts,
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("cascade model name:", cascade.Name())

	// Output:
	// cascade model name: gemini-2.5-flash
}

type redactingEgress struct {
	inner cascadelive.LiveEgress
}

func (r redactingEgress) Synthesize(ctx context.Context, text iter.Seq2[string, error]) iter.Seq2[cascadelive.EgressEvent, error] {
	redacted := func(yield func(string, error) bool) {
		for chunk, err := range text {
			if err != nil {
				yield("", err)
				return
			}
			if !yield(strings.ReplaceAll(chunk, "SECRET", "[redacted]"), nil) {
				return
			}
		}
	}
	return r.inner.Synthesize(ctx, redacted)
}

// A custom LiveEgress wrapper can transform or redact streamed model text
// before a single audio frame is synthesized by the inner egress transform.
func ExampleLiveEgress() {
	egress := redactingEgress{inner: exampleEgress{}}
	stream := func(yield func(string, error) bool) {
		yield("Your code is SECRET.", nil)
	}
	for ev, err := range egress.Synthesize(context.Background(), stream) {
		if err != nil {
			log.Fatal(err)
		}
		switch e := ev.(type) {
		case cascadelive.AudioChunk:
			fmt.Println("audio:", string(e.Blob.Data))
		case cascadelive.AgentSpokenOutput:
			fmt.Println("spoken:", e.Text)
		}
	}

	// Output:
	// audio: <tts>Your code is [redacted].
	// spoken: Your code is [redacted].
}
