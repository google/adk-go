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

package runner_test

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"

	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// liveScript is what the scripted Live API server sends on one connection.
type liveScript struct {
	// afterSetup is sent right after the server acknowledges the setup
	// message.
	afterSetup []string
	// afterInput is sent after each complete user turn (turnComplete true)
	// and, unless turnOnly is true, after each realtime input message.
	afterInput []string
	// turnOnly restricts afterInput to complete clientContent turns.
	turnOnly bool
}

// liveSetup holds the fields of a Live API setup message that the Examples
// print.
type liveSetup struct {
	GenerationConfig *struct {
		ResponseModalities []string `json:"responseModalities"`
	} `json:"generationConfig"`
	InputAudioTranscription  json.RawMessage `json:"inputAudioTranscription"`
	OutputAudioTranscription json.RawMessage `json:"outputAudioTranscription"`
	SessionResumption        json.RawMessage `json:"sessionResumption"`
}

// scriptedLiveServer plays the Gemini Live API over a WebSocket served by an
// httptest server on the loopback interface. It records the setup message of
// each connection and the text of each turn it receives, before it sends the
// replies that the turn triggers, so a caller that has seen a reply in the
// event stream can read the records of everything sent before it.
type scriptedLiveServer struct {
	url  string
	stop func()

	mu     sync.Mutex
	setups []liveSetup
	turns  []string
}

// startScriptedLiveServer starts a server that answers connection n
// (counting from zero) with scripts[n], or with the last script once n runs
// past the end. Its setup acknowledgement gives the connection the Live API
// session ID "live-session-1".
func startScriptedLiveServer(scripts ...liveScript) *scriptedLiveServer {
	s := &scriptedLiveServer{}
	var upgrader websocket.Upgrader
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		conn, err := upgrader.Upgrade(w, req, nil)
		if err != nil {
			return
		}
		defer func() { _ = conn.Close() }()
		_, data, err := conn.ReadMessage()
		if err != nil {
			return
		}
		var setupMsg struct {
			Setup liveSetup `json:"setup"`
		}
		if err := json.Unmarshal(data, &setupMsg); err != nil {
			return
		}
		s.mu.Lock()
		n := len(s.setups)
		s.setups = append(s.setups, setupMsg.Setup)
		s.mu.Unlock()
		script := scripts[min(n, len(scripts)-1)]

		send := func(msgs []string) bool {
			for _, m := range msgs {
				if err := conn.WriteMessage(websocket.TextMessage, []byte(m)); err != nil {
					return false
				}
			}
			return true
		}
		if !send([]string{`{"setupComplete":{"sessionId":"live-session-1"}}`}) || !send(script.afterSetup) {
			return
		}
		for {
			_, data, err := conn.ReadMessage()
			if err != nil {
				return // ADK closed the connection
			}
			var msg struct {
				ClientContent *struct {
					Turns        []*genai.Content `json:"turns"`
					TurnComplete bool             `json:"turnComplete"`
				} `json:"clientContent"`
				RealtimeInput *json.RawMessage `json:"realtimeInput"`
			}
			if err := json.Unmarshal(data, &msg); err != nil {
				return
			}
			switch {
			case msg.ClientContent != nil:
				s.mu.Lock()
				for _, turn := range msg.ClientContent.Turns {
					for _, p := range turn.Parts {
						s.turns = append(s.turns, fmt.Sprintf("%q (turnComplete %v)", p.Text, msg.ClientContent.TurnComplete))
					}
				}
				s.mu.Unlock()
				if !msg.ClientContent.TurnComplete {
					continue
				}
			case msg.RealtimeInput == nil || script.turnOnly:
				continue
			}
			if !send(script.afterInput) {
				return
			}
		}
	}))
	s.url = strings.Replace(srv.URL, "http", "ws", 1)
	s.stop = srv.Close
	return s
}

// newLiveRunner returns a runner for an LLM agent whose Gemini model talks
// to the Live API at url. For a real model, leave out HTTPOptions, pass your
// API key, and use a Live model name.
func newLiveRunner(url string, sessions session.Service) *runner.Runner {
	llm, err := gemini.NewModel(context.Background(), "gemini-live-2.5-flash-native-audio", &genai.ClientConfig{
		Backend:     genai.BackendGeminiAPI,
		APIKey:      "fake-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: url},
	})
	if err != nil {
		log.Fatal(err)
	}
	a, err := llmagent.New(llmagent.Config{
		Name:        "geo_agent",
		Model:       llm,
		Instruction: "Answer geography questions in one sentence.",
	})
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: a, SessionService: sessions, AutoCreateSession: true})
	if err != nil {
		log.Fatal(err)
	}
	return r
}

// liveSetupFor starts a live run with cfg whose queue is already closed, so
// that ADK connects, sends the setup message and closes the connection, and
// returns the setup message the server received.
func liveSetupFor(r *runner.Runner, srv *scriptedLiveServer, cfg agent.LiveRunConfig) liveSetup {
	queue := agent.NewLiveRequestQueue()
	queue.Close()
	liveSess, events, err := r.RunLive(context.Background(), "user", "s1", cfg, runner.WithLiveRequestQueue(queue))
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = liveSess.Close() }()
	for _, err := range events {
		if err != nil {
			log.Fatal(err)
		}
	}
	srv.mu.Lock()
	defer srv.mu.Unlock()
	return srv.setups[len(srv.setups)-1]
}

// orNotSent returns raw as a string, or "(not sent)" when it is empty.
func orNotSent(raw json.RawMessage) string {
	if len(raw) == 0 {
		return "(not sent)"
	}
	return string(raw)
}

const answerTurn = `{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"Paris is the capital of France."}]},"turnComplete":true}}`

// A caller-owned LiveRequestQueue feeds a live run: the run sends what the
// caller queues to the model in order. LiveRequestQueue.Close stops the run
// gracefully: ADK sends what is already queued, closes the model connection,
// and the event stream ends without an error. After that, LiveSession.Send
// returns io.EOF, and the queue reports Closed.
//
// The live model here is a Gemini model whose client talks to an in-process
// WebSocket server that plays the model's part.
func ExampleWithLiveRequestQueue() {
	srv := startScriptedLiveServer(liveScript{afterInput: []string{answerTurn}})
	defer srv.stop()
	r := newLiveRunner(srv.url, session.InMemoryService())

	queue := agent.NewLiveRequestQueue()
	queue.SendContent(genai.NewContentFromText("What is the capital of France?", genai.RoleUser))

	cfg := agent.LiveRunConfig{ResponseModalities: []genai.Modality{genai.ModalityText}}
	liveSess, events, err := r.RunLive(context.Background(), "user", "s1", cfg, runner.WithLiveRequestQueue(queue))
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = liveSess.Close() }()

	for ev, err := range events {
		if err != nil {
			log.Fatal(err)
		}
		if ev.Content != nil {
			for _, p := range ev.Content.Parts {
				fmt.Printf("%s: %s\n", ev.Author, p.Text)
			}
		}
		if ev.TurnComplete {
			queue.Close()
		}
	}
	fmt.Println("the event stream ended")

	err = liveSess.Send(agent.LiveRequest{Content: genai.NewContentFromText("Thanks!", genai.RoleUser)})
	fmt.Printf("Send after the run returns io.EOF: %v\n", errors.Is(err, io.EOF))
	fmt.Printf("queue closed: %v\n", queue.Closed())

	// Output:
	// geo_agent: Paris is the capital of France.
	// the event stream ended
	// Send after the run returns io.EOF: true
	// queue closed: true
}

// A live run asks the Live API for transcriptions of the user's audio and
// of the model's audio unless the LiveRunConfig opts out. A nil
// InputAudioTranscription or OutputAudioTranscription is sent as an empty
// config, which turns the transcription on; DisableInputAudioTranscription
// and DisableOutputAudioTranscription leave it out of the setup message, even
// when the matching config is set.
func ExampleRunner_RunLive_audioTranscription() {
	srv := startScriptedLiveServer(liveScript{})
	defer srv.stop()
	r := newLiveRunner(srv.url, session.InMemoryService())

	configs := []struct {
		name string
		cfg  agent.LiveRunConfig
	}{
		{"zero value", agent.LiveRunConfig{}},
		{"input transcription disabled", agent.LiveRunConfig{
			InputAudioTranscription:        &genai.AudioTranscriptionConfig{},
			DisableInputAudioTranscription: true,
		}},
		{"both disabled", agent.LiveRunConfig{
			DisableInputAudioTranscription:  true,
			DisableOutputAudioTranscription: true,
		}},
	}
	for _, c := range configs {
		setup := liveSetupFor(r, srv, c.cfg)
		fmt.Printf("%s:\n", c.name)
		fmt.Printf("  inputAudioTranscription:  %s\n", orNotSent(setup.InputAudioTranscription))
		fmt.Printf("  outputAudioTranscription: %s\n", orNotSent(setup.OutputAudioTranscription))
	}

	// Output:
	// zero value:
	//   inputAudioTranscription:  {}
	//   outputAudioTranscription: {}
	// input transcription disabled:
	//   inputAudioTranscription:  (not sent)
	//   outputAudioTranscription: {}
	// both disabled:
	//   inputAudioTranscription:  (not sent)
	//   outputAudioTranscription: (not sent)
}

// Runner.RunLive asks for audio responses when LiveRunConfig.ResponseModalities
// is nil. A non-nil value is kept: [TEXT] asks for text, and an empty slice
// leaves the response modalities out of the setup message, so the server's
// default applies. The caller's LiveRunConfig is not changed.
func ExampleRunner_RunLive_responseModalities() {
	srv := startScriptedLiveServer(liveScript{})
	defer srv.stop()
	r := newLiveRunner(srv.url, session.InMemoryService())

	configs := []struct {
		name       string
		modalities []genai.Modality
	}{
		{"nil", nil},
		{"[TEXT]", []genai.Modality{genai.ModalityText}},
		{"empty slice", []genai.Modality{}},
	}
	for _, c := range configs {
		cfg := agent.LiveRunConfig{ResponseModalities: c.modalities}
		setup := liveSetupFor(r, srv, cfg)
		sent := "(not sent)"
		if setup.GenerationConfig != nil && setup.GenerationConfig.ResponseModalities != nil {
			sent = fmt.Sprint(setup.GenerationConfig.ResponseModalities)
		}
		fmt.Printf("%s: responseModalities %s, caller's field still nil: %v\n", c.name, sent, cfg.ResponseModalities == nil)
	}

	// Output:
	// nil: responseModalities [AUDIO], caller's field still nil: true
	// [TEXT]: responseModalities [TEXT], caller's field still nil: false
	// empty slice: responseModalities (not sent), caller's field still nil: false
}

// LiveRequest.Partial sends content to the model without ending the user's
// turn, and the session does not store it. A complete turn is stored as a
// user event. LiveRequest.StateDelta is applied to the session state when the
// run reads the request, and is stored on the event the request records.
func ExampleRunner_RunLive_partialAndStateDelta() {
	srv := startScriptedLiveServer(liveScript{afterInput: []string{answerTurn}})
	defer srv.stop()
	sessions := session.InMemoryService()
	r := newLiveRunner(srv.url, sessions)
	ctx := context.Background()

	queue := agent.NewLiveRequestQueue()
	queue.Send(agent.LiveRequest{
		Content: genai.NewContentFromText("I'm planning a trip to France.", genai.RoleUser),
		Partial: true,
	})
	queue.Send(agent.LiveRequest{
		Content:    genai.NewContentFromText("What is its capital?", genai.RoleUser),
		StateDelta: map[string]any{"trip_country": "France"},
	})

	cfg := agent.LiveRunConfig{ResponseModalities: []genai.Modality{genai.ModalityText}}
	liveSess, events, err := r.RunLive(ctx, "user", "s1", cfg, runner.WithLiveRequestQueue(queue))
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = liveSess.Close() }()
	for ev, err := range events {
		if err != nil {
			log.Fatal(err)
		}
		if ev.TurnComplete {
			queue.Close()
		}
	}

	fmt.Println("The model received:")
	srv.mu.Lock()
	for _, turn := range srv.turns {
		fmt.Println("  " + turn)
	}
	srv.mu.Unlock()

	resp, err := sessions.Get(ctx, &session.GetRequest{AppName: "app", UserID: "user", SessionID: "s1"})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("The session stored:")
	for ev := range resp.Session.Events().All() {
		var texts []string
		if ev.Content != nil {
			for _, p := range ev.Content.Parts {
				texts = append(texts, fmt.Sprintf("%q", p.Text))
			}
		}
		fmt.Printf("  %s: %s, state delta %v\n", ev.Author, strings.Join(texts, " "), ev.Actions.StateDelta)
	}
	country, err := resp.Session.State().Get("trip_country")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("  state trip_country = %v\n", country)

	// Output:
	// The model received:
	//   "I'm planning a trip to France." (turnComplete false)
	//   "What is its capital?" (turnComplete true)
	// The session stored:
	//   user: "What is its capital?", state delta map[trip_country:France]
	//   geo_agent: "Paris is the capital of France.", state delta map[]
	//   geo_agent: , state delta map[]
	//   state trip_country = France
}

// With LiveRunConfig.SessionResumption set, ADK keeps the newest resumption
// handle the Live API sends, and the event built from that update carries it.
// When the server announces with a GoAway that it will close the connection,
// ADK reconnects with the handle, and the run goes on in the same event
// stream, which gets no event for the GoAway. ADK keeps the handle in its own
// copy of the config: the caller's SessionResumption is not changed.
//
// Here the server sends a handle and a GoAway on the first connection, and
// the answer on the second.
func ExampleRunner_RunLive_sessionResumption() {
	srv := startScriptedLiveServer(
		liveScript{afterInput: []string{
			`{"sessionResumptionUpdate":{"newHandle":"handle-1","resumable":true}}`,
			`{"goAway":{"timeLeft":"10s"}}`,
		}},
		liveScript{afterSetup: []string{answerTurn}},
	)
	defer srv.stop()
	r := newLiveRunner(srv.url, session.InMemoryService())

	cfg := agent.LiveRunConfig{
		ResponseModalities: []genai.Modality{genai.ModalityText},
		SessionResumption:  &genai.SessionResumptionConfig{},
	}
	queue := agent.NewLiveRequestQueue()
	queue.SendContent(genai.NewContentFromText("What is the capital of France?", genai.RoleUser))
	liveSess, events, err := r.RunLive(context.Background(), "user", "s1", cfg, runner.WithLiveRequestQueue(queue))
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = liveSess.Close() }()
	for ev, err := range events {
		if err != nil {
			log.Fatal(err)
		}
		if ev.SessionResumptionHandle != "" {
			fmt.Printf("event with resumption handle %q\n", ev.SessionResumptionHandle)
		}
		if ev.Content != nil {
			for _, p := range ev.Content.Parts {
				fmt.Printf("%s: %s\n", ev.Author, p.Text)
			}
		}
		if ev.TurnComplete {
			queue.Close()
		}
	}

	srv.mu.Lock()
	for i, s := range srv.setups {
		fmt.Printf("connection %d sessionResumption: %s\n", i+1, s.SessionResumption)
	}
	srv.mu.Unlock()
	fmt.Printf("caller's handle: %q\n", cfg.SessionResumption.Handle)

	// Output:
	// event with resumption handle "handle-1"
	// geo_agent: Paris is the capital of France.
	// connection 1 sessionResumption: {}
	// connection 2 sessionResumption: {"handle":"handle-1"}
	// caller's handle: ""
}

// A live run turns what the Live API sends into events. A finished input
// transcription becomes an event authored by "user", and an output
// transcription one authored by the agent. A voice activity signal becomes an
// event with VoiceActivity set. Every event carries the Live API session ID
// of its connection in LiveSessionID, except a transcription, resumption
// update or voice activity event with no content and no turn-complete or
// interrupted signal, which carries none.
func ExampleRunner_RunLive_eventFields() {
	srv := startScriptedLiveServer(liveScript{afterInput: []string{
		`{"voiceActivity":{"voiceActivityType":"ACTIVITY_START"}}`,
		`{"serverContent":{"inputTranscription":{"text":"What is the capital of France?","finished":true}}}`,
		`{"voiceActivity":{"voiceActivityType":"ACTIVITY_END"}}`,
		`{"serverContent":{"outputTranscription":{"text":"Paris is the capital of France.","finished":true}}}`,
		`{"serverContent":{"modelTurn":{"role":"model","parts":[{"inlineData":{"mimeType":"audio/pcm;rate=24000","data":"AAAA"}}]},"turnComplete":true}}`,
	}})
	defer srv.stop()
	r := newLiveRunner(srv.url, session.InMemoryService())

	queue := agent.NewLiveRequestQueue()
	queue.SendRealtime(&genai.Blob{MIMEType: "audio/pcm;rate=16000", Data: make([]byte, 320)})
	liveSess, events, err := r.RunLive(context.Background(), "user", "s1", agent.LiveRunConfig{}, runner.WithLiveRequestQueue(queue))
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = liveSess.Close() }()
	for ev, err := range events {
		if err != nil {
			log.Fatal(err)
		}
		var what string
		switch {
		case ev.VoiceActivity != nil:
			what = fmt.Sprintf("voice activity %s", ev.VoiceActivity.VoiceActivityType)
		case ev.InputTranscription != nil:
			what = fmt.Sprintf("input transcription %q", ev.InputTranscription.Text)
		case ev.OutputTranscription != nil:
			what = fmt.Sprintf("output transcription %q", ev.OutputTranscription.Text)
		case ev.Content != nil && len(ev.Content.Parts) > 0 && ev.Content.Parts[0].InlineData != nil:
			what = fmt.Sprintf("%s audio, turn complete %v", ev.Content.Parts[0].InlineData.MIMEType, ev.TurnComplete)
		}
		if what != "" {
			fmt.Printf("%s: %s, LiveSessionID %q\n", ev.Author, what, ev.LiveSessionID)
		}
		if ev.TurnComplete {
			queue.Close()
		}
	}

	// Output:
	// geo_agent: voice activity ACTIVITY_START, LiveSessionID ""
	// user: input transcription "What is the capital of France?", LiveSessionID ""
	// geo_agent: voice activity ACTIVITY_END, LiveSessionID ""
	// geo_agent: output transcription "Paris is the capital of France.", LiveSessionID ""
	// geo_agent: audio/pcm;rate=24000 audio, turn complete false, LiveSessionID "live-session-1"
}

// When a live agent transfers to a sub-agent via transfer_to_agent, ADK sends
// the function response as the connection's last message, closes the parent's
// connection, and opens a new live connection for the target agent in the same
// event stream without carrying over the parent's session resumption handle.
func ExampleRunner_RunLive_transfer() {
	srv := startScriptedLiveServer(
		liveScript{afterInput: []string{
			`{"sessionResumptionUpdate":{"newHandle":"parent-handle","resumable":true}}`,
			`{"toolCall":{"functionCalls":[{"id":"call-1","name":"transfer_to_agent","args":{"agent_name":"billing_agent"}}]}}`,
		}},
		liveScript{afterSetup: []string{
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"Billing here. How can I help?"}]},"turnComplete":true}}`,
		}},
	)
	defer srv.stop()

	ctx := context.Background()
	llm, err := gemini.NewModel(ctx, "gemini-live-2.5-flash-native-audio", &genai.ClientConfig{
		Backend:     genai.BackendGeminiAPI,
		APIKey:      "fake-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: srv.url},
	})
	if err != nil {
		log.Fatal(err)
	}
	billing, err := llmagent.New(llmagent.Config{
		Name:        "billing_agent",
		Description: "Handles billing questions.",
		Model:       llm,
	})
	if err != nil {
		log.Fatal(err)
	}
	triage, err := llmagent.New(llmagent.Config{
		Name:      "triage_agent",
		Model:     llm,
		SubAgents: []agent.Agent{billing},
	})
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             triage,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		log.Fatal(err)
	}

	queue := agent.NewLiveRequestQueue()
	queue.SendContent(genai.NewContentFromText("I have a billing question.", genai.RoleUser))
	cfg := agent.LiveRunConfig{
		ResponseModalities: []genai.Modality{genai.ModalityText},
		SessionResumption:  &genai.SessionResumptionConfig{},
	}
	liveSess, events, err := r.RunLive(ctx, "user", "s1", cfg, runner.WithLiveRequestQueue(queue))
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = liveSess.Close() }()

	for ev, err := range events {
		if err != nil {
			log.Fatal(err)
		}
		if ev.Actions.TransferToAgent != "" {
			fmt.Printf("%s transferred to %s\n", ev.Author, ev.Actions.TransferToAgent)
		}
		if ev.Content != nil {
			for _, p := range ev.Content.Parts {
				if p.Text != "" {
					fmt.Printf("%s: %s\n", ev.Author, p.Text)
				}
			}
		}
		if ev.Author == "billing_agent" && ev.TurnComplete {
			queue.Close()
		}
	}

	srv.mu.Lock()
	for i, s := range srv.setups {
		fmt.Printf("connection %d sessionResumption: %s\n", i+1, orNotSent(s.SessionResumption))
	}
	srv.mu.Unlock()

	// Output:
	// triage_agent transferred to billing_agent
	// billing_agent: Billing here. How can I help?
	// connection 1 sessionResumption: {}
	// connection 2 sessionResumption: {}
}

// Under a sequentialagent, ADK injects the task_completed tool into each live
// sub-agent. When a sub-agent calls task_completed, ADK sends the function
// response, ends that sub-agent's connection, and starts the next sub-agent in
// the same event stream.
func ExampleRunner_RunLive_taskCompleted() {
	srv := startScriptedLiveServer(
		liveScript{afterInput: []string{
			`{"toolCall":{"functionCalls":[{"id":"tc-1","name":"task_completed","args":{}}]}}`,
		}},
		liveScript{afterSetup: []string{
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"text":"Step two ready."}]},"turnComplete":true}}`,
		}},
	)
	defer srv.stop()

	ctx := context.Background()
	llm, err := gemini.NewModel(ctx, "gemini-live-2.5-flash-native-audio", &genai.ClientConfig{
		Backend:     genai.BackendGeminiAPI,
		APIKey:      "fake-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: srv.url},
	})
	if err != nil {
		log.Fatal(err)
	}
	step1, err := llmagent.New(llmagent.Config{Name: "step_one", Model: llm})
	if err != nil {
		log.Fatal(err)
	}
	step2, err := llmagent.New(llmagent.Config{Name: "step_two", Model: llm})
	if err != nil {
		log.Fatal(err)
	}
	seq, err := sequentialagent.New(sequentialagent.Config{
		AgentConfig: agent.Config{
			Name:      "pipeline",
			SubAgents: []agent.Agent{step1, step2},
		},
	})
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             seq,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	if err != nil {
		log.Fatal(err)
	}

	queue := agent.NewLiveRequestQueue()
	queue.SendContent(genai.NewContentFromText("Start the pipeline.", genai.RoleUser))
	cfg := agent.LiveRunConfig{ResponseModalities: []genai.Modality{genai.ModalityText}}
	liveSess, events, err := r.RunLive(ctx, "user", "s1", cfg, runner.WithLiveRequestQueue(queue))
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = liveSess.Close() }()

	for ev, err := range events {
		if err != nil {
			log.Fatal(err)
		}
		if ev.Content != nil {
			for _, p := range ev.Content.Parts {
				if p.FunctionCall != nil {
					fmt.Printf("%s called %s\n", ev.Author, p.FunctionCall.Name)
				}
				if p.Text != "" {
					fmt.Printf("%s: %s\n", ev.Author, p.Text)
				}
			}
		}
		if ev.Author == "step_two" && ev.TurnComplete {
			queue.Close()
		}
	}

	// Output:
	// step_one called task_completed
	// step_two: Step two ready.
}

// LiveSession.Close tears down an active live run immediately: it cancels the
// context of in-flight tool calls, closes the model connection, and ends the
// event stream promptly without an error. Unlike LiveRequestQueue.Close,
// LiveSession.Close does not mark the caller's queue closed, while subsequent
// LiveSession.Send calls return io.EOF.
func ExampleRunner_RunLive_close() {
	srv := startScriptedLiveServer(liveScript{afterInput: []string{
		`{"toolCall":{"functionCalls":[{"id":"call-1","name":"wait_task","args":{}}]}}`,
	}})
	defer srv.stop()

	toolStarted := make(chan struct{})
	toolCanceled := make(chan bool, 1)
	type emptyArgs struct{}
	type waitOut struct {
		Done bool `json:"done"`
	}
	waitTool, err := functiontool.New(functiontool.Config{
		Name:        "wait_task",
		Description: "Waits until canceled by LiveSession.Close.",
	}, func(ctx agent.Context, _ emptyArgs) (waitOut, error) {
		close(toolStarted)
		<-ctx.Done()
		toolCanceled <- true
		return waitOut{}, ctx.Err()
	})
	if err != nil {
		log.Fatal(err)
	}

	ctx := context.Background()
	llm, err := gemini.NewModel(ctx, "gemini-live-2.5-flash-native-audio", &genai.ClientConfig{
		Backend:     genai.BackendGeminiAPI,
		APIKey:      "fake-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: srv.url},
	})
	if err != nil {
		log.Fatal(err)
	}
	a, err := llmagent.New(llmagent.Config{
		Name:  "worker_agent",
		Model: llm,
		Tools: []tool.Tool{waitTool},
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
	queue.SendContent(genai.NewContentFromText("Run the background task.", genai.RoleUser))
	cfg := agent.LiveRunConfig{ResponseModalities: []genai.Modality{genai.ModalityText}}
	liveSess, events, err := r.RunLive(ctx, "user", "s1", cfg, runner.WithLiveRequestQueue(queue))
	if err != nil {
		log.Fatal(err)
	}

	closeDone := make(chan error, 1)
	go func() {
		<-toolStarted
		closeDone <- liveSess.Close()
	}()

	var streamErr error
	for _, err := range events {
		if err != nil {
			streamErr = err
		}
	}
	if err := <-closeDone; err != nil {
		log.Fatal(err)
	}

	sendErr := liveSess.Send(agent.LiveRequest{Content: genai.NewContentFromText("after close", genai.RoleUser)})
	fmt.Printf("stream error: %v\n", streamErr)
	fmt.Printf("tool canceled: %v\n", <-toolCanceled)
	fmt.Printf("Send after Close returns io.EOF: %v\n", errors.Is(sendErr, io.EOF))
	fmt.Printf("queue closed: %v\n", queue.Closed())

	// Output:
	// stream error: <nil>
	// tool canceled: true
	// Send after Close returns io.EOF: true
	// queue closed: false
}

// With LiveRunConfig.SaveLiveBlob enabled and an ArtifactService on the runner,
// ADK caches user audio, model audio, and user image frames and flushes them
// on TurnComplete as FileData events in order (user audio, model audio, user
// image ZIP archive) before yielding the TurnComplete event.
func ExampleRunner_RunLive_saveLiveBlob() {
	srv := startScriptedLiveServer(liveScript{
		turnOnly: true,
		afterInput: []string{
			`{"serverContent":{"modelTurn":{"role":"model","parts":[{"inlineData":{"mimeType":"audio/pcm;rate=24000","data":"bW9kZWwtcGNt"}}]},"turnComplete":true}}`,
		},
	})
	defer srv.stop()

	ctx := context.Background()
	artifacts := artifact.InMemoryService()
	llm, err := gemini.NewModel(ctx, "gemini-live-2.5-flash-native-audio", &genai.ClientConfig{
		Backend:     genai.BackendGeminiAPI,
		APIKey:      "fake-key",
		HTTPOptions: genai.HTTPOptions{BaseURL: srv.url},
	})
	if err != nil {
		log.Fatal(err)
	}
	a, err := llmagent.New(llmagent.Config{Name: "media_agent", Model: llm})
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "app",
		Agent:             a,
		SessionService:    session.InMemoryService(),
		ArtifactService:   artifacts,
		AutoCreateSession: true,
	})
	if err != nil {
		log.Fatal(err)
	}

	queue := agent.NewLiveRequestQueue()
	queue.SendRealtime(&genai.Blob{MIMEType: "audio/pcm;rate=16000", Data: []byte("user-pcm")})
	queue.SendRealtime(&genai.Blob{MIMEType: "image/jpeg", Data: []byte{0xff, 0xd8, 0xff, 0xd9}})
	queue.SendContent(genai.NewContentFromText("Describe this frame.", genai.RoleUser))

	liveSess, events, err := r.RunLive(ctx, "user", "s1", agent.LiveRunConfig{SaveLiveBlob: true}, runner.WithLiveRequestQueue(queue))
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = liveSess.Close() }()

	var zipFileName string
	for ev, err := range events {
		if err != nil {
			log.Fatal(err)
		}
		if ev.Content != nil {
			for _, p := range ev.Content.Parts {
				if p.FileData != nil {
					fmt.Printf("saved %s artifact: %s\n", ev.Author, p.FileData.MIMEType)
					if p.FileData.MIMEType == "application/zip" {
						// URI format: artifact://app/user/s1/<filename>#<version>
						afterSlash := p.FileData.FileURI[strings.LastIndex(p.FileData.FileURI, "/")+1:]
						zipFileName, _, _ = strings.Cut(afterSlash, "#")
					}
				}
			}
		}
		if ev.TurnComplete {
			fmt.Println("turn complete received")
			queue.Close()
		}
	}

	loaded, err := artifacts.Load(ctx, &artifact.LoadRequest{
		AppName:   "app",
		UserID:    "user",
		SessionID: "s1",
		FileName:  zipFileName,
	})
	if err != nil {
		log.Fatal(err)
	}
	zr, err := zip.NewReader(bytes.NewReader(loaded.Part.InlineData.Data), int64(len(loaded.Part.InlineData.Data)))
	if err != nil {
		log.Fatal(err)
	}
	var names []string
	for _, f := range zr.File {
		names = append(names, f.Name)
	}
	slices.Sort(names)
	fmt.Printf("zip entries: %v\n", names)

	// Output:
	// saved user artifact: audio/pcm;rate=16000
	// saved media_agent artifact: audio/pcm;rate=24000
	// saved user artifact: application/zip
	// turn complete received
	// zip entries: [frames/frame_0000.jpeg metadata.json]
}
