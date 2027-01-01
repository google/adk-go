// Copyright 2025 Google LLC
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

// Package console provides a simple way to interact with an agent from console application.
package console

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"github.com/ergochat/readline"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/cmd/launcher/internal/telemetry"
	"google.golang.org/adk/v2/cmd/launcher/universal"
	"google.golang.org/adk/v2/internal/cli/util"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

// consoleConfig contains command-line params for console launcher
type consoleConfig struct {
	streamingMode       agent.StreamingMode
	streamingModeString string // command-line param to be converted to agent.StreamingMode
	showThoughts        bool
	otelToCloud         bool
	shutdownTimeout     time.Duration
}

// consoleLauncher allows to interact with an agent in console
type consoleLauncher struct {
	flags  *flag.FlagSet  // flags are used to parse command-line arguments
	config *consoleConfig // config contains parsed command-line parameters
	// terminal, when set, stands in for a process terminal on stdin and
	// stdout, so tests can drive line editing without a TTY.
	terminal *readline.Config
}

// NewLauncher creates new console launcher
func NewLauncher() launcher.SubLauncher {
	config := &consoleConfig{}

	fs := flag.NewFlagSet("console", flag.ContinueOnError)
	fs.StringVar(&config.streamingModeString, "streaming_mode", "",
		fmt.Sprintf("defines streaming mode (%s|%s)", agent.StreamingModeNone, agent.StreamingModeSSE))
	fs.BoolVar(&config.showThoughts, "show-thoughts", false, "Display reasoning summaries returned by the model.")
	fs.DurationVar(&config.shutdownTimeout, "shutdown-timeout", 2*time.Second, "Console shutdown timeout (i.e. '10s', '2m' - see time.ParseDuration for details) - for waiting for active requests to finish during shutdown")
	fs.BoolVar(&config.otelToCloud, "otel_to_cloud", false, "Enables OpenTelemetry export to GCP: telemetry.googleapis.com. When not set, a telemetry.WithOtelToCloud option in launcher.Config.TelemetryOptions decides. See adk-go/telemetry package for details about supported options, credentials and environment variables.")
	return &consoleLauncher{config: config, flags: fs}
}

// Run implements launcher.SubLauncher. It starts the console interaction loop.
func (l *consoleLauncher) Run(ctx context.Context, config *launcher.Config) error {
	// SIGTERM is caught too so the deferred cleanup runs and the terminal
	// is never left in raw mode.
	ctx, cancel := signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
	defer cancel()

	telemetry, err := telemetry.InitAndSetGlobalOtelProviders(ctx, config, l.config.otelToCloud)
	if err != nil {
		return fmt.Errorf("telemetry initialization failed: %v", err)
	}
	defer func() {
		shutdownCtx, cancel := context.WithTimeout(context.Background(), l.config.shutdownTimeout)
		defer cancel()
		if err := telemetry.Shutdown(shutdownCtx); err != nil {
			log.Printf("telemetry shutdown failed: %v", err)
		}
	}()

	// userID and appName are not important at this moment, we can just use any
	userID, appName := "console_user", "console_app"

	sessionService := config.SessionService
	if sessionService == nil {
		sessionService = session.InMemoryService()
	}
	// Default these too, as the web launcher does, so that a tool which needs
	// one works the same under both.
	artifactService := config.ArtifactService
	if artifactService == nil {
		artifactService = artifact.InMemoryService()
	}
	memoryService := config.MemoryService
	if memoryService == nil {
		memoryService = memory.InMemoryService()
	}

	resp, err := sessionService.Create(ctx, &session.CreateRequest{
		AppName: appName,
		UserID:  userID,
	})
	if err != nil {
		return fmt.Errorf("failed to create the session service: %v", err)
	}

	rootAgent := config.AgentLoader.RootAgent()

	sess := resp.Session

	r, err := runner.New(runner.Config{
		AppName:         appName,
		Agent:           rootAgent,
		SessionService:  sessionService,
		ArtifactService: artifactService,
		PluginConfig:    config.PluginConfig,
		Compaction:      config.Compaction,
		MemoryService:   memoryService,
	})
	if err != nil {
		return fmt.Errorf("failed to create runner: %v", err)
	}

	input, err := newConsoleInput(l.terminal)
	if err != nil {
		return fmt.Errorf("failed to set up console input: %w", err)
	}
	defer func() {
		if err := input.close(); err != nil {
			log.Printf("restoring the terminal failed: %v", err)
		}
	}()
	// Print an initial newline to work around PTY/exec buffering issues in some environments.
	fmt.Println()

	input.prompt("\nUser -> ")

	// Resolve "auto" streaming mode once per session (stdout TTY-ness doesn't change).
	defaultStreamingMode := l.config.streamingMode
	if defaultStreamingMode == "" {
		// Stdlib-only terminal heuristic: stdout is a character device.
		// Avoids adding golang.org/x/term dependency (golangci-lint failed to load its export data in CI).
		if fi, err := os.Stdout.Stat(); err == nil && (fi.Mode()&os.ModeCharDevice) != 0 {
			defaultStreamingMode = agent.StreamingModeSSE
		} else {
			defaultStreamingMode = agent.StreamingModeNone
		}
	}

	// pendingInterrupts carries human-input prompts the agent
	// emitted on the previous turn. While non-empty, the next
	// stdin read is interpreted as the answer to its head; once
	// every prompt has an answer the assembled FunctionResponse
	// content is sent as the next "user message" turn.
	var pendingInterrupts []pendingInterrupt
	var pendingResponses []*genai.Part

	for {
		select {
		case <-ctx.Done():
			return nil
		case err := <-input.errs:
			if errors.Is(err, readline.ErrInterrupt) {
				// Ctrl-C at the prompt. The terminal is in raw mode while
				// readline waits for a line, so Ctrl-C arrives as a key
				// rather than as SIGINT; end the session as SIGINT does.
				return nil
			}
			if errors.Is(err, io.EOF) {
				fmt.Println("\nEOF detected, exiting...")
				return nil
			}
			log.Fatal(err)
		case userInput := <-input.lines:
			// Drop the line terminator the reader keeps, so the message
			// matches what the web UI submits (no trailing newline).
			userInput = strings.TrimRight(userInput, "\r\n")

			var userMsg *genai.Content
			if len(pendingInterrupts) > 0 {
				// Answer the head of the queue; loop back if more
				// prompts remain.
				current := pendingInterrupts[0]
				pendingInterrupts = pendingInterrupts[1:]
				pendingResponses = append(pendingResponses, buildInterruptResponse(current, userInput))
				if len(pendingInterrupts) > 0 {
					renderInterruptPrompt(pendingInterrupts[0])
					input.prompt("User -> ")
					continue
				}
				// All answers collected. Bundle every
				// FunctionResponse into one user Content; the
				// workflow runtime routes each to its waiting
				// node by FunctionResponse.ID.
				// TODO: legacy non-workflow agents still pick
				// one agent from the first FunctionResponse.ID
				// and drop the rest.
				userMsg = &genai.Content{
					Role:  string(genai.RoleUser),
					Parts: pendingResponses,
				}
				pendingResponses = nil
			} else {
				userMsg = genai.NewContentFromText(userInput, genai.RoleUser)
			}

			streamingMode := l.config.streamingMode
			if streamingMode == "" {
				streamingMode = defaultStreamingMode
			}

			var reply consoleReply
			if !l.config.showThoughts {
				reply.startLine(answerLabel)
			}
			answers, thoughts := make(replayBuffers), make(replayBuffers)
			var finalOutput any
			var collectedEvents []*session.Event
			for event, err := range r.Run(ctx, userID, sess.ID(), userMsg, agent.RunConfig{
				StreamingMode: streamingMode,
			}) {
				if err != nil {
					// A compaction failure is not this turn's failure. It runs
					// after the agent has answered and after the answer's events
					// are stored, so all it costs is a larger prompt next time.
					// Printing AGENT_ERROR under an answer the user has already
					// read says the turn failed when it did not. The other
					// surfaces make the same distinction.
					if errors.Is(err, compaction.ErrCompaction) {
						log.Printf("adk: context compaction failed: %v", err)
						continue
					}
					fmt.Printf("\nAGENT_ERROR: %v\n", err)
				} else {
					collectedEvents = append(collectedEvents, event)
					if event.LLMResponse.Content == nil {
						// Function/terminal nodes carry their result in
						// Event.Output, not model content; keep the latest
						// so a content-less turn still surfaces a result.
						if event.Output != nil {
							finalOutput = event.Output
						}
						continue
					}

					parts := event.Content.Parts
					stream := replyStream{branch: event.Branch, author: event.Author}
					if event.NodeInfo != nil {
						stream.nodePath = event.NodeInfo.Path
					}
					var skipAnswer, skipThought int
					if streamingMode == agent.StreamingModeSSE {
						skipAnswer = answers.replayedBytes(stream, parts, false, event.Partial)
						if l.config.showThoughts {
							skipThought = thoughts.replayedBytes(stream, parts, true, event.Partial)
						}
					}
					for _, p := range parts {
						if p == nil {
							continue
						}
						if !p.Thought {
							reply.printText(stream, answerLabel, p.Text, &skipAnswer)
						} else if l.config.showThoughts {
							reply.printText(stream, thoughtLabel, p.Text, &skipThought)
						}
					}
					if !event.Partial && reply.line == thoughtLabel && reply.lineStream == stream {
						reply.line = ""
					}
				}
			}

			// If the turn paused on any long-running interrupts,
			// render the first prompt; the next stdin read will
			// be its answer.
			pendingInterrupts = collectPendingInterrupts(collectedEvents)
			if len(pendingInterrupts) > 0 {
				fmt.Println()
				renderInterruptPrompt(pendingInterrupts[0])
				input.prompt("User -> ")
				continue
			}
			// A workflow whose terminal node returns a value rather than
			// model content streams no text; surface that result so the
			// turn isn't silent.
			if !reply.printedAnswer && finalOutput != nil {
				reply.startLine(answerLabel)
				fmt.Print(renderOutput(finalOutput))
			}
			input.prompt("\nUser -> ")
		}
	}
}

const (
	answerLabel  = "Agent -> "
	thoughtLabel = "Thought: "
)

type consoleReply struct {
	line          string
	lineStream    replyStream
	printedAnswer bool
}

func (r *consoleReply) startLine(label string) {
	if r.line != label {
		fmt.Print("\n", label)
		r.line = label
	}
}

func (r *consoleReply) printText(stream replyStream, label, text string, skip *int) {
	n := min(*skip, len(text))
	*skip -= n
	if n == len(text) {
		return
	}
	r.startLine(label)
	r.lineStream = stream
	fmt.Print(text[n:])
	if label == answerLabel {
		r.printedAnswer = true
	}
}

type replyStream struct {
	branch, author, nodePath string
}

type replayBuffers map[replyStream]*strings.Builder

// A final snapshot can regroup partials and append text. Match each kind's
// raw prefix before printing so the part boundaries do not affect replay.
func (buffers replayBuffers) replayedBytes(stream replyStream, parts []*genai.Part, thought, partial bool) int {
	streamed := buffers[stream]
	if streamed == nil {
		if !partial {
			return 0
		}
		streamed = new(strings.Builder)
		buffers[stream] = streamed
	}
	var final strings.Builder
	dst := &final
	if partial {
		dst = streamed
	}
	for _, p := range parts {
		if p != nil && p.Thought == thought {
			dst.WriteString(p.Text)
		}
	}
	if partial {
		return 0
	}
	prefix := streamed.String()
	delete(buffers, stream)
	if strings.HasPrefix(final.String(), prefix) {
		return len(prefix)
	}
	return 0
}

// renderOutput formats a node's Output value for the console: strings
// as-is, anything else as compact JSON.
func renderOutput(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	if b, err := json.Marshal(v); err == nil {
		return string(b)
	}
	return fmt.Sprint(v)
}

// Parse implements launcher.SubLauncher. After parsing console-specific
// arguments returns remaining un-parsed arguments
func (l *consoleLauncher) Parse(args []string) ([]string, error) {
	err := l.flags.Parse(args)
	if err != nil || !l.flags.Parsed() {
		return nil, fmt.Errorf("failed to parse flags: %v", err)
	}
	if l.config.streamingModeString != "" &&
		l.config.streamingModeString != string(agent.StreamingModeNone) &&
		l.config.streamingModeString != string(agent.StreamingModeSSE) {
		return nil, fmt.Errorf("invalid streaming_mode: %v. Should be (%s|%s)", l.config.streamingModeString,
			agent.StreamingModeNone, agent.StreamingModeSSE)
	}
	l.config.streamingMode = agent.StreamingMode(l.config.streamingModeString)
	return l.flags.Args(), nil
}

// Keyword implements launcher.SubLauncher. Returns the command-line keyword for this launcher.
func (l *consoleLauncher) Keyword() string {
	return "console"
}

// CommandLineSyntax implements launcher.SubLauncher. Returns the command-line syntax for the console launcher.
func (l *consoleLauncher) CommandLineSyntax() string {
	return util.FormatFlagUsage(l.flags)
}

// SimpleDescription implements launcher.SubLauncher. Returns a simple description of the console launcher.
func (l *consoleLauncher) SimpleDescription() string {
	return "runs an agent in console mode."
}

// Execute implements launcher.Launcher. It parses arguments and runs the launcher.
func (l *consoleLauncher) Execute(ctx context.Context, config *launcher.Config, args []string) error {
	if err := config.Validate(); err != nil {
		return err
	}
	remainingArgs, err := l.Parse(args)
	if err != nil {
		return fmt.Errorf("cannot parse args: %w", err)
	}
	// do not accept additional arguments
	err = universal.ErrorOnUnparsedArgs(remainingArgs)
	if err != nil {
		return fmt.Errorf("cannot parse all the arguments: %w", err)
	}
	return l.Run(ctx, config)
}
