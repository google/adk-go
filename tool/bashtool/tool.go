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

package bashtool

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolutils"
)

// Config configures the execute_bash tool built by New. The zero value is
// ready to use: the process's working directory, every command allowed, no
// blocked operators and a 30-second timeout.
//
// New copies the slices and the value Timeout points to, so changing them
// afterwards has no effect.
type Config struct {
	// Workspace is the working directory of every command. A relative path
	// is resolved against the process's working directory when the command
	// starts. Empty means the working directory of the process when New is
	// called. New does not check that the directory exists; a command run
	// in a missing directory fails to start.
	Workspace string

	// AllowedCommandPrefixes lists the commands the model may run. Each
	// entry is split into words with POSIX shell rules, and a command is
	// allowed when its first words equal all the words of some entry:
	// "ls" allows "ls -la" but not "lsof", "./ls" or "/bin/ls", and
	// "git status" allows "git status --short" but not "git push". An entry
	// equal to "*" allows every command. An entry that cannot be split (an
	// unterminated quote) or that has no words is ignored.
	//
	// Nil means every command is allowed, as ["*"] does. A non-nil empty
	// slice allows no command.
	AllowedCommandPrefixes []string

	// BlockedOperators lists substrings that make a command refused
	// wherever they occur, in the raw command string (inside quotes too)
	// or in any parsed word after splitting, whatever
	// AllowedCommandPrefixes allows. The first entry, in order, that the
	// command contains is named in the refusal. Commands never run through
	// a shell, so "|", ";" or "$(" are passed to the program as ordinary
	// arguments unless listed here; this check cannot prevent an allowed
	// shell interpreter (such as "sh -c") from parsing further quoting
	// inside its own script argument. Nil or empty blocks nothing.
	BlockedOperators []string

	// Timeout bounds each command, from its start to the end of its output
	// and exit. When it expires, the command and every process in its
	// process group are killed. Nil means 30 seconds. Zero expires the
	// command at once: it is started, killed, and the call answers the
	// timeout result. A negative value means no limit. new(5 * time.Second)
	// builds the pointer.
	Timeout *time.Duration
}

// The texts of the confirmation round, read by the user and the model.
const (
	textConfirmHint = "Please approve or reject the bash command: "
	textPending     = "This tool call requires confirmation, please approve or reject."
	textRejected    = "This tool call is rejected."
)

const defaultTimeout = 30 * time.Second

// bashTool is the execute_bash tool. It holds only values fixed by New, so
// calls share nothing.
type bashTool struct {
	workspace string
	policy    policy
	// timeout is 30 seconds for a nil Config.Timeout; zero expires a command
	// at once and a negative value sets no limit.
	timeout     time.Duration
	description string
}

// New returns the execute_bash tool configured by cfg.
//
// The tool declares one required string parameter, command. A call is
// answered without running anything, and without asking the user, when
// command is missing, not a string, empty or blank ("Command is required."),
// contains a blocked operator ("Command contains blocked operator: <op>"),
// cannot be split into words ("Unable to parse command."), or matches no
// allowed prefix ("Command blocked. Permitted prefixes are: <prefixes>").
// Every other call asks the user for confirmation through the tool context
// and answers {"error": "This tool call requires confirmation, please
// approve or reject."}; the call resumed with a rejection answers {"error":
// "This tool call is rejected."}, and the call resumed with an approval runs
// the command. A call whose arguments are not a map[string]any returns an
// error and no result.
//
// An approved command runs as a new process, without a shell, in
// Config.Workspace, with the environment of the process, except that PWD
// names the absolute path of the workspace, and an empty standard input, in
// a new process group. The tool waits until the command exits and both of
// its output streams are closed, then kills its process group, and answers
// {"stdout", "stderr", "returncode"}; returncode is the exit status, or
// minus the signal number that ended the command. Output is decoded as
// UTF-8 with U+FFFD for invalid bytes, and an empty stream reads
// "<no stdout captured>" or "<no stderr captured>". When the timeout
// expires, the tool kills the process group, waits at most one second for
// the streams to close, and answers the same map plus "error": "Command
// timed out after <seconds> seconds.", where <seconds> is the timeout in
// seconds without trailing zeros ("30", "0", "0.3", "1.5"). A command that
// cannot be started answers
// {"error": "Execution failed: <reason>", "stdout": "<no stdout captured>",
// "stderr": "<no stderr captured>"}. On a system that is not unix, an
// approved call answers {"error": "ExecuteBashTool is only supported on
// POSIX systems."}.
//
// When the call's context is already done, the tool does not start the
// command and returns context.Cause of the context as its error. When the
// context is done while the command runs, the tool kills the process group,
// waits for the command, and returns context.Cause of the context as its
// error.
//
// New returns an error when Config.Workspace is empty and the working
// directory cannot be read. The tool is safe for concurrent use.
func New(cfg Config) (tool.Tool, error) {
	workspace := cfg.Workspace
	if workspace == "" {
		wd, err := os.Getwd()
		if err != nil {
			return nil, fmt.Errorf("bashtool: reading the working directory: %w", err)
		}
		workspace = wd
	}
	timeout := defaultTimeout
	if cfg.Timeout != nil {
		timeout = *cfg.Timeout
	}
	p := newPolicy(cfg.AllowedCommandPrefixes, cfg.BlockedOperators)
	allowed := "any command"
	if !p.allowAll {
		allowed = "commands matching prefixes: " + p.listed
	}
	return &bashTool{
		workspace:   workspace,
		policy:      p,
		timeout:     timeout,
		description: "Executes a bash command with the working directory set to the workspace. Allowed: " + allowed + ". All commands require user confirmation.",
	}, nil
}

// Name implements tool.Tool.
func (t *bashTool) Name() string { return "execute_bash" }

// Description implements tool.Tool. It names what the allowlist permits.
func (t *bashTool) Description() string { return t.description }

// IsLongRunning implements tool.Tool.
func (t *bashTool) IsLongRunning() bool { return false }

// Declaration returns the function declaration of execute_bash: one
// required string parameter, command, as a JSON Schema.
func (t *bashTool) Declaration() *genai.FunctionDeclaration {
	return &genai.FunctionDeclaration{
		Name:        t.Name(),
		Description: t.description,
		ParametersJsonSchema: &jsonschema.Schema{
			Type: "object",
			Properties: map[string]*jsonschema.Schema{
				"command": {Type: "string", Description: "The bash command to execute."},
			},
			Required: []string{"command"},
		},
	}
}

// ProcessRequest packs the tool's declaration into req.
func (t *bashTool) ProcessRequest(ctx agent.Context, req *model.LLMRequest) error {
	return toolutils.PackTool(req, t)
}

// Run validates the command, asks the user to confirm it, and runs it once
// confirmed. The contract is New's.
func (t *bashTool) Run(ctx agent.Context, args any) (map[string]any, error) {
	m, ok := args.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("unexpected args type, got: %T", args)
	}
	command, ok := m["command"].(string)
	if !ok || command == "" {
		return errorResult(textRequired), nil
	}
	argv, refusal := t.policy.check(command)
	if refusal != "" {
		return errorResult(refusal), nil
	}
	switch c := ctx.ToolConfirmation(); {
	case c == nil:
		if err := ctx.RequestConfirmation(textConfirmHint+command, nil); err != nil {
			return nil, err
		}
		// The context's RequestConfirmation sets it too, but its interface
		// does not promise to.
		ctx.Actions().SkipSummarization = true
		return errorResult(textPending), nil
	case !c.Confirmed:
		return errorResult(textRejected), nil
	}
	return t.execute(ctx, argv)
}

// errorResult returns the result map that answers a call with text.
func errorResult(text string) map[string]any {
	return map[string]any{"error": text}
}

// formatSeconds writes d, which must not be negative, as a decimal number of
// seconds without trailing zeros: 30s is "30", 0 is "0", 300ms is "0.3",
// 1500ms is "1.5".
func formatSeconds(d time.Duration) string {
	whole := strconv.FormatInt(int64(d/time.Second), 10)
	frac := d % time.Second
	if frac == 0 {
		return whole
	}
	return whole + "." + strings.TrimRight(fmt.Sprintf("%09d", int64(frac)), "0")
}
