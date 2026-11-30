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

package bashtool_test

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/jsonschema-go/jsonschema"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/bashtool"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

const (
	pendingText  = "This tool call requires confirmation, please approve or reject."
	rejectedText = "This tool call is rejected."
	requiredText = "Command is required."
	parseText    = "Unable to parse command."
)

// declaringTool is the part of the tool's method set the flow uses to offer
// it to the model.
type declaringTool interface {
	Declaration() *genai.FunctionDeclaration
	ProcessRequest(ctx agent.Context, req *model.LLMRequest) error
}

// wantNoConfirmation fails the test when ctx recorded a confirmation request
// or was told to skip summarization.
func wantNoConfirmation(t *testing.T, ctx agent.Context) {
	t.Helper()
	if got := ctx.Actions().RequestedToolConfirmations; len(got) != 0 {
		t.Errorf("RequestedToolConfirmations = %v, want none", got)
	}
	if ctx.Actions().SkipSummarization {
		t.Error("SkipSummarization = true, want false")
	}
}

// wantPending fails the test unless got is the pending result and ctx
// recorded the confirmation request for command.
func wantPending(t *testing.T, ctx agent.Context, command string, got map[string]any) {
	t.Helper()
	if diff := cmp.Diff(map[string]any{"error": pendingText}, got); diff != "" {
		t.Errorf("Run(%q) mismatch (-want +got):\n%s", command, diff)
	}
	want := map[string]toolconfirmation.ToolConfirmation{
		ctxFunctionCallID: {Hint: "Please approve or reject the bash command: " + command},
	}
	if diff := cmp.Diff(want, ctx.Actions().RequestedToolConfirmations); diff != "" {
		t.Errorf("Run(%q) RequestedToolConfirmations mismatch (-want +got):\n%s", command, diff)
	}
	if !ctx.Actions().SkipSummarization {
		t.Errorf("Run(%q) SkipSummarization = false, want true", command)
	}
}

func TestNew_DeclarationAndDescription(t *testing.T) {
	t.Run("zero config", func(t *testing.T) {
		tl := mustNew(t, bashtool.Config{})
		const wantDesc = "Executes a bash command with the working directory set to the workspace. Allowed: any command. All commands require user confirmation."
		if got := tl.Name(); got != "execute_bash" {
			t.Errorf("Name() = %q, want %q", got, "execute_bash")
		}
		if tl.IsLongRunning() {
			t.Error("IsLongRunning() = true, want false")
		}
		if got := tl.Description(); got != wantDesc {
			t.Errorf("Description() = %q, want %q", got, wantDesc)
		}
		dt, ok := tl.(declaringTool)
		if !ok {
			t.Fatalf("New() returned %T, which has no Declaration or ProcessRequest", tl)
		}
		wantDecl := &genai.FunctionDeclaration{
			Name:        "execute_bash",
			Description: wantDesc,
			ParametersJsonSchema: &jsonschema.Schema{
				Type: "object",
				Properties: map[string]*jsonschema.Schema{
					"command": {Type: "string", Description: "The bash command to execute."},
				},
				Required: []string{"command"},
			},
		}
		if diff := cmp.Diff(wantDecl, dt.Declaration()); diff != "" {
			t.Errorf("Declaration() mismatch (-want +got):\n%s", diff)
		}
		req := &model.LLMRequest{}
		if err := dt.ProcessRequest(newCtx(t, nil), req); err != nil {
			t.Fatalf("ProcessRequest() error = %v", err)
		}
		if req.Tools["execute_bash"] != tl {
			t.Errorf("ProcessRequest() req.Tools[execute_bash] = %v, want the tool", req.Tools["execute_bash"])
		}
		if req.Config == nil {
			t.Fatal("ProcessRequest() left req.Config nil, want the declaration packed into it")
		}
		wantTools := []*genai.Tool{{FunctionDeclarations: []*genai.FunctionDeclaration{wantDecl}}}
		if diff := cmp.Diff(wantTools, req.Config.Tools); diff != "" {
			t.Errorf("ProcessRequest() req.Config.Tools mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("wildcard among entries", func(t *testing.T) {
		tl := mustNew(t, bashtool.Config{AllowedCommandPrefixes: []string{"ls", "*"}})
		if got, want := tl.Description(), "Allowed: any command."; !strings.Contains(got, want) {
			t.Errorf("Description() = %q, want it to contain %q", got, want)
		}
	})

	t.Run("config slice copied", func(t *testing.T) {
		prefixes := []string{"ls", "git status"}
		operators := []string{"|"}
		tl := mustNew(t, bashtool.Config{AllowedCommandPrefixes: prefixes, BlockedOperators: operators})
		prefixes[0] = "rm"
		operators[0] = "rm"
		if got, want := tl.Description(), "Allowed: commands matching prefixes: ls, git status."; !strings.Contains(got, want) {
			t.Errorf("Description() = %q, want it to contain %q", got, want)
		}
		got := runCmd(t, tl, newCtx(t, nil), "rm -rf /")
		want := map[string]any{"error": "Command blocked. Permitted prefixes are: ls, git status"}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Run(rm -rf /) mismatch (-want +got):\n%s", diff)
		}
		got = runCmd(t, tl, newCtx(t, nil), "ls a|b")
		want = map[string]any{"error": "Command contains blocked operator: |"}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("Run(ls a|b) mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("explicitly empty allowlist", func(t *testing.T) {
		tl := mustNew(t, bashtool.Config{AllowedCommandPrefixes: []string{}})
		if got, want := tl.Description(), "Allowed: commands matching prefixes: <none>."; !strings.Contains(got, want) {
			t.Errorf("Description() = %q, want it to contain %q", got, want)
		}
	})
}

// noSkipContext records a confirmation request without setting
// SkipSummarization, which agent.Context's contract does not promise, so a
// tool that relies on the real context setting it fails here.
type noSkipContext struct {
	agent.Context
	hints []string
}

func (c *noSkipContext) RequestConfirmation(hint string, _ any) error {
	c.hints = append(c.hints, hint)
	return nil
}

func TestRun_DefaultAndWildcardPolicyAllowAllCommandsToReachConfirmation(t *testing.T) {
	configs := map[string]bashtool.Config{
		"nil allowlist":        {},
		"wildcard among entry": {AllowedCommandPrefixes: []string{"ls", "*"}},
	}
	commands := []string{"rm -rf /", "cat /etc/passwd", "sudo curl", "echo hello | grep h", "ls ; rm -rf /"}
	for name, cfg := range configs {
		for _, command := range commands {
			t.Run(name+"/"+command, func(t *testing.T) {
				tl := mustNew(t, cfg)
				ctx := newCtx(t, nil)
				got := runCmd(t, tl, ctx, command)
				wantPending(t, ctx, command, got)

				noSkip := &noSkipContext{Context: newCtx(t, nil)}
				got = runCmd(t, tl, noSkip, command)
				if diff := cmp.Diff(map[string]any{"error": pendingText}, got); diff != "" {
					t.Errorf("Run(%q) on a context that does not skip summarization mismatch (-want +got):\n%s", command, diff)
				}
				if diff := cmp.Diff([]string{"Please approve or reject the bash command: " + command}, noSkip.hints); diff != "" {
					t.Errorf("Run(%q) confirmation hints mismatch (-want +got):\n%s", command, diff)
				}
				if !noSkip.Actions().SkipSummarization {
					t.Errorf("Run(%q) SkipSummarization = false on a context that does not set it, want true", command)
				}
			})
		}
	}
}

func TestRun_AllowlistWholeTokenMatching(t *testing.T) {
	tests := []struct {
		name    string
		allowed []string
		allow   []string
		block   []string
		blocked string
	}{
		{
			name:    "single words",
			allowed: []string{"ls", "cat"},
			allow:   []string{"ls -la", "cat file.txt", "  ls -la\t"},
			block:   []string{"lsof -i", "lscpu", "catfish", "./ls", "/tmp/payload/ls", "/bin/ls", "tree", "\x1cls -la\x1f", "\u00a0ls -la"},
			blocked: "Command blocked. Permitted prefixes are: ls, cat",
		},
		{
			name:    "paths and multi-word entries",
			allowed: []string{"/bin/ls", "/usr/bin/unbuffer /bin/cat"},
			allow:   []string{"/bin/ls -la", "/usr/bin/unbuffer /bin/cat f"},
			block:   []string{"/bin/lsof", "ls", "/usr/bin/unbuffer sh", "\u00a0/bin/ls", "\x1c/bin/ls", "\v/bin/ls"},
			blocked: "Command blocked. Permitted prefixes are: /bin/ls, /usr/bin/unbuffer /bin/cat",
		},
		{
			name:    "subcommand",
			allowed: []string{"git status"},
			allow:   []string{"git status", "git status --short", `"git" 'status' --short`},
			block:   []string{"git", "git statuses", "git push"},
			blocked: "Command blocked. Permitted prefixes are: git status",
		},
		{
			name:    "padded entries",
			allowed: []string{"ls ", "cat "},
			allow:   []string{"ls", "cat file.txt"},
			block:   []string{"lsof"},
			blocked: "Command blocked. Permitted prefixes are: ls, cat",
		},
		{
			// shlex splits only on space, tab, CR and LF, so U+001C ends the
			// entry's word without being stripped from it.
			name:    "entry split before stripping",
			allowed: []string{"ls\x1c"},
			allow:   []string{"ls\x1c foo"},
			block:   []string{"ls foo"},
			blocked: "Command blocked. Permitted prefixes are: ls",
		},
		{
			name:    "explicitly empty",
			allowed: []string{},
			block:   []string{"ls"},
			blocked: "Command blocked. Permitted prefixes are: <none>",
		},
	}
	for _, tc := range tests {
		tl := mustNew(t, bashtool.Config{AllowedCommandPrefixes: tc.allowed})
		for _, command := range tc.allow {
			t.Run(tc.name+"/allows "+command, func(t *testing.T) {
				ctx := newCtx(t, nil)
				got := runCmd(t, tl, ctx, command)
				wantPending(t, ctx, command, got)
			})
		}
		for _, command := range tc.block {
			t.Run(tc.name+"/blocks "+command, func(t *testing.T) {
				ctx := newCtx(t, nil)
				got := runCmd(t, tl, ctx, command)
				if diff := cmp.Diff(map[string]any{"error": tc.blocked}, got); diff != "" {
					t.Errorf("Run(%q) mismatch (-want +got):\n%s", command, diff)
				}
				wantNoConfirmation(t, ctx)
			})
		}
	}
}

func TestRun_UnparsableAllowlistEntryIgnored(t *testing.T) {
	tl, err := bashtool.New(bashtool.Config{AllowedCommandPrefixes: []string{"git commit -m 'unterminated", `echo trailing\`, "ls"}})
	if err != nil {
		t.Fatalf("New() error = %v, want nil", err)
	}
	r := tl.(runnable)

	ctx := newCtx(t, nil)
	wantPending(t, ctx, "ls -la", runCmd(t, r, ctx, "ls -la"))

	want := map[string]any{"error": `Command blocked. Permitted prefixes are: git commit -m 'unterminated, echo trailing\, ls`}
	for _, command := range []string{"git commit -m ok", "git status", "echo hi"} {
		t.Run(command, func(t *testing.T) {
			ctx := newCtx(t, nil)
			if diff := cmp.Diff(want, runCmd(t, r, ctx, command)); diff != "" {
				t.Errorf("Run(%q) mismatch (-want +got):\n%s", command, diff)
			}
			wantNoConfirmation(t, ctx)
		})
	}
}

func TestRun_UnparsableCommandRefusedOnRestrictedPolicy(t *testing.T) {
	tl := mustNew(t, bashtool.Config{AllowedCommandPrefixes: []string{"ls", "echo"}})
	contexts := map[string]*toolconfirmation.ToolConfirmation{
		"unconfirmed": nil,
		"approved":    {Confirmed: true},
	}
	for name, confirmation := range contexts {
		for _, command := range []string{"ls 'unterminated", `ls "unterminated`, `echo trailing\`} {
			t.Run(name+"/"+command, func(t *testing.T) {
				ctx := newCtx(t, confirmation)
				if diff := cmp.Diff(map[string]any{"error": parseText}, runCmd(t, tl, ctx, command)); diff != "" {
					t.Errorf("Run(%q) mismatch (-want +got):\n%s", command, diff)
				}
				wantNoConfirmation(t, ctx)
			})
		}
	}
}

func TestRun_RefusesUnparsableCommandUnderDefaultPolicy(t *testing.T) {
	configs := map[string]bashtool.Config{
		"nil allowlist":  {},
		"wildcard entry": {AllowedCommandPrefixes: []string{"*"}},
	}
	for name, cfg := range configs {
		for _, command := range []string{"ls 'unterminated", `echo trailing\`} {
			t.Run(name+"/"+command, func(t *testing.T) {
				tl := mustNew(t, cfg)
				ctx := newCtx(t, nil)
				if diff := cmp.Diff(map[string]any{"error": parseText}, runCmd(t, tl, ctx, command)); diff != "" {
					t.Errorf("Run(%q) mismatch (-want +got):\n%s", command, diff)
				}
				wantNoConfirmation(t, ctx)
			})
		}
	}
}

func TestRun_BlockedOperatorsPrecedenceAndOrder(t *testing.T) {
	tl := mustNew(t, bashtool.Config{
		AllowedCommandPrefixes: []string{"ls"},
		BlockedOperators:       []string{";", "|", "$(", "`", "&&", "||", "\n"},
	})
	tests := []struct {
		name    string
		command string
		want    string
	}{
		{"list order wins over position", "echo a | b ; c", "Command contains blocked operator: ;"},
		{"quoted operator still refused", "grep 'a|b' file.txt", "Command contains blocked operator: |"},
		{"operators before allowlist", "unmatched_cmd && true", "Command contains blocked operator: &&"},
		{"operators matched against the unstripped command", "ls\n", "Command contains blocked operator: \n"},
		{"operator reassembled across double quotes", `sh -c true&""&id`, "Command contains blocked operator: &&"},
		{"operator reassembled across single quotes", `sh -c echo$''(id)`, "Command contains blocked operator: $("},
		{"operator reassembled across backslash escape", `sh -c true&\&id`, "Command contains blocked operator: &&"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := newCtx(t, nil)
			if diff := cmp.Diff(map[string]any{"error": tc.want}, runCmd(t, tl, ctx, tc.command)); diff != "" {
				t.Errorf("Run(%q) mismatch (-want +got):\n%s", tc.command, diff)
			}
			wantNoConfirmation(t, ctx)
		})
	}
}

func TestRun_MissingNonStringEmptyOrBlankCommand(t *testing.T) {
	tl := mustNew(t, bashtool.Config{})
	args := map[string]map[string]any{
		"nil map":         nil,
		"no command":      {},
		"nil command":     {"command": nil},
		"integer command": {"command": 123},
		"empty command":   {"command": ""},
		"ascii blank":     {"command": " \t\r\n"},
		"unicode blank":   {"command": "\x1c\x1d\x1e\x1f\u0085\u00a0"},
	}
	contexts := map[string]*toolconfirmation.ToolConfirmation{
		"unconfirmed": nil,
		"approved":    {Confirmed: true},
	}
	for ctxName, confirmation := range contexts {
		for name, a := range args {
			t.Run(ctxName+"/"+name, func(t *testing.T) {
				ctx := newCtx(t, confirmation)
				got, err := tl.Run(ctx, a)
				if err != nil {
					t.Fatalf("Run(%v) error = %v, want nil", a, err)
				}
				if diff := cmp.Diff(map[string]any{"error": requiredText}, got); diff != "" {
					t.Errorf("Run(%v) mismatch (-want +got):\n%s", a, diff)
				}
				wantNoConfirmation(t, ctx)
			})
		}
	}
}

func TestRun_RequestConfirmationErrorPropagated(t *testing.T) {
	tl := mustNew(t, bashtool.Config{})
	invCtx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{})
	// NewToolContext would replace an empty function call id with a new one,
	// so RequestConfirmation would succeed.
	ctx, err := agent.NewCleanToolContextTestOnly(agent.NewContext(invCtx), "", &session.EventActions{}, nil)
	if err != nil {
		t.Fatalf("NewCleanToolContextTestOnly() error = %v", err)
	}

	got, err := tl.Run(ctx, map[string]any{"command": "ls"})
	if err == nil {
		t.Fatalf("Run() = %v, nil error; want an error", got)
	}
	if got != nil {
		t.Errorf("Run() result = %v, want nil", got)
	}
	if ctx.Actions().SkipSummarization {
		t.Error("SkipSummarization = true, want false")
	}
}

func TestRun_RejectedConfirmationRunsNothing(t *testing.T) {
	dir := t.TempDir()
	tl := mustNew(t, bashtool.Config{Workspace: dir})
	ctx := newCtx(t, &toolconfirmation.ToolConfirmation{Confirmed: false})

	got := runCmd(t, tl, ctx, "sh -c 'echo bad > touched'")

	if diff := cmp.Diff(map[string]any{"error": rejectedText}, got); diff != "" {
		t.Errorf("Run() mismatch (-want +got):\n%s", diff)
	}
	if _, err := os.Stat(filepath.Join(dir, "touched")); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("os.Stat(touched) error = %v, want os.ErrNotExist", err)
	}
}

func TestRun_ArgsNotAMapReturnsGoError(t *testing.T) {
	tl := mustNew(t, bashtool.Config{})
	tests := []struct {
		args    any
		wantErr string
	}{
		{"bad", "unexpected args type, got: string"},
		{nil, "unexpected args type, got: <nil>"},
	}
	for _, tc := range tests {
		t.Run(tc.wantErr, func(t *testing.T) {
			ctx := newCtx(t, nil)
			got, err := tl.Run(ctx, tc.args)
			if err == nil || err.Error() != tc.wantErr {
				t.Errorf("Run(%v) error = %v, want %q", tc.args, err, tc.wantErr)
			}
			if got != nil {
				t.Errorf("Run(%v) result = %v, want nil", tc.args, got)
			}
			wantNoConfirmation(t, ctx)
		})
	}
}

func TestNew_ListsStrippedEntries(t *testing.T) {
	tests := []struct {
		name     string
		allowed  []string
		command  string
		wantDesc string
		want     string
	}{
		{
			name:     "padded and blank entries",
			allowed:  []string{"", "   ", " ls ", "\tgit status\n"},
			command:  "cat x",
			wantDesc: "Executes a bash command with the working directory set to the workspace. Allowed: commands matching prefixes: ls, git status. All commands require user confirmation.",
			want:     "Command blocked. Permitted prefixes are: ls, git status",
		},
		{
			name:     "only blank entries",
			allowed:  []string{"", "   ", "\x1c"},
			command:  "ls",
			wantDesc: "Executes a bash command with the working directory set to the workspace. Allowed: commands matching prefixes: <none>. All commands require user confirmation.",
			want:     "Command blocked. Permitted prefixes are: <none>",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tl := mustNew(t, bashtool.Config{AllowedCommandPrefixes: tc.allowed})
			if got := tl.Description(); got != tc.wantDesc {
				t.Errorf("Description() = %q, want %q", got, tc.wantDesc)
			}
			if diff := cmp.Diff(map[string]any{"error": tc.want}, runCmd(t, tl, newCtx(t, nil), tc.command)); diff != "" {
				t.Errorf("Run(%q) mismatch (-want +got):\n%s", tc.command, diff)
			}
		})
	}
}

func TestNew_UnreadableWorkingDirectory(t *testing.T) {
	dir := t.TempDir()
	t.Chdir(dir)
	if err := os.Remove(dir); err != nil {
		t.Skipf("cannot remove the working directory on this system: %v", err)
	}
	tl, err := bashtool.New(bashtool.Config{})
	if !errors.Is(err, os.ErrNotExist) {
		t.Errorf("bashtool.New(Config{}) error = %v, want one wrapping os.ErrNotExist", err)
	}
	if tl != nil {
		t.Errorf("bashtool.New(Config{}) tool = %v, want nil", tl)
	}
	if _, err := bashtool.New(bashtool.Config{Workspace: dir}); err != nil {
		t.Errorf("bashtool.New(Config{Workspace: dir}) error = %v, want nil", err)
	}
}
