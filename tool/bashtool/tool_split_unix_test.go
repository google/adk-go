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

//go:build unix

package bashtool_test

import (
	"os/exec"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/tool/bashtool"
)

func TestRun_WordSplittingAndNoShellExecution(t *testing.T) {
	if _, err := exec.LookPath("printf"); err != nil {
		t.Skip("printf not found")
	}
	tl := mustNew(t, bashtool.Config{Workspace: t.TempDir()})
	// Each argument after the format is one splitting case; printf writes
	// every argument it received followed by a NUL byte.
	command := `printf '%s\0'` +
		` 'hello world' "hello world" a''b '' "" a\ b \'x "a\"b" "a\\b" "a\nb" "a\` + "\n" +
		`b" 'a\nb' "a 'b' c" 'a "b" c' "$HOME" | ; $(whoami) ` + "`id`" +
		` #notacomment a#b a` + "\v" + `b a` + "\f" + `b café über` + " w\tx\ry\nz"

	got := runCmd(t, tl, approved(t), command)

	if rc, ok := got["returncode"].(int); !ok || rc != 0 {
		t.Fatalf("Run() = %v, want returncode 0", got)
	}
	if got["stderr"] != "<no stderr captured>" {
		t.Errorf("Run() stderr = %q, want %q", got["stderr"], "<no stderr captured>")
	}
	stdout, _ := got["stdout"].(string)
	if !strings.HasSuffix(stdout, "\x00") {
		t.Fatalf("Run() stdout = %q, want NUL-terminated arguments", stdout)
	}
	argv := strings.Split(strings.TrimSuffix(stdout, "\x00"), "\x00")
	want := []string{
		"hello world", "hello world", "ab", "", "", "a b", "'x", `a"b`, `a\b`,
		`a\nb`,
		"a\\\nb", // the backslash before a newline inside double quotes is kept
		`a\nb`, "a 'b' c", `a "b" c`, "$HOME", "|", ";", "$(whoami)", "`id`",
		"#notacomment", "a#b", "a\vb", "a\fb", "café", "über",
		"w", "x", "y", "z", // unquoted tab, carriage return and newline separate words
	}
	if diff := cmp.Diff(want, argv); diff != "" {
		t.Errorf("arguments the program received mismatch (-want +got):\n%s", diff)
	}
}
