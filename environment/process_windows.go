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

//go:build windows

package environment

import (
	"os"
	"os/exec"
	"syscall"
)

func shellCommand(command string) *exec.Cmd {
	shell := os.Getenv("COMSPEC")
	if shell == "" {
		shell = "cmd.exe"
	}
	cmd := exec.Command(shell)
	// Pass the command line verbatim via CmdLine because cmd.exe does not
	// interpret CommandLineToArgvW backslash-escaped double quotes.
	cmd.SysProcAttr = &syscall.SysProcAttr{
		CmdLine: syscall.EscapeArg(shell) + ` /c "` + command + `"`,
	}
	return cmd
}

func startSession(*exec.Cmd) {}

func signalExecution(cmd *exec.Cmd, _ bool) {
	_ = cmd.Process.Kill()
}

func exitCode(ps *os.ProcessState) int {
	if ps == nil {
		return 0
	}
	return ps.ExitCode()
}
