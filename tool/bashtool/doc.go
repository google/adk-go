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

// Package bashtool provides the execute_bash tool, which lets an LLM agent
// run one program in a workspace directory after the user approves the exact
// command.
//
// The model calls execute_bash with a command string. The tool splits the
// string into words with POSIX shell quoting rules and runs the first word
// as a program with the rest as its arguments. No shell is involved: pipes,
// redirections, variables and command substitutions reach the program as
// literal text. To run a shell command, the model has to name the shell
// ("sh -c '...'"), and an allowlist can refuse that.
//
// [Config] decides which commands reach the user:
//
//   - AllowedCommandPrefixes lists the programs, or program and
//     subcommand words, the model may run. Matching compares whole words,
//     so "ls" does not allow "lsof" or "/bin/ls". Nil allows every command.
//   - BlockedOperators refuses any command that contains one of its
//     strings anywhere.
//   - Timeout bounds each command; the default is 30 seconds.
//
// A command the policy refuses is answered at once with an "error" text and
// never shown to the user. Every other command goes through a confirmation
// round: the first call asks the user through the tool context
// ([google.golang.org/adk/v2/agent.Context.RequestConfirmation]) and
// answers that confirmation is pending; the agent flow resumes the call with
// the user's answer, and only an approved call runs the command. The result
// holds the command's stdout, stderr and exit status.
//
// The tool does not apply per-command operating system resource limits
// (such as memory, file size, process count or core dump limits). Isolate
// the host with container or OS-level limits when running untrusted
// commands.
//
// On systems that are not unix an approved command is not run.
package bashtool
