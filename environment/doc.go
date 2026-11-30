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

// Package environment provides an execution environment abstraction for running
// shell commands and reading or writing files inside a workspace, along with a
// local subprocess implementation.
//
// An [Environment] is a workspace directory plus the means to run commands
// in it. Tools that let a model work on files and programs take an
// Environment and call it on the model's behalf. Such a tool initializes the
// environment before its first use and closes it from its own Close method.
// A program that uses an Environment directly calls Initialize and Close
// itself.
//
// [LocalEnvironment], built by [NewLocal], runs commands as subprocesses of
// the agent process through the system shell (/bin/sh -c on unix systems;
// elsewhere %COMSPEC% /c, or cmd.exe /c without COMSPEC) and confines file
// paths to its working directory. Commands are not sandboxed: they run with
// the user, files, network and environment variables of the agent process.
// With an empty [LocalConfig.WorkingDir], Initialize creates a temporary
// directory and Close removes it with everything in it; a directory named in
// LocalConfig.WorkingDir is created when missing and kept after Close.
//
// [Environment.Execute] reports a command that ran, including one that
// exited non-zero or timed out, as an [ExecutionResult] with a nil error. It
// returns an error when the environment has no working directory set
// ([ErrNotInitialized]), the command cannot start, or the context ends first.
// Other implementations, such as a remote sandbox, implement the same interface.
package environment
