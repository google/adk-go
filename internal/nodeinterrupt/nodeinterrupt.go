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

// Package nodeinterrupt holds the sentinel a dynamic workflow child raises
// when it pauses for human input. It is its own leaf package so the agent
// runtime and the LLM flow, which the workflow package imports, can
// recognize the pause without importing workflow.
package nodeinterrupt

import "errors"

// ErrInterrupted is workflow.ErrNodeInterrupted. A tool that runs a node
// (workflow.NodeTool) returns an error wrapping it when the node paused; the
// LLM flow then ends the agent's turn instead of answering the call, as
// adk-python lets NodeInterruptedError propagate past the flow.
var ErrInterrupted = errors.New("workflow: dynamic child interrupted")
