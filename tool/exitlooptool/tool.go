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

// Package exitlooptool provides a tool that allows an agent to exit a loop.
package exitlooptool

import (
	"fmt"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// exitLoop returns no result: after-tool callbacks see nil, and the flow
// answers the call with {"result": null}. Its map[string]any result type
// declares the response as an object with values of any type, which that
// answer satisfies.
func exitLoop(ctx agent.Context, myArgs struct{}) (map[string]any, error) {
	ctx.Actions().Escalate = true
	ctx.Actions().SkipSummarization = true
	return nil, nil
}

// New creates an instance of an exitLoop tool.
func New() (tool.Tool, error) {
	exitLoopTool, err := functiontool.New(functiontool.Config{
		Name:        "exit_loop",
		Description: "Exits the loop.\n\nCall this function only when you are instructed to do so.\n",
	}, exitLoop)
	if err != nil {
		return nil, fmt.Errorf("error creating exit loop tool: %w", err)
	}
	return exitLoopTool, nil
}
