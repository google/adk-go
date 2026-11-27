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
	"fmt"
	"time"

	"google.golang.org/adk/v2/tool/bashtool"
)

func ExampleNew() {
	bash, err := bashtool.New(bashtool.Config{
		Workspace:              "/srv/agent-workspace",
		AllowedCommandPrefixes: []string{"ls", "git status", "make test"},
		BlockedOperators:       []string{"|", ";", "&&"},
		Timeout:                new(10 * time.Second),
	})
	if err != nil {
		panic(err)
	}
	// Give bash to an agent with llmagent.Config.Tools.
	fmt.Println(bash.Name())
	fmt.Println(bash.Description())
	// Output:
	// execute_bash
	// Executes a bash command with the working directory set to the workspace. Allowed: commands matching prefixes: ls, git status, make test. All commands require user confirmation.
}
