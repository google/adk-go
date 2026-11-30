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

package agent_test

import (
	"errors"
	"fmt"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
)

// The name "user" is reserved for the end user's input in session history,
// so New refuses it. Every constructor that builds its agent through New,
// such as llmagent.New and sequentialagent.New, refuses it too. The check is
// case-sensitive.
func ExampleNew_reservedName() {
	_, err := agent.New(agent.Config{Name: "user"})
	fmt.Println(err)
	fmt.Println(errors.Is(err, agent.ErrInvalidAgentConfig))

	_, err = llmagent.New(llmagent.Config{Name: "user"})
	fmt.Println(errors.Is(err, agent.ErrInvalidAgentConfig))

	_, err = agent.New(agent.Config{Name: "User"})
	fmt.Println(err)
	// Output:
	// invalid agent configuration: agent name cannot be `user`, it is reserved for the end user's input
	// true
	// true
	// <nil>
}
