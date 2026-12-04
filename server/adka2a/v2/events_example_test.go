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

package adka2a_test

import (
	"fmt"

	"github.com/a2aproject/a2a-go/v2/a2a"

	adka2a "google.golang.org/adk/v2/server/adka2a/v2"
)

func ExampleToSessionEventWithParts() {
	// A message a remote agent sent, converted outside any agent run: with no
	// invocation context the event is authored by "a2a agent".
	msg := a2a.NewMessage(a2a.MessageRoleAgent, a2a.NewTextPart("It is 20C in Warsaw."))

	event, err := adka2a.ToSessionEventWithParts(nil, msg, nil)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("%s: %s\n", event.Author, event.Content.Parts[0].Text)

	// Output:
	// a2a agent: It is 20C in Warsaw.
}

func ExampleToSessionEventAuthoredBy() {
	// A message the end user sent through an A2A client, recorded in the
	// session as the user's own input.
	msg := a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("Book a table for two."))

	event, err := adka2a.ToSessionEventAuthoredBy(nil, msg, "user", nil)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("%s/%s: %s\n", event.Author, event.Content.Role, event.Content.Parts[0].Text)

	// Output:
	// user/user: Book a table for two.
}
