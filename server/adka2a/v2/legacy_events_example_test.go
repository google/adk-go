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

func ExampleLegacyMessageToSessionEvent() {
	// A message without parts from a peer that does not write ADKExtensionURI.
	// The legacy conversion still returns an event, with content that keeps the
	// message's role and has no parts.
	msg := a2a.NewMessage(a2a.MessageRoleAgent)

	event, err := adka2a.LegacyMessageToSessionEvent(nil, msg, "weather_agent", nil)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("%s: role %s, %d parts\n", event.Author, event.Content.Role, len(event.Content.Parts))

	// Output:
	// weather_agent: role model, 0 parts
}
