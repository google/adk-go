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

package session_test

import (
	"context"
	"fmt"
	"log"

	"google.golang.org/adk/v2/session"
)

// An empty UserID lists every user's sessions; FilterEmptyUserID makes it name
// the user "" instead.
func ExampleListRequest_filterEmptyUserID() {
	ctx := context.Background()
	svc := session.InMemoryService()

	for _, req := range []*session.CreateRequest{
		{AppName: "support", UserID: "", SessionID: "s-anon"},
		{AppName: "support", UserID: "alice", SessionID: "s-alice"},
	} {
		if _, err := svc.Create(ctx, req); err != nil {
			log.Fatal(err)
		}
	}

	for _, filter := range []bool{false, true} {
		list, err := svc.List(ctx, &session.ListRequest{
			AppName:           "support",
			UserID:            "",
			FilterEmptyUserID: filter,
		})
		if err != nil {
			log.Fatal(err)
		}
		var ids []string
		for _, s := range list.Sessions {
			ids = append(ids, s.ID())
		}
		fmt.Printf("FilterEmptyUserID=%t: %v\n", filter, ids)
	}

	// Output:
	// FilterEmptyUserID=false: [s-anon s-alice]
	// FilterEmptyUserID=true: [s-anon]
}
