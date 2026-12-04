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

package adka2a

import (
	"cmp"

	"github.com/a2aproject/a2a-go/v2/a2a"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/session"
)

// ToSessionEventAuthoredBy converts an A2A task, message, task status update or
// task artifact update received from a remote A2A peer to a session event, as
// [ToSessionEventWithParts] does, and authors the event by author.
//
// author may be any string, including "user"; it is not validated. An empty author gives
// "a2a agent". ctx's agent is never the author, so the author does not depend on which
// agent is running. A session event authored "user" is end-user input to the session, so
// pass "user" only for an A2A message that the end user sent.
//
// ctx may be nil; when it is not nil, it must not be a typed nil and its Agent must not be
// nil. The event's invocation id and branch come from ctx; for a nil ctx the event gets a
// fresh invocation id and no branch. event, partConverter, the result, the (nil, nil)
// result and the errors are those of [ToSessionEventWithParts]; author changes none of
// them. The input is never modified. It is safe for concurrent use when partConverter is.
//
// To take the author from ctx's agent instead, call [ToSessionEventWithParts].
//
// EXPERIMENTAL: ToSessionEventAuthoredBy is experimental; its API and behavior may change or be removed in a later version.
func ToSessionEventAuthoredBy(ctx agent.InvocationContext, event a2a.Event, author string, partConverter A2APartConverter) (*session.Event, error) {
	converted, err := ToSessionEventWithParts(ctx, event, partConverter)
	if converted == nil {
		return nil, err
	}
	converted.Author = cmp.Or(author, peerEventAuthor)
	return converted, nil
}
