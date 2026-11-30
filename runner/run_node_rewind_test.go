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

package runner

import (
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/session"
)

// rewindOf returns a rewind event that removes invocation target.
func rewindOf(target string) *session.Event {
	return &session.Event{InvocationID: "rewind-" + target, Actions: session.EventActions{RewindBeforeInvocationID: target}}
}

func TestOpenLongRunningCallIDs_SkipsRewoundCalls(t *testing.T) {
	sess := sessionOf(
		inInvocation("inv-1", interruptEvent("call-1")),
		inInvocation("inv-2", interruptEvent("call-2")),
		rewindOf("inv-2"),
	)

	got := openLongRunningCallIDs(sess)

	if diff := cmp.Diff(map[string]struct{}{"call-1": {}}, got); diff != "" {
		t.Errorf("openLongRunningCallIDs() mismatch (-want +got):\n%s", diff)
	}
}

// Two invocations raised a call with the same ID; once a rewind removes
// the later one, an answer to that ID resumes the earlier invocation.
func TestResolveInvocationID_SkipsRewoundCalls(t *testing.T) {
	sess := sessionOf(
		inInvocation("inv-1", interruptEvent("call-shared")),
		inInvocation("inv-2", interruptEvent("call-shared")),
		rewindOf("inv-2"),
	)

	id, spans := resolveInvocationID(sess, userTurn(responsePart("call-shared")))

	if id != "inv-1" || spans {
		t.Errorf("resolveInvocationID() = (%q, %v), want (\"inv-1\", false)", id, spans)
	}
}
