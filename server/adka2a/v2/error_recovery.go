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
	"slices"
	"strings"
	"unicode"

	"google.golang.org/adk/v2/session"
)

// errorRecoveryTracker records the error events of one execution and drops those the run recovers from.
// A non-root error event is recovered when a later successful result comes from the error's branch or from a
// branch that encloses it. An error event of the root agent or root node is never recovered. The zero value is
// an empty tracker.
type errorRecoveryTracker struct{ unresolved []trackedError }

// trackedError is the part of an error event the recovery decision needs, read once when the event is observed.
type trackedError struct {
	event  *session.Event
	root   bool
	branch string
}

// observe records event, which the caller received from the runner in emission order.
// Pre: event is not nil. Post: an error event is appended; a successful result removes
// every non-root unresolved error whose branch is in the scope of event.Branch; any other
// event changes nothing. Not safe for concurrent use; each execution owns one.
func (t *errorRecoveryTracker) observe(event *session.Event) {
	if hasError(event) {
		t.unresolved = append(t.unresolved, trackedError{event: event, root: isRootEvent(event), branch: event.Branch})
		return
	}
	if !isSuccessfulResult(event) {
		return
	}
	t.unresolved = slices.DeleteFunc(t.unresolved, func(e trackedError) bool {
		return !e.root && inBranchScope(e.branch, event.Branch)
	})
}

// isUnresolved reports whether event, a pointer passed to observe, is an error event the
// run has not recovered from. It is false for a recovered error and for an event never observed.
// Events are matched by pointer, so event must be the exact *session.Event the runner yielded and
// observe received, not a copy made later, such as the event without its long-running parts.
func (t *errorRecoveryTracker) isUnresolved(event *session.Event) bool {
	return slices.ContainsFunc(t.unresolved, func(e trackedError) bool { return e.event == event })
}

// isRootEvent reports whether event was emitted by the root agent or root node itself: it has no NodeInfo, an
// empty node path, or a node path of one segment.
func isRootEvent(event *session.Event) bool {
	return event.NodeInfo == nil || event.NodeInfo.Path == "" || !strings.Contains(event.NodeInfo.Path, "/")
}

// isSuccessfulResult reports whether event ends a unit of work with something a user can see: it is not authored
// by the user, not partial, not an error event, final, and carries a result payload.
func isSuccessfulResult(event *session.Event) bool {
	if event.Author == "user" || event.Partial || hasError(event) || !hasResultPayload(event) {
		return false
	}
	return event.IsFinalResponse()
}

// hasResultPayload reports whether event carries a node output, or a part that is not a thought and holds
// non-blank text, inline data or file data. Nil parts are skipped.
func hasResultPayload(event *session.Event) bool {
	if event.Output != nil {
		return true
	}
	if event.Content == nil {
		return false
	}
	for _, part := range event.Content.Parts {
		if part == nil || part.Thought {
			continue
		}
		if strings.TrimFunc(part.Text, isSpaceOrSeparator) != "" || part.InlineData != nil || part.FileData != nil {
			return true
		}
	}
	return false
}

// inBranchScope reports whether branch lies at or below scope: it equals scope, scope is empty, or scope is a
// dot-separated prefix of branch.
func inBranchScope(branch, scope string) bool {
	return branch == scope || scope == "" || strings.HasPrefix(branch, scope+".")
}

// isSpaceOrSeparator reports whether r is Unicode white space or one of the
// separators U+001C to U+001F, which unicode.IsSpace does not report.
func isSpaceOrSeparator(r rune) bool {
	return unicode.IsSpace(r) || (r >= 0x1C && r <= 0x1F)
}
