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

package gcsartifact

import (
	"slices"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/artifact"
)

// The tests in this file pin the behaviors that the package documentation's
// migration steps and "What stays exposed" section describe, so the
// documentation cannot drift from the code.

// A legacy object whose user ID literally holds "~1" has the escaped name of
// another user ID. That other owner can add versions on top of it and delete
// it, in every mode that writes escaped names.
func TestLiteralTildeLegacyObjectExposedToMatchingOwner(t *testing.T) {
	other := artifactID{"app", "sales/john", "s1", "f"}
	for _, l := range []layout{layoutEscaped, layoutLegacyRead} {
		t.Run(layoutNames[l], func(t *testing.T) {
			svc := newLayoutService(l)
			putObject(t, svc, "app/sales~1john/s1/f/1", "legacy")

			if got := other.save(t, svc, "other owner"); got != 2 {
				t.Errorf("Save() version = %d, want 2 (on top of the legacy object)", got)
			}
			if err := svc.Delete(t.Context(), &artifact.DeleteRequest{
				AppName: other.app, UserID: other.user, SessionID: other.session, FileName: other.file,
			}); err != nil {
				t.Fatalf("Delete() failed: %v", err)
			}
			if slices.Contains(storedNames(svc), "app/sales~1john/s1/f/1") {
				t.Error("legacy object survived the other owner's Delete, want it deleted")
			}
		})
	}
}

// In a bucket that only runs stage 1, a literal "~1" user ID that saves after
// the matching "/" user ID becomes what that user's Load returns.
func TestStage1LiteralTildeSaveSubstitutes(t *testing.T) {
	svc := newLayoutService(layoutLegacyReadWrite)
	own := artifactID{"app", "sales/john", "s1", "f"}
	own.save(t, svc, "own")
	artifactID{"app", "sales~1john", "s1", "f"}.save(t, svc, "other owner")
	if got := own.load(t, svc, 0); got != "other owner" {
		t.Errorf("Load(sales/john) = %q, want %q", got, "other owner")
	}
}

// NewService hides legacy objects of an ID with a "." or ".." path segment, so
// its first save restarts at version 1. This is why the migration steps move
// those objects during stage 1.
func TestDotSegmentSaveRestartsUnderNewService(t *testing.T) {
	svc := newLayoutService(layoutLegacyRead)
	putObject(t, svc, "app/../x/s1/f/1", "old v1")
	putObject(t, svc, "app/../x/s1/f/2", "old v2")
	id := artifactID{"app", "../x", "s1", "f"}

	if got := id.save(t, svc, "new"); got != 1 {
		t.Errorf("Save() version = %d, want 1 (legacy versions hidden)", got)
	}
	if got := id.load(t, svc, 0); got != "new" {
		t.Errorf("Load() = %q, want %q", got, "new")
	}
}

// The stage 1 move must not overwrite an object whose name is another
// object's escaped name. User "a~0-" escapes to "a~00-", which is also the
// legacy name of user "a~00-". Moving with a does-not-exist precondition,
// longest source name first, keeps both.
func TestStage1MoveLongestFirstWithPrecondition(t *testing.T) {
	ctx := t.Context()
	svc := newLayoutService(layoutLegacyReadWrite)
	putObject(t, svc, "app/a~0-/s1/f/1", "short")
	putObject(t, svc, "app/a~00-/s1/f/1", "long")

	move := func(user, text string) error {
		src := buildBlobNamePrefix("app", user, "s1", "f") + "1"
		dst := buildBlobNamePrefix("app", escapeSegment(user), "s1", "f") + "1"
		if err := writeArtifact(ctx, svc.bucket.object(dst).ifNotExist(), genai.NewPartFromText(text)); err != nil {
			return err
		}
		return svc.bucket.object(src).delete(ctx)
	}

	// Listing order would move "a~0-" first; the precondition refuses it,
	// because its target is the other user's legacy object.
	if err := move("a~0-", "short"); err == nil {
		t.Fatal("moving the shorter name first succeeded, want a precondition failure")
	}
	moves := []struct{ user, text string }{{"a~0-", "short"}, {"a~00-", "long"}}
	slices.SortFunc(moves, func(x, y struct{ user, text string }) int {
		return len(y.user) - len(x.user) // longest source name first
	})
	for _, m := range moves {
		if err := move(m.user, m.text); err != nil {
			t.Fatalf("move(%q) failed: %v", m.user, err)
		}
	}

	strict := newLayoutService(layoutEscaped)
	strict.bucket = svc.bucket
	for _, want := range []struct{ user, text string }{{"a~0-", "short"}, {"a~00-", "long"}} {
		if got := (artifactID{"app", want.user, "s1", "f"}).load(t, strict, 0); got != want.text {
			t.Errorf("Load(%q) under New = %q, want %q", want.user, got, want.text)
		}
	}
}
