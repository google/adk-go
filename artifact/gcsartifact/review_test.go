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

	"google.golang.org/adk/v2/artifact"
)

// The tests in this file pin the behaviors that the package documentation's
// migration steps and "What stays exposed" section describe, so the
// documentation cannot drift from the code.

// A legacy object whose user ID literally holds "~1" has the escaped name of
// another user ID. That other owner can add versions on top of it and delete
// it, in every mode that writes escaped names.
func TestLiteralTildeLegacyObjectExposedToMatchingOwner(t *testing.T) {
	for _, tc := range []struct {
		name   string
		layout layout
	}{
		{"New", layoutEscaped},
		{"NewService", layoutLegacyRead},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			svc := newLayoutServiceForTesting(tc.layout)
			seedObject(t, svc, "app/sales~1john/s1/f/0", "legacy")

			resp, err := svc.Save(ctx, &artifact.SaveRequest{
				AppName: "app", UserID: "sales/john", SessionID: "s1", FileName: "f",
				Part: genai.NewPartFromText("other owner"),
			})
			if err != nil {
				t.Fatalf("Save() failed: %v", err)
			}
			if resp.Version != 1 {
				t.Errorf("Save() version = %d, want 1 (on top of the legacy object)", resp.Version)
			}
			if err := svc.Delete(ctx, &artifact.DeleteRequest{
				AppName: "app", UserID: "sales/john", SessionID: "s1", FileName: "f",
			}); err != nil {
				t.Fatalf("Delete() failed: %v", err)
			}
			if objectExists(svc, "app/sales~1john/s1/f/0") {
				t.Error("legacy object survived the other owner's Delete, want it deleted")
			}
		})
	}
}

// In a bucket that only runs stage 1, a literal "~1" user ID that saves after
// the matching "/" user ID becomes what that user's Load returns.
func TestStage1LiteralTildeSaveSubstitutes(t *testing.T) {
	ctx := t.Context()
	svc := newLayoutServiceForTesting(layoutLegacyReadWrite)
	for _, s := range []struct{ user, text string }{
		{"sales/john", "own"},
		{"sales~1john", "other owner"},
	} {
		if _, err := svc.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: s.user, SessionID: "s1", FileName: "f",
			Part: genai.NewPartFromText(s.text),
		}); err != nil {
			t.Fatalf("Save(%q) failed: %v", s.user, err)
		}
	}
	got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "sales/john", SessionID: "s1", FileName: "f"})
	if got != "other owner" {
		t.Errorf("Load(sales/john) = %q, want %q", got, "other owner")
	}
}

// NewService hides legacy objects of an ID with a "." or ".." path segment, so
// its first save restarts at version 0. This is why the migration steps move
// those objects during stage 1.
func TestDotSegmentSaveRestartsUnderNewService(t *testing.T) {
	ctx := t.Context()
	svc := newLayoutServiceForTesting(layoutLegacyRead)
	seedObject(t, svc, "app/../x/s1/f/0", "old v0")
	seedObject(t, svc, "app/../x/s1/f/1", "old v1")

	resp, err := svc.Save(ctx, &artifact.SaveRequest{
		AppName: "app", UserID: "../x", SessionID: "s1", FileName: "f",
		Part: genai.NewPartFromText("new"),
	})
	if err != nil {
		t.Fatalf("Save() failed: %v", err)
	}
	if resp.Version != 0 {
		t.Errorf("Save() version = %d, want 0 (legacy versions hidden)", resp.Version)
	}
	if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "../x", SessionID: "s1", FileName: "f"}); got != "new" {
		t.Errorf("Load() = %q, want %q", got, "new")
	}
}

// The stage 1 move must not overwrite an object whose name is another
// object's escaped name. User "a~0-" escapes to "a~00-", which is also the
// legacy name of user "a~00-". Moving with a does-not-exist precondition,
// longest source name first, keeps both.
func TestStage1MoveLongestFirstWithPrecondition(t *testing.T) {
	ctx := t.Context()
	svc := newLayoutServiceForTesting(layoutLegacyReadWrite)
	seedObject(t, svc, "app/a~0-/s1/f/0", "short")
	seedObject(t, svc, "app/a~00-/s1/f/0", "long")

	move := func(user, text string) error {
		src := buildBlobNamePrefix(keepSegment, "app", user, "s1", "f") + "0"
		dst := buildBlobNamePrefix(escapeSegment, "app", user, "s1", "f") + "0"
		if err := writeArtifact(ctx, svc.bucket.object(dst).ifNotExist(), genai.NewPartFromText(text), nil); err != nil {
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

	strict := newLayoutServiceForTesting(layoutEscaped)
	strict.bucket = svc.bucket
	for _, want := range []struct{ user, text string }{{"a~0-", "short"}, {"a~00-", "long"}} {
		if got := loadText(t, strict, &artifact.LoadRequest{AppName: "app", UserID: want.user, SessionID: "s1", FileName: "f"}); got != want.text {
			t.Errorf("Load(%q) under New = %q, want %q", want.user, got, want.text)
		}
	}
}
