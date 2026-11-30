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

package artifact_test

import (
	"context"
	"errors"
	"io/fs"
	"strings"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/artifact"
)

// TestInMemoryArtifactService_ReferenceErrorsWrapSentinel checks that every
// refused artifact reference wraps artifact.ErrInputValidation and leaves the
// URI out of the message.
func TestInMemoryArtifactService_ReferenceErrorsWrapSentinel(t *testing.T) {
	ctx := context.Background()

	// assertRefused checks err against the sentinel and the wanted substrings,
	// and that it holds none of the unwanted ones.
	assertRefused := func(t *testing.T, err error, want, unwanted []string) {
		t.Helper()
		if err == nil {
			t.Fatal("got nil error, want a refused reference")
		}
		if !errors.Is(err, artifact.ErrInputValidation) {
			t.Errorf("errors.Is(%v, artifact.ErrInputValidation) = false, want true", err)
		}
		for _, s := range want {
			if !strings.Contains(err.Error(), s) {
				t.Errorf("error %q does not contain %q", err.Error(), s)
			}
		}
		for _, s := range unwanted {
			if strings.Contains(err.Error(), s) {
				t.Errorf("error %q contains %q, want it left out", err.Error(), s)
			}
		}
	}

	t.Run("save of a malformed URI", func(t *testing.T) {
		svc := artifact.InMemoryService()
		_, err := svc.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: "user", SessionID: "s", FileName: "alias.txt",
			Part: &genai.Part{FileData: &genai.FileData{FileURI: "artifact://secret-app/secret-user/invalid"}},
		})
		assertRefused(t, err,
			[]string{"invalid artifact reference URI"},
			[]string{"secret"})

		list, err := svc.List(ctx, &artifact.ListRequest{AppName: "app", UserID: "user", SessionID: "s"})
		if err != nil {
			t.Fatalf("List() failed: %v", err)
		}
		if len(list.FileNames) != 0 {
			t.Errorf("List().FileNames = %v, want none", list.FileNames)
		}
		if _, err := svc.Versions(ctx, &artifact.VersionsRequest{
			AppName: "app", UserID: "user", SessionID: "s", FileName: "alias.txt",
		}); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("Versions(alias) error = %v, want fs.ErrNotExist", err)
		}
	})

	t.Run("save of a cross-user reference", func(t *testing.T) {
		svc := artifact.InMemoryService()
		_, err := svc.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: "user", SessionID: "s", FileName: "alias.txt",
			Part: refPart("app", "victim", "s", "target.txt", 0),
		})
		assertRefused(t, err,
			[]string{"must stay within the same app and user scope"},
			[]string{"victim"})
	})

	t.Run("load hop into another session", func(t *testing.T) {
		svc := artifact.InMemoryService()
		if _, err := svc.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: "user", SessionID: "s1", FileName: "target.txt",
			Part: genai.NewPartFromText("private"),
		}); err != nil {
			t.Fatalf("Save(target) failed: %v", err)
		}
		if _, err := svc.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: "user", SessionID: "s1", FileName: "user:alias",
			Part: refPart("app", "user", "s1", "target.txt", 0),
		}); err != nil {
			t.Fatalf("Save(user:alias) failed: %v", err)
		}
		_, err := svc.Load(ctx, &artifact.LoadRequest{
			AppName: "app", UserID: "user", SessionID: "s2", FileName: "user:alias",
		})
		assertRefused(t, err,
			[]string{"session-scoped artifact reference must stay within the same session scope"},
			[]string{"s1", "target.txt"})
	})

	t.Run("load past the depth limit", func(t *testing.T) {
		svc := artifact.InMemoryService()
		if _, err := svc.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: "user", SessionID: "s", FileName: "loop.txt",
			Part: refPart("app", "user", "s", "loop.txt", 0),
		}); err != nil {
			t.Fatalf("Save(loop) failed: %v", err)
		}
		_, err := svc.Load(ctx, &artifact.LoadRequest{
			AppName: "app", UserID: "user", SessionID: "s", FileName: "loop.txt",
		})
		assertRefused(t, err,
			[]string{"maximum depth of 5"},
			[]string{"artifact://", "loop.txt"})
	})
}

// TestInMemoryService_SlashIDsDoNotCollide checks that IDs holding "/", which
// ValidatePathSegment accepts, keep the app, user and session apart: user
// "victim" with session "x/s" and user "victim/x" with session "s" are
// different scopes, although joining the IDs into one "app/user/session/file"
// path would make them collide.
func TestInMemoryService_SlashIDsDoNotCollide(t *testing.T) {
	ctx := t.Context()
	svc := artifact.InMemoryService()
	if _, err := svc.Save(ctx, &artifact.SaveRequest{
		AppName: "app", UserID: "victim", SessionID: "x/s", FileName: "f.txt",
		Part: genai.NewPartFromText("secret"),
	}); err != nil {
		t.Fatalf("Save() failed: %v", err)
	}

	v0 := int64(0)
	if _, err := svc.Load(ctx, &artifact.LoadRequest{
		AppName: "app", UserID: "victim/x", SessionID: "s", FileName: "f.txt", Version: &v0,
	}); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("Load() from the other user error = %v, want fs.ErrNotExist", err)
	}
	list, err := svc.List(ctx, &artifact.ListRequest{AppName: "app", UserID: "victim/x", SessionID: "s"})
	if err != nil {
		t.Fatalf("List() failed: %v", err)
	}
	if len(list.FileNames) != 0 {
		t.Errorf("List() for the other user = %v, want none", list.FileNames)
	}
}
