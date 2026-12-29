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
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"cloud.google.com/go/storage"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/api/option"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/artifact"
)

// newLayoutServiceForTesting returns a fake-backed service using layout l.
func newLayoutServiceForTesting(l layout) *gcsService {
	svc := newGCSServiceForTesting("bucket")
	svc.layout = l
	return svc
}

// listCalls returns how many listings the service's fake bucket served.
func listCalls(svc *gcsService) int {
	fb := svc.bucket.(*fakeBucket)
	fb.mu.Lock()
	defer fb.mu.Unlock()
	return fb.listCalls
}

func TestConstructorsSelectLayout(t *testing.T) {
	t.Setenv("STORAGE_EMULATOR_HOST", "")
	for _, tc := range []struct {
		name string
		new  func(context.Context, string, ...option.ClientOption) (artifact.Service, error)
		want layout
	}{
		{"New", New, layoutEscaped},
		{"NewService", NewService, layoutLegacyRead},
		{"NewWithLegacyReadWrite", NewWithLegacyReadWrite, layoutLegacyReadWrite},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc, err := tc.new(t.Context(), "bucket", option.WithoutAuthentication())
			if err != nil {
				t.Fatalf("%s() failed: %v", tc.name, err)
			}
			gcsSvc := svc.(*gcsService)
			t.Cleanup(func() {
				if err := gcsSvc.storageClient.(*gcsClientWrapper).client.Close(); err != nil {
					t.Errorf("storage client Close() failed: %v", err)
				}
			})
			if got := gcsSvc.layout; got != tc.want {
				t.Errorf("%s() layout = %v, want %v", tc.name, got, tc.want)
			}
		})
	}
}

// TestLegacyLayoutSlashID runs every operation against legacy objects of a
// user ID holding "/", whose legacy names have six segments.
func TestLegacyLayoutSlashID(t *testing.T) {
	const (
		legacyPrefix  = "app/sales/john/s1/f/"
		escapedPrefix = "app/sales~1john/s1/f/"
	)
	for _, tc := range []struct {
		name        string
		layout      layout
		writePrefix string
	}{
		{"legacy read", layoutLegacyRead, escapedPrefix},
		{"legacy read write", layoutLegacyReadWrite, legacyPrefix},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			svc := newLayoutServiceForTesting(tc.layout)
			foreign := []string{legacyPrefix + "x/0", legacyPrefix + "01", legacyPrefix + "+1"}
			for _, name := range append([]string{legacyPrefix + "0", legacyPrefix + "1"}, foreign...) {
				seedObject(t, svc, name, name)
			}
			app, user, session, file := "app", "sales/john", "s1", "f"

			versions, err := svc.Versions(ctx, &artifact.VersionsRequest{AppName: app, UserID: user, SessionID: session, FileName: file})
			if err != nil {
				t.Fatalf("Versions() failed: %v", err)
			}
			if diff := cmp.Diff([]int64{0, 1}, versions.Versions); diff != "" {
				t.Errorf("Versions() mismatch (-want +got):\n%s", diff)
			}

			if got := loadText(t, svc, &artifact.LoadRequest{AppName: app, UserID: user, SessionID: session, FileName: file}); got != legacyPrefix+"1" {
				t.Errorf("Load(latest) = %q, want %q", got, legacyPrefix+"1")
			}
			if got := loadText(t, svc, &artifact.LoadRequest{AppName: app, UserID: user, SessionID: session, FileName: file, Version: new(int64(0))}); got != legacyPrefix+"0" {
				t.Errorf("Load(v0) = %q, want %q", got, legacyPrefix+"0")
			}
			for _, v := range []*int64{nil, new(int64(0))} {
				got, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{AppName: app, UserID: user, SessionID: session, FileName: file, Version: v})
				if err != nil {
					t.Fatalf("GetArtifactVersion(%v) failed: %v", v, err)
				}
				want := "gs://bucket/" + legacyPrefix + "1"
				if v != nil {
					want = "gs://bucket/" + legacyPrefix + "0"
				}
				if got.ArtifactVersion.CanonicalURI != want {
					t.Errorf("GetArtifactVersion(%v).CanonicalURI = %q, want %q", v, got.ArtifactVersion.CanonicalURI, want)
				}
			}

			list, err := svc.List(ctx, &artifact.ListRequest{AppName: app, UserID: user, SessionID: session})
			if err != nil {
				t.Fatalf("List() failed: %v", err)
			}
			// "f/x" is left out: no request accepts a filename holding "/".
			if diff := cmp.Diff([]string{"f"}, list.FileNames); diff != "" {
				t.Errorf("List() mismatch (-want +got):\n%s", diff)
			}

			saved, err := svc.Save(ctx, &artifact.SaveRequest{AppName: app, UserID: user, SessionID: session, FileName: file, Part: genai.NewPartFromText("v2")})
			if err != nil {
				t.Fatalf("Save() failed: %v", err)
			}
			if saved.Version != 2 {
				t.Errorf("Save() version = %d, want 2", saved.Version)
			}
			if !objectExists(svc, tc.writePrefix+"2") {
				t.Errorf("Save() did not write %q", tc.writePrefix+"2")
			}
			latest, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{AppName: app, UserID: user, SessionID: session, FileName: file})
			if err != nil {
				t.Fatalf("GetArtifactVersion(latest) failed: %v", err)
			}
			if want := "gs://bucket/" + tc.writePrefix + "2"; latest.ArtifactVersion.CanonicalURI != want {
				t.Errorf("GetArtifactVersion(latest).CanonicalURI = %q, want %q", latest.ArtifactVersion.CanonicalURI, want)
			}

			if _, err := svc.Load(ctx, &artifact.LoadRequest{AppName: app, UserID: user, SessionID: session, FileName: file, Version: new(int64(5))}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("Load(missing version) = %v, want %v", err, fs.ErrNotExist)
			}
			if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: app, UserID: user, SessionID: session, FileName: file, Version: new(int64(5))}); !errors.Is(err, storage.ErrObjectNotExist) {
				t.Errorf("Delete(missing version) = %v, want %v", err, storage.ErrObjectNotExist)
			}

			if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: app, UserID: user, SessionID: session, FileName: file, Version: new(int64(0))}); err != nil {
				t.Fatalf("Delete(v0) failed: %v", err)
			}
			if objectExists(svc, legacyPrefix+"0") {
				t.Error("Delete(v0) left the legacy object")
			}
			if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: app, UserID: user, SessionID: session, FileName: file}); err != nil {
				t.Fatalf("Delete(all) failed: %v", err)
			}
			for _, name := range []string{legacyPrefix + "1", tc.writePrefix + "2"} {
				if objectExists(svc, name) {
					t.Errorf("Delete(all) left %q", name)
				}
			}
			for _, name := range foreign {
				if !objectExists(svc, name) {
					t.Errorf("Delete(all) removed %q, which is not a version of the artifact", name)
				}
			}
		})
	}
}

// TestEscapedLayoutIgnoresLegacyObjects checks that New neither reads, lists
// nor deletes objects stored under legacy names that differ from the escaped
// ones.
func TestEscapedLayoutIgnoresLegacyObjects(t *testing.T) {
	ctx := t.Context()
	svc := newLayoutServiceForTesting(layoutEscaped)
	seedObject(t, svc, "app/sales/john/s1/f/0", "legacy")
	seedObject(t, svc, "app/u/s/report~draft.pdf/0", "legacy tilde")

	for _, tc := range []struct{ user, session, file string }{
		{"sales/john", "s1", "f"},
		{"u", "s", "report~draft.pdf"},
	} {
		if _, err := svc.Versions(ctx, &artifact.VersionsRequest{AppName: "app", UserID: tc.user, SessionID: tc.session, FileName: tc.file}); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("Versions(%+v) = %v, want %v", tc, err, fs.ErrNotExist)
		}
		if _, err := svc.Load(ctx, &artifact.LoadRequest{AppName: "app", UserID: tc.user, SessionID: tc.session, FileName: tc.file, Version: new(int64(0))}); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("Load(%+v, v0) = %v, want %v", tc, err, fs.ErrNotExist)
		}
		if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: "app", UserID: tc.user, SessionID: tc.session, FileName: tc.file, Version: new(int64(0))}); !errors.Is(err, storage.ErrObjectNotExist) {
			t.Errorf("Delete(%+v, v0) = %v, want %v", tc, err, storage.ErrObjectNotExist)
		}
		list, err := svc.List(ctx, &artifact.ListRequest{AppName: "app", UserID: tc.user, SessionID: tc.session})
		if err != nil {
			t.Fatalf("List(%+v) failed: %v", tc, err)
		}
		if len(list.FileNames) != 0 {
			t.Errorf("List(%+v) = %v, want none", tc, list.FileNames)
		}
	}
	for _, name := range []string{"app/sales/john/s1/f/0", "app/u/s/report~draft.pdf/0"} {
		if !objectExists(svc, name) {
			t.Errorf("legacy object %q was deleted", name)
		}
	}
}

// TestReadErrorIsNotNotFound checks that a failure other than not-found while
// reading the escaped object is returned rather than taken as a miss that
// falls back to the legacy object.
func TestReadErrorIsNotNotFound(t *testing.T) {
	const escaped = "app/a~1b/s/f/0"
	for _, l := range []layout{layoutEscaped, layoutLegacyRead} {
		for _, v := range []*int64{nil, new(int64(0))} {
			svc := newLayoutServiceForTesting(l)
			seedObject(t, svc, escaped, "escaped")
			seedObject(t, svc, "app/a/b/s/f/0", "legacy")
			fb := svc.bucket.(*fakeBucket)
			fb.mu.Lock()
			fb.attrsErrs = map[string]error{escaped: fs.ErrPermission}
			fb.mu.Unlock()

			_, err := svc.Load(t.Context(), &artifact.LoadRequest{AppName: "app", UserID: "a/b", SessionID: "s", FileName: "f", Version: v})
			if !errors.Is(err, fs.ErrPermission) {
				t.Errorf("layout %v: Load(%v) = %v, want %v", l, v, err, fs.ErrPermission)
			}
			_, err = svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{AppName: "app", UserID: "a/b", SessionID: "s", FileName: "f", Version: v})
			if !errors.Is(err, fs.ErrPermission) {
				t.Errorf("layout %v: GetArtifactVersion(%v) = %v, want %v", l, v, err, fs.ErrPermission)
			}
		}
	}
}

// TestLegacyLayoutLatestEscapedGone checks that when the escaped object
// holding the latest version is gone by the time it is read, a legacy copy of
// that version is returned.
func TestLegacyLayoutLatestEscapedGone(t *testing.T) {
	const escaped = "app/a~1b/s/f/1"
	svc := newLayoutServiceForTesting(layoutLegacyRead)
	seedObject(t, svc, escaped, "escaped v1")
	seedObject(t, svc, "app/a/b/s/f/0", "legacy v0")
	seedObject(t, svc, "app/a/b/s/f/1", "legacy v1")
	fb := svc.bucket.(*fakeBucket)
	fb.mu.Lock()
	fb.attrsErrs = map[string]error{escaped: storage.ErrObjectNotExist}
	fb.mu.Unlock()

	if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "a/b", SessionID: "s", FileName: "f"}); got != "legacy v1" {
		t.Errorf("Load(latest) = %q, want legacy v1", got)
	}
	meta, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{AppName: "app", UserID: "a/b", SessionID: "s", FileName: "f"})
	if err != nil {
		t.Fatalf("GetArtifactVersion(latest) failed: %v", err)
	}
	if want := "gs://bucket/app/a/b/s/f/1"; meta.ArtifactVersion.Version != 1 || meta.ArtifactVersion.CanonicalURI != want {
		t.Errorf("GetArtifactVersion(latest) = version %d at %q, want version 1 at %q", meta.ArtifactVersion.Version, meta.ArtifactVersion.CanonicalURI, want)
	}
}

// TestLegacyLayoutLiteralEscapeFileName checks how a five-segment legacy
// object literally named "a~1b" under plain IDs is handled: stage 1
// (NewWithLegacyReadWrite) lists and loads it by its literal name, while stage
// 2 (NewService) hides it under the tilde guard in both List and Load.
func TestLegacyLayoutLiteralEscapeFileName(t *testing.T) {
	t.Run("stage 1 keeps fallback", func(t *testing.T) {
		svc := newLayoutServiceForTesting(layoutLegacyReadWrite)
		seedObject(t, svc, "app/u/s/a~1b/0", "legacy")
		list, err := svc.List(t.Context(), &artifact.ListRequest{AppName: "app", UserID: "u", SessionID: "s"})
		if err != nil {
			t.Fatalf("List() failed: %v", err)
		}
		if diff := cmp.Diff([]string{"a~1b"}, list.FileNames); diff != "" {
			t.Errorf("List() mismatch (-want +got):\n%s", diff)
		}
		if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "a~1b"}); got != "legacy" {
			t.Errorf("Load(a~1b) = %q, want legacy", got)
		}
	})

	t.Run("stage 2 hides under tilde guard", func(t *testing.T) {
		svc := newLayoutServiceForTesting(layoutLegacyRead)
		seedObject(t, svc, "app/u/s/a~1b/0", "legacy")
		list, err := svc.List(t.Context(), &artifact.ListRequest{AppName: "app", UserID: "u", SessionID: "s"})
		if err != nil {
			t.Fatalf("List() failed: %v", err)
		}
		if len(list.FileNames) != 0 {
			t.Errorf("List() = %v, want empty", list.FileNames)
		}
		if _, err := svc.Load(t.Context(), &artifact.LoadRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "a~1b"}); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("Load(a~1b) = %v, want %v", err, fs.ErrNotExist)
		}
	})
}

// TestLegacyLayoutTiePrefersEscaped checks that when the same version exists
// under both names, reads return the escaped object and Delete removes both.
func TestLegacyLayoutTiePrefersEscaped(t *testing.T) {
	ctx := t.Context()
	svc := newLayoutServiceForTesting(layoutLegacyRead)
	seedObject(t, svc, "app/a/b/s/f/0", "legacy")
	seedObject(t, svc, "app/a~1b/s/f/0", "escaped")

	for _, v := range []*int64{nil, new(int64(0))} {
		if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "a/b", SessionID: "s", FileName: "f", Version: v}); got != "escaped" {
			t.Errorf("Load(%v) = %q, want escaped", v, got)
		}
		meta, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{AppName: "app", UserID: "a/b", SessionID: "s", FileName: "f", Version: v})
		if err != nil {
			t.Fatalf("GetArtifactVersion(%v) failed: %v", v, err)
		}
		if want := "gs://bucket/app/a~1b/s/f/0"; meta.ArtifactVersion.CanonicalURI != want {
			t.Errorf("GetArtifactVersion(%v).CanonicalURI = %q, want %q", v, meta.ArtifactVersion.CanonicalURI, want)
		}
	}
	versions, err := svc.Versions(ctx, &artifact.VersionsRequest{AppName: "app", UserID: "a/b", SessionID: "s", FileName: "f"})
	if err != nil {
		t.Fatalf("Versions() failed: %v", err)
	}
	if diff := cmp.Diff([]int64{0}, versions.Versions); diff != "" {
		t.Errorf("Versions() mismatch (-want +got):\n%s", diff)
	}
	if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: "app", UserID: "a/b", SessionID: "s", FileName: "f", Version: new(int64(0))}); err != nil {
		t.Fatalf("Delete(v0) failed: %v", err)
	}
	for _, name := range []string{"app/a/b/s/f/0", "app/a~1b/s/f/0"} {
		if objectExists(svc, name) {
			t.Errorf("Delete(v0) left %q", name)
		}
	}
}

// TestLegacyLayoutPlainIDs covers legacy objects under IDs holding neither "/"
// nor "~", where both layouts share the scope prefixes, including legacy
// filenames with a raw "~".
func TestLegacyLayoutPlainIDs(t *testing.T) {
	seed := []string{
		"app/u/s/plain/0",
		"app/u/s/a~0b/0",
		"app/u/s/report~draft.pdf/0",
		"app/u/s/report~draft.pdf/1",
		"app/u/s/nested/f/0",
		"app/u/s/bad/01",
		"app/u/s/user:hidden/0",
		"app/u/user/user:ok/0",
		"app/u/user/user:p~q/0",
		"app/u/user/user:/0",
		"app/u/s/../0",
	}
	for _, tc := range []struct {
		layout layout
		want   []string
	}{
		{layoutEscaped, []string{"a~b", "plain", "user:ok"}},
		{layoutLegacyRead, []string{"a~b", "plain", "report~draft.pdf", "user:ok", "user:p~q"}},
		{layoutLegacyReadWrite, []string{"a~b", "plain", "report~draft.pdf", "user:ok", "user:p~q"}},
	} {
		svc := newLayoutServiceForTesting(tc.layout)
		for _, name := range seed {
			seedObject(t, svc, name, name)
		}
		list, err := svc.List(t.Context(), &artifact.ListRequest{AppName: "app", UserID: "u", SessionID: "s"})
		if err != nil {
			t.Fatalf("layout %v: List() failed: %v", tc.layout, err)
		}
		if diff := cmp.Diff(tc.want, list.FileNames); diff != "" {
			t.Errorf("layout %v: List() mismatch (-want +got):\n%s", tc.layout, diff)
		}
		// The scope prefixes are shared, so List costs the same two listings
		// as with escaped names only.
		if got := listCalls(svc); got != 2 {
			t.Errorf("layout %v: List() made %d listings, want 2", tc.layout, got)
		}
	}

	for _, tc := range []struct {
		layout      layout
		writePrefix string
	}{
		{layoutLegacyRead, "app/u/s/report~0draft.pdf/"},
		{layoutLegacyReadWrite, "app/u/s/report~draft.pdf/"},
	} {
		ctx := t.Context()
		svc := newLayoutServiceForTesting(tc.layout)
		for _, name := range seed {
			seedObject(t, svc, name, name)
		}
		app, user, session, file := "app", "u", "s", "report~draft.pdf"
		if got := loadText(t, svc, &artifact.LoadRequest{AppName: app, UserID: user, SessionID: session, FileName: file}); got != "app/u/s/report~draft.pdf/1" {
			t.Errorf("layout %v: Load(latest) = %q, want the legacy v1", tc.layout, got)
		}
		saved, err := svc.Save(ctx, &artifact.SaveRequest{AppName: app, UserID: user, SessionID: session, FileName: file, Part: genai.NewPartFromText("v2")})
		if err != nil {
			t.Fatalf("layout %v: Save() failed: %v", tc.layout, err)
		}
		if saved.Version != 2 || !objectExists(svc, tc.writePrefix+"2") {
			t.Errorf("layout %v: Save() = version %d, want version 2 at %q", tc.layout, saved.Version, tc.writePrefix+"2")
		}
		versions, err := svc.Versions(ctx, &artifact.VersionsRequest{AppName: app, UserID: user, SessionID: session, FileName: file})
		if err != nil {
			t.Fatalf("layout %v: Versions() failed: %v", tc.layout, err)
		}
		if diff := cmp.Diff([]int64{0, 1, 2}, versions.Versions); diff != "" {
			t.Errorf("layout %v: Versions() mismatch (-want +got):\n%s", tc.layout, diff)
		}
		if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: app, UserID: user, SessionID: session, FileName: file}); err != nil {
			t.Fatalf("layout %v: Delete() failed: %v", tc.layout, err)
		}
		for _, name := range []string{"app/u/s/report~draft.pdf/0", "app/u/s/report~draft.pdf/1", tc.writePrefix + "2"} {
			if objectExists(svc, name) {
				t.Errorf("layout %v: Delete() left %q", tc.layout, name)
			}
		}
	}
}

// TestLegacyLayoutHigherLegacyVersion checks that a legacy version above
// every escaped one is the latest, and that Save continues after it.
func TestLegacyLayoutHigherLegacyVersion(t *testing.T) {
	ctx := t.Context()
	svc := newLayoutServiceForTesting(layoutLegacyRead)
	seedObject(t, svc, "app/a~1b/s/f/0", "escaped v0")
	seedObject(t, svc, "app/a/b/s/f/1", "legacy v1")
	seedObject(t, svc, "app/a/b/s/f/2", "legacy v2")

	if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "a/b", SessionID: "s", FileName: "f"}); got != "legacy v2" {
		t.Errorf("Load(latest) = %q, want legacy v2", got)
	}
	meta, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{AppName: "app", UserID: "a/b", SessionID: "s", FileName: "f"})
	if err != nil {
		t.Fatalf("GetArtifactVersion(latest) failed: %v", err)
	}
	if meta.ArtifactVersion.Version != 2 || meta.ArtifactVersion.CanonicalURI != "gs://bucket/app/a/b/s/f/2" {
		t.Errorf("GetArtifactVersion(latest) = version %d at %q, want version 2 at gs://bucket/app/a/b/s/f/2", meta.ArtifactVersion.Version, meta.ArtifactVersion.CanonicalURI)
	}
	saved, err := svc.Save(ctx, &artifact.SaveRequest{AppName: "app", UserID: "a/b", SessionID: "s", FileName: "f", Part: genai.NewPartFromText("v3")})
	if err != nil {
		t.Fatalf("Save() failed: %v", err)
	}
	if saved.Version != 3 || !objectExists(svc, "app/a~1b/s/f/3") {
		t.Errorf("Save() = version %d, want version 3 at app/a~1b/s/f/3", saved.Version)
	}
}

// TestLegacyLayoutPlainIDsSameCalls checks that a request whose fields hold
// neither "/" nor "~" makes the same storage calls in every layout.
func TestLegacyLayoutPlainIDsSameCalls(t *testing.T) {
	for _, l := range []layout{layoutEscaped, layoutLegacyRead, layoutLegacyReadWrite} {
		svc := newLayoutServiceForTesting(l)
		if _, err := svc.Save(t.Context(), saveReq()); err != nil {
			t.Fatalf("layout %v: Save() failed: %v", l, err)
		}
		if _, err := svc.Load(t.Context(), &artifact.LoadRequest{AppName: "app", UserID: "user", SessionID: "session", FileName: "file"}); err != nil {
			t.Fatalf("layout %v: Load() failed: %v", l, err)
		}
		if _, err := svc.Versions(t.Context(), &artifact.VersionsRequest{AppName: "app", UserID: "user", SessionID: "session", FileName: "file"}); err != nil {
			t.Fatalf("layout %v: Versions() failed: %v", l, err)
		}
		if got := listCalls(svc); got != 3 {
			t.Errorf("layout %v: made %d listings, want 3 (one each for Save, Load and Versions)", l, got)
		}
	}
}

// TestLegacyLayoutDifferentPrefixes checks that List merges both layouts when
// the IDs hold "/", decoding escaped names and taking legacy names as they
// are.
func TestLegacyLayoutDifferentPrefixes(t *testing.T) {
	svc := newLayoutServiceForTesting(layoutLegacyRead)
	for _, name := range []string{
		"app/sales/john/s1/f/0",
		"app/sales/john/s1/nested/g/0",
		"app/sales/john/s1/v/01",
		"app/sales/john/s1//0",
		"app/sales/john/user/user:u/0",
		"app/sales~1john/s1/e~0x/0",
		"app/sales~1john/s1/x/y/0",
		"app/sales~1john/s1/bad~/0",
		"app/sales~1john/user/user:v/0",
	} {
		seedObject(t, svc, name, name)
	}
	list, err := svc.List(t.Context(), &artifact.ListRequest{AppName: "app", UserID: "sales/john", SessionID: "s1"})
	if err != nil {
		t.Fatalf("List() failed: %v", err)
	}
	want := []string{"e~x", "f", "user:u", "user:v"}
	if diff := cmp.Diff(want, list.FileNames); diff != "" {
		t.Errorf("List() mismatch (-want +got):\n%s", diff)
	}
	if got := listCalls(svc); got != 4 {
		t.Errorf("List() made %d listings, want 4", got)
	}
}

// TestLegacyLayoutSessionNamedUser checks that a session whose ID is "user"
// and the user-scoped files stay apart under legacy names too.
func TestLegacyLayoutSessionNamedUser(t *testing.T) {
	svc := newLayoutServiceForTesting(layoutLegacyRead)
	seedObject(t, svc, "app/a/b/user/f/0", "session file")
	seedObject(t, svc, "app/a/b/user/user:f/0", "user file")

	for _, tc := range []struct{ file, want string }{
		{"f", "session file"},
		{"user:f", "user file"},
	} {
		if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "a/b", SessionID: "user", FileName: tc.file}); got != tc.want {
			t.Errorf("Load(%q) = %q, want %q", tc.file, got, tc.want)
		}
	}
	for _, tc := range []struct {
		session string
		want    []string
	}{
		{"user", []string{"f", "user:f"}},
		{"other", []string{"user:f"}},
	} {
		list, err := svc.List(t.Context(), &artifact.ListRequest{AppName: "app", UserID: "a/b", SessionID: tc.session})
		if err != nil {
			t.Fatalf("List(%q) failed: %v", tc.session, err)
		}
		if diff := cmp.Diff(tc.want, list.FileNames); diff != "" {
			t.Errorf("List(%q) mismatch (-want +got):\n%s", tc.session, diff)
		}
	}
}

// TestLegacyLayoutConcurrentSave checks that concurrent saves through one
// layout get distinct versions after the legacy ones.
func TestLegacyLayoutConcurrentSave(t *testing.T) {
	for _, l := range []layout{layoutLegacyRead, layoutLegacyReadWrite} {
		svc := newLayoutServiceForTesting(l)
		seedObject(t, svc, "app/a/b/s/f/0", "legacy")
		const savers = 10
		var wg sync.WaitGroup
		got := make([]int64, savers)
		errs := make([]error, savers)
		for i := range savers {
			wg.Go(func() {
				resp, err := svc.Save(t.Context(), &artifact.SaveRequest{
					AppName: "app", UserID: "a/b", SessionID: "s", FileName: "f", Part: genai.NewPartFromText("x"),
				})
				if err != nil {
					errs[i] = err
					return
				}
				got[i] = resp.Version
			})
		}
		wg.Wait()
		if err := errors.Join(errs...); err != nil {
			t.Fatalf("layout %v: Save() failed: %v", l, err)
		}
		slices.Sort(got)
		want := []int64{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("layout %v: saved versions mismatch (-want +got):\n%s", l, diff)
		}
		versions, err := svc.Versions(t.Context(), &artifact.VersionsRequest{AppName: "app", UserID: "a/b", SessionID: "s", FileName: "f"})
		if err != nil {
			t.Fatalf("layout %v: Versions() failed: %v", l, err)
		}
		if diff := cmp.Diff(append([]int64{0}, want...), versions.Versions); diff != "" {
			t.Errorf("layout %v: stored versions mismatch (-want +got):\n%s", l, diff)
		}
	}
}

// TestTildeGuardBlocksCrossOwnerAttack checks that under NewService (stage 2)
// an attacker whose ID contains "~0" or "~1" (such as "sales~1john") cannot
// read, inspect, list, version-list, delete or observe the version count of
// another owner's escaped objects (such as "sales/john"), across both session
// and "user:" scopes.
func TestTildeGuardBlocksCrossOwnerAttack(t *testing.T) {
	type coords struct{ app, user, session, file string }
	cases := []struct {
		name           string
		victim         coords
		attacker       coords
		seedVictim     bool // true when victim's filename contains "/" (cannot Save in Go)
		victimObject   string
		attackerObject string
	}{
		{
			name:           "session file user ~1 vs /",
			victim:         coords{"app", "sales/john", "s1", "secret.txt"},
			attacker:       coords{"app", "sales~1john", "s1", "secret.txt"},
			victimObject:   "app/sales~1john/s1/secret.txt/0",
			attackerObject: "app/sales~01john/s1/secret.txt/0",
		},
		{
			name:           "user file user ~1 vs /",
			victim:         coords{"app", "sales/john", "s1", "user:secret.txt"},
			attacker:       coords{"app", "sales~1john", "s1", "user:secret.txt"},
			victimObject:   "app/sales~1john/user/user:secret.txt/0",
			attackerObject: "app/sales~01john/user/user:secret.txt/0",
		},
		{
			name:           "user file slash in attacker session does not bypass guard",
			victim:         coords{"app", "sales/john", "s1", "user:secret.txt"},
			attacker:       coords{"app", "sales~1john", "team/s1", "user:secret.txt"},
			victimObject:   "app/sales~1john/user/user:secret.txt/0",
			attackerObject: "app/sales~01john/user/user:secret.txt/0",
		},
		{
			name:           "session file user ~0 vs ~",
			victim:         coords{"app", "sales~john", "s1", "secret.txt"},
			attacker:       coords{"app", "sales~0john", "s1", "secret.txt"},
			victimObject:   "app/sales~0john/s1/secret.txt/0",
			attackerObject: "app/sales~00john/s1/secret.txt/0",
		},
		{
			name:           "user file user ~0 vs ~",
			victim:         coords{"app", "sales~john", "s1", "user:secret.txt"},
			attacker:       coords{"app", "sales~0john", "s1", "user:secret.txt"},
			victimObject:   "app/sales~0john/user/user:secret.txt/0",
			attackerObject: "app/sales~00john/user/user:secret.txt/0",
		},
		{
			name:           "session file app ~1 vs /",
			victim:         coords{"org/app", "u1", "s1", "secret.txt"},
			attacker:       coords{"org~1app", "u1", "s1", "secret.txt"},
			victimObject:   "org~1app/u1/s1/secret.txt/0",
			attackerObject: "org~01app/u1/s1/secret.txt/0",
		},
		{
			name:           "user file app ~0 vs ~",
			victim:         coords{"org~app", "u1", "s1", "user:secret.txt"},
			attacker:       coords{"org~0app", "u1", "s1", "user:secret.txt"},
			victimObject:   "org~0app/u1/user/user:secret.txt/0",
			attackerObject: "org~00app/u1/user/user:secret.txt/0",
		},
		{
			name:           "session file session ~1 vs /",
			victim:         coords{"app", "u1", "team/s1", "secret.txt"},
			attacker:       coords{"app", "u1", "team~1s1", "secret.txt"},
			victimObject:   "app/u1/team~1s1/secret.txt/0",
			attackerObject: "app/u1/team~01s1/secret.txt/0",
		},
		{
			name:           "session file filename ~0 vs ~",
			victim:         coords{"app", "u1", "s1", "a~b"},
			attacker:       coords{"app", "u1", "s1", "a~0b"},
			victimObject:   "app/u1/s1/a~0b/0",
			attackerObject: "app/u1/s1/a~00b/0",
		},
		{
			name:           "user file filename ~0 vs ~",
			victim:         coords{"app", "u1", "s1", "user:a~b"},
			attacker:       coords{"app", "u1", "s1", "user:a~0b"},
			victimObject:   "app/u1/user/user:a~0b/0",
			attackerObject: "app/u1/user/user:a~00b/0",
		},
		{
			name:           "session file filename ~1 vs escaped /",
			victim:         coords{"app", "u1", "s1", "a/b"},
			attacker:       coords{"app", "u1", "s1", "a~1b"},
			seedVictim:     true,
			victimObject:   "app/u1/s1/a~1b/0",
			attackerObject: "app/u1/s1/a~01b/0",
		},
		{
			name:           "user file filename ~1 vs escaped /",
			victim:         coords{"app", "u1", "s1", "user:a/b"},
			attacker:       coords{"app", "u1", "s1", "user:a~1b"},
			seedVictim:     true,
			victimObject:   "app/u1/user/user:a~1b/0",
			attackerObject: "app/u1/user/user:a~01b/0",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			svc := newLayoutServiceForTesting(layoutLegacyRead)

			if tc.seedVictim {
				seedObject(t, svc, tc.victimObject, "victim secret")
			} else {
				saved, err := svc.Save(ctx, &artifact.SaveRequest{
					AppName: tc.victim.app, UserID: tc.victim.user, SessionID: tc.victim.session, FileName: tc.victim.file,
					Part: genai.NewPartFromText("victim secret"),
				})
				if err != nil {
					t.Fatalf("victim Save() failed: %v", err)
				}
				if saved.Version != 0 {
					t.Fatalf("victim Save() version = %d, want 0", saved.Version)
				}
			}
			if !objectExists(svc, tc.victimObject) {
				t.Fatalf("victim object %q does not exist", tc.victimObject)
			}

			a := tc.attacker
			if _, err := svc.Load(ctx, &artifact.LoadRequest{AppName: a.app, UserID: a.user, SessionID: a.session, FileName: a.file}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("attacker Load(latest) = %v, want %v", err, fs.ErrNotExist)
			}
			if _, err := svc.Load(ctx, &artifact.LoadRequest{AppName: a.app, UserID: a.user, SessionID: a.session, FileName: a.file, Version: new(int64(0))}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("attacker Load(v0) = %v, want %v", err, fs.ErrNotExist)
			}
			if _, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{AppName: a.app, UserID: a.user, SessionID: a.session, FileName: a.file}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("attacker GetArtifactVersion(latest) = %v, want %v", err, fs.ErrNotExist)
			}
			if _, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{AppName: a.app, UserID: a.user, SessionID: a.session, FileName: a.file, Version: new(int64(0))}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("attacker GetArtifactVersion(v0) = %v, want %v", err, fs.ErrNotExist)
			}
			if _, err := svc.Versions(ctx, &artifact.VersionsRequest{AppName: a.app, UserID: a.user, SessionID: a.session, FileName: a.file}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("attacker Versions() = %v, want %v", err, fs.ErrNotExist)
			}

			list, err := svc.List(ctx, &artifact.ListRequest{AppName: a.app, UserID: a.user, SessionID: a.session})
			if err != nil {
				t.Fatalf("attacker List() failed: %v", err)
			}
			if slices.Contains(list.FileNames, a.file) {
				t.Errorf("attacker List() = %v, must not contain %q", list.FileNames, a.file)
			}
			if a.user == "sales~1john" && len(list.FileNames) != 0 {
				t.Errorf("attacker sales~1john List() = %v, want empty", list.FileNames)
			}

			if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: a.app, UserID: a.user, SessionID: a.session, FileName: a.file, Version: new(int64(0))}); !errors.Is(err, storage.ErrObjectNotExist) {
				t.Errorf("attacker Delete(v0) = %v, want %v", err, storage.ErrObjectNotExist)
			}
			if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: a.app, UserID: a.user, SessionID: a.session, FileName: a.file}); err != nil {
				t.Errorf("attacker Delete(all) = %v, want nil", err)
			}
			if !objectExists(svc, tc.victimObject) {
				t.Fatalf("attacker Delete removed victim object %q", tc.victimObject)
			}

			// Attacker Save starts at version 0 under its own escaped key,
			// neither learning victim's version count nor touching victim's object.
			saved, err := svc.Save(ctx, &artifact.SaveRequest{
				AppName: a.app, UserID: a.user, SessionID: a.session, FileName: a.file,
				Part: genai.NewPartFromText("attacker data"),
			})
			if err != nil {
				t.Fatalf("attacker Save() failed: %v", err)
			}
			if saved.Version != 0 {
				t.Errorf("attacker Save() version = %d, want 0 (must not see victim's version)", saved.Version)
			}
			if !objectExists(svc, tc.attackerObject) {
				t.Errorf("attacker object %q does not exist", tc.attackerObject)
			}
			if !tc.seedVictim {
				if got := loadText(t, svc, &artifact.LoadRequest{AppName: tc.victim.app, UserID: tc.victim.user, SessionID: tc.victim.session, FileName: tc.victim.file}); got != "victim secret" {
					t.Errorf("victim Load() = %q, want %q", got, "victim secret")
				}
			}
		})
	}

	t.Run("guarded scope does not list legacy scope", func(t *testing.T) {
		svc := newLayoutServiceForTesting(layoutLegacyRead)
		seedObject(t, svc, "app/sales~1john/s1/f/0", "victim")
		seedObject(t, svc, "app/sales~1john/user/user:u/0", "victim user")
		before := listCalls(svc)
		list, err := svc.List(t.Context(), &artifact.ListRequest{AppName: "app", UserID: "sales~1john", SessionID: "s1"})
		if err != nil {
			t.Fatalf("List() failed: %v", err)
		}
		if len(list.FileNames) != 0 {
			t.Errorf("List() = %v, want empty", list.FileNames)
		}
		// Only the two escaped scopes are listed; neither legacy scope is queried.
		if got := listCalls(svc) - before; got != 2 {
			t.Errorf("List() made %d listings, want 2", got)
		}
	})
}

// TestTildeGuardFallbackCases checks the cases that must keep the legacy
// fallback under NewService (stage 2):
//   - E1: a "user:" file ignores "~0"/"~1" in SessionID;
//   - E2: a plain "~" not followed by "0" or "1" keeps the fallback;
//   - E3: a "/" in any name field keeps the fallback even when another field
//     (or the same field) contains "~0" or "~1".
func TestTildeGuardFallbackCases(t *testing.T) {
	cases := []struct {
		name                        string
		app, user, session, file    string
		legacyPrefix, escapedPrefix string
	}{
		{
			name:          "E1 user file with ~1 session and plain ~ filename",
			app:           "app",
			user:          "u",
			session:       "s~1x",
			file:          "user:report~draft.pdf",
			legacyPrefix:  "app/u/user/user:report~draft.pdf/",
			escapedPrefix: "app/u/user/user:report~0draft.pdf/",
		},
		{
			name:          "E1 user file with ~1 session and plain ~ user",
			app:           "app",
			user:          "u~draft",
			session:       "s~1x",
			file:          "user:f",
			legacyPrefix:  "app/u~draft/user/user:f/",
			escapedPrefix: "app/u~0draft/user/user:f/",
		},
		{
			name:          "E2 plain tilde in filename",
			app:           "app",
			user:          "u",
			session:       "s",
			file:          "report~draft.pdf",
			legacyPrefix:  "app/u/s/report~draft.pdf/",
			escapedPrefix: "app/u/s/report~0draft.pdf/",
		},
		{
			name:          "E2 tilde-2 in filename",
			app:           "app",
			user:          "u",
			session:       "s",
			file:          "a~2b",
			legacyPrefix:  "app/u/s/a~2b/",
			escapedPrefix: "app/u/s/a~02b/",
		},
		{
			name:          "E2 plain tilde in user ID",
			app:           "app",
			user:          "u~draft",
			session:       "s",
			file:          "f",
			legacyPrefix:  "app/u~draft/s/f/",
			escapedPrefix: "app/u~0draft/s/f/",
		},
		{
			name:          "E3 slash and ~1 in same user ID",
			app:           "app",
			user:          "sales/john~1x",
			session:       "s1",
			file:          "f",
			legacyPrefix:  "app/sales/john~1x/s1/f/",
			escapedPrefix: "app/sales~1john~01x/s1/f/",
		},
		{
			name:          "E3 slash in user and ~1 in session",
			app:           "app",
			user:          "sales/john",
			session:       "s~1x",
			file:          "f",
			legacyPrefix:  "app/sales/john/s~1x/f/",
			escapedPrefix: "app/sales~1john/s~01x/f/",
		},
		{
			name:          "E3 slash in user and ~1 in filename",
			app:           "app",
			user:          "sales/john",
			session:       "s1",
			file:          "a~1b",
			legacyPrefix:  "app/sales/john/s1/a~1b/",
			escapedPrefix: "app/sales~1john/s1/a~01b/",
		},
		{
			name:          "E3 slash in app and ~0 in user for user file",
			app:           "org/app",
			user:          "sales~0john",
			session:       "s1",
			file:          "user:f",
			legacyPrefix:  "org/app/sales~0john/user/user:f/",
			escapedPrefix: "org~1app/sales~00john/user/user:f/",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			svc := newLayoutServiceForTesting(layoutLegacyRead)
			seedObject(t, svc, tc.legacyPrefix+"0", "legacy v0")

			if got := loadText(t, svc, &artifact.LoadRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file}); got != "legacy v0" {
				t.Errorf("Load(latest) = %q, want legacy v0", got)
			}
			if got := loadText(t, svc, &artifact.LoadRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file, Version: new(int64(0))}); got != "legacy v0" {
				t.Errorf("Load(v0) = %q, want legacy v0", got)
			}
			for _, v := range []*int64{nil, new(int64(0))} {
				meta, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file, Version: v})
				if err != nil {
					t.Fatalf("GetArtifactVersion(%v) failed: %v", v, err)
				}
				if want := "gs://bucket/" + tc.legacyPrefix + "0"; meta.ArtifactVersion.CanonicalURI != want {
					t.Errorf("GetArtifactVersion(%v).CanonicalURI = %q, want %q", v, meta.ArtifactVersion.CanonicalURI, want)
				}
			}
			versions, err := svc.Versions(ctx, &artifact.VersionsRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file})
			if err != nil {
				t.Fatalf("Versions() failed: %v", err)
			}
			if diff := cmp.Diff([]int64{0}, versions.Versions); diff != "" {
				t.Errorf("Versions() mismatch (-want +got):\n%s", diff)
			}
			list, err := svc.List(ctx, &artifact.ListRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session})
			if err != nil {
				t.Fatalf("List() failed: %v", err)
			}
			if diff := cmp.Diff([]string{tc.file}, list.FileNames); diff != "" {
				t.Errorf("List() mismatch (-want +got):\n%s", diff)
			}

			saved, err := svc.Save(ctx, &artifact.SaveRequest{
				AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file,
				Part: genai.NewPartFromText("escaped v1"),
			})
			if err != nil {
				t.Fatalf("Save() failed: %v", err)
			}
			if saved.Version != 1 || !objectExists(svc, tc.escapedPrefix+"1") {
				t.Errorf("Save() = version %d, want version 1 at %q", saved.Version, tc.escapedPrefix+"1")
			}

			if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file}); err != nil {
				t.Fatalf("Delete() failed: %v", err)
			}
			for _, name := range []string{tc.legacyPrefix + "0", tc.escapedPrefix + "1"} {
				if objectExists(svc, name) {
					t.Errorf("Delete() left %q", name)
				}
			}
		})
	}
}

// TestTildeGuardListAndLoadAgree checks E5: under NewService (stage 2), List
// and Load agree for every guarded and unguarded case, including plain scopes,
// plain-tilde scopes (where scopePrefix != legacyScopePrefix with five-segment
// legacy objects), guarded scopes and slash scopes (six-segment legacy
// objects).
func TestTildeGuardListAndLoadAgree(t *testing.T) {
	cases := []struct {
		name               string
		app, user, session string
		objects            []string
		wantListed         []string
		wantRefused        []string
	}{
		{
			name:    "plain scope with guarded and unguarded legacy filenames",
			app:     "app",
			user:    "u",
			session: "s",
			objects: []string{
				"app/u/s/plain/0",
				"app/u/s/a~0b/0",
				"app/u/s/a~1b/0",
				"app/u/s/a~0b~2/0",
				"app/u/s/~~1/0",
				"app/u/s/report~draft.pdf/0",
				"app/u/s/a~2b/0",
				"app/u/user/user:a~1b/0",
				"app/u/user/user:a~0b~x/0",
				"app/u/user/user:report~draft.pdf/0",
			},
			wantListed:  []string{"a~2b", "a~b", "plain", "report~draft.pdf", "user:report~draft.pdf"},
			wantRefused: []string{"a~0b", "a~1b", "a~0b~2", "~~1", "user:a~1b", "user:a~0b~x"},
		},
		{
			name:    "plain-tilde user scope drops 5-segment ~0/~1 legacy filenames",
			app:     "app",
			user:    "u~draft",
			session: "s",
			objects: []string{
				"app/u~draft/s/plain/0",
				"app/u~draft/s/report~draft.pdf/0",
				"app/u~draft/s/a~1b/0",
				"app/u~draft/s/a~0b/0",
				"app/u~draft/user/user:plain/0",
				"app/u~draft/user/user:a~1b/0",
				"app/u~draft/user/user:a~0b/0",
			},
			wantListed:  []string{"plain", "report~draft.pdf", "user:plain"},
			wantRefused: []string{"a~1b", "a~0b", "user:a~1b", "user:a~0b"},
		},
		{
			name:    "guarded scope drops all legacy objects",
			app:     "app",
			user:    "sales~1john",
			session: "s1",
			objects: []string{
				"app/sales~1john/s1/f/0",
				"app/sales~1john/user/user:u/0",
				"app/sales~01john/s1/own/0",
			},
			wantListed:  []string{"own"},
			wantRefused: []string{"f", "user:u"},
		},
		{
			name:    "slash scope keeps 6-segment legacy objects with ~0/~1 filenames",
			app:     "app",
			user:    "sales/john",
			session: "s1",
			objects: []string{
				"app/sales/john/s1/a~1b/0",
				"app/sales/john/s1/a~0b/0",
				"app/sales/john/user/user:a~1b/0",
			},
			wantListed: []string{"a~0b", "a~1b", "user:a~1b"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			svc := newLayoutServiceForTesting(layoutLegacyRead)
			for _, name := range tc.objects {
				seedObject(t, svc, name, name)
			}
			list, err := svc.List(ctx, &artifact.ListRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session})
			if err != nil {
				t.Fatalf("List() failed: %v", err)
			}
			if diff := cmp.Diff(tc.wantListed, list.FileNames); diff != "" {
				t.Errorf("List() mismatch (-want +got):\n%s", diff)
			}
			for _, file := range list.FileNames {
				if _, err := svc.Load(ctx, &artifact.LoadRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: file}); err != nil {
					t.Errorf("Load(%q) failed for listed file: %v", file, err)
				}
			}
			for _, file := range tc.wantRefused {
				if _, err := svc.Load(ctx, &artifact.LoadRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: file}); !errors.Is(err, fs.ErrNotExist) {
					t.Errorf("Load(%q) = %v, want %v (refused file)", file, err, fs.ErrNotExist)
				}
			}
		})
	}
}

// TestStage1TildeIDsKeepFallback checks E4: under NewWithLegacyReadWrite
// (stage 1), IDs and filenames containing "~0" or "~1" keep the legacy
// fallback so repeated Save calls find their own legacy versions and increment
// cleanly without hitting ErrVersionConflict.
func TestStage1TildeIDsKeepFallback(t *testing.T) {
	cases := []struct {
		name                     string
		app, user, session, file string
		legacyPrefix             string
	}{
		{"user ~1 session file", "app", "sales~1john", "s1", "f", "app/sales~1john/s1/f/"},
		{"user ~0 user file", "app", "sales~0john", "s1", "user:f", "app/sales~0john/user/user:f/"},
		{"filename ~1 under plain IDs", "app", "u", "s", "a~1b", "app/u/s/a~1b/"},
		{"filename ~1 under plain-tilde user", "app", "u~draft", "s", "a~1b", "app/u~draft/s/a~1b/"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			svc := newLayoutServiceForTesting(layoutLegacyReadWrite)

			r0, err := svc.Save(ctx, &artifact.SaveRequest{
				AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file,
				Part: genai.NewPartFromText("v0"),
			})
			if err != nil {
				t.Fatalf("Save(v0) failed: %v", err)
			}
			if r0.Version != 0 || !objectExists(svc, tc.legacyPrefix+"0") {
				t.Fatalf("Save(v0) = version %d, want 0 at %q", r0.Version, tc.legacyPrefix+"0")
			}

			r1, err := svc.Save(ctx, &artifact.SaveRequest{
				AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file,
				Part: genai.NewPartFromText("v1"),
			})
			if err != nil {
				t.Fatalf("Save(v1) failed (possible ErrVersionConflict if guard leaked into stage 1): %v", err)
			}
			if r1.Version != 1 || !objectExists(svc, tc.legacyPrefix+"1") {
				t.Fatalf("Save(v1) = version %d, want 1 at %q", r1.Version, tc.legacyPrefix+"1")
			}

			versions, err := svc.Versions(ctx, &artifact.VersionsRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file})
			if err != nil {
				t.Fatalf("Versions() failed: %v", err)
			}
			if diff := cmp.Diff([]int64{0, 1}, versions.Versions); diff != "" {
				t.Errorf("Versions() mismatch (-want +got):\n%s", diff)
			}
			if got := loadText(t, svc, &artifact.LoadRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file}); got != "v1" {
				t.Errorf("Load(latest) = %q, want v1", got)
			}
			if got := loadText(t, svc, &artifact.LoadRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file, Version: new(int64(0))}); got != "v0" {
				t.Errorf("Load(v0) = %q, want v0", got)
			}
			meta, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file})
			if err != nil {
				t.Fatalf("GetArtifactVersion(latest) failed: %v", err)
			}
			if want := "gs://bucket/" + tc.legacyPrefix + "1"; meta.ArtifactVersion.CanonicalURI != want {
				t.Errorf("GetArtifactVersion(latest).CanonicalURI = %q, want %q", meta.ArtifactVersion.CanonicalURI, want)
			}
			list, err := svc.List(ctx, &artifact.ListRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session})
			if err != nil {
				t.Fatalf("List() failed: %v", err)
			}
			if diff := cmp.Diff([]string{tc.file}, list.FileNames); diff != "" {
				t.Errorf("List() mismatch (-want +got):\n%s", diff)
			}
			if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file}); err != nil {
				t.Fatalf("Delete() failed: %v", err)
			}
			for _, name := range []string{tc.legacyPrefix + "0", tc.legacyPrefix + "1"} {
				if objectExists(svc, name) {
					t.Errorf("Delete() left %q", name)
				}
			}
		})
	}

	t.Run("stage 1 keeps fallback for all guard vectors", func(t *testing.T) {
		raw, err := os.ReadFile(filepath.Join("testdata", "object_names.json"))
		if err != nil {
			t.Fatalf("reading test vectors failed: %v", err)
		}
		var vectors struct {
			Guard []struct {
				Name    string `json:"name"`
				App     string `json:"app"`
				User    string `json:"user"`
				Session string `json:"session"`
				File    string `json:"file"`
			} `json:"guard"`
		}
		if err := json.Unmarshal(raw, &vectors); err != nil {
			t.Fatalf("parsing test vectors failed: %v", err)
		}
		stage1 := newLayoutServiceForTesting(layoutLegacyReadWrite)
		for _, tc := range vectors.Guard {
			escaped := buildBlobNamePrefix(escapeSegment, tc.App, tc.User, tc.Session, tc.File)
			legacy := buildBlobNamePrefix(keepSegment, tc.App, tc.User, tc.Session, tc.File)
			nameFields := []string{tc.App, tc.User, tc.Session, tc.File}
			if fileHasUserNamespace(tc.File) {
				nameFields = []string{tc.App, tc.User, tc.File}
			}
			want := []string{escaped}
			if legacy != escaped && !anyDotSegment(nameFields...) {
				want = append(want, legacy)
			}
			if diff := cmp.Diff(want, stage1.artifactPrefixes(tc.App, tc.User, tc.Session, tc.File)); diff != "" {
				t.Errorf("%s: stage 1 artifactPrefixes mismatch (-want +got):\n%s", tc.Name, diff)
			}
		}
	})
}

// TestDotSegmentDisablesLegacyFallback checks that a field containing a "." or
// ".." segment when split on "/" disables the legacy fallback in both dual-read
// modes (NewService and NewWithLegacyReadWrite), while New and NewService still
// accept "../x" as an ID (escaped to "..~1x") and "user:" files ignore dot
// segments in SessionID.
func TestDotSegmentDisablesLegacyFallback(t *testing.T) {
	cases := []struct {
		name                     string
		app, user, session, file string
		decoyObject              string
	}{
		{
			name:        "session .. decoy targeting sales/john",
			app:         "app",
			user:        "mallory",
			session:     "../sales~1john/s1",
			file:        "secret.txt",
			decoyObject: "app/mallory/../sales~1john/s1/secret.txt/0",
		},
		{
			name:        "user . segment",
			app:         "app",
			user:        "a/./b",
			session:     "s1",
			file:        "f",
			decoyObject: "app/a/./b/s1/f/0",
		},
		{
			name:        "app .. segment",
			app:         "a/../b",
			user:        "u1",
			session:     "s1",
			file:        "f",
			decoyObject: "a/../b/u1/s1/f/0",
		},
		{
			name:        "user .. segment on user file",
			app:         "app",
			user:        "a/../b",
			session:     "s1",
			file:        "user:f",
			decoyObject: "app/a/../b/user/user:f/0",
		},
	}

	for _, l := range []struct {
		name   string
		layout layout
	}{
		{"stage 2 (NewService)", layoutLegacyRead},
		{"stage 1 (NewWithLegacyReadWrite)", layoutLegacyReadWrite},
	} {
		t.Run(l.name, func(t *testing.T) {
			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					ctx := t.Context()
					svc := newLayoutServiceForTesting(l.layout)
					seedObject(t, svc, tc.decoyObject, "decoy")

					if _, err := svc.Load(ctx, &artifact.LoadRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file}); !errors.Is(err, fs.ErrNotExist) {
						t.Errorf("Load(latest) = %v, want %v", err, fs.ErrNotExist)
					}
					if _, err := svc.Load(ctx, &artifact.LoadRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file, Version: new(int64(0))}); !errors.Is(err, fs.ErrNotExist) {
						t.Errorf("Load(v0) = %v, want %v", err, fs.ErrNotExist)
					}
					if _, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file}); !errors.Is(err, fs.ErrNotExist) {
						t.Errorf("GetArtifactVersion(latest) = %v, want %v", err, fs.ErrNotExist)
					}
					if _, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file, Version: new(int64(0))}); !errors.Is(err, fs.ErrNotExist) {
						t.Errorf("GetArtifactVersion(v0) = %v, want %v", err, fs.ErrNotExist)
					}
					if _, err := svc.Versions(ctx, &artifact.VersionsRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file}); !errors.Is(err, fs.ErrNotExist) {
						t.Errorf("Versions() = %v, want %v", err, fs.ErrNotExist)
					}
					list, err := svc.List(ctx, &artifact.ListRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session})
					if err != nil {
						t.Fatalf("List() failed: %v", err)
					}
					if len(list.FileNames) != 0 {
						t.Errorf("List() = %v, want empty", list.FileNames)
					}
					if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file, Version: new(int64(0))}); !errors.Is(err, storage.ErrObjectNotExist) {
						t.Errorf("Delete(v0) = %v, want %v", err, storage.ErrObjectNotExist)
					}
					if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file}); err != nil {
						t.Errorf("Delete(all) = %v, want nil", err)
					}
					if !objectExists(svc, tc.decoyObject) {
						t.Errorf("Delete removed legacy decoy object %q", tc.decoyObject)
					}
				})
			}
		})
	}

	t.Run("New and NewService still accept ../x escaped to ..~1x", func(t *testing.T) {
		for _, l := range []layout{layoutEscaped, layoutLegacyRead} {
			ctx := t.Context()
			svc := newLayoutServiceForTesting(l)
			saved, err := svc.Save(ctx, &artifact.SaveRequest{
				AppName: "app", UserID: "../x", SessionID: "./s", FileName: "f",
				Part: genai.NewPartFromText("ok"),
			})
			if err != nil || saved.Version != 0 {
				t.Fatalf("layout %v: Save() = (%v, %v), want v0", l, saved, err)
			}
			const wantObj = "app/..~1x/.~1s/f/0"
			if !objectExists(svc, wantObj) {
				t.Fatalf("layout %v: expected object %q", l, wantObj)
			}
			if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "../x", SessionID: "./s", FileName: "f"}); got != "ok" {
				t.Errorf("layout %v: Load() = %q, want ok", l, got)
			}
			list, err := svc.List(ctx, &artifact.ListRequest{AppName: "app", UserID: "../x", SessionID: "./s"})
			if err != nil {
				t.Fatalf("layout %v: List() failed: %v", l, err)
			}
			if diff := cmp.Diff([]string{"f"}, list.FileNames); diff != "" {
				t.Errorf("layout %v: List() mismatch (-want +got):\n%s", l, diff)
			}
		}
	})

	t.Run("user file ignores dot segment in SessionID", func(t *testing.T) {
		for _, l := range []layout{layoutLegacyRead, layoutLegacyReadWrite} {
			ctx := t.Context()
			svc := newLayoutServiceForTesting(l)
			seedObject(t, svc, "app/u~draft/user/user:f/0", "legacy user file")

			if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "u~draft", SessionID: "../x", FileName: "user:f"}); got != "legacy user file" {
				t.Errorf("layout %v: Load() = %q, want legacy user file", l, got)
			}
			list, err := svc.List(ctx, &artifact.ListRequest{AppName: "app", UserID: "u~draft", SessionID: "../x"})
			if err != nil {
				t.Fatalf("layout %v: List() failed: %v", l, err)
			}
			if diff := cmp.Diff([]string{"user:f"}, list.FileNames); diff != "" {
				t.Errorf("layout %v: List() mismatch (-want +got):\n%s", l, diff)
			}
		}
	})
}

// TestStage1SaveRejectsDotSegment checks that NewWithLegacyReadWrite refuses
// Save when the legacy object name it would write contains a "." or ".." path
// segment, naming the offending field without echoing its value, and making no
// storage calls.
func TestStage1SaveRejectsDotSegment(t *testing.T) {
	cases := []struct {
		name                     string
		app, user, session, file string
		wantField                string
		secretValue              string
	}{
		{"dot-dot in app", "a/../secret-app", "u", "s", "f", "AppName", "secret-app"},
		{"dot in app", "./secret-app", "u", "s", "f", "AppName", "secret-app"},
		{"dot-dot in user", "app", "../secret-user", "s", "f", "UserID", "secret-user"},
		{"dot in user", "app", "u/./secret-user", "s", "f", "UserID", "secret-user"},
		{"dot-dot in user on user file", "app", "u/../secret-user", "s", "user:f", "UserID", "secret-user"},
		{"dot-dot in session", "app", "mallory", "../sales~1john/s1", "secret.txt", "SessionID", "sales~1john"},
		{"trailing dot in session", "app", "u", "secret-sess/.", "f", "SessionID", "secret-sess"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			svc := newLayoutServiceForTesting(layoutLegacyReadWrite)
			_, err := svc.Save(t.Context(), &artifact.SaveRequest{
				AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file,
				Part: genai.NewPartFromText("data"),
			})
			if err == nil {
				t.Fatal("Save() succeeded, want validation error")
			}
			if !strings.Contains(err.Error(), tc.wantField) {
				t.Errorf("Save() err = %q, want it to name field %q", err, tc.wantField)
			}
			if strings.Contains(err.Error(), tc.secretValue) {
				t.Errorf("Save() err = %q, must not echo field value %q", err, tc.secretValue)
			}
			fb := svc.bucket.(*fakeBucket)
			fb.mu.Lock()
			calls, objs := fb.listCalls, len(fb.blobs)
			fb.mu.Unlock()
			if calls != 0 || objs != 0 {
				t.Errorf("storage was called on rejected Save (%d listings, %d handles)", calls, objs)
			}
		})
	}

	t.Run("user file accepts dot segment in unused SessionID", func(t *testing.T) {
		svc := newLayoutServiceForTesting(layoutLegacyReadWrite)
		resp, err := svc.Save(t.Context(), &artifact.SaveRequest{
			AppName: "app", UserID: "u", SessionID: "../unused", FileName: "user:f",
			Part: genai.NewPartFromText("ok"),
		})
		if err != nil || resp.Version != 0 {
			t.Fatalf("Save() = (%v, %v), want v0", resp, err)
		}
		if !objectExists(svc, "app/u/user/user:f/0") {
			t.Error("expected legacy object app/u/user/user:f/0")
		}
	})
}

// TestStage1PlainScopeTildeZeroFilename pins the documented behavior of
// NewWithLegacyReadWrite under plain IDs when a legacy object's filename holds
// "~0": List decodes it as escaped ("a~b"), while Load reads that object under
// either "a~b" or "a~0b".
func TestStage1PlainScopeTildeZeroFilename(t *testing.T) {
	ctx := t.Context()
	svc := newLayoutServiceForTesting(layoutLegacyReadWrite)
	seedObject(t, svc, "app/u/s/a~0b/0", "legacy tilde-zero")

	list, err := svc.List(ctx, &artifact.ListRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if err != nil {
		t.Fatalf("List() failed: %v", err)
	}
	if diff := cmp.Diff([]string{"a~b"}, list.FileNames); diff != "" {
		t.Errorf("List() mismatch (-want +got):\n%s", diff)
	}
	for _, name := range []string{"a~b", "a~0b"} {
		if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: name}); got != "legacy tilde-zero" {
			t.Errorf("Load(%q) = %q, want legacy tilde-zero", name, got)
		}
	}
}
