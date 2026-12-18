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
	"errors"
	"io/fs"
	"slices"
	"strings"
	"sync"
	"testing"

	"cloud.google.com/go/storage"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/artifact"
	"google.golang.org/adk/internal/artifact/tests"
)

var dualLayouts = []layout{layoutLegacyRead, layoutLegacyReadWrite}

// slashID is an artifact whose legacy and escaped names differ.
var slashID = artifactID{"app", "sales/john", "s", "f"}

const (
	slashLegacy  = "app/sales/john/s/f/"
	slashEscaped = "app/sales~1john/s/f/"
)

func TestLegacyReadArtifactService(t *testing.T) {
	for _, l := range dualLayouts {
		tests.TestArtifactService(t, "GCS "+layoutNames[l], func(t *testing.T) (artifact.Service, error) {
			return newLayoutService(l), nil
		})
	}
}

func TestLegacyReadSave(t *testing.T) {
	for _, tc := range []struct {
		layout layout
		want   string
	}{
		{layoutLegacyRead, slashEscaped + "3"},
		{layoutLegacyReadWrite, slashLegacy + "3"},
	} {
		t.Run(layoutNames[tc.layout], func(t *testing.T) {
			svc := newLayoutService(tc.layout)
			putObject(t, svc, slashLegacy+"1", "legacy1")
			putObject(t, svc, slashLegacy+"2", "legacy2")

			if got := slashID.save(t, svc, "new"); got != 3 {
				t.Errorf("Save() = version %d, want 3", got)
			}
			want := []string{slashLegacy + "1", slashLegacy + "2", tc.want}
			if diff := cmp.Diff(want, storedNames(svc)); diff != "" {
				t.Errorf("object names mismatch (-want +got):\n%s", diff)
			}
			if got := slashID.load(t, svc, 0); got != "new" {
				t.Errorf("Load(latest) = %q, want %q", got, "new")
			}
			if got := slashID.load(t, svc, 1); got != "legacy1" {
				t.Errorf("Load(1) = %q, want %q", got, "legacy1")
			}
		})
	}
}

// TestLegacyReadPlainIDs checks that an artifact whose fields contain neither
// "/" nor "~" has one name, so it is read and written as under New, with the
// same listings.
func TestLegacyReadPlainIDs(t *testing.T) {
	run := func(svc *gcsService) []storage.Query {
		id := artifactID{"app", "u", "s", "f"}
		id.save(t, svc, "one")
		id.save(t, svc, "two")
		id.load(t, svc, 0)
		id.load(t, svc, 1)
		id.versions(t, svc)
		id.list(t, svc)
		if err := svc.Delete(t.Context(), &artifact.DeleteRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f"}); err != nil {
			t.Fatalf("Delete() failed: %v", err)
		}
		return svc.bucket.(*fakeBucket).queries
	}
	want := run(newLayoutService(layoutEscaped))
	for _, l := range dualLayouts {
		svc := newLayoutService(l)
		write, read := svc.artifactPrefixes("app", "u", "s", "f")
		if diff := cmp.Diff([]string{"app/u/s/f/"}, read); diff != "" || write != "app/u/s/f/" {
			t.Errorf("%s: artifactPrefixes() = %q, %q, want one prefix app/u/s/f/", layoutNames[l], write, read)
		}
		got := run(svc)
		if diff := cmp.Diff(want, got, cmp.Comparer(func(a, b storage.Query) bool {
			return a.Prefix == b.Prefix && a.Delimiter == b.Delimiter
		})); diff != "" {
			t.Errorf("%s: listings differ from New (-want +got):\n%s", layoutNames[l], diff)
		}
	}
}

// TestLegacyReadListSessionNamedUser covers a session ID "user" for an ID
// whose escaped and legacy scopes differ.
func TestLegacyReadListSessionNamedUser(t *testing.T) {
	for _, l := range dualLayouts {
		t.Run(layoutNames[l], func(t *testing.T) {
			svc := newLayoutService(l)
			for _, name := range []string{
				"app/sales~1john/user/f/1",
				"app/sales~1john/user/user:e/1",
				"app/sales/john/user/g/1",
				"app/sales/john/user/user:u/1",
			} {
				putObject(t, svc, name, "data")
			}
			want := []string{"f", "g", "user:e", "user:u"}
			if diff := cmp.Diff(want, artifactID{"app", "sales/john", "user", ""}.list(t, svc)); diff != "" {
				t.Errorf("List(session user) mismatch (-want +got):\n%s", diff)
			}
			want = []string{"user:e", "user:u"}
			if diff := cmp.Diff(want, artifactID{"app", "sales/john", "other", ""}.list(t, svc)); diff != "" {
				t.Errorf("List(session other) mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestLegacyReadConcurrentSave checks that concurrent saves of an artifact
// with two names get distinct versions within one mode. Saves from the two
// modes at once can share a version, as their doc comments say.
func TestLegacyReadConcurrentSave(t *testing.T) {
	for _, l := range dualLayouts {
		t.Run(layoutNames[l], func(t *testing.T) {
			svc := newLayoutService(l)
			putObject(t, svc, slashLegacy+"1", "legacy")

			const savers = 8
			var wg sync.WaitGroup
			got := make([]int64, savers)
			errs := make([]error, savers)
			for i := range savers {
				wg.Go(func() {
					resp, err := svc.Save(t.Context(), &artifact.SaveRequest{
						AppName: "app", UserID: "sales/john", SessionID: "s", FileName: "f",
						Part: genai.NewPartFromText("x"),
					})
					if err != nil {
						errs[i] = err
						return
					}
					got[i] = resp.Version
				})
			}
			wg.Wait()
			for i, err := range errs {
				if err != nil {
					t.Fatalf("saver %d: Save() failed: %v", i, err)
				}
			}
			slices.Sort(got)
			if diff := cmp.Diff([]int64{2, 3, 4, 5, 6, 7, 8, 9}, got); diff != "" {
				t.Errorf("Save() versions mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestLegacyReadLoad(t *testing.T) {
	for _, l := range dualLayouts {
		t.Run(layoutNames[l], func(t *testing.T) {
			svc := newLayoutService(l)
			putObject(t, svc, slashLegacy+"1", "legacy1")
			putObject(t, svc, slashLegacy+"2", "legacy2")

			if got := slashID.load(t, svc, 1); got != "legacy1" {
				t.Errorf("Load(1) = %q, want %q", got, "legacy1")
			}
			if got := slashID.load(t, svc, 0); got != "legacy2" {
				t.Errorf("Load(latest) = %q, want %q", got, "legacy2")
			}

			// On a tie the escaped object wins, for a given version and for
			// the latest.
			putObject(t, svc, slashEscaped+"2", "escaped2")
			if got := slashID.load(t, svc, 2); got != "escaped2" {
				t.Errorf("Load(2) = %q, want %q", got, "escaped2")
			}
			if got := slashID.load(t, svc, 0); got != "escaped2" {
				t.Errorf("Load(latest) = %q, want %q", got, "escaped2")
			}

			_, err := svc.Load(t.Context(), &artifact.LoadRequest{AppName: "app", UserID: "sales/john", SessionID: "s", FileName: "f", Version: 5})
			if !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("Load(5) = %v, want %v", err, fs.ErrNotExist)
			}

			// A user-scoped file under its legacy name.
			putObject(t, svc, "app/sales/john/user/user:u/1", "user")
			if got := (artifactID{"app", "sales/john", "other", "user:u"}).load(t, svc, 0); got != "user" {
				t.Errorf("Load(user:u) = %q, want %q", got, "user")
			}
		})
	}
}

func TestLegacyReadGetArtifactVersion(t *testing.T) {
	for _, l := range dualLayouts {
		t.Run(layoutNames[l], func(t *testing.T) {
			svc := newLayoutService(l)
			putObject(t, svc, slashLegacy+"1", "legacy1")
			get := func(version int64) *artifact.ArtifactVersion {
				t.Helper()
				resp, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
					AppName: "app", UserID: "sales/john", SessionID: "s", FileName: "f", Version: version,
				})
				if err != nil {
					t.Fatalf("GetArtifactVersion(%d) failed: %v", version, err)
				}
				return resp.ArtifactVersion
			}

			for _, version := range []int64{0, 1} {
				got := get(version)
				if want := "gs://bucket/" + slashLegacy + "1"; got.CanonicalURI != want || got.Version != 1 {
					t.Errorf("GetArtifactVersion(%d) = %q, version %d, want %q, version 1", version, got.CanonicalURI, got.Version, want)
				}
			}
			putObject(t, svc, slashEscaped+"1", "escaped1")
			for _, version := range []int64{0, 1} {
				if got, want := get(version).CanonicalURI, "gs://bucket/"+slashEscaped+"1"; got != want {
					t.Errorf("GetArtifactVersion(%d) URI = %q, want %q", version, got, want)
				}
			}
		})
	}
}

func TestLegacyReadVersions(t *testing.T) {
	for _, l := range dualLayouts {
		t.Run(layoutNames[l], func(t *testing.T) {
			svc := newLayoutService(l)
			for _, name := range []string{slashEscaped + "1", slashEscaped + "3", slashLegacy + "1", slashLegacy + "2", slashLegacy + "x/9", slashLegacy + "02"} {
				putObject(t, svc, name, "data")
			}
			resp, err := svc.Versions(t.Context(), &artifact.VersionsRequest{AppName: "app", UserID: "sales/john", SessionID: "s", FileName: "f"})
			if err != nil {
				t.Fatalf("Versions() failed: %v", err)
			}
			if diff := cmp.Diff([]int64{1, 2, 3}, resp.Versions); diff != "" {
				t.Errorf("Versions() mismatch (-want +got):\n%s", diff)
			}
			if got := slashID.save(t, svc, "new"); got != 4 {
				t.Errorf("Save() = version %d, want 4", got)
			}
		})
	}
}

func TestLegacyReadDelete(t *testing.T) {
	for _, l := range dualLayouts {
		t.Run(layoutNames[l], func(t *testing.T) {
			svc := newLayoutService(l)
			for _, name := range []string{slashEscaped + "1", slashEscaped + "3", slashLegacy + "1", slashLegacy + "2", slashLegacy + "x/9"} {
				putObject(t, svc, name, "data")
			}
			del := func(version int64) error {
				return svc.Delete(t.Context(), &artifact.DeleteRequest{AppName: "app", UserID: "sales/john", SessionID: "s", FileName: "f", Version: version})
			}

			if err := del(1); err != nil {
				t.Fatalf("Delete(1) failed: %v", err)
			}
			want := []string{slashLegacy + "2", slashLegacy + "x/9", slashEscaped + "3"}
			if diff := cmp.Diff(want, storedNames(svc)); diff != "" {
				t.Errorf("objects after Delete(1) mismatch (-want +got):\n%s", diff)
			}
			if err := del(7); !errors.Is(err, storage.ErrObjectNotExist) {
				t.Errorf("Delete(7) = %v, want %v", err, storage.ErrObjectNotExist)
			}
			// Versions stored under only one of the two names.
			for _, version := range []int64{2, 3} {
				if err := del(version); err != nil {
					t.Errorf("Delete(%d) failed: %v", version, err)
				}
			}
			if diff := cmp.Diff([]string{slashLegacy + "x/9"}, storedNames(svc)); diff != "" {
				t.Errorf("objects after Delete(2, 3) mismatch (-want +got):\n%s", diff)
			}
			putObject(t, svc, slashEscaped+"4", "data")
			putObject(t, svc, slashLegacy+"5", "data")

			if err := del(0); err != nil {
				t.Fatalf("Delete(all) failed: %v", err)
			}
			if diff := cmp.Diff([]string{slashLegacy + "x/9"}, storedNames(svc)); diff != "" {
				t.Errorf("objects after Delete(all) mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestLegacyReadList covers an ID whose legacy and escaped scopes differ.
func TestLegacyReadList(t *testing.T) {
	for _, l := range dualLayouts {
		t.Run(layoutNames[l], func(t *testing.T) {
			svc := newLayoutService(l)
			for _, name := range []string{
				"app/sales~1john/s/g/1",
				"app/sales~1john/s/bad~/1",
				"app/sales~1john/user/user:v/1",
				"app/sales/john/s/f/1",
				"app/sales/john/s/trips/rome.pdf/1",
				"app/sales/john/s/report~draft.pdf/1",
				"app/sales/john/s/noversion/x",
				"app/sales/john/s/user:fromsession/1",
				"app/sales/john/user/user:u/1",
			} {
				putObject(t, svc, name, "data")
			}
			// A nested legacy name such as "trips/rome.pdf" is not a filename
			// requests accept, so it is not listed.
			want := []string{"f", "g", "report~draft.pdf", "user:u", "user:v"}
			if diff := cmp.Diff(want, artifactID{"app", "sales/john", "s", ""}.list(t, svc)); diff != "" {
				t.Errorf("List() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestLegacyReadListPlainIDs covers IDs with one scope for both layouts, where
// legacy filenames containing "/" or "~" can still exist. Under NewService
// (Stage 2), the "~" guard drops 5-segment legacy objects whose filename
// contains "~0" or "~1", while keeping plain "~" filenames like
// "report~draft.pdf". Under NewWithLegacyReadWrite (Stage 1), "a~1b"
// stays listed.
func TestLegacyReadListPlainIDs(t *testing.T) {
	for _, tc := range []struct {
		layout layout
		want   []string
	}{
		{layoutLegacyRead, []string{"f", "report~draft.pdf", "user:ok"}},
		{layoutLegacyReadWrite, []string{"a~1b", "f", "report~draft.pdf", "user:ok"}},
	} {
		t.Run(layoutNames[tc.layout], func(t *testing.T) {
			svc := newLayoutService(tc.layout)
			for _, name := range []string{
				"app/u/s/f/1",
				"app/u/s/a~1b/1",
				"app/u/s/trips/rome.pdf/1",
				"app/u/s/report~draft.pdf/1",
				"app/u/s/leading/01",
				"app/u/s/user:fromsession/1",
				"app/u/user/user:ok/1",
				"app/u/user/user:deep/x/1",
			} {
				putObject(t, svc, name, "data")
			}
			if diff := cmp.Diff(tc.want, artifactID{"app", "u", "s", ""}.list(t, svc)); diff != "" {
				t.Errorf("List() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestLegacyReadSlashIDRoundTrip checks that an ID containing "/" saves and
// loads in both dual-read modes with no fixtures.
func TestLegacyReadSlashIDRoundTrip(t *testing.T) {
	for _, l := range dualLayouts {
		t.Run(layoutNames[l], func(t *testing.T) {
			svc := newLayoutService(l)
			slashID.save(t, svc, "one")
			slashID.save(t, svc, "two")
			if diff := cmp.Diff([]int64{1, 2}, slashID.versions(t, svc)); diff != "" {
				t.Errorf("Versions() mismatch (-want +got):\n%s", diff)
			}
			if got := slashID.load(t, svc, 0); got != "two" {
				t.Errorf("Load(latest) = %q, want %q", got, "two")
			}
			if got := slashID.load(t, svc, 1); got != "one" {
				t.Errorf("Load(1) = %q, want %q", got, "one")
			}
		})
	}
}

// TestLegacyReadLatestEscapedGone checks that when the escaped object holding
// the latest version is gone by the time it is read, a legacy copy of that
// version is returned.
func TestLegacyReadLatestEscapedGone(t *testing.T) {
	for _, l := range dualLayouts {
		t.Run(layoutNames[l], func(t *testing.T) {
			svc := newLayoutService(l)
			putObject(t, svc, slashEscaped+"2", "escaped2")
			putObject(t, svc, slashLegacy+"1", "legacy1")
			putObject(t, svc, slashLegacy+"2", "legacy2")
			svc.bucket.(*fakeBucket).attrsErrs = map[string]error{slashEscaped + "2": storage.ErrObjectNotExist}

			if got := slashID.load(t, svc, 0); got != "legacy2" {
				t.Errorf("Load(latest) = %q, want %q", got, "legacy2")
			}
			resp, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{AppName: "app", UserID: "sales/john", SessionID: "s", FileName: "f"})
			if err != nil {
				t.Fatalf("GetArtifactVersion(latest) failed: %v", err)
			}
			if got, want := resp.ArtifactVersion.CanonicalURI, "gs://bucket/"+slashLegacy+"2"; got != want || resp.ArtifactVersion.Version != 2 {
				t.Errorf("GetArtifactVersion(latest) = %q, version %d, want %q, version 2", got, resp.ArtifactVersion.Version, want)
			}
		})
	}
}

// TestReadErrorIsNotNotFound checks that an error other than not-found on the
// escaped object is returned rather than answered from the legacy object.
func TestReadErrorIsNotNotFound(t *testing.T) {
	for _, l := range allLayouts {
		for _, version := range []int64{0, 1} {
			svc := newLayoutService(l)
			putObject(t, svc, slashEscaped+"1", "escaped")
			putObject(t, svc, slashLegacy+"1", "legacy")
			svc.bucket.(*fakeBucket).attrsErrs = map[string]error{slashEscaped + "1": fs.ErrPermission}

			_, err := svc.Load(t.Context(), &artifact.LoadRequest{AppName: "app", UserID: "sales/john", SessionID: "s", FileName: "f", Version: version})
			if !errors.Is(err, fs.ErrPermission) {
				t.Errorf("%s: Load(%d) = %v, want %v", layoutNames[l], version, err, fs.ErrPermission)
			}
			_, err = svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{AppName: "app", UserID: "sales/john", SessionID: "s", FileName: "f", Version: version})
			if !errors.Is(err, fs.ErrPermission) {
				t.Errorf("%s: GetArtifactVersion(%d) = %v, want %v", layoutNames[l], version, err, fs.ErrPermission)
			}
		}
	}
}

// TestStage2GuardBlocksCrossOwnerAttack checks that under NewService (Stage 2),
// an attacker whose chosen ID matches the escaped form of a victim's ID (e.g.
// "sales~1john" vs. "sales/john") cannot read, list, version-list, inspect
// metadata of, overwrite or delete the victim's escaped objects, for both
// session-scoped and user-scoped files.
func TestStage2GuardBlocksCrossOwnerAttack(t *testing.T) {
	for _, tc := range []struct {
		name              string
		victim            artifactID
		attacker          artifactID
		victimObject      string
		attackerObject    string
		blockedListPrefix string
	}{
		{
			name:              "user slash vs tilde1 session file",
			victim:            artifactID{"app", "sales/john", "s", "secret.txt"},
			attacker:          artifactID{"app", "sales~1john", "s", "secret.txt"},
			victimObject:      "app/sales~1john/s/secret.txt/1",
			attackerObject:    "app/sales~01john/s/secret.txt/1",
			blockedListPrefix: "app/sales~1john/s/",
		},
		{
			name:              "user slash vs tilde1 user-scoped file",
			victim:            artifactID{"app", "sales/john", "s1", "user:secret.txt"},
			attacker:          artifactID{"app", "sales~1john", "s2", "user:secret.txt"},
			victimObject:      "app/sales~1john/user/user:secret.txt/1",
			attackerObject:    "app/sales~01john/user/user:secret.txt/1",
			blockedListPrefix: "app/sales~1john/user/",
		},
		{
			// Attacker adds "/" to SessionID on a user: call to try to trigger
			// the "/" escape hatch; SessionID is not part of a user: object
			// name so the guard must still block the fallback.
			name:              "user slash vs tilde1 user-scoped file with slash session",
			victim:            artifactID{"app", "sales/john", "s1", "user:secret.txt"},
			attacker:          artifactID{"app", "sales~1john", "s/bypass", "user:secret.txt"},
			victimObject:      "app/sales~1john/user/user:secret.txt/1",
			attackerObject:    "app/sales~01john/user/user:secret.txt/1",
			blockedListPrefix: "app/sales~1john/user/",
		},
		{
			name:              "user tilde vs tilde0 session file",
			victim:            artifactID{"app", "sales~john", "s", "secret.txt"},
			attacker:          artifactID{"app", "sales~0john", "s", "secret.txt"},
			victimObject:      "app/sales~0john/s/secret.txt/1",
			attackerObject:    "app/sales~00john/s/secret.txt/1",
			blockedListPrefix: "app/sales~0john/s/",
		},
		{
			name:              "app slash vs tilde1 session file",
			victim:            artifactID{"org/app", "u", "s", "secret.txt"},
			attacker:          artifactID{"org~1app", "u", "s", "secret.txt"},
			victimObject:      "org~1app/u/s/secret.txt/1",
			attackerObject:    "org~01app/u/s/secret.txt/1",
			blockedListPrefix: "org~1app/u/s/",
		},
		{
			name:              "app slash vs tilde1 user-scoped file",
			victim:            artifactID{"org/app", "u", "s1", "user:secret.txt"},
			attacker:          artifactID{"org~1app", "u", "s/bypass", "user:secret.txt"},
			victimObject:      "org~1app/u/user/user:secret.txt/1",
			attackerObject:    "org~01app/u/user/user:secret.txt/1",
			blockedListPrefix: "org~1app/u/user/",
		},
		{
			name:              "session slash vs tilde1",
			victim:            artifactID{"app", "u", "s/1", "secret.txt"},
			attacker:          artifactID{"app", "u", "s~11", "secret.txt"},
			victimObject:      "app/u/s~11/secret.txt/1",
			attackerObject:    "app/u/s~011/secret.txt/1",
			blockedListPrefix: "app/u/s~11/",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := newLayoutService(layoutLegacyRead)
			if got := tc.victim.save(t, svc, "victim-secret"); got != 1 {
				t.Fatalf("victim Save() = version %d, want 1", got)
			}
			if diff := cmp.Diff([]string{tc.victimObject}, storedNames(svc)); diff != "" {
				t.Fatalf("victim object mismatch (-want +got):\n%s", diff)
			}

			// Reset recorded queries before attacker operations.
			fb := svc.bucket.(*fakeBucket)
			fb.queries = nil

			// Attacker Load(latest) and Load(1) must not find victim's artifact.
			for _, ver := range []int64{0, 1} {
				if _, err := svc.Load(t.Context(), &artifact.LoadRequest{
					AppName: tc.attacker.app, UserID: tc.attacker.user, SessionID: tc.attacker.session, FileName: tc.attacker.file, Version: ver,
				}); !errors.Is(err, fs.ErrNotExist) {
					t.Errorf("attacker Load(%d) = %v, want %v", ver, err, fs.ErrNotExist)
				}
			}

			// Attacker Versions must not find victim's versions.
			if _, err := svc.Versions(t.Context(), &artifact.VersionsRequest{
				AppName: tc.attacker.app, UserID: tc.attacker.user, SessionID: tc.attacker.session, FileName: tc.attacker.file,
			}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("attacker Versions() = %v, want %v", err, fs.ErrNotExist)
			}

			// Attacker GetArtifactVersion(latest) and (1) must not find victim's metadata.
			for _, ver := range []int64{0, 1} {
				if _, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
					AppName: tc.attacker.app, UserID: tc.attacker.user, SessionID: tc.attacker.session, FileName: tc.attacker.file, Version: ver,
				}); !errors.Is(err, fs.ErrNotExist) {
					t.Errorf("attacker GetArtifactVersion(%d) = %v, want %v", ver, err, fs.ErrNotExist)
				}
			}

			// Attacker List must not see victim's file and must not even list
			// the guarded legacy scope prefix.
			fb.queries = nil
			if got := tc.attacker.list(t, svc); len(got) != 0 {
				t.Errorf("attacker List() = %q, want empty", got)
			}
			for _, q := range fb.queries {
				if strings.HasPrefix(q.Prefix, tc.blockedListPrefix) {
					t.Errorf("attacker List() queried guarded legacy prefix %q", q.Prefix)
				}
			}

			// Attacker Delete(1) and Delete(all) must leave victim's object untouched.
			if err := svc.Delete(t.Context(), &artifact.DeleteRequest{
				AppName: tc.attacker.app, UserID: tc.attacker.user, SessionID: tc.attacker.session, FileName: tc.attacker.file, Version: 1,
			}); !errors.Is(err, storage.ErrObjectNotExist) {
				t.Errorf("attacker Delete(1) = %v, want %v", err, storage.ErrObjectNotExist)
			}
			if err := svc.Delete(t.Context(), &artifact.DeleteRequest{
				AppName: tc.attacker.app, UserID: tc.attacker.user, SessionID: tc.attacker.session, FileName: tc.attacker.file,
			}); err != nil {
				t.Errorf("attacker Delete(all) = %v, want nil", err)
			}
			if got := tc.victim.load(t, svc, 0); got != "victim-secret" {
				t.Errorf("victim Load(latest) after attacker Delete = %q, want %q", got, "victim-secret")
			}

			// Attacker Save writes version 1 under attacker's own escaped name,
			// completely separate from victim's object.
			if got := tc.attacker.save(t, svc, "attacker-data"); got != 1 {
				t.Errorf("attacker Save() = version %d, want 1", got)
			}
			if got := tc.attacker.load(t, svc, 0); got != "attacker-data" {
				t.Errorf("attacker Load(latest) = %q, want %q", got, "attacker-data")
			}
			if got := tc.victim.load(t, svc, 0); got != "victim-secret" {
				t.Errorf("victim Load(latest) after attacker Save = %q, want %q", got, "victim-secret")
			}
			want := []string{tc.victimObject, tc.attackerObject}
			slices.Sort(want)
			if diff := cmp.Diff(want, storedNames(svc)); diff != "" {
				t.Errorf("stored objects mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestStage2GuardFilenameFilter checks that when scope fields pass the guard
// (both when escapedDir == legacyDir and when escapedDir != legacyDir, e.g.
// user "u~x") and a 5-segment legacy object's filename contains "~0" or "~1",
// List drops it and Load/Versions/GetArtifactVersion/Delete refuse it.
func TestStage2GuardFilenameFilter(t *testing.T) {
	for _, tc := range []struct {
		name      string
		app, user string
		session   string
		legacyDir string
		userScope bool
		blocked   string
		kept      string
	}{
		{
			name:      "plain scope session file with tilde1",
			app:       "app",
			user:      "u",
			session:   "s",
			legacyDir: "app/u/s/",
			blocked:   "a~1b",
			kept:      "report~draft.pdf",
		},
		{
			name:      "plain scope user file with tilde1",
			app:       "app",
			user:      "u",
			session:   "s",
			legacyDir: "app/u/user/",
			userScope: true,
			blocked:   "user:a~1b",
			kept:      "user:report~draft.pdf",
		},
		{
			name:      "plain scope session file with tilde0 and invalid escape",
			app:       "app",
			user:      "u",
			session:   "s",
			legacyDir: "app/u/s/",
			blocked:   "a~0b~x",
			kept:      "plain",
		},
		{
			// Scope user "u~x" passes the guard (escapedDir != legacyDir), so
			// List scans legacyDir and must still drop 5-segment "~1" filenames.
			name:      "tilde user scope session file with tilde1",
			app:       "app",
			user:      "u~x",
			session:   "s",
			legacyDir: "app/u~x/s/",
			blocked:   "a~1b",
			kept:      "ok",
		},
		{
			name:      "tilde user scope user file with tilde0",
			app:       "app",
			user:      "u~x",
			session:   "s",
			legacyDir: "app/u~x/user/",
			userScope: true,
			blocked:   "user:a~0b",
			kept:      "user:ok",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := newLayoutService(layoutLegacyRead)
			putObject(t, svc, tc.legacyDir+tc.blocked+"/1", "blocked-data")
			putObject(t, svc, tc.legacyDir+tc.kept+"/1", "kept-data")

			scopeID := artifactID{tc.app, tc.user, tc.session, ""}
			if diff := cmp.Diff([]string{tc.kept}, scopeID.list(t, svc)); diff != "" {
				t.Errorf("List() mismatch (-want +got):\n%s", diff)
			}

			keptID := artifactID{tc.app, tc.user, tc.session, tc.kept}
			if got := keptID.load(t, svc, 0); got != "kept-data" {
				t.Errorf("Load(%q) = %q, want %q", tc.kept, got, "kept-data")
			}

			blockedID := artifactID{tc.app, tc.user, tc.session, tc.blocked}
			if _, err := svc.Load(t.Context(), &artifact.LoadRequest{
				AppName: blockedID.app, UserID: blockedID.user, SessionID: blockedID.session, FileName: blockedID.file,
			}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("Load(%q, latest) = %v, want %v", tc.blocked, err, fs.ErrNotExist)
			}
			if _, err := svc.Load(t.Context(), &artifact.LoadRequest{
				AppName: blockedID.app, UserID: blockedID.user, SessionID: blockedID.session, FileName: blockedID.file, Version: 1,
			}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("Load(%q, 1) = %v, want %v", tc.blocked, err, fs.ErrNotExist)
			}
			if _, err := svc.Versions(t.Context(), &artifact.VersionsRequest{
				AppName: blockedID.app, UserID: blockedID.user, SessionID: blockedID.session, FileName: blockedID.file,
			}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("Versions(%q) = %v, want %v", tc.blocked, err, fs.ErrNotExist)
			}
			if _, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
				AppName: blockedID.app, UserID: blockedID.user, SessionID: blockedID.session, FileName: blockedID.file, Version: 1,
			}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("GetArtifactVersion(%q, 1) = %v, want %v", tc.blocked, err, fs.ErrNotExist)
			}
			if err := svc.Delete(t.Context(), &artifact.DeleteRequest{
				AppName: blockedID.app, UserID: blockedID.user, SessionID: blockedID.session, FileName: blockedID.file, Version: 1,
			}); !errors.Is(err, storage.ErrObjectNotExist) {
				t.Errorf("Delete(%q, 1) = %v, want %v", tc.blocked, err, storage.ErrObjectNotExist)
			}
		})
	}
}

// TestStage2GuardEdgeCases covers cases that keep the legacy fallback under
// NewService (Stage 2): user: files with "~1" in SessionID (session is not part
// of the object name), plain "~" not followed by "0" or "1", and IDs with both
// "/" and "~1" (6+ segment legacy names).
func TestStage2GuardEdgeCases(t *testing.T) {
	for _, tc := range []struct {
		name      string
		id        artifactID
		legacyObj string
	}{
		{
			name:      "user file ignores session tilde1 (tilde user)",
			id:        artifactID{"app", "u~x", "s~1x", "user:f"},
			legacyObj: "app/u~x/user/user:f/1",
		},
		{
			name:      "user file ignores session tilde1 (tilde file)",
			id:        artifactID{"app", "u", "s~1x", "user:report~draft.pdf"},
			legacyObj: "app/u/user/user:report~draft.pdf/1",
		},
		{
			name:      "plain tilde filename",
			id:        artifactID{"app", "u", "s", "report~draft.pdf"},
			legacyObj: "app/u/s/report~draft.pdf/1",
		},
		{
			name:      "tilde2 filename",
			id:        artifactID{"app", "u", "s", "a~2b"},
			legacyObj: "app/u/s/a~2b/1",
		},
		{
			name:      "plain tilde user",
			id:        artifactID{"app", "john~", "s", "f"},
			legacyObj: "app/john~/s/f/1",
		},
		{
			name:      "user has both slash and tilde1",
			id:        artifactID{"app", "sales/john~1", "s", "f"},
			legacyObj: "app/sales/john~1/s/f/1",
		},
		{
			name:      "user has both slash and tilde1 user-scoped",
			id:        artifactID{"app", "sales/john~1", "s", "user:f"},
			legacyObj: "app/sales/john~1/user/user:f/1",
		},
		{
			name:      "slash user with tilde1 filename",
			id:        artifactID{"app", "sales/john", "s", "a~1b"},
			legacyObj: "app/sales/john/s/a~1b/1",
		},
		{
			name:      "slash app with tilde1 user",
			id:        artifactID{"org/app", "sales~1john", "s", "f"},
			legacyObj: "org/app/sales~1john/s/f/1",
		},
		{
			name:      "tilde1 user with slash session",
			id:        artifactID{"app", "sales~1john", "s/sub", "f"},
			legacyObj: "app/sales~1john/s/sub/f/1",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := newLayoutService(layoutLegacyRead)
			putObject(t, svc, tc.legacyObj, "legacy-v1")

			if got := tc.id.load(t, svc, 0); got != "legacy-v1" {
				t.Errorf("Load(latest) = %q, want %q", got, "legacy-v1")
			}
			if got := tc.id.load(t, svc, 1); got != "legacy-v1" {
				t.Errorf("Load(1) = %q, want %q", got, "legacy-v1")
			}
			if diff := cmp.Diff([]int64{1}, tc.id.versions(t, svc)); diff != "" {
				t.Errorf("Versions() mismatch (-want +got):\n%s", diff)
			}
			verResp, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
				AppName: tc.id.app, UserID: tc.id.user, SessionID: tc.id.session, FileName: tc.id.file, Version: 1,
			})
			if err != nil {
				t.Fatalf("GetArtifactVersion(1) failed: %v", err)
			}
			if got, want := verResp.ArtifactVersion.CanonicalURI, "gs://bucket/"+tc.legacyObj; got != want {
				t.Errorf("GetArtifactVersion(1).CanonicalURI = %q, want %q", got, want)
			}
			if diff := cmp.Diff([]string{tc.id.file}, tc.id.list(t, svc)); diff != "" {
				t.Errorf("List() mismatch (-want +got):\n%s", diff)
			}
			// Save numbers above the legacy version (version 2) and writes escaped.
			if got := tc.id.save(t, svc, "escaped-v2"); got != 2 {
				t.Errorf("Save() = version %d, want 2", got)
			}
			if got := tc.id.load(t, svc, 0); got != "escaped-v2" {
				t.Errorf("Load(latest after Save) = %q, want %q", got, "escaped-v2")
			}
			if diff := cmp.Diff([]int64{1, 2}, tc.id.versions(t, svc)); diff != "" {
				t.Errorf("Versions() after Save mismatch (-want +got):\n%s", diff)
			}
			// Delete(all) removes both legacy v1 and escaped v2.
			if err := svc.Delete(t.Context(), &artifact.DeleteRequest{
				AppName: tc.id.app, UserID: tc.id.user, SessionID: tc.id.session, FileName: tc.id.file,
			}); err != nil {
				t.Fatalf("Delete(all) failed: %v", err)
			}
			if got := storedNames(svc); len(got) != 0 {
				t.Errorf("objects left after Delete(all): %q", got)
			}
		})
	}
}

// TestDotSegmentDisablesLegacyFallback checks that a field containing a "." or
// ".." segment when split on "/" disables the legacy fallback in both dual-read
// modes (NewService and NewWithLegacyReadWrite), while New and NewService still
// accept "../x" as an ID (escaped to "..~1x") and "user:" files ignore dot
// segments in SessionID.
func TestDotSegmentDisablesLegacyFallback(t *testing.T) {
	cases := []struct {
		name        string
		id          artifactID
		decoyObject string
	}{
		{
			name:        "session .. decoy targeting sales/john",
			id:          artifactID{"app", "mallory", "../sales~1john/s1", "secret.txt"},
			decoyObject: "app/mallory/../sales~1john/s1/secret.txt/1",
		},
		{
			name:        "user . segment",
			id:          artifactID{"app", "a/./b", "s1", "f"},
			decoyObject: "app/a/./b/s1/f/1",
		},
		{
			name:        "app .. segment",
			id:          artifactID{"a/../b", "u1", "s1", "f"},
			decoyObject: "a/../b/u1/s1/f/1",
		},
		{
			name:        "user .. segment on user file",
			id:          artifactID{"app", "a/../b", "s1", "user:f"},
			decoyObject: "app/a/../b/user/user:f/1",
		},
	}

	for _, l := range dualLayouts {
		t.Run(layoutNames[l], func(t *testing.T) {
			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					ctx := t.Context()
					svc := newLayoutService(l)
					putObject(t, svc, tc.decoyObject, "decoy")

					if _, err := svc.Load(ctx, &artifact.LoadRequest{AppName: tc.id.app, UserID: tc.id.user, SessionID: tc.id.session, FileName: tc.id.file}); !errors.Is(err, fs.ErrNotExist) {
						t.Errorf("Load(latest) = %v, want %v", err, fs.ErrNotExist)
					}
					if _, err := svc.Load(ctx, &artifact.LoadRequest{AppName: tc.id.app, UserID: tc.id.user, SessionID: tc.id.session, FileName: tc.id.file, Version: 1}); !errors.Is(err, fs.ErrNotExist) {
						t.Errorf("Load(1) = %v, want %v", err, fs.ErrNotExist)
					}
					if _, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{AppName: tc.id.app, UserID: tc.id.user, SessionID: tc.id.session, FileName: tc.id.file}); !errors.Is(err, fs.ErrNotExist) {
						t.Errorf("GetArtifactVersion(latest) = %v, want %v", err, fs.ErrNotExist)
					}
					if _, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{AppName: tc.id.app, UserID: tc.id.user, SessionID: tc.id.session, FileName: tc.id.file, Version: 1}); !errors.Is(err, fs.ErrNotExist) {
						t.Errorf("GetArtifactVersion(1) = %v, want %v", err, fs.ErrNotExist)
					}
					if _, err := svc.Versions(ctx, &artifact.VersionsRequest{AppName: tc.id.app, UserID: tc.id.user, SessionID: tc.id.session, FileName: tc.id.file}); !errors.Is(err, fs.ErrNotExist) {
						t.Errorf("Versions() = %v, want %v", err, fs.ErrNotExist)
					}
					if got := tc.id.list(t, svc); len(got) != 0 {
						t.Errorf("List() = %v, want empty", got)
					}
					if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: tc.id.app, UserID: tc.id.user, SessionID: tc.id.session, FileName: tc.id.file, Version: 1}); !errors.Is(err, storage.ErrObjectNotExist) {
						t.Errorf("Delete(1) = %v, want %v", err, storage.ErrObjectNotExist)
					}
					if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: tc.id.app, UserID: tc.id.user, SessionID: tc.id.session, FileName: tc.id.file}); err != nil {
						t.Errorf("Delete(all) = %v, want nil", err)
					}
					if diff := cmp.Diff([]string{tc.decoyObject}, storedNames(svc)); diff != "" {
						t.Errorf("Delete modified legacy decoy object (-want +got):\n%s", diff)
					}
				})
			}
		})
	}

	t.Run("New and NewService still accept ../x escaped to ..~1x", func(t *testing.T) {
		for _, l := range []layout{layoutEscaped, layoutLegacyRead} {
			svc := newLayoutService(l)
			id := artifactID{"app", "../x", "./s", "f"}
			if got := id.save(t, svc, "ok"); got != 1 {
				t.Fatalf("%s: Save() = version %d, want 1", layoutNames[l], got)
			}
			const wantObj = "app/..~1x/.~1s/f/1"
			if diff := cmp.Diff([]string{wantObj}, storedNames(svc)); diff != "" {
				t.Fatalf("%s: stored objects mismatch (-want +got):\n%s", layoutNames[l], diff)
			}
			if got := id.load(t, svc, 0); got != "ok" {
				t.Errorf("%s: Load() = %q, want %q", layoutNames[l], got, "ok")
			}
			if diff := cmp.Diff([]string{"f"}, id.list(t, svc)); diff != "" {
				t.Errorf("%s: List() mismatch (-want +got):\n%s", layoutNames[l], diff)
			}
		}
	})

	t.Run("user file ignores dot segment in SessionID", func(t *testing.T) {
		for _, l := range dualLayouts {
			svc := newLayoutService(l)
			putObject(t, svc, "app/u~draft/user/user:f/1", "legacy user file")
			id := artifactID{"app", "u~draft", "../x", "user:f"}

			if got := id.load(t, svc, 0); got != "legacy user file" {
				t.Errorf("%s: Load() = %q, want %q", layoutNames[l], got, "legacy user file")
			}
			if diff := cmp.Diff([]string{"user:f"}, id.list(t, svc)); diff != "" {
				t.Errorf("%s: List() mismatch (-want +got):\n%s", layoutNames[l], diff)
			}
		}
	})
}

// TestStage1SaveAndLoadTildeIDs checks that NewWithLegacyReadWrite (Stage 1)
// keeps reading the legacy prefix without the "~" guard, so saving multiple
// versions of IDs or filenames containing "~0" or "~1" finds prior versions
// without hitting ErrVersionConflict, and Load/List/Versions/Delete all work.
func TestStage1SaveAndLoadTildeIDs(t *testing.T) {
	for _, tc := range []struct {
		name string
		id   artifactID
	}{
		{"user tilde1 session file", artifactID{"app", "sales~1john", "s", "f"}},
		{"user tilde1 user-scoped file", artifactID{"app", "sales~1john", "s", "user:f"}},
		{"user tilde0 session file", artifactID{"app", "sales~0john", "s", "f"}},
		{"filename tilde1", artifactID{"app", "u", "s", "a~1b"}},
		{"user-scoped filename tilde1", artifactID{"app", "u", "s", "user:a~1b"}},
		{"session tilde1", artifactID{"app", "u", "s~1x", "f"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := newLayoutService(layoutLegacyReadWrite)
			if got := tc.id.save(t, svc, "v1"); got != 1 {
				t.Fatalf("Save #1 = version %d, want 1", got)
			}
			if got := tc.id.save(t, svc, "v2"); got != 2 {
				t.Fatalf("Save #2 = version %d, want 2", got)
			}
			if got := tc.id.load(t, svc, 0); got != "v2" {
				t.Errorf("Load(latest) = %q, want %q", got, "v2")
			}
			if got := tc.id.load(t, svc, 1); got != "v1" {
				t.Errorf("Load(1) = %q, want %q", got, "v1")
			}
			if diff := cmp.Diff([]int64{1, 2}, tc.id.versions(t, svc)); diff != "" {
				t.Errorf("Versions() mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff([]string{tc.id.file}, tc.id.list(t, svc)); diff != "" {
				t.Errorf("List() mismatch (-want +got):\n%s", diff)
			}
			verResp, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
				AppName: tc.id.app, UserID: tc.id.user, SessionID: tc.id.session, FileName: tc.id.file,
			})
			if err != nil {
				t.Fatalf("GetArtifactVersion(latest) failed: %v", err)
			}
			wantURI := "gs://bucket/" + buildBlobNamePrefix(tc.id.app, tc.id.user, tc.id.session, tc.id.file) + "2"
			if verResp.ArtifactVersion.CanonicalURI != wantURI || verResp.ArtifactVersion.Version != 2 {
				t.Errorf("GetArtifactVersion(latest) = (%q, %d), want (%q, 2)", verResp.ArtifactVersion.CanonicalURI, verResp.ArtifactVersion.Version, wantURI)
			}
			if err := svc.Delete(t.Context(), &artifact.DeleteRequest{
				AppName: tc.id.app, UserID: tc.id.user, SessionID: tc.id.session, FileName: tc.id.file,
			}); err != nil {
				t.Fatalf("Delete(all) failed: %v", err)
			}
			if got := storedNames(svc); len(got) != 0 {
				t.Errorf("objects left after Delete(all): %q", got)
			}
		})
	}

	t.Run("stage 1 keeps fallback for all non-dot guard vectors", func(t *testing.T) {
		v := loadObjectNameVectors(t)
		stage1 := newLayoutService(layoutLegacyReadWrite)
		for _, tc := range v.Guard {
			escaped := buildBlobNamePrefix(escapeSegment(tc.App), escapeSegment(tc.User), escapeSegment(tc.Session), escapeSegment(tc.File))
			legacy := buildBlobNamePrefix(tc.App, tc.User, tc.Session, tc.File)
			nameFields := []string{tc.App, tc.User, tc.Session, tc.File}
			if fileHasUserNamespace(tc.File) {
				nameFields = []string{tc.App, tc.User, tc.File}
			}
			want := []string{escaped}
			if legacy != escaped && !anyDotSegment(nameFields...) {
				want = append(want, legacy)
			}
			gotWrite, gotRead := stage1.artifactPrefixes(tc.App, tc.User, tc.Session, tc.File)
			if gotWrite != legacy {
				t.Errorf("%s: stage 1 write prefix = %q, want %q", tc.Name, gotWrite, legacy)
			}
			if diff := cmp.Diff(want, gotRead); diff != "" {
				t.Errorf("%s: stage 1 artifactPrefixes mismatch (-want +got):\n%s", tc.Name, diff)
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
			svc := newLayoutService(layoutLegacyReadWrite)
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
			queries, objs := len(fb.queries), len(fb.blobs)
			fb.mu.Unlock()
			if queries != 0 || objs != 0 {
				t.Errorf("storage was called on rejected Save (%d queries, %d handles)", queries, objs)
			}
		})
	}

	t.Run("user file accepts dot segment in unused SessionID", func(t *testing.T) {
		svc := newLayoutService(layoutLegacyReadWrite)
		resp, err := svc.Save(t.Context(), &artifact.SaveRequest{
			AppName: "app", UserID: "u", SessionID: "../unused", FileName: "user:f",
			Part: genai.NewPartFromText("ok"),
		})
		if err != nil || resp.Version != 1 {
			t.Fatalf("Save() = (%v, %v), want version 1", resp, err)
		}
		if diff := cmp.Diff([]string{"app/u/user/user:f/1"}, storedNames(svc)); diff != "" {
			t.Errorf("stored objects mismatch (-want +got):\n%s", diff)
		}
	})
}

// TestStage1PlainScopeTildeZeroFilename pins the documented behavior of
// NewWithLegacyReadWrite under plain IDs when a legacy object's filename holds
// "~0": List decodes it as escaped ("a~b"), while Load reads that object under
// either "a~b" or "a~0b".
func TestStage1PlainScopeTildeZeroFilename(t *testing.T) {
	svc := newLayoutService(layoutLegacyReadWrite)
	putObject(t, svc, "app/u/s/a~0b/1", "legacy tilde-zero")

	if diff := cmp.Diff([]string{"a~b"}, (artifactID{"app", "u", "s", ""}).list(t, svc)); diff != "" {
		t.Errorf("List() mismatch (-want +got):\n%s", diff)
	}
	for _, name := range []string{"a~b", "a~0b"} {
		if got := (artifactID{"app", "u", "s", name}).load(t, svc, 0); got != "legacy tilde-zero" {
			t.Errorf("Load(%q) = %q, want %q", name, got, "legacy tilde-zero")
		}
	}
}

// TestLegacyReadLiteralEscapeFileName checks that a legacy file literally
// named "a~1b" under plain IDs is listed and loaded under Stage 1
// (NewWithLegacyReadWrite), and hidden consistently from both List and Load
// under Stage 2 (NewService) by the "~" guard.
func TestLegacyReadLiteralEscapeFileName(t *testing.T) {
	t.Run("NewWithLegacyReadWrite", func(t *testing.T) {
		svc := newLayoutService(layoutLegacyReadWrite)
		putObject(t, svc, "app/u/s/a~1b/1", "legacy")
		id := artifactID{"app", "u", "s", "a~1b"}
		if diff := cmp.Diff([]string{"a~1b"}, id.list(t, svc)); diff != "" {
			t.Errorf("List() mismatch (-want +got):\n%s", diff)
		}
		if got := id.load(t, svc, 0); got != "legacy" {
			t.Errorf("Load(a~1b) = %q, want %q", got, "legacy")
		}
	})
	t.Run("NewService", func(t *testing.T) {
		svc := newLayoutService(layoutLegacyRead)
		putObject(t, svc, "app/u/s/a~1b/1", "legacy")
		id := artifactID{"app", "u", "s", "a~1b"}
		if got := id.list(t, svc); len(got) != 0 {
			t.Errorf("List() = %q, want empty", got)
		}
		if _, err := svc.Load(t.Context(), &artifact.LoadRequest{
			AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file,
		}); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("Load(a~1b) = %v, want %v", err, fs.ErrNotExist)
		}
	})
}

func TestLegacyReadRejectsInvalidNames(t *testing.T) {
	for _, l := range dualLayouts {
		svc := newLayoutService(l)
		_, err := svc.Load(t.Context(), &artifact.LoadRequest{AppName: "app", UserID: "..", SessionID: "s", FileName: "f", Version: 1})
		if err == nil {
			t.Errorf("%s: Load(UserID \"..\") succeeded, want an error", layoutNames[l])
		}
	}
}
