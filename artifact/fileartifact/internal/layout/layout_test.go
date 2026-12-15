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

package layout

import (
	"errors"
	"io/fs"
	"slices"
	"testing"
)

func TestResolvePaths(t *testing.T) {
	location, err := ResolveNewLocation("app", "alice", "s1", "docs/report.txt")
	if err != nil {
		t.Fatalf("ResolveNewLocation(session) failed: %v", err)
	}
	if location.ScopePath != "apps/app/users/alice/sessions/s1/artifacts" {
		t.Errorf("ScopePath = %q", location.ScopePath)
	}
	if location.Name != "docs/report.txt" {
		t.Errorf("Name = %q", location.Name)
	}
	if location.VersionsPath() != "apps/app/users/alice/sessions/s1/artifacts/docs/report.txt/versions" {
		t.Errorf("VersionsPath() = %q", location.VersionsPath())
	}
	if location.PayloadName() != "report.txt" {
		t.Errorf("PayloadName() = %q", location.PayloadName())
	}
	if got := location.PayloadPath(3); got != "apps/app/users/alice/sessions/s1/artifacts/docs/report.txt/versions/3/report.txt" {
		t.Errorf("PayloadPath(3) = %q", got)
	}
	if got := location.ScopeRelativeSegments(); !slices.Equal(got, []string{"docs", "report.txt", "versions"}) {
		t.Errorf("ScopeRelativeSegments() = %v", got)
	}

	userLocation, err := ResolveExistingLocation("app", "alice", "", "user:prefs/theme.json")
	if err != nil {
		t.Fatalf("ResolveExistingLocation(user:) failed: %v", err)
	}
	if userLocation.ScopePath != "apps/app/users/alice/artifacts" {
		t.Errorf("user ScopePath = %q", userLocation.ScopePath)
	}
	if userLocation.Name != "prefs/theme.json" || userLocation.PayloadName() != "theme.json" {
		t.Errorf("user Name/PayloadName = (%q, %q)", userLocation.Name, userLocation.PayloadName())
	}

	// Empty required fields are rejected directly by ResolveExistingLocation as well.
	for _, tc := range []struct {
		name, app, user, session, fileName string
	}{
		{"empty app", "", "alice", "s1", "a.txt"},
		{"empty user", "app", "", "s1", "a.txt"},
		{"empty session for bare file", "app", "alice", "", "a.txt"},
		{"empty file", "app", "alice", "s1", ""},
	} {
		if _, err := ResolveExistingLocation(tc.app, tc.user, tc.session, tc.fileName); !errors.Is(err, fs.ErrInvalid) {
			t.Errorf("ResolveExistingLocation(%s): err = %v, want fs.ErrInvalid", tc.name, err)
		}
	}
}

func TestResolveScopesAndScopeRules(t *testing.T) {
	scopes, err := ResolveScopes("app", "alice", "s1")
	if err != nil {
		t.Fatalf("ResolveScopes(with session) failed: %v", err)
	}
	if len(scopes) != 2 {
		t.Fatalf("len(scopes) = %d, want 2", len(scopes))
	}
	sess, user := scopes[0], scopes[1]
	if sess.Path != "apps/app/users/alice/sessions/s1/artifacts" || sess.UserScoped {
		t.Errorf("session scope = %+v", sess)
	}
	if user.Path != "apps/app/users/alice/artifacts" || !user.UserScoped {
		t.Errorf("user scope = %+v", user)
	}
	if sess.FileName("docs/a.txt") != "docs/a.txt" {
		t.Errorf("session FileName = %q", sess.FileName("docs/a.txt"))
	}
	if user.FileName("docs/a.txt") != "user:docs/a.txt" {
		t.Errorf("user FileName = %q", user.FileName("docs/a.txt"))
	}
	// Session scope skips directories starting with "user:"; user scope allows them.
	if sess.ValidSubdir("user:shadow") {
		t.Error("session ValidSubdir(user:shadow) = true, want false")
	}
	if !user.ValidSubdir("user:nested") {
		t.Error("user ValidSubdir(user:nested) = false, want true")
	}

	userOnly, err := ResolveScopes("app", "alice", "")
	if err != nil {
		t.Fatalf("ResolveScopes(user-only) failed: %v", err)
	}
	if len(userOnly) != 1 || !userOnly[0].UserScoped {
		t.Errorf("user-only scopes = %+v", userOnly)
	}
}

func TestDotsAndSpacesWindowsRule(t *testing.T) {
	orig := isWindows
	t.Cleanup(func() { isWindows = orig })

	cases := []struct {
		name     string
		user     string
		fileName string
	}{
		{"dots filename", "alice", "..."},
		{"nested dots filename", "alice", "a/..."},
		{"blank middle segment", "alice", "a/ /b"},
		{"dots user ID", "...", "note.txt"},
		{"backslash dots user ID", `a\...`, "note.txt"},
	}

	isWindows = false
	for _, tc := range cases {
		if _, err := ResolveNewLocation("app", tc.user, "s1", tc.fileName); !errors.Is(err, fs.ErrInvalid) {
			t.Errorf("Unix ResolveNewLocation %s: err = %v, want fs.ErrInvalid", tc.name, err)
		}
		if _, err := ResolveExistingLocation("app", tc.user, "s1", tc.fileName); err != nil {
			t.Errorf("Unix ResolveExistingLocation %s: err = %v, want nil", tc.name, err)
		}
	}

	isWindows = true
	sessScope := Scope{Path: "apps/app/users/alice/sessions/s1/artifacts", UserScoped: false}
	for _, tc := range cases {
		if _, err := ResolveExistingLocation("app", tc.user, "s1", tc.fileName); !errors.Is(err, fs.ErrInvalid) {
			t.Errorf("Windows ResolveExistingLocation %s: err = %v, want fs.ErrInvalid", tc.name, err)
		}
		if tc.user != "alice" {
			if _, err := ResolveScopes("app", tc.user, "s1"); !errors.Is(err, fs.ErrInvalid) {
				t.Errorf("Windows ResolveScopes %s: err = %v, want fs.ErrInvalid", tc.name, err)
			}
		} else {
			if ValidExistingName(tc.fileName) {
				t.Errorf("Windows ValidExistingName(%q) = true, want false", tc.fileName)
			}
			if sessScope.ValidSubdir(tc.fileName) {
				t.Errorf("Windows ValidSubdir(%q) = true, want false", tc.fileName)
			}
		}
	}
}

func TestParseVersion(t *testing.T) {
	for _, tc := range []struct {
		in     string
		want   int64
		wantOK bool
	}{
		{"0", 0, true},
		{"42", 42, true},
		{"01", 0, false},
		{"+1", 0, false},
		{"-1", 0, false},
		{"", 0, false},
		{"1_0", 0, false},
		{"99999999999999999999", 0, false},
	} {
		got, ok := ParseVersion(tc.in)
		if ok != tc.wantOK || got != tc.want {
			t.Errorf("ParseVersion(%q) = (%d, %v), want (%d, %v)", tc.in, got, ok, tc.want, tc.wantOK)
		}
	}
}
