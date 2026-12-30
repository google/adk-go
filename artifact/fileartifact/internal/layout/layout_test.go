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
	"strings"
	"testing"
)

func TestResolvePaths(t *testing.T) {
	orig := isWindows
	t.Cleanup(func() { isWindows = orig })
	isWindows = false
	location, err := ResolveLocation("app", "alice", "s1", "docs/report.txt")
	if err != nil {
		t.Fatalf("ResolveLocation(session) failed: %v", err)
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

	userLocation, err := ResolveLocation("app", "alice", "", "user:prefs/theme.json")
	if err != nil {
		t.Fatalf("ResolveLocation(user:) failed: %v", err)
	}
	if userLocation.ScopePath != "apps/app/users/alice/artifacts" {
		t.Errorf("user ScopePath = %q", userLocation.ScopePath)
	}
	if userLocation.Name != "prefs/theme.json" || userLocation.PayloadName() != "theme.json" {
		t.Errorf("user Name/PayloadName = (%q, %q)", userLocation.Name, userLocation.PayloadName())
	}

	// "user:" files route to user scope even when SessionID is populated.
	if loc, err := ResolveLocation("app", "alice", "s1", "user:x"); err != nil || loc.ScopePath != "apps/app/users/alice/artifacts" || loc.Name != "x" {
		t.Errorf("ResolveLocation(user:x with session) = (%+v, %v), want user scope Name=x", loc, err)
	}

	// Valid edge-case IDs and filenames that must be accepted.
	for _, tc := range []struct {
		name, app, user, session, fileName, wantScope, wantName string
	}{
		{"metadata.json parent dir", "app", "alice", "s1", "metadata.json/report.txt", "apps/app/users/alice/sessions/s1/artifacts", "metadata.json/report.txt"},
		{"resembles reserved names", "app", "alice", "s1", "myversions/metadata.json.bak", "apps/app/users/alice/sessions/s1/artifacts", "myversions/metadata.json.bak"},
		{"single-segment layout keywords as IDs", "apps", "sessions", "user", "versions.txt", "apps/apps/users/sessions/sessions/user/artifacts", "versions.txt"},
		{"inner separators in IDs", "org/app", "group/alice", `back\slash`, "a.txt", `apps/org/app/users/group/alice/sessions/back\slash/artifacts`, "a.txt"},
		{"trailing space on intermediate dir", "app", "alice", "s1", "dir /a.txt", "apps/app/users/alice/sessions/s1/artifacts", "dir /a.txt"},
		{"double user prefix", "app", "alice", "s1", "user:user:nested.txt", "apps/app/users/alice/artifacts", "user:nested.txt"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			loc, err := ResolveLocation(tc.app, tc.user, tc.session, tc.fileName)
			if err != nil {
				t.Fatalf("ResolveLocation() failed: %v", err)
			}
			if loc.ScopePath != tc.wantScope || loc.Name != tc.wantName {
				t.Errorf("ResolveLocation() = (%q, %q), want (%q, %q)", loc.ScopePath, loc.Name, tc.wantScope, tc.wantName)
			}
		})
	}
}

func TestInvalidIdentifiers(t *testing.T) {
	const secret = "secret-caller-token"
	invalidIDs := map[string]string{
		"empty":                      "",
		"spaces only":                "   ",
		"white space only":           "\t\n",
		"information separator only": "\x1c\x1d\x1e\x1f",
		"no-break space only":        "\u00a0",
		"parent":                     "..",
		"current":                    ".",
		"traversal":                  secret + "/../b",
		"backslash traversal":        secret + `\..\b`,
		"backslash current":          secret + `\.\b`,
		"mixed traversal":            `./..\`,
		"rooted":                     "/" + secret,
		"rooted with backslash":      `\` + secret,
		"trailing separator":         secret + "/",
		"empty segment":              secret + "//b",
		"drive":                      "C:" + secret,
		"drive path":                 `c:\` + secret,
		"null byte":                  secret + "\x00b",
		"invalid UTF-8":              secret + "\xffb",
		"apps directory":             secret + "/apps",
		"layout directory first":     "apps/" + secret,
		"users directory":            secret + `\users`,
		"sessions directory":         secret + "/sessions/s1",
		"artifacts directory":        secret + "/Artifacts",
		"versions directory":         secret + "/versions.",
	}
	for name, id := range invalidIDs {
		for _, field := range []string{"AppName", "UserID", "SessionID"} {
			t.Run(field+" "+name, func(t *testing.T) {
				app, user, session := "app", "alice", "s1"
				switch field {
				case "AppName":
					app = id
				case "UserID":
					user = id
				case "SessionID":
					session = id
				}
				if _, err := ResolveLocation(app, user, session, "file.txt"); !errors.Is(err, fs.ErrInvalid) {
					t.Errorf("ResolveLocation(session file): err = %v, want fs.ErrInvalid", err)
				} else if strings.Contains(err.Error(), secret) {
					t.Errorf("ResolveLocation(session file): error leaked caller ID: %v", err)
				}

				_, userErr := ResolveLocation(app, user, session, "user:file.txt")
				_, scopesErr := ResolveScopes(app, user, session)
				if field == "SessionID" && id == "" {
					if userErr != nil {
						t.Errorf("ResolveLocation(user: with empty SessionID) failed: %v", userErr)
					}
					if scopesErr != nil {
						t.Errorf("ResolveScopes(empty SessionID) failed: %v", scopesErr)
					}
					return
				}
				if !errors.Is(userErr, fs.ErrInvalid) {
					t.Errorf("ResolveLocation(user:): err = %v, want fs.ErrInvalid", userErr)
				} else if strings.Contains(userErr.Error(), secret) {
					t.Errorf("ResolveLocation(user:): error leaked caller ID: %v", userErr)
				}
				if !errors.Is(scopesErr, fs.ErrInvalid) {
					t.Errorf("ResolveScopes(): err = %v, want fs.ErrInvalid", scopesErr)
				} else if strings.Contains(scopesErr.Error(), secret) {
					t.Errorf("ResolveScopes(): error leaked caller ID: %v", scopesErr)
				}
			})
		}
	}
}

func TestInvalidFileNames(t *testing.T) {
	const secret = "secret-file-token"
	for name, fileName := range map[string]string{
		"empty":                     "",
		"prefix only":               "user:",
		"spaces only":               "   ",
		"current":                   ".",
		"parent":                    "..",
		"traversal":                 secret + "/../alias.txt",
		"deep traversal":            "../../../../bob/artifacts/notes.txt",
		"user-scoped traversal":     "user:../" + secret,
		"rooted":                    "/" + secret,
		"trailing separator":        secret + "/",
		"empty segment":             secret + "//b",
		"backslash":                 secret + `\file.txt`,
		"drive":                     "C:" + secret,
		"user-scoped drive":         "user:c:" + secret,
		"null byte":                 secret + "\x00b",
		"invalid UTF-8":             secret + "\xffb",
		"leading space":             " " + secret,
		"trailing space":            secret + "/notes.txt ",
		"trailing newline":          secret + "\n",
		"leading no-break space":    "\u00a0" + secret,
		"information separator":     secret + "\x1f",
		"user-scoped leading space": "user: " + secret,
		"metadata":                  "metadata.json",
		"metadata in another case":  "MetaData.Json",
		"metadata with a dot":       "metadata.json.",
		"nested metadata":           secret + "/metadata.json",
		"user-scoped metadata":      "user:metadata.json",
		"versions":                  "versions",
		"user-scoped versions":      "user:versions",
		"versions segment":          secret + "/versions/v2.md",
		"versions in another case":  secret + "/VeRsIoNs/v2.md",
		"versions with a dot":       secret + "/versions./v2.md",
		"versions with a space":     secret + "/versions /v2.md",
		"versions as last segment":  secret + "/report.txt/versions",
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := ResolveLocation("app", "alice", "s1", fileName); !errors.Is(err, fs.ErrInvalid) {
				t.Errorf("ResolveLocation(%q): err = %v, want fs.ErrInvalid", name, err)
			} else if strings.Contains(err.Error(), secret) {
				t.Errorf("ResolveLocation(%q): error leaked caller filename: %v", name, err)
			}
		})
	}
}

func TestResolveScopesAndScopeRules(t *testing.T) {
	orig := isWindows
	t.Cleanup(func() { isWindows = orig })
	isWindows = false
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

	// ValidSubdir accepting and rejecting cases.
	for _, wantTrue := range []string{"docs", "docs/sub", "metadata.json", "dir "} {
		if !sess.ValidSubdir(wantTrue) {
			t.Errorf("session ValidSubdir(%q) = false, want true", wantTrue)
		}
		if !user.ValidSubdir(wantTrue) {
			t.Errorf("user ValidSubdir(%q) = false, want true", wantTrue)
		}
	}
	for _, wantFalse := range []string{"versions", "docs/versions", `a\b`, " dir", "\tdir"} {
		if sess.ValidSubdir(wantFalse) {
			t.Errorf("session ValidSubdir(%q) = true, want false", wantFalse)
		}
		if user.ValidSubdir(wantFalse) {
			t.Errorf("user ValidSubdir(%q) = true, want false", wantFalse)
		}
	}
	// Session scope skips directories starting with "user:"; user scope allows them.
	if sess.ValidSubdir("user:shadow") {
		t.Error("session ValidSubdir(user:shadow) = true, want false")
	}
	if !user.ValidSubdir("user:nested") {
		t.Error("user ValidSubdir(user:nested) = false, want true")
	}

	// ValidName accepting and rejecting cases.
	for _, wantTrue := range []string{"a.txt", "docs/a.txt", "metadata.json/report.txt", "dir /a.txt"} {
		if !ValidName(wantTrue) {
			t.Errorf("ValidName(%q) = false, want true", wantTrue)
		}
	}
	for _, wantFalse := range []string{"", "metadata.json", "docs/metadata.json", "versions", " a.txt", "a.txt ", `a\b`} {
		if ValidName(wantFalse) {
			t.Errorf("ValidName(%q) = true, want false", wantFalse)
		}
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

	rejectedOnWindows := []struct {
		name     string
		user     string
		fileName string
	}{
		{"dots filename", "alice", "..."},
		{"nested dots filename", "alice", "a/..."},
		{"blank middle segment", "alice", "a/ /b"},
		{"dots user ID", "...", "note.txt"},
		{"dots and spaces user ID", ". .", "note.txt"},
		{"blank leading segment user ID", "  /a", "note.txt"},
		{"backslash dots user ID", `a\...`, "note.txt"},
		{"backslash spaces user ID", `a\   `, "note.txt"},
		{"trailing dot filename", "alice", "notes."},
		{"trailing dot nested filename", "alice", "docs/notes."},
		{"trailing dot user ID", "alice.", "notes"},
		{"trailing space segment filename", "alice", "dir /a.txt"},
		{"trailing space user ID", "alice ", "notes"},
		{"invalid char filename", "alice", "a?b.txt"},
		{"control char filename", "alice", "a\x1fb.txt"},
		{"invalid char user ID", "a?b", "note.txt"},
		{"star char user ID", "a*b", "note.txt"},
		{"control char user ID", "a\x1fb", "note.txt"},
	}

	isWindows = false
	for _, tc := range rejectedOnWindows {
		if _, err := ResolveLocation("app", tc.user, "s1", tc.fileName); err != nil {
			t.Errorf("Unix ResolveLocation %s: err = %v, want nil", tc.name, err)
		}
	}

	isWindows = true
	sessScope := Scope{Path: "apps/app/users/alice/sessions/s1/artifacts", UserScoped: false}
	for _, tc := range rejectedOnWindows {
		if _, err := ResolveLocation("app", tc.user, "s1", tc.fileName); !errors.Is(err, fs.ErrInvalid) {
			t.Errorf("Windows ResolveLocation %s: err = %v, want fs.ErrInvalid", tc.name, err)
		}
		if tc.user != "alice" {
			if _, err := ResolveScopes("app", tc.user, "s1"); !errors.Is(err, fs.ErrInvalid) {
				t.Errorf("Windows ResolveScopes %s: err = %v, want fs.ErrInvalid", tc.name, err)
			}
		} else {
			if ValidName(tc.fileName) {
				t.Errorf("Windows ValidName(%q) = true, want false", tc.fileName)
			}
			if sessScope.ValidSubdir(tc.fileName) {
				t.Errorf("Windows ValidSubdir(%q) = true, want false", tc.fileName)
			}
		}
	}

	// Normal paths and non-ASCII whitespace segments stay accepted on Windows
	// because Win32 strips only ASCII spaces and dots.
	for _, tc := range []struct {
		name, user, fileName string
	}{
		{"normal nested file", "alice", "docs/report.txt"},
		{"dots beside text", "..alice", "a..b"},
		{"ideographic space segment", "a/\u3000", "a/\u3000/b"},
	} {
		if _, err := ResolveLocation("app", tc.user, "s1", tc.fileName); err != nil {
			t.Errorf("Windows ResolveLocation(%s): err = %v, want nil", tc.name, err)
		}
	}
	if !ValidName("docs/report.txt") {
		t.Error(`Windows ValidName("docs/report.txt") = false, want true`)
	}
	if !sessScope.ValidSubdir("docs") {
		t.Error(`Windows ValidSubdir("docs") = false, want true`)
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
