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

// Package layout validates request identifiers and filenames and maps them
// to the on-disk directory tree shared with adk-python's FileArtifactService.
package layout

import (
	"fmt"
	"io/fs"
	"path"
	"runtime"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

const (
	VersionsDir  = "versions"
	MetadataFile = "metadata.json"
	UserPrefix   = "user:"
)

// Location is where an artifact is stored as slash-separated paths relative to
// the store root.
type Location struct {
	ScopePath string // Session or user artifacts directory.
	Name      string // Artifact path below ScopePath (without "user:" prefix).
}

func (l Location) VersionsPath() string {
	return l.ScopePath + "/" + l.Name + "/" + VersionsDir
}

func (l Location) PayloadName() string {
	return path.Base(l.Name)
}

func (l Location) PayloadPath(version int64) string {
	return l.VersionsPath() + "/" + strconv.FormatInt(version, 10) + "/" + l.PayloadName()
}

// ScopeRelativeSegments returns the directory segments below ScopePath down to
// and including "versions" (e.g. ["reports", "q1.txt", "versions"]).
func (l Location) ScopeRelativeSegments() []string {
	return append(strings.Split(l.Name, "/"), VersionsDir)
}

// ResolveLocation validates inputs and maps an artifact to its on-disk
// location. On Windows, segments consisting only of ASCII spaces and dots are
// rejected because Win32 strips trailing spaces and dots.
func ResolveLocation(app, user, session, fileName string) (Location, error) {
	name, userScoped := strings.CutPrefix(fileName, UserPrefix)
	if err := validateID("AppName", app); err != nil {
		return Location{}, err
	}
	if err := validateID("UserID", user); err != nil {
		return Location{}, err
	}
	// Session may be empty only for "user:" filenames; any non-empty session is
	// still validated.
	if !userScoped || session != "" {
		if err := validateID("SessionID", session); err != nil {
			return Location{}, err
		}
	}
	if err := validateName(name, userScoped); err != nil {
		return Location{}, err
	}
	scopePath := sessionScopePath(app, user, session)
	if userScoped {
		scopePath = userScopePath(app, user)
	}
	return Location{ScopePath: scopePath, Name: name}, nil
}

// Scope describes one session- or user-scoped artifacts directory for List.
type Scope struct {
	Path       string
	UserScoped bool
}

// ValidSubdir reports whether subdirectory rel under this scope can contain
// artifacts addressable by Load/Delete. List uses it to skip unaddressable
// subtrees (such as "versions", backslashes, leading whitespace, or a session
// folder named "user:foo" whose prefix routes lookups to the user scope
// instead).
func (s Scope) ValidSubdir(rel string) bool {
	if validateArtifactPath(rel) != nil || strings.TrimLeftFunc(rel, isSpace) != rel {
		return false
	}
	return s.UserScoped || !strings.HasPrefix(rel, UserPrefix)
}

func (s Scope) FileName(rel string) string {
	if s.UserScoped {
		return UserPrefix + rel
	}
	return rel
}

// ResolveScopes validates List identifiers and returns the scopes to walk:
// session scope (if session is non-empty) followed by user scope.
func ResolveScopes(app, user, session string) ([]Scope, error) {
	if err := validateID("AppName", app); err != nil {
		return nil, err
	}
	if err := validateID("UserID", user); err != nil {
		return nil, err
	}
	var scopes []Scope
	if session != "" {
		if err := validateID("SessionID", session); err != nil {
			return nil, err
		}
		scopes = append(scopes, Scope{Path: sessionScopePath(app, user, session), UserScoped: false})
	}
	scopes = append(scopes, Scope{Path: userScopePath(app, user), UserScoped: true})
	return scopes, nil
}

// ValidName reports whether an on-disk artifact path is addressable.
func ValidName(name string) bool {
	return validateName(name, false) == nil
}

// ParseVersion accepts only canonical non-negative decimal version names so
// "01" or "+1" cannot alias version 1.
func ParseVersion(name string) (int64, bool) {
	version, err := strconv.ParseInt(name, 10, 64)
	if err != nil || version < 0 || strconv.FormatInt(version, 10) != name {
		return 0, false
	}
	return version, true
}

const (
	appsDir      = "apps"
	usersDir     = "users"
	sessionsDir  = "sessions"
	artifactsDir = "artifacts"
)

// Overridden in tests so Windows path rules are exercised on Unix CI.
var isWindows = runtime.GOOS == "windows"

func sessionScopePath(app, user, session string) string {
	return strings.Join([]string{appsDir, app, usersDir, user, sessionsDir, session, artifactsDir}, "/")
}

func userScopePath(app, user string) string {
	return strings.Join([]string{appsDir, app, usersDir, user, artifactsDir}, "/")
}

// validateID checks an app name, user ID, or session ID. Like adk-python,
// identifiers may contain "/" or "\" (backslashes split into segments on
// Windows and stay literal on Unix, so validation checks both readings).
// Single-segment layout keywords (e.g. UserID "sessions") fill exactly one
// fixed level and stay unambiguous; multi-segment IDs cannot contain layout
// keywords (e.g. user "alice/sessions/s1" with a "user:" file would collide
// with session s1 of alice).
func validateID(field, id string) error {
	if id == "" {
		return invalid(field + " must not be empty")
	}
	if strings.TrimFunc(id, isSpace) == "" {
		return invalid(field + " must not be whitespace-only")
	}
	normalized := id
	if strings.ContainsRune(id, '\\') {
		normalized = strings.ReplaceAll(id, `\`, "/")
	}
	if err := validatePath(field, normalized); err != nil {
		return err
	}
	if strings.ContainsRune(normalized, '/') {
		for segment := range strings.SplitSeq(normalized, "/") {
			if isLayoutDir(segment) {
				return invalid(field + " must not contain a reserved layout directory segment")
			}
		}
	}
	return nil
}

// validateName checks a filename (without "user:"). Rejects outer whitespace
// rather than trimming it, and rejects "metadata.json" as the last segment or
// "versions" anywhere. Unlike adk-python (which rejects reserved names only on
// save so pre-2.10 stores stay readable), ADK Go enforces this on every
// operation because it has no pre-existing stores to grandfather in and keeps a
// single validation path across Save, Load, Delete, and List.
func validateName(name string, userScoped bool) error {
	if name == "" && userScoped {
		return invalid(`FileName must not be bare "user:"`)
	}
	if err := validateArtifactPath(name); err != nil {
		return err
	}
	if strings.TrimFunc(name, isSpace) != name {
		return invalid("FileName must not begin or end with whitespace")
	}
	if sameName(path.Base(name), MetadataFile) {
		return invalid(`FileName must not end with reserved "metadata.json"`)
	}
	return nil
}

func validateArtifactPath(name string) error {
	if err := validatePath("FileName", name); err != nil {
		return err
	}
	if strings.ContainsRune(name, '\\') {
		return invalid("FileName must not contain a backslash")
	}
	for segment := range strings.SplitSeq(name, "/") {
		if sameName(segment, VersionsDir) {
			return invalid(`FileName must not contain a reserved "versions" segment`)
		}
		if isWindows && containsWindowsInvalidChar(segment) {
			return invalid("FileName must not contain characters that are invalid on Windows")
		}
	}
	return nil
}

func validatePath(field, s string) error {
	if !utf8.ValidString(s) {
		return invalid(field + " must be valid UTF-8")
	}
	if strings.ContainsRune(s, 0) {
		return invalid(field + " must not contain a null byte")
	}
	if driveQualified(s) {
		return invalid(field + " must not start with a drive prefix")
	}
	for segment := range strings.SplitSeq(s, "/") {
		if segment == "" || segment == "." || segment == ".." {
			return invalid(field + ` must not contain empty, ".", or ".." segments`)
		}
		if isWindows && isDotsOrSpaces(segment) {
			return invalid(field + " must not contain segments made only of spaces and dots")
		}
		if isWindows && strings.HasSuffix(segment, ".") || isWindows && strings.HasSuffix(segment, " ") {
			return invalid(field + " must not contain segments ending in a space or dot")
		}
	}
	return nil
}

// On Windows, Win32 strips trailing ASCII spaces and dots from path
// segments, so "notes." and "notes" alias the same folder (and "alice."
// aliases user "alice"). Reject segments ending in a space or dot rather
// than silently sharing one artifact.
func containsWindowsInvalidChar(segment string) bool {
	for _, r := range segment {
		if r < 0x20 || strings.ContainsRune(`<>"|?*`, r) {
			return true
		}
	}
	return false
}

// Windows strips trailing ASCII spaces and dots, turning segments made only of
// them into the empty name (aliasing the parent directory).
func isDotsOrSpaces(segment string) bool {
	return strings.Trim(segment, " .") == ""
}

// Matches Python's str.isspace (used by adk-python's .strip() checks), which
// includes ASCII information separators.
func isSpace(r rune) bool {
	return unicode.IsSpace(r) || '\x1c' <= r && r <= '\x1f'
}

func isLayoutDir(segment string) bool {
	switch {
	case sameName(segment, appsDir),
		sameName(segment, usersDir),
		sameName(segment, sessionsDir),
		sameName(segment, artifactsDir),
		sameName(segment, VersionsDir):
		return true
	default:
		return false
	}
}

// Matches case-insensitively and ignoring trailing ASCII spaces/dots (Windows).
func sameName(segment, name string) bool {
	return strings.EqualFold(strings.TrimRight(segment, " ."), name)
}

func driveQualified(s string) bool {
	if len(s) < 2 || s[1] != ':' {
		return false
	}
	return 'a' <= s[0] && s[0] <= 'z' || 'A' <= s[0] && s[0] <= 'Z'
}

func invalid(msg string) error {
	return fmt.Errorf("%w: %s", fs.ErrInvalid, msg)
}
