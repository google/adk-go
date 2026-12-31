// Copyright 2025 Google LLC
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

// Package gcsartifact provides a Google Cloud Storage (GCS) [artifact.Service].
//
// This package allows storing and retrieving artifacts in a GCS bucket.
// Artifacts are organized by application name, user ID, session ID, and filename,
// with support for versioning.
//
// # Object names
//
// [New] stores each version as one object whose name joins the app name, user
// ID, session ID (or "user" for a filename starting with "user:"), filename
// and version with "/", after escaping each field: "~" becomes "~0", then "/"
// becomes "~1". Releases before escaping joined the fields without escaping
// them, so a "/" in a field could make two artifacts share an object. The two
// layouts give the same name to every field that holds neither "/" nor "~".
// Escaping adds one byte for each "~" or "/", so object names already near
// Cloud Storage's 1024-byte limit can exceed it and start failing.
//
// The package provides three constructors:
//
//   - [New] (strict) reads and writes only escaped five-segment names. Use it
//     for new, unaffected and migrated buckets.
//   - [NewService] (deprecated, stage 2) writes escaped five-segment names and
//     also reads, lists and deletes legacy names, except that its tilde guard
//     skips the legacy fallback when a field in the object name holds "~0" or
//     "~1" and none holds "/", and it skips the legacy fallback when a field,
//     split on "/", contains a "." or ".." path segment. Upgrading existing
//     callers of [NewService] activates this mode automatically.
//   - [NewWithLegacyReadWrite] (deprecated, stage 1) reads, lists and deletes
//     both escaped and legacy names without the tilde guard, and writes legacy
//     names. Like [NewService], it skips the legacy fallback when a field in
//     the object name, split on "/", contains a "." or ".." path segment, and
//     Save rejects writes with such a segment.
//
// Legacy objects whose fields contain a "." or ".." path segment alongside "/"
// (such as "../x") are therefore not readable through the legacy fallback in
// either dual-read mode and must be found by a bucket scan and moved to
// escaped names (such as "..~1x") in stage 1 below. Pre-fix releases also
// accepted fields that are exactly "." or ".." and bare "user:" filenames;
// those objects can have five segments and no "~", are rejected by all three
// constructors in the new code, and must be found by a bucket scan
// and renamed to valid values when copied.
//
// # Migrating from NewService
//
// MIGRATION.md in this package's directory walks through the same steps as a
// guide for operators.
//
// A bucket is unaffected when no app name, user ID, session ID or filename
// stored in it holds "/" or "~", is exactly "." or "..", or is a bare "user:"
// filename. Upgrading keeps [NewService] working with no data migration and
// uses the same object names and the same number of calls on plain fields.
// Confirm the bucket is unaffected with a one-time scan for objects with more
// than five "/"-separated segments, with "~" in any segment, with "." or ".."
// in any of the first four segments, or with "user:" as the fourth segment,
// then replace [NewService] with [New]. Existing objects keep their names and
// no data moves.
//
// Any other bucket, such as one whose app names are Agent Engine resource names
// or whose user IDs hold "/", migrates online. Upgrading directly to
// [NewService] starts writing escaped names immediately, so check the gate
// below before deploying:
//
//   - Cross-ADK and rolling-deploy gate: if the bucket is shared with another
//     ADK (Python, Java, Kotlin, TypeScript) or service whose readers do not
//     yet understand escaped names, if a multi-instance rolling deploy takes
//     long enough that pre-upgrade instances still serve traffic, or if the
//     bucket may hold pre-existing five-segment objects whose fields literally
//     contain "~0" or "~1" or objects whose fields contain a "." or ".." path
//     segment alongside "/" (such as "../x"), deploy with
//     [NewWithLegacyReadWrite] in the upgrade build instead of [NewService]
//     (or migrate offline). Keep [NewWithLegacyReadWrite] running until every
//     reader sharing the bucket understands escaped names.
//
// Online migration steps:
//
//  1. Stage 1 (required whenever the gate above applies; optional for a fast
//     single-instance deploy with no other-ADK readers, no pre-existing literal
//     "~0" or "~1" objects and no objects with a "." or ".." path segment
//     alongside "/"): deploy [NewWithLegacyReadWrite] on every instance and
//     wait until every reader sharing the bucket understands escaped names and
//     no pre-upgrade instance is serving. Pause writes and deletes for IDs
//     whose fields literally contain "~0" or "~1" (or migrate offline). Then,
//     in one pass that follows "Moving legacy objects" below, move every
//     five-segment object whose fields literally contain "~0" or "~1" (for
//     example "sales~1john" to "sales~01john", and "~0" to "~00") and every
//     object whose fields contain a "." or ".." path segment alongside "/"
//     (such as "../x" to "..~1x") to its escaped name. While no writer writes
//     escaped names yet, every match is a legacy object, and stage 1 instances
//     read the moved copies immediately. Stage 1 already rejects writes with
//     dot segments. Keep the pause until step 2 runs on every instance: a stage
//     1 write after the listing leaves a legacy object that [NewService] hides,
//     and moving any of these objects after stage 2 has written for the same ID
//     is unsafe, because [NewService] does not see them, so its new versions
//     restart at 0 and a later copy serves an old version as the latest. Legacy
//     objects whose field is exactly "." or ".." or whose filename is bare
//     "user:" are rejected in every mode; step 3 renames them.
//  2. Stage 2: deploy [NewService] on every instance (services that skipped
//     step 1 land here automatically on upgrade). New versions are written
//     exclusively under escaped five-segment names while legacy objects with
//     "/" or plain "~" stay readable, except those whose field is exactly "."
//     or ".." or whose filename is bare "user:" (rejected by the new code),
//     which step 3 renames. A deployment that reached stage 2 without step 1
//     and holds objects with a "." or ".." path segment alongside "/" must not
//     copy them into the artifact's names, because once [NewService] writes for
//     such an ID its new versions restart at 0: archive them all in another
//     bucket and leave them out of step 3. Those objects were not readable
//     correctly before the upgrade either. During a rolling handoff from
//     [NewWithLegacyReadWrite] to [NewService], simultaneous saves of the same
//     artifact from one instance in each stage can claim the same version, one
//     under each name; reads prefer the escaped copy.
//  3. Final copy before [New]: once step 2 runs on every instance, scan for
//     every remaining legacy object, meaning objects with six or more
//     "/"-separated segments (a "/" in a field), objects with a "~" not
//     followed by "0" or "1" (such as "report~draft.pdf"), and five-segment
//     objects with "." or ".." in any of the first four segments or "user:" as
//     the fourth segment (which pre-fix code accepted and can have five
//     segments and no "~"). Excluding those ".", ".." and bare "user:" objects,
//     five-segment objects in which every "~" is followed by "0" or "1" at this
//     point are stage 2 escaped writes (or unaffected plain objects) and must
//     be left alone. Recover the four fields: when IDs hold no "/", take the
//     first three segments as the app name, user ID and session ID, the last as
//     the version, and join the segments between them with "/" as the filename
//     (older releases and other ADKs accepted "/" in filenames); when IDs may
//     hold "/", split off known ID shapes first, such as
//     "projects/<project>/locations/<location>/reasoningEngines/<id>", or use
//     your own session and user records. Copy each legacy object to its escaped
//     five-segment name following "Moving legacy objects" below, which also
//     renames fields that are exactly "." or ".." and bare "user:" filenames,
//     and keep the original until step 5. When the does-not-exist precondition
//     fails here, a version was already written under the escaped name (the
//     rolling handoff in step 2): keep it, since reads already return it, and
//     archive the legacy object. Go rejects "/" in filenames, so legacy "/"
//     filenames (including from other ADKs) need renaming to be readable in Go.
//  4. Verify and switch to [New]: scan again to confirm every legacy object
//     has an escaped copy, then switch to [New]. Legacy names are no longer
//     read or deleted.
//  5. Clean up: delete the old legacy objects once they are no longer needed
//     for rollback. Confirm no leftover five-segment legacy objects with a
//     literal "~0" or "~1" remain, because [New] reads them as escaped names;
//     leftover six-or-more-segment objects are already unreachable from [New].
//
// # Moving legacy objects
//
// The stage 1 move and the final copy in step 3 follow the same procedure, so
// that no object is overwritten, lost or escaped twice:
//
//   - List the objects to move once and save the list, recording each
//     object's name, its target name and its generation. Do not list the
//     bucket again for the same pass: moved copies have escaped names that
//     match the scan patterns again.
//   - Build each target by first renaming every field that is exactly "." or
//     "..", and a bare "user:" filename, to a value no live ID uses in that
//     field, whatever the other fields hold, and recording the mapping for the
//     application; then escape every field. Leave out an object whose target
//     equals its own name.
//   - Run one mover at a time. Process the list in descending order of object
//     name length, so that an object whose name is another entry's target
//     moves before anything lands on it (user "a~00-" moves to "a~000-" before
//     user "a~0-" moves to "a~00-").
//   - Copy server-side with a does-not-exist precondition
//     (ifGenerationMatch=0), keeping the content type and custom metadata,
//     and record the copy's generation. In the stage 1 move, then delete the
//     original pinned to its recorded generation. The step 3 copy keeps the
//     originals until step 5, because instances still read them.
//   - Record each finished entry. A rerun reads the saved list and skips
//     finished entries. If the target exists with the recorded copy
//     generation, the copy already happened: continue with the delete. If the
//     original is gone after a recorded copy, the entry is finished. Any other
//     failed precondition or pinned delete stops the run for that entry to be
//     resolved by hand, keeping both objects. Never delete an original because
//     its target looks the same.
//
// # What stays exposed during migration
//
//   - Legacy objects whose fields hold "/" remain exposed to name ambiguity:
//     another app, user or session whose fields joined with "/" give the same
//     legacy name can read, overwrite or delete them, until they are copied to
//     escaped names and every instance switches to [New].
//   - Legacy objects whose fields contain a "." or ".." path segment alongside
//     "/" (such as "../x") are not readable through the legacy fallback in
//     either dual-read mode (so Cloud Storage's XML read path normalization
//     cannot redirect a read into another owner's object); they stay
//     unavailable until moved to escaped names (such as "..~1x") in stage 1.
//     Legacy objects whose field is exactly "." or ".." or whose filename is
//     bare "user:" are rejected by the new code in every mode and stay
//     unavailable until found by a bucket scan
//     and renamed when copied.
//   - Pre-existing five-segment legacy objects whose fields literally hold
//     "~0" or "~1" (such as user ID "sales~1john") match the escaped name of
//     another value ("sales/john"). That owner can read them, save new
//     versions on top of them and delete them, in every mode including [New],
//     until they are moved and deleted. In a bucket that runs only
//     [NewWithLegacyReadWrite], a save by "sales~1john" after one by
//     "sales/john" becomes what "sales/john" loads.
//   - [NewWithLegacyReadWrite] omits the tilde guard so it can keep reading
//     the legacy names it writes, so a chosen "~0" or "~1" ID can read, add
//     versions to, and delete another owner's escaped artifacts in the bucket
//     (migrated copies, [NewService] or [New] instances, or other ADKs). After
//     the stage 1 move, user "a~00-" reads the legacy name "a~00-", which now
//     holds the moved copy of user "a~0-", and a delete by "a~00-" would
//     remove it, until step 2 runs on every instance; the stage 1 pause covers
//     deletes for this reason. Use it only as a short transition.
package gcsartifact

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"math"
	"math/rand/v2"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"cloud.google.com/go/storage"
	"google.golang.org/api/googleapi"
	"google.golang.org/api/iterator"
	"google.golang.org/api/option"
	"google.golang.org/genai"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"google.golang.org/adk/v2/artifact"
)

// gcsService is a google cloud storage implementation of the Service.
type gcsService struct {
	bucketName    string
	storageClient gcsClient
	bucket        gcsBucket
	// sleep waits for d or until ctx is done; a field so tests can stub out the
	// Save retry backoff. Never nil: every construction site sets it.
	sleep func(ctx context.Context, d time.Duration) error
	// layout selects the object names the service reads and writes.
	layout layout
}

// layout selects which object names a service reads and writes.
type layout int

const (
	// layoutEscaped reads and writes escaped names only ([New]).
	layoutEscaped layout = iota
	// layoutLegacyRead also reads legacy names (subject to the tilde guard)
	// and writes escaped names ([NewService]).
	layoutLegacyRead
	// layoutLegacyReadWrite also reads legacy names (without the tilde guard)
	// and writes legacy names ([NewWithLegacyReadWrite]).
	layoutLegacyReadWrite
)

// New creates a Google Cloud Storage service for the specified bucket.
//
// Each version of an artifact is stored as one object named
//
//	<app name>/<user ID>/<session ID>/<filename>/<version>
//
// or, for a filename starting with "user:",
//
//	<app name>/<user ID>/user/<filename>/<version>
//
// where every field is escaped by replacing "~" with "~0" and then "/" with
// "~1", so that each object name has exactly five "/"-separated segments and
// names no other artifact. A field holding neither "~" nor "/" is stored as
// it is. Escaping adds one byte for each "~" or "/", so object names already
// near Cloud Storage's 1024-byte limit can exceed it and start failing. The
// service rejects, before calling Cloud Storage, a request whose app name,
// user ID, session ID or filename is empty, is exactly "." or "..", or is not
// valid UTF-8, and a filename that is "user:" alone. Filenames still cannot
// contain "/" or "\", as for every [artifact.Service].
func New(ctx context.Context, bucketName string, opts ...option.ClientOption) (artifact.Service, error) {
	return newService(ctx, bucketName, layoutEscaped, opts)
}

// NewService creates a Google Cloud Storage service for the specified bucket
// that writes the escaped names [New] writes, and also reads, lists and
// deletes objects stored under the legacy names, which joined the fields with
// "/" without escaping them. It keeps existing buckets working during
// migration when an app name, user ID, session ID or filename contains "/" or
// "~".
//
// To prevent an ID holding "~0" or "~1" (such as "sales~1john") from reaching
// another owner's escaped writes (such as "sales/john") through the legacy
// fallback, NewService skips the legacy prefix whenever a field that is part
// of the object name (app name, user ID, filename, and session ID only for
// session-scoped files) contains "~0" or "~1" and none of those fields
// contains "/". List drops five-segment legacy objects whose filename contains
// "~0" or "~1", except that when the escaped and legacy prefixes of a scope are
// the same (plain app, user and session IDs), a filename that decodes to a
// valid filename is shown decoded instead (showing "a~0b" as "a~b"). Either
// way List and Load agree.
// NewService also disables the legacy fallback whenever a field in the object
// name, split on "/", contains a "." or ".." path segment, since Cloud
// Storage's XML read API collapses dot segments in unescaped paths.
//
// Save picks the next version from the versions under the checked names and
// writes the escaped name. Load and GetArtifactVersion read the escaped name
// first and fall back to the legacy one when allowed; the latest version is
// the highest under either, the escaped object winning a tie, and the
// canonical URI names the object actually read. Versions and List return the
// union of both, except that List leaves out filenames no request accepts,
// such as ones holding "/", and legacy filenames filtered by the tilde guard.
// Delete removes the versions under the checked names. When a request's fields
// hold neither "/" nor "~", both names are the same and the service uses the
// same object names and the same number of calls as [New].
//
// Deprecated: objects stored under legacy names holding "/" remain exposed to
// name ambiguity — another app, user or session whose fields joined with "/"
// give the same legacy name can read, overwrite or delete them — until they are
// copied to their escaped names and the service is switched to [New]. A
// pre-existing five-segment legacy object whose fields literally contain "~0"
// or "~1" is also the escaped name of another value: that owner can read it,
// save new versions on top of it and delete it until it is moved, while
// NewService's tilde guard hides it from its legacy name. While instances using
// [NewWithLegacyReadWrite] and instances using this function save the same
// artifact at the same time, both can claim the same version, one under each
// name; reads then return the escaped one. Migrate the bucket and use [New].
// See the package documentation.
func NewService(ctx context.Context, bucketName string, opts ...option.ClientOption) (artifact.Service, error) {
	return newService(ctx, bucketName, layoutLegacyRead, opts)
}

// NewWithLegacyReadWrite creates a Google Cloud Storage service for the
// specified bucket that reads like [NewService], except it keeps the legacy
// fallback even when fields contain "~0" or "~1", and writes new versions
// under the legacy names. It lets a deployment roll out while older instances
// or other ADKs sharing the bucket cannot yet read escaped names, and lets
// operators move pre-existing literal "~0" or "~1" objects before switching to
// [NewService]. Like [NewService], it disables the legacy fallback whenever a
// field in the object name, split on "/", contains a "." or ".." path segment,
// and Save rejects any request whose legacy name would contain such a segment.
// Under plain IDs (holding neither "/" nor "~"), List shows a legacy filename
// in which every "~" is "~0" in its decoded form (for example showing "a~0b"
// as "a~b"), while Load reads that object under either name. A legacy filename
// that does not decode to a valid filename (such as "a~1b", which would
// decode to "a/b", or "a~0b~draft") is shown as stored, and Load finds it only
// under that name.
//
// Deprecated: every version it writes, and every object already stored under
// the legacy names, remains exposed to name ambiguity: another app, user or
// session whose fields joined with "/" give the same legacy name can read,
// overwrite or delete it, until it is copied to its escaped name and the
// service is switched to [New]. Because it omits [NewService]'s tilde guard, a
// chosen "~0" or "~1" ID can read, add versions to, and delete another owner's
// escaped artifacts in the bucket (migrated copies, [NewService] or [New]
// instances, or other ADKs). While instances using [NewService] and instances
// using this function save the same artifact at the same time, both can claim
// the same version, one under each name; reads then return the escaped one. Use
// it only as a short transition, migrate the bucket and switch to [New]. See
// the package documentation.
func NewWithLegacyReadWrite(ctx context.Context, bucketName string, opts ...option.ClientOption) (artifact.Service, error) {
	return newService(ctx, bucketName, layoutLegacyReadWrite, opts)
}

func newService(ctx context.Context, bucketName string, l layout, opts []option.ClientOption) (artifact.Service, error) {
	storageClient, err := storage.NewClient(ctx, opts...)
	if err != nil {
		return nil, fmt.Errorf("failed to create gcs service: %w", err)
	}
	// Wrap the real client
	clientWrapper := &gcsClientWrapper{client: storageClient}
	s := &gcsService{
		bucketName:    bucketName,
		storageClient: clientWrapper,
		bucket:        clientWrapper.bucket(bucketName),
		sleep:         sleepContext,
		layout:        l,
	}
	return s, nil
}

// fileHasUserNamespace checks if a filename indicates a user-namespaced blob.
func fileHasUserNamespace(filename string) bool {
	return strings.HasPrefix(filename, "user:")
}

// escapeSegment escapes s for use as one object-name segment: "~" becomes
// "~0", then "/" becomes "~1" (RFC 6901), so the result holds no "/".
func escapeSegment(s string) string {
	return strings.ReplaceAll(strings.ReplaceAll(s, "~", "~0"), "/", "~1")
}

// unescapeSegment reverses [escapeSegment] in a single left-to-right pass. It
// reports false for a "~" that is not followed by "0" or "1", including a
// trailing "~".
func unescapeSegment(s string) (string, bool) {
	if !strings.Contains(s, "~") {
		return s, true
	}
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); i++ {
		if s[i] != '~' {
			b.WriteByte(s[i])
			continue
		}
		if i+1 == len(s) {
			return "", false
		}
		switch s[i+1] {
		case '0':
			b.WriteByte('~')
		case '1':
			b.WriteByte('/')
		default:
			return "", false
		}
		i++
	}
	return b.String(), true
}

// parseVersion parses a version segment in canonical form: ASCII digits with
// no sign and no leading zero, except "0" itself.
func parseVersion(s string) (int64, bool) {
	if s == "" || (len(s) > 1 && s[0] == '0') {
		return 0, false
	}
	for i := range len(s) {
		if s[i] < '0' || s[i] > '9' {
			return 0, false
		}
	}
	v, err := strconv.ParseInt(s, 10, 64)
	if err != nil {
		return 0, false
	}
	return v, true
}

// validateNames rejects the field values that cannot be stored under an
// unambiguous object name. fields alternates field names and values. Errors
// name the field, never its value. Empty fields are rejected earlier, by the
// request's Validate method.
func validateNames(fields ...string) error {
	for i := 0; i+1 < len(fields); i += 2 {
		name, value := fields[i], fields[i+1]
		switch {
		case value == "." || value == "..":
			return fmt.Errorf(`invalid name: %s cannot be "." or ".."`, name)
		case !utf8.ValidString(value):
			return fmt.Errorf("invalid name: %s is not valid UTF-8", name)
		case name == "FileName" && value == "user:":
			return fmt.Errorf("invalid name: %s has an empty name after the user: prefix", name)
		}
	}
	return nil
}

// validateArtifactNames runs [validateNames] on the four fields that name an
// artifact.
func validateArtifactNames(appName, userID, sessionID, fileName string) error {
	return validateNames("AppName", appName, "UserID", userID, "SessionID", sessionID, "FileName", fileName)
}

// keepSegment returns s unchanged. Legacy object names joined the fields
// without escaping them.
func keepSegment(s string) string {
	return s
}

// buildBlobName constructs the escaped blob name in GCS.
func buildBlobName(appName, userID, sessionID, fileName string, version int64) string {
	return buildBlobNamePrefix(escapeSegment, appName, userID, sessionID, fileName) + strconv.FormatInt(version, 10)
}

// buildBlobNamePrefix returns the prefix shared by every version of an
// artifact, ending in "/", with each field passed through esc.
func buildBlobNamePrefix(esc func(string) string, appName, userID, sessionID, fileName string) string {
	if fileHasUserNamespace(fileName) {
		sessionID = "user"
	} else {
		sessionID = esc(sessionID)
	}
	return esc(appName) + "/" + esc(userID) + "/" + sessionID + "/" + esc(fileName) + "/"
}

// buildSessionPrefix returns the prefix of a session's files.
func buildSessionPrefix(esc func(string) string, appName, userID, sessionID string) string {
	return esc(appName) + "/" + esc(userID) + "/" + esc(sessionID) + "/"
}

// buildUserPrefix returns the prefix of a user's user-scoped files. A session
// whose ID is "user" shares it.
func buildUserPrefix(esc func(string) string, appName, userID string) string {
	return esc(appName) + "/" + esc(userID) + "/user/"
}

// containsEscape reports whether s contains "~0" or "~1", the escape sequences
// [escapeSegment] produces.
func containsEscape(s string) bool {
	return strings.Contains(s, "~0") || strings.Contains(s, "~1")
}

// hasDotSegment reports whether s, split on "/", has a segment equal to "." or
// "..". A legacy object name keeps "/" literally, and Cloud Storage's XML read
// API collapses dot segments in the path, so a legacy name holding one could
// read another owner's object.
func hasDotSegment(s string) bool {
	for seg := range strings.SplitSeq(s, "/") {
		if seg == "." || seg == ".." {
			return true
		}
	}
	return false
}

// anyDotSegment reports whether any field contains a "." or ".." segment when
// split on "/".
func anyDotSegment(fields ...string) bool {
	return slices.ContainsFunc(fields, hasDotSegment)
}

// validateLegacySaveNames rejects fields whose unescaped legacy name would
// contain a "." or ".." path segment. Errors name the field, never its value.
func validateLegacySaveNames(appName, userID, sessionID, fileName string) error {
	fields := []string{"AppName", appName, "UserID", userID, "FileName", fileName}
	if !fileHasUserNamespace(fileName) {
		fields = []string{"AppName", appName, "UserID", userID, "SessionID", sessionID, "FileName", fileName}
	}
	for i := 0; i+1 < len(fields); i += 2 {
		if hasDotSegment(fields[i+1]) {
			return fmt.Errorf(`invalid name: %s cannot contain a "." or ".." path segment in legacy layout`, fields[i])
		}
	}
	return nil
}

// skipLegacyFallback reports whether stage 2 ([NewService]) skips the legacy
// fallback for an object name built from fields under the tilde guard. It
// returns true when at least one field contains "~0" or "~1" and none contains
// "/": such a legacy name has five segments and could equal another owner's
// escaped name (for example user "sales~1john" vs "sales/john"). When any
// field contains "/", the legacy name has six or more segments and can never
// equal a five-segment escaped name.
func skipLegacyFallback(fields ...string) bool {
	hasEscape := false
	for _, f := range fields {
		if strings.Contains(f, "/") {
			return false
		}
		if containsEscape(f) {
			hasEscape = true
		}
	}
	return hasEscape
}

// skipLegacy reports whether the service skips the legacy prefix for an object
// or scope whose name is built from fields. Escaped-only mode always skips it;
// both dual-read modes skip it when any field contains a "." or ".." path
// segment; stage 2 also skips it under the tilde guard.
func (s *gcsService) skipLegacy(fields ...string) bool {
	if s.layout == layoutEscaped {
		return true
	}
	if anyDotSegment(fields...) {
		return true
	}
	return s.layout == layoutLegacyRead && skipLegacyFallback(fields...)
}

// skipLegacyForArtifact applies [gcsService.skipLegacy] to the fields that
// form an artifact's object name. A "user:" file uses the literal "user"
// segment in place of sessionID, so sessionID is excluded.
func (s *gcsService) skipLegacyForArtifact(appName, userID, sessionID, fileName string) bool {
	if fileHasUserNamespace(fileName) {
		return s.skipLegacy(appName, userID, fileName)
	}
	return s.skipLegacy(appName, userID, sessionID, fileName)
}

// artifactPrefixes returns the prefixes the versions of an artifact are read
// from: the escaped prefix, then the legacy prefix when the service reads
// legacy names, it differs, and the dot-segment and tilde guards allow it.
func (s *gcsService) artifactPrefixes(appName, userID, sessionID, fileName string) []string {
	prefixes := []string{buildBlobNamePrefix(escapeSegment, appName, userID, sessionID, fileName)}
	if s.skipLegacyForArtifact(appName, userID, sessionID, fileName) {
		return prefixes
	}
	if legacy := buildBlobNamePrefix(keepSegment, appName, userID, sessionID, fileName); legacy != prefixes[0] {
		prefixes = append(prefixes, legacy)
	}
	return prefixes
}

// writePrefix returns the prefix Save writes new versions of an artifact
// under.
func (s *gcsService) writePrefix(appName, userID, sessionID, fileName string) string {
	if s.layout == layoutLegacyReadWrite {
		return buildBlobNamePrefix(keepSegment, appName, userID, sessionID, fileName)
	}
	return buildBlobNamePrefix(escapeSegment, appName, userID, sessionID, fileName)
}

// prefixVersions holds the versions found directly under one prefix.
type prefixVersions struct {
	prefix   string
	versions []int64
}

// listVersions returns the versions of an artifact under each prefix it is
// read from, in the order of [gcsService.artifactPrefixes].
func (s *gcsService) listVersions(ctx context.Context, appName, userID, sessionID, fileName string) ([]prefixVersions, error) {
	var found []prefixVersions
	for _, prefix := range s.artifactPrefixes(appName, userID, sessionID, fileName) {
		versions, err := s.versionsUnder(ctx, prefix)
		if err != nil {
			return nil, err
		}
		found = append(found, prefixVersions{prefix: prefix, versions: versions})
	}
	return found, nil
}

// latestVersion returns the highest version in found and the prefix holding
// it, preferring the earlier prefix on a tie. ok is false when found holds no
// version.
func latestVersion(found []prefixVersions) (prefix string, version int64, ok bool) {
	for _, pv := range found {
		for _, v := range pv.versions {
			if !ok || v > version {
				prefix, version, ok = pv.prefix, v, true
			}
		}
	}
	return prefix, version, ok
}

const (
	// maxSaveAttempts caps Save's retries; each retry means a concurrent writer
	// took the version we picked, so this is how many colliding writers we
	// tolerate before returning [ErrVersionConflict].
	maxSaveAttempts = 16
	// saveRetryBaseDelay and saveRetryMaxDelay bound the jittered backoff Save
	// waits between those retries.
	saveRetryBaseDelay = 10 * time.Millisecond
	saveRetryMaxDelay  = 1 * time.Second
)

// displayNameKey is the object metadata key that holds an artifact's display
// name. adk-python uses the same key and also keeps it out of custom metadata.
const displayNameKey = "adkDisplayName"

// ErrVersionConflict is returned by Save when it cannot claim a new version
// within its retry budget because concurrent writers keep taking the version it
// picks. It is always wrapped, so test for it with [errors.Is]; a caller seeing
// it can safely retry the save.
var ErrVersionConflict = errors.New("artifact version conflict")

// Save implements [artifact.Service].
//
// GCS can't list-then-write atomically, so versions are assigned optimistically:
// Save writes version max+1 with a does-not-exist precondition and, if another
// writer already took that version, backs off and retries with a fresh one (up
// to [maxSaveAttempts]). It returns [ErrVersionConflict] if that budget is
// exhausted rather than overwriting an existing version. Each attempt costs one
// listing plus one upload.
//
// The scheme only holds if every writer uses the precondition: a bucket also
// written by a client that assigns versions unconditionally can still lose one.
func (s *gcsService) Save(ctx context.Context, req *artifact.SaveRequest) (*artifact.SaveResponse, error) {
	if err := req.Validate(); err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}
	appName, userID, sessionID, fileName := req.AppName, req.UserID, req.SessionID, req.FileName
	if err := validateArtifactNames(appName, userID, sessionID, fileName); err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}
	if s.layout == layoutLegacyReadWrite {
		if err := validateLegacySaveNames(appName, userID, sessionID, fileName); err != nil {
			return nil, fmt.Errorf("request validation failed: %w", err)
		}
	}
	var metadata map[string]string
	if req.CustomMetadata != nil {
		metadata = make(map[string]string, len(req.CustomMetadata))
		for key, value := range req.CustomMetadata {
			if key != displayNameKey {
				metadata[key] = fmt.Sprint(value)
			}
		}
	}
	if req.Part.InlineData != nil && req.Part.InlineData.DisplayName != "" {
		if metadata == nil {
			metadata = make(map[string]string, 1)
		}
		metadata[displayNameKey] = req.Part.InlineData.DisplayName
	}

	var lastErr error
	for attempt := range maxSaveAttempts {
		found, err := s.listVersions(ctx, appName, userID, sessionID, fileName)
		if err != nil {
			return nil, fmt.Errorf("failed to list artifact versions: %w", err)
		}
		nextVersion := int64(0)
		if _, latest, ok := latestVersion(found); ok {
			if latest == math.MaxInt64 {
				return nil, errors.New("artifact has reached the maximum version number")
			}
			nextVersion = latest + 1
		}

		blobName := s.writePrefix(appName, userID, sessionID, fileName) + strconv.FormatInt(nextVersion, 10)
		obj := s.bucket.object(blobName).ifNotExist()
		err = writeArtifact(ctx, obj, req.Part, metadata)
		if err == nil {
			return &artifact.SaveResponse{Version: nextVersion}, nil
		}
		if !isPreconditionFailed(err) {
			return nil, fmt.Errorf("failed to save artifact: %w", err)
		}
		lastErr = err
		// Lost the race for this version. Back off (skip after the final attempt)
		// and retry with a fresh version.
		if attempt < maxSaveAttempts-1 {
			if err := s.sleep(ctx, backoffDelay(attempt)); err != nil {
				return nil, fmt.Errorf("failed to save artifact: %w", err)
			}
		}
	}
	return nil, fmt.Errorf("failed to save artifact after %d attempts (last error: %v): %w", maxSaveAttempts, lastErr, ErrVersionConflict)
}

// backoffDelay returns a full-jitter backoff for the given zero-based retry
// attempt, capped at saveRetryMaxDelay.
func backoffDelay(attempt int) time.Duration {
	d := saveRetryMaxDelay
	if attempt < 63 {
		if scaled := saveRetryBaseDelay << attempt; scaled > 0 && scaled < d {
			d = scaled
		}
	}
	return time.Duration(rand.Int64N(int64(d) + 1))
}

// sleepContext waits for d or until ctx is done, returning ctx.Err() if ctx is
// done first.
func sleepContext(ctx context.Context, d time.Duration) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if d <= 0 {
		return nil
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

// writeArtifact streams part to obj. A precondition on obj surfaces as an error
// from Close, not Write.
func writeArtifact(ctx context.Context, obj gcsObject, part *genai.Part, metadata map[string]string) (err error) {
	writer := obj.newWriter(ctx)
	defer func() {
		if closeErr := writer.Close(); closeErr != nil && err == nil {
			err = fmt.Errorf("failed to close blob writer: %w", closeErr)
		}
	}()
	writer.SetMetadata(metadata)

	if part.InlineData != nil {
		writer.SetContentType(part.InlineData.MIMEType)
		setUploadChunkSize(writer, len(part.InlineData.Data))
		if _, err := writer.Write(part.InlineData.Data); err != nil {
			return fmt.Errorf("failed to write blob to GCS: %w", err)
		}
	} else {
		writer.SetContentType("text/plain")
		setUploadChunkSize(writer, len(part.Text))
		if _, err := writer.Write([]byte(part.Text)); err != nil {
			return fmt.Errorf("failed to write text to GCS: %w", err)
		}
	}
	return nil
}

// setUploadChunkSize sets w's chunk size just above payloadLen when it is
// below googleapi.DefaultUploadChunkSize, leaving storage.Writer's default
// intact otherwise. payloadLen must be a non-negative byte length (from len);
// the guard runs before adding 1 so it cannot overflow. Adding 1 keeps an
// empty payload above 0 (so transient-error retries stay enabled) and keeps
// exact 256 KiB multiples strictly below the SDK's rounded buffer size (so
// uploads stay single-request multipart), matching
// plugin/agentanalytics/gcs_offloader.go.
func setUploadChunkSize(w gcsWriter, payloadLen int) {
	if payloadLen < googleapi.DefaultUploadChunkSize {
		w.SetChunkSize(payloadLen + 1)
	}
}

// isPreconditionFailed reports whether err is a GCS precondition failure: HTTP
// 412 (*googleapi.Error) on the JSON API, or codes.FailedPrecondition on the
// gRPC transport. Both status.FromError and errors.As unwrap wrapped errors.
func isPreconditionFailed(err error) bool {
	if apiErr, ok := errors.AsType[*googleapi.Error](err); ok {
		return apiErr.Code == http.StatusPreconditionFailed
	}
	return status.Code(err) == codes.FailedPrecondition
}

// Delete implements [artifact.Service]
func (s *gcsService) Delete(ctx context.Context, req *artifact.DeleteRequest) error {
	err := req.Validate()
	if err != nil {
		return fmt.Errorf("request validation failed: %w", err)
	}
	appName, userID, sessionID, fileName := req.AppName, req.UserID, req.SessionID, req.FileName
	if err := validateArtifactNames(appName, userID, sessionID, fileName); err != nil {
		return fmt.Errorf("request validation failed: %w", err)
	}
	if req.Version != nil && *req.Version < 0 {
		// No version is negative; "<prefix>-1" would name an object that is
		// not a version of this artifact.
		return fmt.Errorf("failed to delete artifact: %w", storage.ErrObjectNotExist)
	}

	// Delete specific version, under every prefix it is read from, so a legacy
	// copy does not reappear on the next read. It is not found only when no
	// prefix holds it.
	if req.Version != nil {
		var notFound error
		deleted := false
		for _, prefix := range s.artifactPrefixes(appName, userID, sessionID, fileName) {
			err := s.bucket.object(prefix + strconv.FormatInt(*req.Version, 10)).delete(ctx)
			switch {
			case err == nil:
				deleted = true
			case errors.Is(err, storage.ErrObjectNotExist):
				if notFound == nil {
					notFound = err
				}
			default:
				return fmt.Errorf("failed to delete artifact: %w", err)
			}
		}
		if !deleted {
			return fmt.Errorf("failed to delete artifact: %w", notFound)
		}
		return nil
	}

	// Delete all versions
	found, err := s.listVersions(ctx, appName, userID, sessionID, fileName)
	if err != nil {
		return fmt.Errorf("failed to fetch versions on delete artifact: %w", err)
	}
	var names []string
	for _, pv := range found {
		for _, v := range pv.versions {
			names = append(names, pv.prefix+strconv.FormatInt(v, 10))
		}
	}
	return s.deleteObjects(ctx, names)
}

// deleteObjects deletes the named objects in parallel. It tries every object
// even after a failure, treats objects already gone as deleted, and its error
// says how many were left.
func (s *gcsService) deleteObjects(ctx context.Context, names []string) error {
	var (
		mu       sync.Mutex
		failed   int
		firstErr error
		wg       sync.WaitGroup
	)
	for _, name := range names {
		wg.Go(func() {
			if err := s.bucket.object(name).delete(ctx); err != nil && !errors.Is(err, storage.ErrObjectNotExist) {
				mu.Lock()
				defer mu.Unlock()
				failed++
				if firstErr == nil {
					firstErr = err
				}
			}
		})
	}
	wg.Wait()
	if failed > 0 {
		return fmt.Errorf("failed to delete artifact: %d of %d objects left: %w", failed, len(names), firstErr)
	}
	return nil
}

// Load implements [artifact.Service]
func (s *gcsService) Load(ctx context.Context, req *artifact.LoadRequest) (_ *artifact.LoadResponse, err error) {
	err = req.Validate()
	if err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}
	appName, userID, sessionID, fileName := req.AppName, req.UserID, req.SessionID, req.FileName
	if err := validateArtifactNames(appName, userID, sessionID, fileName); err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}
	if req.Version != nil && *req.Version < 0 {
		return nil, fmt.Errorf("artifact version %d not found: %w", *req.Version, fs.ErrNotExist)
	}
	blob, attrs, _, version, err := s.find(ctx, appName, userID, sessionID, fileName, req.Version)
	if err != nil {
		return nil, err
	}

	// Pin the content read to the generation returned by attrs (JSON API) so
	// reading over the XML API rejects a replacement written between calls and,
	// relying on unique object generations, guards against a server path
	// normalization returning a different object.
	reader, err := blob.newReaderAt(ctx, attrs.Generation)
	if err != nil {
		if errors.Is(err, storage.ErrObjectNotExist) {
			return nil, fmt.Errorf("artifact version %d not found: %w", version, fs.ErrNotExist)
		}
		return nil, fmt.Errorf("could not create blob reader: %w", err)
	}
	defer func() {
		if closeErr := reader.Close(); closeErr != nil && err == nil {
			err = fmt.Errorf("failed to close blob reader: %w", closeErr)
		}
	}()

	// Read all the content into a byte slice
	data, err := io.ReadAll(reader)
	if err != nil {
		return nil, fmt.Errorf("could not read blob data: %w", err)
	}

	// Create the genai.Part and return the response.
	part := genai.NewPartFromBytes(data, attrs.ContentType)
	part.InlineData.DisplayName = attrs.Metadata[displayNameKey]

	return &artifact.LoadResponse{Part: part}, nil
}

// fetchFilenamesFromPrefix adds to filenamesSet the filename that parse
// returns for each object under prefix, skipping objects it rejects. userScope
// selects the filenames that start with "user:"; the others are skipped, so a
// session ID "user" cannot list user-scoped files.
func (s *gcsService) fetchFilenamesFromPrefix(ctx context.Context, prefix string, userScope bool, parse func(objectName string) (string, bool), filenamesSet map[string]bool) error {
	query := &storage.Query{
		Prefix: prefix,
	}
	// Only fill the attribute Name of the blob, the other attributes will have defaults.
	err := query.SetAttrSelection([]string{"Name"})
	if err != nil {
		return fmt.Errorf("error setting query attribute selection: %w", err)
	}
	blobsIterator := s.bucket.objects(ctx, query)

	for {
		blob, err := blobsIterator.next()
		if err == iterator.Done {
			break
		}
		if err != nil {
			return fmt.Errorf("error iterating blobs: %w", err)
		}
		filename, ok := parse(blob.Name)
		if ok && fileHasUserNamespace(filename) == userScope {
			filenamesSet[filename] = true
		}
	}

	return nil
}

// decodeFileName returns the filename of an object named by [buildBlobName]:
// exactly five segments, a filename segment with valid escapes and a canonical
// version.
func decodeFileName(objectName string) (string, bool) {
	segments := strings.Split(objectName, "/")
	if len(segments) != 5 {
		return "", false
	}
	if _, ok := parseVersion(segments[4]); !ok {
		return "", false
	}
	filename, ok := unescapeSegment(segments[3])
	if !ok || !isFileName(filename) {
		return "", false
	}
	return filename, true
}

// isFileName reports whether a filename recovered from an object name is one
// that requests accept, including the filename rules every [artifact.Service]
// shares, so List never returns a name no other method can use.
func isFileName(filename string) bool {
	req := &artifact.LoadRequest{AppName: "app", UserID: "user", SessionID: "session", FileName: filename}
	return req.Validate() == nil && validateNames("FileName", filename) == nil
}

// legacyFileName returns the filename of a legacy object under scopePrefix:
// everything between scopePrefix and a final canonical version segment, with
// no unescaping.
func legacyFileName(objectName, scopePrefix string) (string, bool) {
	rest := strings.TrimPrefix(objectName, scopePrefix)
	i := strings.LastIndexByte(rest, '/')
	if i < 0 {
		return "", false
	}
	if _, ok := parseVersion(rest[i+1:]); !ok || !isFileName(rest[:i]) {
		return "", false
	}
	return rest[:i], true
}

// listScope adds to filenamesSet the filenames stored under one scope: a
// session's files, or with userScope the user's "user:" files. scopePrefix and
// legacyScopePrefix are the escaped and legacy prefixes of the scope, built
// from scopeFields (app, user and session for a session scope; app and user
// for a user scope).
func (s *gcsService) listScope(ctx context.Context, scopePrefix, legacyScopePrefix string, scopeFields []string, userScope bool, filenamesSet map[string]bool) error {
	namespace := ""
	if userScope {
		namespace = "user:"
	}
	legacy := func(name string) (string, bool) {
		filename, ok := legacyFileName(name, legacyScopePrefix)
		if !ok {
			return "", false
		}
		// Match artifactPrefixes's tilde guard: a five-segment legacy object
		// whose filename contains "~0" or "~1" would be refused by Load in
		// stage 2, so drop it here too.
		if s.layout == layoutLegacyRead && strings.Count(name, "/") == 4 && containsEscape(filename) {
			return "", false
		}
		return filename, true
	}
	switch {
	case s.skipLegacy(scopeFields...):
		return s.fetchFilenamesFromPrefix(ctx, scopePrefix+namespace, userScope, decodeFileName, filenamesSet)
	case scopePrefix == legacyScopePrefix:
		// One listing holds both layouts. An object that does not decode as an
		// escaped name is a legacy one, such as a filename with a raw "~".
		return s.fetchFilenamesFromPrefix(ctx, scopePrefix+namespace, userScope, func(name string) (string, bool) {
			if filename, ok := decodeFileName(name); ok {
				return filename, true
			}
			return legacy(name)
		}, filenamesSet)
	default:
		if err := s.fetchFilenamesFromPrefix(ctx, scopePrefix+namespace, userScope, decodeFileName, filenamesSet); err != nil {
			return err
		}
		return s.fetchFilenamesFromPrefix(ctx, legacyScopePrefix+namespace, userScope, legacy, filenamesSet)
	}
}

// List implements [artifact.Service]
func (s *gcsService) List(ctx context.Context, req *artifact.ListRequest) (*artifact.ListResponse, error) {
	err := req.Validate()
	if err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}
	appName, userID, sessionID := req.AppName, req.UserID, req.SessionID
	if err := validateNames("AppName", appName, "UserID", userID, "SessionID", sessionID); err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}
	filenamesSet := map[string]bool{}

	// Fetch filenames for the session.
	err = s.listScope(ctx, buildSessionPrefix(escapeSegment, appName, userID, sessionID), buildSessionPrefix(keepSegment, appName, userID, sessionID), []string{appName, userID, sessionID}, false, filenamesSet)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch session filenames: %w", err)
	}

	// Fetch filenames for the user. Session ID "user" shares this prefix with
	// user-scoped artifacts, so only "user:" filenames are listed here. Python
	// rejects the ID instead, but Go already accepts it.
	err = s.listScope(ctx, buildUserPrefix(escapeSegment, appName, userID), buildUserPrefix(keepSegment, appName, userID), []string{appName, userID}, true, filenamesSet)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch user filenames: %w", err)
	}

	filenames := slices.Sorted(maps.Keys(filenamesSet))
	return &artifact.ListResponse{FileNames: filenames}, nil
}

// versionsUnder returns the versions stored directly under prefix: the objects
// named prefix followed by a single canonical version segment. An object
// nested deeper, such as prefix + "x/0", is not a version of this artifact.
func (s *gcsService) versionsUnder(ctx context.Context, prefix string) ([]int64, error) {
	query := &storage.Query{
		Prefix:    prefix,
		Delimiter: "/",
	}
	err := query.SetAttrSelection([]string{"Name"})
	if err != nil {
		return nil, fmt.Errorf("error setting query attribute selection: %w", err)
	}
	blobsIterator := s.bucket.objects(ctx, query)

	versions := make([]int64, 0)
	for {
		blob, err := blobsIterator.next()
		if err == iterator.Done {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("error iterating blobs: %w", err)
		}
		// With a delimiter, deeper objects come back as synthetic prefix
		// entries with an empty Name; parseVersion rejects those too.
		if version, ok := parseVersion(strings.TrimPrefix(blob.Name, prefix)); ok {
			versions = append(versions, version)
		}
	}
	return versions, nil
}

// Versions implements [artifact.Service] and returns an error if no versions
// are found. The versions come back sorted, each listed once.
func (s *gcsService) Versions(ctx context.Context, req *artifact.VersionsRequest) (*artifact.VersionsResponse, error) {
	err := req.Validate()
	if err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}
	appName, userID, sessionID, fileName := req.AppName, req.UserID, req.SessionID, req.FileName
	if err := validateArtifactNames(appName, userID, sessionID, fileName); err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}
	found, err := s.listVersions(ctx, appName, userID, sessionID, fileName)
	if err != nil {
		return nil, err
	}
	var versions []int64
	for _, pv := range found {
		versions = append(versions, pv.versions...)
	}
	if len(versions) == 0 {
		return nil, fmt.Errorf("artifact not found: %w", fs.ErrNotExist)
	}
	slices.Sort(versions)
	return &artifact.VersionsResponse{Versions: slices.Compact(versions)}, nil
}

// find locates the object holding the given version of an artifact, or its
// latest version when version is nil. It returns the object handle, its
// attributes, its name and the version it holds, or an error wrapping
// [fs.ErrNotExist] when there is no such object. A given version is looked up
// under each prefix in the order of [gcsService.artifactPrefixes]; the latest
// version starts at the prefix that listed it, so a legacy copy still serves it
// if the escaped object goes away between the listing and the attributes
// lookup. A caller that reads the object afterwards, pinned to the returned
// generation, gets not found if it goes away after that lookup.
func (s *gcsService) find(ctx context.Context, appName, userID, sessionID, fileName string, version *int64) (gcsObject, *storage.ObjectAttrs, string, int64, error) {
	var prefixes []string
	var v int64
	if version != nil {
		prefixes, v = s.artifactPrefixes(appName, userID, sessionID, fileName), *version
	} else {
		found, err := s.listVersions(ctx, appName, userID, sessionID, fileName)
		if err != nil {
			return nil, nil, "", 0, fmt.Errorf("failed to list artifact versions: %w", err)
		}
		prefix, latest, ok := latestVersion(found)
		if !ok {
			return nil, nil, "", 0, fmt.Errorf("artifact not found: %w", fs.ErrNotExist)
		}
		all := s.artifactPrefixes(appName, userID, sessionID, fileName)
		prefixes, v = all[slices.Index(all, prefix):], latest
	}

	for _, prefix := range prefixes {
		blobName := prefix + strconv.FormatInt(v, 10)
		blob := s.bucket.object(blobName)
		attrs, err := blob.attrs(ctx)
		if err == nil {
			return blob, attrs, blobName, v, nil
		}
		if !errors.Is(err, storage.ErrObjectNotExist) {
			return nil, nil, "", 0, fmt.Errorf("could not get blob attributes: %w", err)
		}
	}
	return nil, nil, "", 0, fmt.Errorf("artifact version %d not found: %w", v, fs.ErrNotExist)
}

// GetArtifactVersion implements [artifact.Service] and returns the metadata for a specific version.
func (s *gcsService) GetArtifactVersion(ctx context.Context, req *artifact.GetArtifactVersionRequest) (*artifact.GetArtifactVersionResponse, error) {
	err := req.Validate()
	if err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}
	appName, userID, sessionID, fileName := req.AppName, req.UserID, req.SessionID, req.FileName
	if err := validateArtifactNames(appName, userID, sessionID, fileName); err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}
	if req.Version != nil && *req.Version < 0 {
		return nil, fmt.Errorf("artifact version %d not found: %w", *req.Version, fs.ErrNotExist)
	}
	_, attrs, blobName, version, err := s.find(ctx, appName, userID, sessionID, fileName, req.Version)
	if err != nil {
		return nil, err
	}

	// Always use the gs:// form, matching adk-python's GCS artifact service. The
	// object's MediaLink is an authenticated JSON API download URL, which a
	// consumer handed the URI cannot fetch: a model given it as the file_uri of
	// a file_data part treats it as a web page and fails to read it. Keep the
	// object name literal so the URI names the object Save wrote, including any
	// spaces or non-ASCII characters.
	canonicalURI := fmt.Sprintf("gs://%s/%s", s.bucketName, blobName)

	customMeta := make(map[string]any)
	if attrs.Metadata != nil {
		for k, v := range attrs.Metadata {
			if k != displayNameKey {
				customMeta[k] = v
			}
		}
	}

	return &artifact.GetArtifactVersionResponse{
		ArtifactVersion: &artifact.ArtifactVersion{
			Version:        version,
			CanonicalURI:   canonicalURI,
			CustomMetadata: customMeta,
			CreateTime:     attrs.Created,
			MimeType:       attrs.ContentType,
		},
	}, nil
}
