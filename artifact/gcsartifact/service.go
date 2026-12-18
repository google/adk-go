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
// Each version of an artifact is stored under a five-segment object name,
// <app>/<user>/<session>/<filename>/<version>, escaping "~" as "~0" and "/"
// as "~1" (RFC 6901) in every field. A filename starting with "user:" is
// stored under the literal session segment "user" with its "user:" prefix
// kept. Earlier releases of [NewService] joined the raw fields with "/"
// instead, so a field containing "/" added segments, and artifacts of
// different apps, users or sessions could end up under the same object names.
// Both layouts produce identical object names when no field contains "/" or
// "~". Escaping adds one byte per "~" or "/", so object names already near
// Cloud Storage's 1024-byte limit can start failing once escaped.
//
// # Constructors
//
// Three constructors select how a bucket is read and written:
//
//   - [New] (strict): reads and writes only escaped five-segment names. Use
//     this for new, unaffected and migrated buckets.
//   - [NewService] (deprecated; Stage 2): reads escaped names first, falls back
//     to legacy names (for reads, lists and deletes) subject to the "~" and
//     dot-segment guards, and writes escaped names. Upgrading to a release with
//     this change switches existing [NewService] callers immediately to escaped
//     writes, starts rejecting ".", "..", invalid UTF-8 in any field and bare
//     "user:" filenames (negative versions return not found without calling
//     Cloud Storage), hides existing five-segment artifacts whose fields
//     literally contain "~0" or "~1" until moved, hides legacy objects whose
//     fields contain a "." or ".." path segment in either dual-read mode until
//     moved in Stage 1, writes escaped
//     names that older replicas cannot read for fields containing "/" or "~",
//     and can cause names near Cloud Storage's 1024-byte limit to start failing
//     because escaping adds one byte per "~" or "/".
//   - [NewWithLegacyReadWrite] (deprecated; Stage 1): reads both escaped and
//     legacy names without the "~" guard (still disabling legacy fallback for
//     "." or ".." path segments and rejecting Save whose legacy name would hold
//     one) and keeps writing legacy names. Legacy objects whose fields contain
//     a "." or ".." path segment are not readable through the legacy fallback
//     in either dual-read mode and must be found by a bucket scan and moved in
//     Stage 1.
//
// # Migrating a bucket
//
// MIGRATION.md in this package's directory walks through the same steps as a
// guide for operators.
//
// A bucket where no app name, user ID, session ID or filename ever contained
// "/" or "~", equaled "." or "..", or used the bare "user:" filename needs no
// data migration: confirm it by scanning the bucket for object names with six
// or more segments, a "~" in any segment, a segment equal to "." or "..", or a
// bare "user:" filename segment, then switch to [New].
//
// Cross-ADK and rolling-deploy gate: if any other service sharing the bucket
// (another ADK implementation in Python, Java, Kotlin or TypeScript, or older
// replicas during a long rolling deployment) cannot yet read escaped names, do
// not deploy [NewService] or [New] yet. Deploy [NewWithLegacyReadWrite] first
// and wait until every reader sharing the bucket understands escaped names.
//
// Any affected bucket — such as one whose app names are Agent Engine resource
// names, whose IDs or filenames contain "/" or "~", or that is shared across
// services — migrates online:
//
//  1. Stage 1 (required for mixed-ADK buckets, long rolling deployments, and
//     any bucket holding pre-existing five-segment objects whose fields
//     literally contain "~0" or "~1" or objects whose fields contain a "." or
//     ".." path segment alongside "/" (such as "../x")): because upgrading
//     [NewService] starts escaped writes immediately, switch to
//     [NewWithLegacyReadWrite] in the upgrade build (or migrate offline) and
//     roll it out on every writer of the bucket, then wait until every reader
//     sharing the bucket understands escaped names and no pre-upgrade instance
//     is serving. Pause writes and deletes for IDs whose fields literally
//     contain "~0" or "~1" (or migrate offline). Then, in one pass that follows
//     "Moving legacy objects" below, move every five-segment object whose
//     fields literally contain "~0" or "~1" (for example "sales~1john" to
//     "sales~01john", and "~0" to "~00") and every object whose fields contain
//     a "." or ".." path segment alongside "/" (such as "../x" to "..~1x") to
//     its escaped name. While no instance writes escaped names yet, every match
//     is a legacy object, and Stage 1 instances read the moved copies
//     immediately. Stage 1 already rejects writes with dot segments. Keep the
//     pause until step 2 runs on every instance: step 2 skips the legacy prefix
//     for those IDs and cannot see objects written there after the listing, and
//     moving any of these objects after Stage 2 has written for the same ID is
//     unsafe, because its new versions restart at 1 and a later copy serves an
//     old version as the latest.
//  2. Stage 2: deploy [NewService] (or stay on [NewService] if step 1 was not
//     needed). New versions are written under escaped five-segment names while
//     remaining legacy objects stay readable through the fallback. A
//     deployment that reached Stage 2 without step 1 and holds objects with a
//     "." or ".." path segment alongside "/" must not copy them into the
//     artifact's names, because once [NewService] writes for such an ID its
//     new versions restart at 1: archive them all in another bucket and leave
//     them out of step 3. Those objects were not readable correctly before the
//     upgrade either.
//  3. Final copy before [New]: once step 2 runs on every instance, scan for
//     remaining legacy objects — those with six or more segments (a field
//     contained "/"), a segment containing a "~" not followed by "0" or "1"
//     (such as "report~draft.pdf"), a segment equal to "." or "..", or a bare
//     "user:" filename segment (earlier releases accepted exact "." or ".."
//     fields and bare "user:" filenames; they have five segments and no "~",
//     and because the new code rejects them, they must be renamed when copied).
//     Leave five-segment objects in which every "~" is followed by "0" or "1"
//     alone (provided they have no "." or ".." segment and no bare "user:"
//     filename): at this point they are escaped Stage 2 writes. Recover the
//     four fields of each legacy object. With IDs that hold no "/", the first
//     three segments are the app, user and session, the last is the version,
//     and the segments between them, joined with "/", are the filename. When
//     IDs may hold "/", split off fields of a known shape first (such as
//     "projects/<project>/locations/<location>/reasoningEngines/<id>"), or
//     consult your own session and user records where a split is ambiguous.
//     Copy each object to its escaped name following "Moving legacy objects"
//     below, which also renames exact "." or ".." fields and bare "user:"
//     filenames, and keep the original until step 5. When the does-not-exist
//     precondition fails here, a version was already written under the escaped
//     name (the rolling handoff in step 2): keep it, since reads already return
//     it, and archive the legacy object.
//  4. Verify and switch to [New]: scan again to confirm every legacy object
//     has an escaped copy, then switch to [New]. Legacy names are no longer
//     read or deleted.
//  5. Delete the old legacy objects once they are no longer needed for
//     rollback. Leftover five-segment objects with a literal "~0" or "~1" must
//     already be gone before [New] runs, because [New] reads them as escaped
//     names.
//
// # Moving legacy objects
//
// The Stage 1 move and the final copy in step 3 follow the same procedure, so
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
//   - Old "/" objects until migrated: under [NewService] and
//     [NewWithLegacyReadWrite], legacy fallback reads, lists and deletes of
//     six-or-more-segment objects keep the old path ambiguity — another app,
//     user or session whose fields joined with "/" give the same legacy name
//     can read, list and delete them (and under [NewWithLegacyReadWrite], also
//     add versions to them) — until those objects are copied to escaped names
//     and every instance switches to [New].
//   - Old literal "~0"/"~1" objects until moved: an unmoved five-segment
//     object written for "sales~1john" sits at the escaped path of
//     "sales/john", so "sales/john" can read it, save new versions on top of
//     it and delete it, in every mode including [New], until the old object is
//     moved. In a bucket that runs only [NewWithLegacyReadWrite], a save by
//     "sales~1john" after one by "sales/john" becomes what "sales/john" loads.
//   - Chosen "~0"/"~1" IDs in Stage 1: [NewWithLegacyReadWrite] writes, reads
//     and deletes under legacy names without the "~" guard so its own Save sees
//     its own versions. It therefore gives no protection against a caller
//     choosing an ID like "sales~1john" to not only read and list escaped
//     artifacts of "sales/john", but also add versions to and delete them.
//     After the Stage 1 move, user "a~00-" reads the legacy name "a~00-",
//     which now holds the moved copy of user "a~0-", and a delete by "a~00-"
//     would remove it, until step 2 runs on every instance; the Stage 1 pause
//     covers deletes for this reason. Keep Stage 1 short.
//   - Chosen "~0"/"~1" IDs in Stage 2: [NewService] blocks that attack with
//     the "~" guard, skipping the legacy fallback when any field that is part
//     of the object name (app, user, filename, and session for session-scoped
//     files) contains "~0" or "~1" and none contains "/". While replicas run
//     both [NewWithLegacyReadWrite] and [NewService], two saves of the same
//     artifact at the same moment can claim the same version number, and the
//     escaped object wins on reads.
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
	"golang.org/x/sync/errgroup"
	"google.golang.org/api/googleapi"
	"google.golang.org/api/iterator"
	"google.golang.org/api/option"
	"google.golang.org/genai"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"google.golang.org/adk/artifact"
)

// gcsService is a google cloud storage implementation of the Service.
type gcsService struct {
	bucketName    string
	storageClient gcsClient
	bucket        gcsBucket
	// layout selects how artifacts map to object names.
	layout layout
	// sleep waits for d or until ctx is done; a field so tests can stub out the
	// Save retry backoff. Never nil: every construction site sets it.
	sleep func(ctx context.Context, d time.Duration) error
}

// layout selects how a service maps an artifact to object names.
type layout int

const (
	// layoutEscaped escapes every field into one segment, as [New] does.
	layoutEscaped layout = iota
	// layoutLegacyRead reads both layouts (skipping the legacy prefix under the
	// "~" guard) and writes escaped names, as [NewService] does.
	layoutLegacyRead
	// layoutLegacyReadWrite reads both layouts without the "~" guard and writes
	// legacy names, as [NewWithLegacyReadWrite] does.
	layoutLegacyReadWrite
)

// NewService creates a Google Cloud Storage service for the specified bucket
// that writes object names as [New] does and also reads, lists and deletes
// the unescaped legacy names written by earlier releases, for use while a
// bucket migrates to the escaped layout.
//
// Upgrading from an earlier release switches NewService to escaped writes and
// starts rejecting ".", "..", invalid UTF-8 in any field and bare "user:"
// filenames (negative versions return not found without calling Cloud Storage).
// Existing five-segment artifacts whose fields literally contain "~0" or "~1"
// become invisible to NewService until moved, legacy objects whose fields
// contain a "." or ".." path segment are not readable through the legacy
// fallback in either dual-read mode and must be found by a bucket scan and
// moved in Stage 1, escaping adds one byte per "~" or "/" so
// names near Cloud Storage's 1024-byte limit can start failing, and replicas
// still on the old release cannot read new escaped writes for fields
// containing "/" or "~" (use [NewWithLegacyReadWrite] during such rollouts).
//
// When an artifact's escaped and legacy names differ, Save numbers the new
// version above every version under the checked names and writes only the
// escaped name. Load and GetArtifactVersion look for a given version under the
// escaped name first and then the legacy one when the guard allows, and
// GetArtifactVersion's URI names the object found. The latest version is the
// highest under either name when the guard allows, the escaped object on a
// tie. Versions returns the union, Delete removes matching versions under both
// names when the guard allows, and List reports filenames under both (excluding
// legacy filenames filtered by the guard). When the names match, every
// operation uses the same object names and the same number of calls as [New],
// and List also reports legacy filenames that do not decode in the escaped
// layout.
//
// To prevent a caller from choosing an ID such as "sales~1john" to reach the
// escaped objects of "sales/john", NewService skips the legacy fallback
// whenever any field that is part of the object name (app name, user ID,
// filename, and session ID for session-scoped files) contains "~0" or "~1" and
// none of those fields contains "/". List applies the same rule, skipping the
// legacy scope when the scope fields trigger the guard and dropping
// five-segment legacy objects whose filename contains "~0" or "~1", except that
// when the escaped and legacy prefixes of a scope are the same (plain app, user
// and session IDs), a filename that decodes to a valid filename is shown
// decoded instead (showing "a~0b" as "a~b"). Either way List and Load agree.
// NewService also disables the legacy fallback whenever a field in the object
// name, split on "/", contains a "." or ".." path segment, since Cloud
// Storage's XML read API collapses dot segments in unescaped paths.
//
// The legacy fallback still keeps the ambiguity of pre-existing "/" objects —
// another app, user or session whose fields joined with "/" give the same
// legacy name can read, list and delete them — until they are migrated, and an
// unmoved five-segment legacy object holding a literal "~0" or "~1" is the
// escaped name of another value, whose owner can read it, save new versions on
// top of it and delete it. The package documentation describes
// the migration that removes these cases.
//
// Deprecated: Use [New] once the bucket holds no legacy object names. See the
// package documentation for how to migrate.
func NewService(ctx context.Context, bucketName string, opts ...option.ClientOption) (artifact.Service, error) {
	return newService(ctx, bucketName, layoutLegacyRead, opts)
}

// New creates a Google Cloud Storage service for the specified bucket.
//
// Each of the app name, user ID, session ID and filename becomes exactly one
// segment of the object name, escaped as in RFC 6901: "~" is stored as "~0"
// and "/" as "~1". Every object name has five segments,
// <app>/<user>/<session>/<filename>/<version>, and a filename starting with
// "user:" is stored under the literal session segment "user" with its prefix
// kept. Two different artifacts never share an object name. Escaping adds one
// byte per "~" or "/", so names near Cloud Storage's 1024-byte limit can start
// failing.
//
// Operations return an error, without calling Cloud Storage, when the app
// name, user ID, session ID or filename is "." or "..", is not valid UTF-8, or
// when the filename is the bare "user:" prefix. As with every
// [artifact.Service], a filename still cannot contain "/" or "\", so the
// escaping matters for filenames only through "~".
//
// Fields that contain neither "/" nor "~" map to the same object names as
// earlier releases wrote, so a bucket whose names never contain those
// characters needs no data migration. List only reports objects whose names
// follow this layout.
func New(ctx context.Context, bucketName string, opts ...option.ClientOption) (artifact.Service, error) {
	return newService(ctx, bucketName, layoutEscaped, opts)
}

// NewWithLegacyReadWrite creates a Google Cloud Storage service that reads
// both layouts (without the "~" guard of [NewService]) and writes new versions
// under unescaped legacy names. It is the first stage of a rolling or
// cross-ADK migration: services that do not yet understand escaped names keep
// reading every new version, while upgraded services already read the escaped
// names written once Stage 2 starts.
//
// Like [NewService], it disables the legacy fallback whenever a field in the
// object name, split on "/", contains a "." or ".." path segment, and Save
// rejects any request whose legacy name would contain such a segment. Legacy
// objects whose fields contain a "." or ".." path segment are therefore not
// readable through the legacy fallback in either dual-read mode and must be
// found by a bucket scan and moved in Stage 1. Under plain IDs (holding
// neither "/" nor "~"), List shows a legacy filename in which every "~" is
// "~0" in its decoded form (for example showing "a~0b" as "a~b"), while Load
// reads that object under either name. A legacy filename that does not decode
// to a valid filename (such as "a~1b", which would decode to "a/b", or
// "a~0b~draft") is shown as stored, and Load finds it only under that name.
//
// Because this mode writes to and reads from the legacy prefix without the "~"
// guard so Save sees its own versions, it gives no protection against chosen
// "~0" or "~1" IDs: a caller choosing an ID such as "sales~1john" can not only
// read and list another owner's escaped artifacts for "sales/john", but also
// add versions to and delete them, and the ambiguity of legacy names applies to
// writes, lists and deletes as well as reads. Keep this stage short.
//
// Deprecated: Use [New] once the bucket holds no legacy object names. This
// mode exists only for migration and fields are validated as by [New].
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
		layout:        l,
		sleep:         sleepContext,
	}
	return s, nil
}

// fileHasUserNamespace checks if a filename indicates a user-namespaced blob.
func fileHasUserNamespace(filename string) bool {
	return strings.HasPrefix(filename, "user:")
}

func buildBlobNamePrefix(appName, userID, sessionID, fileName string) string {
	if fileHasUserNamespace(fileName) {
		return fmt.Sprintf("%s/%s/user/%s/", appName, userID, fileName)
	}
	return fmt.Sprintf("%s/%s/%s/%s/", appName, userID, sessionID, fileName)
}

func buildSessionPrefix(appName, userID, sessionID string) string {
	return fmt.Sprintf("%s/%s/%s/", appName, userID, sessionID)
}

// segmentEscaper escapes one object-name segment as in RFC 6901. A Replacer
// scans its input once, so "~" becomes "~0" before "/" becomes "~1" can add a
// new "~".
var segmentEscaper = strings.NewReplacer("~", "~0", "/", "~1")

func escapeSegment(s string) string {
	return segmentEscaper.Replace(s)
}

// unescapeSegment reverses [escapeSegment] in one left-to-right pass, so "~01"
// decodes to "~1" rather than "/". It reports false for a "~" followed by
// anything but "0" or "1", including a trailing "~".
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
		i++
		if i == len(s) {
			return "", false
		}
		switch s[i] {
		case '0':
			b.WriteByte('~')
		case '1':
			b.WriteByte('/')
		default:
			return "", false
		}
	}
	return b.String(), true
}

// parseVersion parses s, the version segment of an object name. Only the
// canonical decimal form is accepted: ASCII digits, with no sign and no
// leading zero except in "0".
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

// validateNameFields rejects fields that the escaped layout would store as a
// "." or ".." segment, which Cloud Storage's XML API collapses, or that are not
// valid UTF-8. The messages name the field, never its value.
func validateNameFields(appName, userID, sessionID, fileName string) error {
	for _, f := range []struct{ name, value string }{
		{"AppName", appName},
		{"UserID", userID},
		{"SessionID", sessionID},
		{"FileName", fileName},
	} {
		if f.value == "." || f.value == ".." {
			return fmt.Errorf("%s cannot be %q", f.name, f.value)
		}
		if !utf8.ValidString(f.value) {
			return fmt.Errorf("%s is not valid UTF-8", f.name)
		}
	}
	if fileName == "user:" {
		return errors.New("FileName needs a name after the \"user:\" prefix")
	}
	return nil
}

// checkNames applies [validateNameFields] and wraps any failure as a request
// validation error.
func checkNames(appName, userID, sessionID, fileName string) error {
	if err := validateNameFields(appName, userID, sessionID, fileName); err != nil {
		return fmt.Errorf("request validation failed: %w", err)
	}
	return nil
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

// allowLegacyFallback reports whether a Stage 2 ([NewService]) operation may
// fall back to the legacy prefix for the given object-name fields. It returns
// false when any field contains "~0" or "~1" and no field contains "/":
// without a "/", the legacy name has five segments and can coincide with
// another artifact's escaped five-segment name (for example user "sales~1john"
// vs. escaped "sales/john"). With a "/", the legacy name has six or more
// segments and cannot match any escaped name.
func allowLegacyFallback(fields ...string) bool {
	hasEscape := false
	for _, f := range fields {
		if strings.Contains(f, "/") {
			return true
		}
		if strings.Contains(f, "~0") || strings.Contains(f, "~1") {
			hasEscape = true
		}
	}
	return !hasEscape
}

// skipLegacy reports whether the service skips the legacy prefix for an object
// or scope whose name is built from fields. Escaped-only mode always skips it;
// dual-read modes skip it when any field contains a "." or ".." path segment;
// Stage 2 ([NewService]) also skips it under the tilde guard.
func (s *gcsService) skipLegacy(fields ...string) bool {
	if s.layout == layoutEscaped {
		return true
	}
	if anyDotSegment(fields...) {
		return true
	}
	return s.layout == layoutLegacyRead && !allowLegacyFallback(fields...)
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

// artifactPrefixes returns the prefix, ending in "/", that new versions of the
// artifact are written under, and the prefixes its versions are read from, in
// order of preference.
func (s *gcsService) artifactPrefixes(appName, userID, sessionID, fileName string) (write string, read []string) {
	legacy := buildBlobNamePrefix(appName, userID, sessionID, fileName)
	escaped := buildBlobNamePrefix(escapeSegment(appName), escapeSegment(userID), escapeSegment(sessionID), escapeSegment(fileName))
	write = escaped
	if s.layout == layoutLegacyReadWrite {
		write = legacy
	}
	if s.layout == layoutEscaped || escaped == legacy {
		return write, []string{escaped}
	}
	if s.skipLegacyForArtifact(appName, userID, sessionID, fileName) {
		return write, []string{escaped}
	}
	return write, []string{escaped, legacy}
}

// blobName returns the object name of version under prefix.
func blobName(prefix string, version int64) string {
	return prefix + strconv.FormatInt(version, 10)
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
	if err := checkNames(appName, userID, sessionID, fileName); err != nil {
		return nil, err
	}
	if s.layout == layoutLegacyReadWrite {
		if err := validateLegacySaveNames(appName, userID, sessionID, fileName); err != nil {
			return nil, fmt.Errorf("request validation failed: %w", err)
		}
	}
	writePrefix, _ := s.artifactPrefixes(appName, userID, sessionID, fileName)

	var lastErr error
	for attempt := range maxSaveAttempts {
		found, err := s.versions(ctx, appName, userID, sessionID, fileName)
		if err != nil {
			return nil, fmt.Errorf("failed to list artifact versions: %w", err)
		}
		nextVersion := int64(1)
		if _, latest, ok := latestVersion(found); ok {
			if latest == math.MaxInt64 {
				return nil, errors.New("failed to save artifact: maximum version reached")
			}
			nextVersion = latest + 1
		}

		obj := s.bucket.object(blobName(writePrefix, nextVersion)).ifNotExist()
		err = writeArtifact(ctx, obj, req.Part)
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
func writeArtifact(ctx context.Context, obj gcsObject, part *genai.Part) (err error) {
	writer := obj.newWriter(ctx)
	defer func() {
		if closeErr := writer.Close(); closeErr != nil && err == nil {
			err = fmt.Errorf("failed to close blob writer: %w", closeErr)
		}
	}()

	if part.InlineData != nil {
		writer.SetContentType(part.InlineData.MIMEType)
		if _, err := writer.Write(part.InlineData.Data); err != nil {
			return fmt.Errorf("failed to write blob to GCS: %w", err)
		}
	} else {
		writer.SetContentType("text/plain")
		if _, err := writer.Write([]byte(part.Text)); err != nil {
			return fmt.Errorf("failed to write text to GCS: %w", err)
		}
	}
	return nil
}

// isPreconditionFailed reports whether err is a GCS precondition failure: HTTP
// 412 (*googleapi.Error) on the JSON API, or codes.FailedPrecondition on the
// gRPC transport. Both status.FromError and errors.As unwrap wrapped errors.
func isPreconditionFailed(err error) bool {
	var apiErr *googleapi.Error
	if errors.As(err, &apiErr) {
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
	if err := checkNames(appName, userID, sessionID, fileName); err != nil {
		return err
	}
	// No version is negative; avoid looking up "<prefix>-1" in Cloud Storage.
	if req.Version < 0 {
		return fmt.Errorf("failed to delete artifact: %w", storage.ErrObjectNotExist)
	}

	// Delete specific version
	if req.Version != 0 {
		return s.deleteVersion(ctx, appName, userID, sessionID, fileName, req.Version)
	}

	// Delete all versions
	found, err := s.versions(ctx, appName, userID, sessionID, fileName)
	if err != nil {
		return fmt.Errorf("failed to fetch versions on delete artifact: %w", err)
	}
	var names []string
	for _, f := range found {
		for _, v := range f.versions {
			names = append(names, blobName(f.prefix, v))
		}
	}

	// Delete in parallel, and let every deletion run even when one fails so a
	// failure leaves as few versions behind as possible. Objects already gone
	// are treated as deleted.
	var (
		g    errgroup.Group
		mu   sync.Mutex
		errs []error
	)
	for _, name := range names {
		g.Go(func() error {
			if err := s.bucket.object(name).delete(ctx); err != nil && !errors.Is(err, storage.ErrObjectNotExist) {
				mu.Lock()
				errs = append(errs, err)
				mu.Unlock()
			}
			return nil
		})
	}
	_ = g.Wait() // The goroutines report through errs.
	if len(errs) > 0 {
		return fmt.Errorf("failed to delete %d of %d artifact versions: %w", len(errs), len(names), errors.Join(errs...))
	}
	return nil
}

// deleteVersion deletes one version of an artifact from every prefix it is
// read from. It returns [storage.ErrObjectNotExist] when no prefix held it.
func (s *gcsService) deleteVersion(ctx context.Context, appName, userID, sessionID, fileName string, version int64) error {
	_, readPrefixes := s.artifactPrefixes(appName, userID, sessionID, fileName)
	var notFound error
	deleted := false
	for _, prefix := range readPrefixes {
		err := s.bucket.object(blobName(prefix, version)).delete(ctx)
		switch {
		case err == nil:
			deleted = true
		case errors.Is(err, storage.ErrObjectNotExist):
			notFound = err
		default:
			return fmt.Errorf("failed to delete artifact: %w", err)
		}
	}
	if !deleted {
		return fmt.Errorf("failed to delete artifact: %w", notFound)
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
	if err := checkNames(appName, userID, sessionID, fileName); err != nil {
		return nil, err
	}
	if req.Version < 0 {
		return nil, fmt.Errorf("artifact version %d not found: %w", req.Version, fs.ErrNotExist)
	}
	blob, _, attrs, version, err := s.findVersion(ctx, appName, userID, sessionID, fileName, req.Version)
	if err != nil {
		return nil, err
	}

	// Pin the content read to the generation returned by attrs (JSON API) so
	// that reading over the XML API cannot return a different object if the
	// server normalizes the path or the object is replaced between calls.
	reader, err := blob.newReaderAtGeneration(ctx, attrs.Generation)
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

	return &artifact.LoadResponse{Part: part}, nil
}

// findVersion returns the object holding a version of an artifact, its name,
// its attributes and the version number; version 0 means the latest. An
// explicit version is looked up under each read prefix in turn. The latest is
// the highest version across them, from the earliest prefix on a tie, and is
// looked up from the prefix that listed it onward, so a legacy copy still
// serves it if the escaped object goes away between the listing and the
// attributes lookup. A caller that reads the object afterwards, pinned to the
// returned generation, gets not found if it goes away after that lookup.
func (s *gcsService) findVersion(ctx context.Context, appName, userID, sessionID, fileName string, version int64) (gcsObject, string, *storage.ObjectAttrs, int64, error) {
	_, prefixes := s.artifactPrefixes(appName, userID, sessionID, fileName)
	if version == 0 {
		found, err := s.versions(ctx, appName, userID, sessionID, fileName)
		if err != nil {
			return nil, "", nil, 0, fmt.Errorf("failed to list artifact versions: %w", err)
		}
		prefix, latest, ok := latestVersion(found)
		if !ok {
			return nil, "", nil, 0, fmt.Errorf("artifact not found: %w", fs.ErrNotExist)
		}
		prefixes, version = prefixes[slices.Index(prefixes, prefix):], latest
	}

	var name string
	for _, prefix := range prefixes {
		name = blobName(prefix, version)
		blob := s.bucket.object(name)
		attrs, err := blob.attrs(ctx)
		if err == nil {
			return blob, name, attrs, version, nil
		}
		if !errors.Is(err, storage.ErrObjectNotExist) {
			return nil, "", nil, 0, fmt.Errorf("could not get blob attributes: %w", err)
		}
	}
	return nil, "", nil, 0, fmt.Errorf("artifact version %d not found: %w", version, fs.ErrNotExist)
}

// List implements [artifact.Service].
func (s *gcsService) List(ctx context.Context, req *artifact.ListRequest) (*artifact.ListResponse, error) {
	if err := req.Validate(); err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}
	appName, userID, sessionID := req.AppName, req.UserID, req.SessionID
	if err := checkNames(appName, userID, sessionID, ""); err != nil {
		return nil, err
	}
	set := map[string]bool{}
	for _, scope := range []struct {
		session, namePrefix string
		userScope           bool
	}{
		{session: sessionID},
		{session: "user", namePrefix: "user:", userScope: true},
	} {
		escapedDir := buildSessionPrefix(escapeSegment(appName), escapeSegment(userID), escapeSegment(scope.session))
		legacyDir := buildSessionPrefix(appName, userID, scope.session)
		add := func(f string, ok bool) {
			if ok && fileHasUserNamespace(f) == scope.userScope {
				set[f] = true
			}
		}
		addLegacy := func(name string) {
			f, ok := legacyFileName(name, legacyDir)
			if !ok {
				return
			}
			if s.skipLegacy(appName, userID, scope.session, f) {
				return
			}
			add(f, true)
		}
		var err error
		switch {
		case s.skipLegacy(appName, userID, scope.session):
			err = s.forEachObject(ctx, escapedDir+scope.namePrefix, func(name string) {
				add(escapedFileName(name))
			})
		case escapedDir == legacyDir:
			// One listing covers both layouts. Legacy filenames containing "/"
			// or "~" can sit here even under plain IDs, so a name that does not
			// decode is read as a legacy one.
			err = s.forEachObject(ctx, escapedDir+scope.namePrefix, func(name string) {
				if f, ok := escapedFileName(name); ok {
					add(f, true)
					return
				}
				addLegacy(name)
			})
		default:
			err = s.forEachObject(ctx, escapedDir+scope.namePrefix, func(name string) {
				add(escapedFileName(name))
			})
			if err == nil {
				err = s.forEachObject(ctx, legacyDir+scope.namePrefix, addLegacy)
			}
		}
		if err != nil {
			return nil, fmt.Errorf("failed to list artifacts: %w", err)
		}
	}
	filenames := slices.Sorted(maps.Keys(set))
	return &artifact.ListResponse{FileNames: filenames}, nil
}

// escapedFileName returns the decoded filename of an object named in the
// escaped layout. It reports false for any other name: one without exactly
// five segments, with an invalid escape in its filename, with a filename New
// would reject, or whose last segment is not a version.
func escapedFileName(name string) (string, bool) {
	segments := strings.Split(name, "/")
	if len(segments) != 5 {
		return "", false
	}
	if _, ok := parseVersion(segments[4]); !ok {
		return "", false
	}
	f, ok := unescapeSegment(segments[3])
	if !ok || !isFileName(f) {
		return "", false
	}
	return f, true
}

// isFileName reports whether a filename recovered from an object name is one
// that requests accept, under the filename rules every [artifact.Service]
// shares and the checks of [validateNameFields], so List never returns a name
// no other method can use.
func isFileName(fileName string) bool {
	req := &artifact.LoadRequest{AppName: "app", UserID: "user", SessionID: "session", FileName: fileName}
	return req.Validate() == nil && validateNameFields("app", "user", "session", fileName) == nil
}

// legacyFileName returns the filename of an object named in the legacy layout
// under dir: everything between dir and a final version segment, taken as
// stored. It reports false when the name has no such parts or the filename is
// not one requests accept.
func legacyFileName(name, dir string) (string, bool) {
	rest, ok := strings.CutPrefix(name, dir)
	if !ok {
		return "", false
	}
	i := strings.LastIndexByte(rest, '/')
	if i <= 0 {
		return "", false
	}
	if _, ok := parseVersion(rest[i+1:]); !ok || !isFileName(rest[:i]) {
		return "", false
	}
	return rest[:i], true
}

// forEachObject calls fn with the name of every object under prefix.
func (s *gcsService) forEachObject(ctx context.Context, prefix string, fn func(name string)) error {
	query := &storage.Query{Prefix: prefix}
	if err := query.SetAttrSelection([]string{"Name"}); err != nil {
		return fmt.Errorf("error setting query attribute selection: %w", err)
	}
	it := s.bucket.objects(ctx, query)
	for {
		blob, err := it.next()
		if err == iterator.Done {
			return nil
		}
		if err != nil {
			return fmt.Errorf("error iterating blobs: %w", err)
		}
		fn(blob.Name)
	}
}

// prefixVersions holds the versions found under one artifact prefix.
type prefixVersions struct {
	prefix   string
	versions []int64
}

// versions lists the versions of an artifact under each prefix it is read
// from, in the order of [gcsService.artifactPrefixes]. It does not fail when
// there are none.
func (s *gcsService) versions(ctx context.Context, appName, userID, sessionID, fileName string) ([]prefixVersions, error) {
	_, readPrefixes := s.artifactPrefixes(appName, userID, sessionID, fileName)
	found := make([]prefixVersions, 0, len(readPrefixes))
	for _, prefix := range readPrefixes {
		versions, err := s.listVersions(ctx, prefix)
		if err != nil {
			return nil, err
		}
		found = append(found, prefixVersions{prefix: prefix, versions: versions})
	}
	return found, nil
}

// listVersions returns the versions stored directly under prefix. An object
// counts only when the rest of its name after prefix is one segment holding a
// version, so a deeper object, such as one that belongs to a filename or ID
// containing "/", is never taken for a version of this artifact.
func (s *gcsService) listVersions(ctx context.Context, prefix string) ([]int64, error) {
	// The delimiter makes Cloud Storage roll deeper objects up into prefixes
	// instead of listing each one.
	query := &storage.Query{Prefix: prefix, Delimiter: "/"}
	if err := query.SetAttrSelection([]string{"Name"}); err != nil {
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
		version, ok := parseVersion(strings.TrimPrefix(blob.Name, prefix))
		if !ok {
			continue
		}
		versions = append(versions, version)
	}
	return versions, nil
}

// latestVersion returns the highest version in found and the prefix holding
// it, preferring the earliest prefix on a tie. It reports false when found
// holds no versions.
func latestVersion(found []prefixVersions) (string, int64, bool) {
	var (
		prefix string
		latest int64
		ok     bool
	)
	for _, f := range found {
		for _, v := range f.versions {
			if !ok || v > latest {
				prefix, latest, ok = f.prefix, v, true
			}
		}
	}
	return prefix, latest, ok
}

// Versions implements [artifact.Service] and returns an error if no versions are found.
func (s *gcsService) Versions(ctx context.Context, req *artifact.VersionsRequest) (*artifact.VersionsResponse, error) {
	if err := req.Validate(); err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}
	appName, userID, sessionID, fileName := req.AppName, req.UserID, req.SessionID, req.FileName
	if err := checkNames(appName, userID, sessionID, fileName); err != nil {
		return nil, err
	}
	found, err := s.versions(ctx, appName, userID, sessionID, fileName)
	if err != nil {
		return nil, err
	}
	var versions []int64
	for _, f := range found {
		versions = append(versions, f.versions...)
	}
	slices.Sort(versions)
	versions = slices.Compact(versions)
	if len(versions) == 0 {
		return nil, fmt.Errorf("artifact not found: %w", fs.ErrNotExist)
	}
	return &artifact.VersionsResponse{Versions: versions}, nil
}

// GetArtifactVersion implements [artifact.Service] and returns the metadata for a specific version.
func (s *gcsService) GetArtifactVersion(ctx context.Context, req *artifact.GetArtifactVersionRequest) (*artifact.GetArtifactVersionResponse, error) {
	err := req.Validate()
	if err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}
	appName, userID, sessionID, fileName := req.AppName, req.UserID, req.SessionID, req.FileName
	if err := checkNames(appName, userID, sessionID, fileName); err != nil {
		return nil, err
	}
	if req.Version < 0 {
		return nil, fmt.Errorf("artifact version %d not found: %w", req.Version, fs.ErrNotExist)
	}
	_, blobName, attrs, version, err := s.findVersion(ctx, appName, userID, sessionID, fileName, req.Version)
	if err != nil {
		return nil, err
	}

	// Always the gs:// form, matching adk-python's GCS artifact service. The
	// object's MediaLink is an authenticated JSON API download URL, which a
	// consumer handed the URI cannot fetch: a model given it as the file_uri of
	// a file_data part treats it as a web page and fails to read it.
	canonicalURI := fmt.Sprintf("gs://%s/%s", s.bucketName, blobName)

	customMeta := make(map[string]any)
	if attrs.Metadata != nil {
		for k, v := range attrs.Metadata {
			customMeta[k] = v
		}
	}

	return &artifact.GetArtifactVersionResponse{
		ArtifactVersion: &artifact.ArtifactVersion{
			Version:        version,
			CanonicalURI:   canonicalURI,
			CustomMetadata: customMeta,
			CreateTime:     float64(attrs.Created.Unix()),
			MimeType:       attrs.ContentType,
		},
	}, nil
}
