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

// Package fileartifact stores versioned artifacts in a directory on the local
// filesystem, so that they outlive the process without a cloud bucket.
//
// Create a service with [New] and pass it to runner.Config.ArtifactService:
//
//	service, err := fileartifact.New(fileartifact.Config{RootDir: "./artifacts"})
//	if err != nil {
//		return err
//	}
//
// # Layout
//
// Artifacts are stored in the directory tree shared with adk-python's
// FileArtifactService:
//
//	RootDir/apps/{app}/users/{user}/sessions/{session}/artifacts/{name}/versions/{version}/
//	RootDir/apps/{app}/users/{user}/artifacts/{name}/versions/{version}/
//
// Filenames prefixed with "user:" use the second form and are shared across all
// sessions of the user (SessionID may be empty for "user:" calls and user-only
// List; if set, it is still validated). Each version directory holds the
// payload file (named after the last segment of the filename) and a
// metadata.json sidecar. Directories and files use umask-derived permissions
// (0777/0666).
//
// # Names and safety
//
// Identifiers and filenames map to relative "/"-separated directory segments
// (nested filenames such as "reports/q1.txt" are supported). Requests fail with
// [fs.ErrInvalid] before touching disk for invalid paths: non-UTF-8, null
// bytes, empty/"."/".." segments, Windows drive prefixes, whitespace-only IDs,
// reserved layout segments ("apps", "users", "sessions", "artifacts",
// "versions") in multi-segment IDs, bare "user:", backslashes or outer
// whitespace in filenames, reserved "versions" or leaf "metadata.json" in
// filenames, or (on Windows) segments ending in a space or dot or
// containing characters that are invalid in Windows filenames. On
// case-insensitive filesystems, names that fold to the same path share storage;
// on Windows, "\" and "/" in IDs also map to the same directory.
//
// Save persists Part.InlineData and Part.Text payloads (FileData is rejected;
// if both InlineData and Text are set, InlineData takes precedence). Save
// writes and fsyncs payload and metadata files inside a staging directory before
// publishing with an atomic rename, guaranteeing crash atomicity: readers always
// see either a complete version or none, and any version present after a crash
// or power loss is intact. Parent directories are not fsynced after the rename,
// so a version whose Save just returned may not survive sudden power loss.
// Abandoned staging directories from crashed saves are swept during Delete once
// they are older than 24 hours.
//
// CustomMetadata values are converted to strings with fmt.Sprint when saving
// (keys and stringified values must be valid UTF-8), matching
// [artifact.Service], and GetArtifactVersion stringifies native JSON values
// written by adk-python without float64 truncation. Load returns
// [ErrCorruptArtifact] when a stored
// version has no recorded MIME type and its payload bytes are not valid UTF-8.
// GetArtifactVersion reports "text/plain" for intact text artifacts, leaves
// MimeType empty when metadata.json is corrupt, and falls back CreateTime to
// the payload file's modification time when createTime is missing or
// unreadable. Versions returns published version numbers in ascending order and
// wraps [fs.ErrNotExist] when none exist. Delete supports removing a single
// version or all versions, and deleting a missing artifact or version is not an
// error. Operations are confined to RootDir via [os.Root] so paths and symbolic
// links cannot escape RootDir, and returned errors never include file paths or
// caller identifiers.
//
// # Interoperability
//
// Compatible on disk with adk-python's FileArtifactService (v2.7.0+ and
// v1.39.1+) via sequential handoff (stop one ADK before starting the other on
// the same RootDir). When handing off between ADKs, note that ADK Go writes
// stringified CustomMetadata values (matching gcsartifact and
// [artifact.Service]), does not filter empty application/octet-stream rewind
// tombstones as absent, lists user-scoped artifacts saved with session_id=None
// under a "user:" prefix, and adk-python v1.39.1 does not read DisplayName.
package fileartifact
