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
// List). Each version directory holds the payload file (named after the last
// segment of the filename) and a metadata.json sidecar. Directories and files
// use umask-derived permissions (0777/0666).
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
// filenames, or dots/spaces-only segments (rejected on Save everywhere and on
// all operations on Windows). On case-insensitive filesystems, names that fold
// to the same path share storage.
//
// Save writes and fsyncs files in a staging directory before publishing with an
// atomic rename, so readers see a complete version or none and a version found
// after power loss is intact. CustomMetadata preserves native JSON types and
// must be JSON-serializable. Operations are confined to RootDir via [os.Root]
// so paths and symbolic links cannot escape RootDir, and returned errors never
// include file paths or caller identifiers.
//
// # Interoperability
//
// Compatible on disk with adk-python's FileArtifactService (v2.6.0+ and
// v1.39.1+) via sequential handoff (stop one ADK before starting the other on
// the same RootDir).
package fileartifact
