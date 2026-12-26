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

package fileartifact

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"slices"
	"strings"
	"unicode/utf8"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/artifact/fileartifact/internal/layout"
	"google.golang.org/adk/v2/artifact/fileartifact/internal/store"
	"google.golang.org/adk/v2/platform"
)

// ErrCorruptArtifact is returned by Load when a stored version has no recorded
// MIME type (a text artifact or damaged metadata.json) and its payload bytes
// are not valid UTF-8. It is always wrapped; test with [errors.Is].
var ErrCorruptArtifact = errors.New("corrupt artifact")

// Config configures a filesystem artifact service.
type Config struct {
	// RootDir is the directory that holds the artifacts. It must not be empty.
	// New creates it when missing and resolves it to an absolute path with
	// symbolic links followed (a dangling symlink target is not created).
	// A leading "~" is treated literally, not expanded.
	RootDir string
}

// New returns an artifact service that stores its data under cfg.RootDir.
//
// The service keeps no file open between calls. On Unix, it is safe for
// concurrent use by multiple ADK Go instances and processes sharing RootDir on
// a local filesystem; on Windows, a concurrent Delete may fail with a
// permission error while another reader holds an open handle inside the deleted
// version directory.
func New(cfg Config) (artifact.Service, error) {
	// Unlike adk-python's FileArtifactService (which resolves Path("") to CWD,
	// expands "~", and creates dangling symlink targets), New rejects an empty
	// RootDir, treats "~" literally, and refuses dangling root symlinks to
	// match Go's os/filepath conventions and prevent accidental writes.
	if cfg.RootDir == "" {
		return nil, fmt.Errorf("%w: artifact root directory is required", fs.ErrInvalid)
	}
	st, err := store.New(cfg.RootDir)
	if err != nil {
		return nil, err
	}
	return &service{store: st}, nil
}

type service struct {
	store *store.Store
}

var _ artifact.Service = (*service)(nil)

// Save implements [artifact.Service]. It persists Part.InlineData and Part.Text
// payloads (FileData is rejected). A part that sets both InlineData and Text is
// stored as InlineData, matching the Cloud Storage service.
func (s *service) Save(ctx context.Context, req *artifact.SaveRequest) (*artifact.SaveResponse, error) {
	if req == nil {
		return nil, invalid("save request is nil")
	}
	location, err := resolveLocation("save", req.AppName, req.UserID, req.SessionID, req.FileName, requiredField{"Part", req.Part == nil})
	if err != nil {
		return nil, err
	}
	// Matches artifact.SaveRequest.Validate: genai.Part.Text is a value string,
	// so empty text is indistinguishable from an unset part (unlike adk-python,
	// where artifact.text is not None accepts "").
	if req.Part.Text == "" && req.Part.InlineData == nil {
		return nil, invalid("save request: Part.InlineData or Part.Text has to be set")
	}
	data, metadata, err := prepareSave(ctx, req)
	if err != nil {
		return nil, err
	}
	version, err := s.store.Save(ctx, location, data, metadata)
	if err != nil {
		return nil, err
	}
	return &artifact.SaveResponse{Version: version}, nil
}

// Load implements [artifact.Service].
func (s *service) Load(ctx context.Context, req *artifact.LoadRequest) (*artifact.LoadResponse, error) {
	if req == nil {
		return nil, invalid("load request is nil")
	}
	location, err := resolveLocation("load", req.AppName, req.UserID, req.SessionID, req.FileName)
	if err != nil {
		return nil, err
	}
	data, metadata, err := s.store.Load(ctx, location, req.Version)
	if err != nil {
		return nil, err
	}
	var part *genai.Part
	switch {
	case metadata.MIMEType != "":
		// Do not filter empty application/octet-stream payloads as rewind
		// tombstones; ADK Go does not implement adk-python's rewind marker.
		part = &genai.Part{InlineData: &genai.Blob{Data: data, MIMEType: metadata.MIMEType, DisplayName: metadata.DisplayName}}
	case !utf8.Valid(data):
		// Without a MIME type (text artifact or corrupt metadata), non-UTF-8
		// bytes cannot be decoded as text. Unlike adk-python (which logs and
		// returns None), return ErrCorruptArtifact so callers can distinguish
		// corruption from absence without stepping back to an older version.
		return nil, fmt.Errorf("%w: artifact payload is not valid UTF-8 text", ErrCorruptArtifact)
	default:
		part = genai.NewPartFromText(string(data))
	}
	return &artifact.LoadResponse{Part: part}, nil
}

// GetArtifactVersion implements [artifact.Service].
func (s *service) GetArtifactVersion(ctx context.Context, req *artifact.GetArtifactVersionRequest) (*artifact.GetArtifactVersionResponse, error) {
	if req == nil {
		return nil, invalid("get artifact version request is nil")
	}
	location, err := resolveLocation("get artifact version", req.AppName, req.UserID, req.SessionID, req.FileName)
	if err != nil {
		return nil, err
	}
	info, err := s.store.VersionInfo(ctx, location, req.Version)
	if err != nil {
		return nil, err
	}
	// Convert every value to its string representation so metadata written by
	// adk-python with native JSON types still satisfies artifact.Service's
	// string-valued CustomMetadata contract (using json.Number from the store
	// so integers above 2^53 keep exact digits).
	custom := make(map[string]any, len(info.CustomMetadata))
	for k, v := range info.CustomMetadata {
		custom[k] = fmt.Sprint(v)
	}
	result := &artifact.ArtifactVersion{
		Version:        info.Version,
		CanonicalURI:   info.CanonicalURI,
		CustomMetadata: custom,
		CreateTime:     info.CreateTime,
	}
	// Unlike adk-python (which leaves mime_type as None for text artifacts),
	// report "text/plain" for intact text metadata to match ADK Go's other
	// artifact services. When metadata.json is corrupt, leave MimeType empty
	// instead of guessing "text/plain" (Load still decodes valid UTF-8 payloads
	// as text to match adk-python).
	if !info.CorruptMetadata {
		result.MimeType = cmp.Or(info.Metadata.MIMEType, textMIMEType)
	}
	return &artifact.GetArtifactVersionResponse{ArtifactVersion: result}, nil
}

// Versions implements [artifact.Service]. Returns an error wrapping
// [fs.ErrNotExist] when no versions exist, matching ADK Go's other artifact
// services (unlike adk-python, which returns an empty list).
func (s *service) Versions(ctx context.Context, req *artifact.VersionsRequest) (*artifact.VersionsResponse, error) {
	if req == nil {
		return nil, invalid("versions request is nil")
	}
	location, err := resolveLocation("versions", req.AppName, req.UserID, req.SessionID, req.FileName)
	if err != nil {
		return nil, err
	}
	versions, err := s.store.Versions(ctx, location)
	if err != nil {
		return nil, err
	}
	return &artifact.VersionsResponse{Versions: versions}, nil
}

// Delete implements [artifact.Service]. Unlike adk-python's delete_artifact
// (which always deletes all versions), Delete supports deleting a single
// version when req.Version is non-nil. Deleting a missing artifact or version
// is not an error.
func (s *service) Delete(ctx context.Context, req *artifact.DeleteRequest) error {
	if req == nil {
		return invalid("delete request is nil")
	}
	location, err := resolveLocation("delete", req.AppName, req.UserID, req.SessionID, req.FileName)
	if err != nil {
		return err
	}
	return s.store.Delete(ctx, location, req.Version)
}

// List implements [artifact.Service]. It returns the session's artifacts and
// the user-scoped ones, sorted. When req.SessionID is empty, it returns only
// the user-scoped artifacts. Unlike adk-python (whose os.walk silently skips
// unreadable directories), List surfaces filesystem errors such as
// [fs.ErrPermission] so callers do not mistake a partial listing for complete.
func (s *service) List(ctx context.Context, req *artifact.ListRequest) (*artifact.ListResponse, error) {
	if req == nil {
		return nil, invalid("list request is nil")
	}
	if err := checkRequired("list",
		requiredField{"AppName", req.AppName == ""},
		requiredField{"UserID", req.UserID == ""},
	); err != nil {
		return nil, err
	}
	scopes, err := layout.ResolveScopes(req.AppName, req.UserID, req.SessionID)
	if err != nil {
		return nil, err
	}
	var names []string
	for _, scope := range scopes {
		found, err := s.store.ListScope(ctx, scope)
		if err != nil {
			return nil, err
		}
		names = append(names, found...)
	}
	slices.Sort(names)
	return &artifact.ListResponse{FileNames: names}, nil
}

const (
	// Inline data without a MIME type gets a default so it stays distinct from
	// text parts, which omit mimeType in metadata.json.
	defaultMIMEType = "application/octet-stream"
	textMIMEType    = "text/plain"
)

// prepareSave validates req's payload and custom metadata and returns the
// payload bytes plus caller-derived metadata. Version and CanonicalURI are
// filled by store.Store.Save.
func prepareSave(ctx context.Context, req *artifact.SaveRequest) ([]byte, store.Metadata, error) {
	metadata := store.Metadata{
		FileName: req.FileName,
	}
	var data []byte
	if blob := req.Part.InlineData; blob != nil {
		// Nil blob.Data writes 0 bytes (matching Go slice conventions and
		// gcsartifact, unlike adk-python which rejects data=None).
		data = blob.Data
		metadata.MIMEType = cmp.Or(blob.MIMEType, defaultMIMEType)
		metadata.DisplayName = blob.DisplayName
		// encoding/json replaces invalid UTF-8 with U+FFFD instead of failing.
		if !utf8.ValidString(metadata.MIMEType) || !utf8.ValidString(metadata.DisplayName) {
			return nil, store.Metadata{}, invalid("Part.InlineData.MIMEType and Part.InlineData.DisplayName must be valid UTF-8")
		}
	} else {
		if !utf8.ValidString(req.Part.Text) {
			return nil, store.Metadata{}, invalid("Part.Text must be valid UTF-8")
		}
		data = []byte(req.Part.Text)
	}
	if len(req.CustomMetadata) > 0 {
		stringified := make(map[string]string, len(req.CustomMetadata))
		for k, v := range req.CustomMetadata {
			s := fmt.Sprint(v)
			// encoding/json replaces invalid UTF-8 with U+FFFD instead of failing.
			if !utf8.ValidString(k) || !utf8.ValidString(s) {
				return nil, store.Metadata{}, invalid("CustomMetadata keys and values must be valid UTF-8")
			}
			stringified[k] = s
		}
		customMetadata, err := json.Marshal(stringified)
		if err != nil {
			return nil, store.Metadata{}, fmt.Errorf("encode custom metadata: %w", err)
		}
		metadata.CustomMetadata = json.RawMessage(customMetadata)
	}
	seconds := float64(platform.Now(ctx).UnixMicro()) / 1e6
	metadata.CreateTime = &seconds
	return data, metadata, nil
}

// resolveLocation validates required fields and resolves an artifact location.
// fileartifact does not call req.Validate() from package artifact because that
// helper forbids "/" in filenames, requires SessionID even for "user:" /
// user-only List calls, and does not wrap fs.ErrInvalid. Empty SessionID with
// a non-"user:" filename is rejected instead of widening to user scope (unlike
// adk-python's session_id=None) so an unset string field cannot leak session
// artifacts across sessions; a non-empty SessionID on a "user:" call is still
// validated (unlike adk-python, which ignores it) to catch malformed inputs
// consistently.
func resolveLocation(op, app, user, session, fileName string, extra ...requiredField) (layout.Location, error) {
	userScoped := strings.HasPrefix(fileName, layout.UserPrefix)
	fields := append([]requiredField{
		{"AppName", app == ""},
		{"UserID", user == ""},
		{"SessionID", !userScoped && session == ""},
		{"FileName", fileName == ""},
	}, extra...)
	if err := checkRequired(op, fields...); err != nil {
		return layout.Location{}, err
	}
	return layout.ResolveLocation(app, user, session, fileName)
}

type requiredField struct {
	name    string
	missing bool
}

func checkRequired(op string, fields ...requiredField) error {
	var missing []string
	for _, f := range fields {
		if f.missing {
			missing = append(missing, f.name)
		}
	}
	if len(missing) > 0 {
		return invalid(fmt.Sprintf("%s request: missing required fields: %s", op, strings.Join(missing, ", ")))
	}
	return nil
}

// invalid returns a request-validation error wrapping [fs.ErrInvalid].
// msg must not contain caller-supplied values.
func invalid(msg string) error {
	return fmt.Errorf("%w: %s", fs.ErrInvalid, msg)
}
