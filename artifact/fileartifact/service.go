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
	"bytes"
	"cmp"
	"context"
	"encoding/json"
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
// The service keeps no file open between calls and is safe for concurrent use
// by multiple ADK Go instances and processes sharing RootDir on a local
// filesystem.
func New(cfg Config) (artifact.Service, error) {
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
	store store.Store
}

var _ artifact.Service = (*service)(nil)

// Save implements [artifact.Service]. A part that has both inline data and
// text is stored as inline data, as the Cloud Storage service does.
func (s *service) Save(ctx context.Context, req *artifact.SaveRequest) (*artifact.SaveResponse, error) {
	if req == nil {
		return nil, invalid("save request is nil")
	}
	_, userScoped := strings.CutPrefix(req.FileName, layout.UserPrefix)
	if err := checkRequired("save",
		requiredField{"AppName", req.AppName == ""},
		requiredField{"UserID", req.UserID == ""},
		requiredField{"SessionID", !userScoped && req.SessionID == ""},
		requiredField{"FileName", req.FileName == ""},
		requiredField{"Part", req.Part == nil},
	); err != nil {
		return nil, err
	}
	location, err := layout.ResolveNewLocation(req.AppName, req.UserID, req.SessionID, req.FileName)
	if err != nil {
		return nil, fmt.Errorf("request validation failed: %w", err)
	}
	if req.Part.Text == "" && req.Part.InlineData == nil {
		return nil, invalid("invalid save request: Part.InlineData or Part.Text has to be set")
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
	location, err := resolveExisting("load", req.AppName, req.UserID, req.SessionID, req.FileName)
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
		part = &genai.Part{InlineData: &genai.Blob{Data: data, MIMEType: metadata.MIMEType, DisplayName: metadata.DisplayName}}
	case !utf8.Valid(data):
		// Without a MIME type (text artifact or corrupt metadata), non-UTF-8
		// bytes cannot be decoded as text. Return fs.ErrNotExist (matching
		// adk-python's None return) instead of returning corrupt text; unlike
		// missing metadata.json, Load(latest) does not step back to older versions.
		return nil, fmt.Errorf("%w: artifact payload is not valid UTF-8 text", fs.ErrNotExist)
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
	location, err := resolveExisting("get artifact version", req.AppName, req.UserID, req.SessionID, req.FileName)
	if err != nil {
		return nil, err
	}
	info, err := s.store.VersionInfo(ctx, location, req.Version)
	if err != nil {
		return nil, err
	}
	custom := info.Metadata.CustomMetadata
	if custom == nil {
		custom = map[string]any{}
	}
	result := &artifact.ArtifactVersion{
		Version:        info.Version,
		CanonicalURI:   info.CanonicalURI,
		CustomMetadata: custom,
		CreateTime:     info.CreateTime,
	}
	// When metadata.json is corrupt, leave MimeType empty instead of guessing
	// "text/plain" (Load still decodes valid UTF-8 payloads as text to match
	// adk-python).
	if !info.CorruptMetadata {
		result.MimeType = cmp.Or(info.Metadata.MIMEType, textMIMEType)
	}
	return &artifact.GetArtifactVersionResponse{ArtifactVersion: result}, nil
}

// Versions implements [artifact.Service].
func (s *service) Versions(ctx context.Context, req *artifact.VersionsRequest) (*artifact.VersionsResponse, error) {
	if req == nil {
		return nil, invalid("versions request is nil")
	}
	location, err := resolveExisting("versions", req.AppName, req.UserID, req.SessionID, req.FileName)
	if err != nil {
		return nil, err
	}
	versions, err := s.store.Versions(ctx, location)
	if err != nil {
		return nil, err
	}
	return &artifact.VersionsResponse{Versions: versions}, nil
}

// Delete implements [artifact.Service]. Deleting a version that does not
// exist is not an error.
func (s *service) Delete(ctx context.Context, req *artifact.DeleteRequest) error {
	if req == nil {
		return invalid("delete request is nil")
	}
	location, err := resolveExisting("delete", req.AppName, req.UserID, req.SessionID, req.FileName)
	if err != nil {
		return err
	}
	return s.store.Delete(ctx, location, req.Version)
}

// List implements [artifact.Service]. It returns the session's artifacts and
// the user-scoped ones, sorted. When req.SessionID is empty, it returns only
// the user-scoped artifacts.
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
		return nil, fmt.Errorf("request validation failed: %w", err)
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
	seconds := float64(platform.Now(ctx).UnixMicro()) / 1e6
	metadata := store.Metadata{
		FileName:       req.FileName,
		CustomMetadata: map[string]any{},
		CreateTime:     &seconds,
	}
	var data []byte
	if blob := req.Part.InlineData; blob != nil {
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
		// Validate JSON-serializability and deep-copy into JSON-native types.
		// TODO: Switch to encoding/json/v2.Marshal once go.mod moves to Go 1.27
		// so invalid UTF-8 inside CustomMetadata strings and TextMarshalers is
		// rejected instead of replaced with U+FFFD by encoding/json v1.
		customMetadata, err := json.Marshal(req.CustomMetadata)
		if err != nil {
			return nil, store.Metadata{}, invalid("CustomMetadata must be JSON-serializable")
		}
		// Catches raw invalid UTF-8 emitted by json.RawMessage or custom
		// json.Marshaler implementations (which v1 passes through unchanged).
		if !utf8.Valid(customMetadata) {
			return nil, store.Metadata{}, invalid("CustomMetadata must be valid UTF-8 JSON")
		}
		// UseNumber preserves exact int64 precision (> 2^53) when store.Save
		// marshals metadata.json for adk-python interop.
		dec := json.NewDecoder(bytes.NewReader(customMetadata))
		dec.UseNumber()
		if err := dec.Decode(&metadata.CustomMetadata); err != nil {
			return nil, store.Metadata{}, invalid("CustomMetadata must be valid JSON")
		}
	}
	return data, metadata, nil
}

// resolveExisting validates required fields and resolves an existing artifact
// location. fileartifact does not call req.Validate() from package artifact
// because that helper forbids "/" in filenames, requires SessionID even for
// "user:" / user-only List calls, and does not wrap fs.ErrInvalid.
func resolveExisting(op, app, user, session, fileName string) (layout.Location, error) {
	_, userScoped := strings.CutPrefix(fileName, layout.UserPrefix)
	if err := checkRequired(op,
		requiredField{"AppName", app == ""},
		requiredField{"UserID", user == ""},
		requiredField{"SessionID", !userScoped && session == ""},
		requiredField{"FileName", fileName == ""},
	); err != nil {
		return layout.Location{}, err
	}
	location, err := layout.ResolveExistingLocation(app, user, session, fileName)
	if err != nil {
		return layout.Location{}, fmt.Errorf("request validation failed: %w", err)
	}
	return location, nil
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
		return invalid(fmt.Sprintf("invalid %s request: missing required fields: %s", op, strings.Join(missing, ", ")))
	}
	return nil
}

// invalid returns a request-validation error wrapping [fs.ErrInvalid].
// msg must not contain caller-supplied values.
func invalid(msg string) error {
	return fmt.Errorf("request validation failed: %w: %s", fs.ErrInvalid, msg)
}
