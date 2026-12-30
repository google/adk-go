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

// Package artifact provides a service for managing artifacts.
//
// An artifact is a file identified by an application name, a user ID, a session ID,
// and a filename. The service provides basic storage operations for artifacts,
// such as Save, Load, Delete, and List. It also supports versioning of artifacts.
package artifact

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"strings"
	"time"

	"google.golang.org/genai"
)

// Service is the artifact storage service.
type Service interface {
	// Save saves an artifact to the artifact service storage.
	// The artifact is a file identified by the app name, user ID, session ID, and fileName.
	// After saving the artifact, a revision ID is returned to identify the artifact version.
	// The first version of a new artifact is 0, and each subsequent save increments the
	// highest existing version by 1.
	// Implementations that assign versions optimistically may fail to claim one
	// while other writers save the same artifact; that failure is transient and
	// the call can be retried.
	Save(ctx context.Context, req *SaveRequest) (*SaveResponse, error)
	// Load loads an artifact from the storage.
	// The artifact is a file identified by the appName, userID, sessionID and fileName.
	// If req.Version is nil, the latest version is loaded.
	Load(ctx context.Context, req *LoadRequest) (*LoadResponse, error)
	// Delete deletes an artifact. If req.Version is nil, all versions are deleted,
	// and deleting an artifact that does not exist is not an error. If req.Version
	// is non-nil and that version does not exist, implementations may return an error.
	Delete(ctx context.Context, req *DeleteRequest) error
	// List lists all the artifact filenames within a session.
	List(ctx context.Context, req *ListRequest) (*ListResponse, error)
	// Versions lists all versions of an artifact.
	Versions(ctx context.Context, req *VersionsRequest) (*VersionsResponse, error)
	// GetArtifactVersion gets the metadata for a specific version of an artifact.
	// If req.Version is nil, metadata for the latest version is returned.
	GetArtifactVersion(ctx context.Context, req *GetArtifactVersionRequest) (*GetArtifactVersionResponse, error)
}

// requiredField is an internal type to use on validate operations
type requiredField struct {
	Name  string
	Value string
}

// SaveRequest is the parameter for [Service.Save].
type SaveRequest struct {
	AppName, UserID, SessionID, FileName string
	// Part is the artifact to store.
	Part *genai.Part

	// Below are optional fields.

	// CustomMetadata contains caller-defined metadata persisted with the artifact.
	// Service implementations must convert each value to its string representation
	// when saving it and return the value as a string.
	CustomMetadata map[string]any

	// Deprecated: Save ignores Version. Every Save creates a new version and
	// returns it in SaveResponse.Version.
	Version int64
}

// validateRequiredStrings checks a slice of fields in order.
// It returns the names of any fields with empty values, preserving the original order.
func validateRequiredStrings(fields []requiredField) []string {
	var missingFields []string
	for _, field := range fields {
		if field.Value == "" {
			missingFields = append(missingFields, field.Name)
		}
	}
	return missingFields
}

// Validate checks if the struct is valid or if it is missing fields.
// Errors caused solely by an empty or path-separated FileName wrap [fs.ErrInvalid].
func (req *SaveRequest) Validate() error {
	return req.validate(false)
}

// validate is the shared request validation, with allowRef tolerating an
// artifact reference part. Backends that forbid nested filenames and always
// require SessionID (such as the in-memory and GCS services) call Validate()
// (allowRef false), rejecting a part that is neither text nor inline data.
// Only the in-memory service understands references, so it is the sole caller
// that sets allowRef. Backends with different naming rules (such as
// artifact/fileartifact) enforce the same part requirement in their own
// validation.
func (req *SaveRequest) validate(allowRef bool) error {
	// Define the fields to check in the desired order
	fieldsToCheck := []requiredField{
		{Name: "AppName", Value: req.AppName},
		{Name: "UserID", Value: req.UserID},
		{Name: "SessionID", Value: req.SessionID},
		{Name: "FileName", Value: req.FileName},
	}

	// Use the helper function for all required string fields
	missingFields := validateRequiredStrings(fieldsToCheck)

	// Perform checks that don't fit the helper
	if req.Part == nil {
		missingFields = append(missingFields, "Part")
	}

	// If the slice has any items, it means fields were missing.
	if len(missingFields) > 0 {
		return missingRequiredFieldsError("save", missingFields)
	}

	// A reference part carries neither Part.Text nor Part.InlineData; only the
	// in-memory service accepts one, so the content rule tolerates it there and
	// stays strict for every other caller.
	if req.Part.Text == "" && req.Part.InlineData == nil && !(allowRef && isArtifactRef(req.Part)) {
		return fmt.Errorf("invalid save request: Part.InlineData or Part.Text has to be set")
	}

	// Validate that FileName doesn't contain path separators
	if err := validateFileName(req.FileName); err != nil {
		return err
	}
	return nil
}

// invalidNameError preserves the existing validation error text while matching
// fs.ErrInvalid via errors.Is so callers can distinguish invalid artifact names
// from storage or configuration errors.
type invalidNameError struct {
	msg string
}

func (e invalidNameError) Error() string { return e.msg }
func (e invalidNameError) Unwrap() error { return fs.ErrInvalid }

func missingRequiredFieldsError(kind string, missingFields []string) error {
	msg := fmt.Sprintf("invalid %s request: missing required fields: %s", kind, strings.Join(missingFields, ", "))
	if len(missingFields) == 1 && missingFields[0] == "FileName" {
		return invalidNameError{msg: msg}
	}
	return errors.New(msg)
}

func validateFileName(name string) error {
	if strings.Contains(name, "/") || strings.Contains(name, "\\") {
		return invalidNameError{msg: "invalid name: filename cannot contain path separators"}
	}
	return nil
}

// SaveResponse is the return type of [Service.Save].
type SaveResponse struct {
	Version int64
}

// LoadRequest is the parameter for [Service.Load].
type LoadRequest struct {
	AppName, UserID, SessionID, FileName string

	// Below are optional fields.

	// Version is the version to load, or nil for the latest version.
	Version *int64
}

// Validate checks if the struct is valid or if it is missing fields.
// Errors caused solely by an empty or path-separated FileName wrap [fs.ErrInvalid].
func (req *LoadRequest) Validate() error {
	// Define the fields to check in the desired order
	fieldsToCheck := []requiredField{
		{Name: "AppName", Value: req.AppName},
		{Name: "UserID", Value: req.UserID},
		{Name: "SessionID", Value: req.SessionID},
		{Name: "FileName", Value: req.FileName},
	}

	// Use the helper function for all required string fields
	missingFields := validateRequiredStrings(fieldsToCheck)

	// If the slice has any items, it means fields were missing.
	if len(missingFields) > 0 {
		return missingRequiredFieldsError("load", missingFields)
	}

	// Validate that FileName doesn't contain path separators
	if err := validateFileName(req.FileName); err != nil {
		return err
	}

	return nil
}

// LoadResponse is the return type of [Service.Load].
type LoadResponse struct {
	// Part is the artifact stored.
	Part *genai.Part
}

// DeleteRequest is the parameter for [Service.Delete].
type DeleteRequest struct {
	AppName, UserID, SessionID, FileName string

	// Below are optional fields.

	// Version is the version to delete, or nil to delete all versions.
	Version *int64
}

// Validate checks if the struct is valid or if it is missing fields.
// Errors caused solely by an empty or path-separated FileName wrap [fs.ErrInvalid].
func (req *DeleteRequest) Validate() error {
	// Define the fields to check in the desired order
	fieldsToCheck := []requiredField{
		{Name: "AppName", Value: req.AppName},
		{Name: "UserID", Value: req.UserID},
		{Name: "SessionID", Value: req.SessionID},
		{Name: "FileName", Value: req.FileName},
	}

	// Use the helper function for all required string fields
	missingFields := validateRequiredStrings(fieldsToCheck)

	// If the slice has any items, it means fields were missing.
	if len(missingFields) > 0 {
		return missingRequiredFieldsError("delete", missingFields)
	}

	// Validate that FileName doesn't contain path separators
	if err := validateFileName(req.FileName); err != nil {
		return err
	}

	return nil
}

// ListRequest is the parameter for [Service.List].
type ListRequest struct {
	AppName, UserID, SessionID string
}

// Validate checks if the struct is valid or if it is missing a field.
func (req *ListRequest) Validate() error {
	// Define the fields to check in the desired order
	fieldsToCheck := []requiredField{
		{Name: "AppName", Value: req.AppName},
		{Name: "UserID", Value: req.UserID},
		{Name: "SessionID", Value: req.SessionID},
	}

	// Use the helper function for all required string fields
	missingFields := validateRequiredStrings(fieldsToCheck)

	// If the slice has any items, it means fields were missing.
	if len(missingFields) > 0 {
		return fmt.Errorf("invalid list request: missing required fields: %s", strings.Join(missingFields, ", "))
	}
	return nil
}

// ListResponse is the return type of [Service.List].
type ListResponse struct {
	FileNames []string
}

// VersionsRequest is the parameter for [Service.Versions].
type VersionsRequest struct {
	AppName, UserID, SessionID, FileName string
}

// Validate checks if the struct is valid or if it is missing a field.
// Errors caused solely by an empty or path-separated FileName wrap [fs.ErrInvalid].
func (req *VersionsRequest) Validate() error {
	// Define the fields to check in the desired order
	fieldsToCheck := []requiredField{
		{Name: "AppName", Value: req.AppName},
		{Name: "UserID", Value: req.UserID},
		{Name: "SessionID", Value: req.SessionID},
		{Name: "FileName", Value: req.FileName},
	}

	// Use the helper function for all required string fields
	missingFields := validateRequiredStrings(fieldsToCheck)

	// If the slice has any items, it means fields were missing.
	if len(missingFields) > 0 {
		return missingRequiredFieldsError("versions", missingFields)
	}

	// Validate that FileName doesn't contain path separators
	if err := validateFileName(req.FileName); err != nil {
		return err
	}

	return nil
}

// VersionsResponse is the return type of [Service.Versions].
type VersionsResponse struct {
	Versions []int64
}

// ArtifactVersion contains metadata describing a specific version of an artifact.
// Service implementations must populate its fields as documented below.
type ArtifactVersion struct {
	Version int64

	// CanonicalURI is a stable identity for the stored payload. Implementations
	// with a native scheme should use it, such as gs:// for Google Cloud Storage;
	// other implementations should define a stable service-specific scheme. It
	// is not necessarily a download endpoint or an authenticated HTTP URL.
	CanonicalURI string

	// Implementations must return a non-nil map containing only string values.
	// It is empty when no custom metadata was saved.
	CustomMetadata map[string]any

	// CreateTime is when this artifact version was created.
	CreateTime time.Time

	// MimeType is the media type associated with the stored part. It may be empty
	// when the part was saved without a media type, or when the stored part is a
	// reference to another artifact, whose media type is only known once the
	// reference is loaded.
	MimeType string
}

// GetArtifactVersionRequest is the parameter for [Service.GetArtifactVersion].
type GetArtifactVersionRequest struct {
	AppName, UserID, SessionID, FileName string

	// Below are optional fields.

	// Version is the version to inspect, or nil for the latest version.
	Version *int64
}

// Validate checks if the struct is valid or if it is missing a field.
// Errors caused solely by an empty or path-separated FileName wrap [fs.ErrInvalid].
func (req *GetArtifactVersionRequest) Validate() error {
	// Define the fields to check in the desired order
	fieldsToCheck := []requiredField{
		{Name: "AppName", Value: req.AppName},
		{Name: "UserID", Value: req.UserID},
		{Name: "SessionID", Value: req.SessionID},
		{Name: "FileName", Value: req.FileName},
	}

	// Use the helper function for all required string fields
	missingFields := validateRequiredStrings(fieldsToCheck)

	// If the slice has any items, it means fields were missing.
	if len(missingFields) > 0 {
		return missingRequiredFieldsError("get artifact version", missingFields)
	}

	// Validate that FileName doesn't contain path separators
	if err := validateFileName(req.FileName); err != nil {
		return err
	}

	return nil
}

// GetArtifactVersionResponse is the return type of [Service.GetArtifactVersion].
type GetArtifactVersionResponse struct {
	ArtifactVersion *ArtifactVersion
}
