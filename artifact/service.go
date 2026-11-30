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

// ErrInputValidation classifies an artifact request or an artifact reference
// that carries invalid input: a missing or malformed app name, user ID,
// session ID or file name, an unsupported part, or an artifact:// reference
// that is malformed, leaves the caller's scope or is followed too deep. The
// Validate methods of the request types, [ValidatePathSegment] and the
// in-memory service wrap it, so callers test for it with [errors.Is]. The
// messages never echo the caller's values.
var ErrInputValidation = errors.New("invalid input")

// validationError carries a message and wraps ErrInputValidation without
// changing the message: Error returns msg byte for byte.
type validationError struct {
	msg string
	err error
}

func (e *validationError) Error() string { return e.msg }
func (e *validationError) Unwrap() error { return e.err }

// invalidInput returns an error with the text msg that wraps
// ErrInputValidation.
func invalidInput(msg string) error {
	return &validationError{msg: msg, err: ErrInputValidation}
}

// validateIDs path-checks the app name, the user ID and the session ID with
// [ValidatePathSegment], in that order.
func validateIDs(appName, userID, sessionID string) error {
	if err := ValidatePathSegment(appName, "app_name"); err != nil {
		return err
	}
	if err := ValidatePathSegment(userID, "user_id"); err != nil {
		return err
	}
	return ValidatePathSegment(sessionID, "session_id")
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

// Validate checks the request: AppName, UserID, SessionID, FileName and Part
// are required, the IDs are checked with [ValidatePathSegment] in that order,
// the part must carry text or inline data, and the file name must not contain
// a path separator. Every error wraps [ErrInputValidation].
func (req *SaveRequest) Validate() error {
	return req.validate(false)
}

// validate is the shared request validation, with allowRef tolerating an
// artifact reference part. Every Service calls Validate() (allowRef false),
// which rejects a part that is neither text nor inline data; this is a shared
// contract that backends such as GCS rely on. Only the in-memory service
// understands references, so it is the sole caller that sets allowRef.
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
		return invalidInput(fmt.Sprintf("invalid save request: missing required fields: %s", strings.Join(missingFields, ", ")))
	}

	if err := validateIDs(req.AppName, req.UserID, req.SessionID); err != nil {
		return err
	}

	// A reference part carries neither Part.Text nor Part.InlineData; only the
	// in-memory service accepts one, so the content rule tolerates it there and
	// stays strict for every other caller.
	if req.Part.Text == "" && req.Part.InlineData == nil && !(allowRef && isArtifactRef(req.Part)) {
		return invalidInput("invalid save request: Part.InlineData or Part.Text has to be set")
	}

	// Validate that FileName doesn't contain path separators
	if err := validateFileName(req.FileName); err != nil {
		return err
	}
	return nil
}

// validateFileName returns an error wrapping [ErrInputValidation] when name
// contains a path separator ("/" or "\"). The error text does not contain
// name.
func validateFileName(name string) error {
	if strings.Contains(name, "/") || strings.Contains(name, "\\") {
		return invalidInput("invalid name: filename cannot contain path separators")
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

// Validate has the same field rules as [SaveRequest.Validate], without the part.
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
		return invalidInput(fmt.Sprintf("invalid load request: missing required fields: %s", strings.Join(missingFields, ", ")))
	}

	if err := validateIDs(req.AppName, req.UserID, req.SessionID); err != nil {
		return err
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

// Validate has the same field rules as [SaveRequest.Validate], without the part.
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
		return invalidInput(fmt.Sprintf("invalid delete request: missing required fields: %s", strings.Join(missingFields, ", ")))
	}

	if err := validateIDs(req.AppName, req.UserID, req.SessionID); err != nil {
		return err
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

// Validate checks the request: AppName, UserID and SessionID are required and
// are checked with [ValidatePathSegment] in that order. Every error wraps
// [ErrInputValidation].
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
		return invalidInput(fmt.Sprintf("invalid list request: missing required fields: %s", strings.Join(missingFields, ", ")))
	}
	return validateIDs(req.AppName, req.UserID, req.SessionID)
}

// ListResponse is the return type of [Service.List].
type ListResponse struct {
	FileNames []string
}

// VersionsRequest is the parameter for [Service.Versions].
type VersionsRequest struct {
	AppName, UserID, SessionID, FileName string
}

// Validate has the same field rules as [SaveRequest.Validate], without the part.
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
		return invalidInput(fmt.Sprintf("invalid versions request: missing required fields: %s", strings.Join(missingFields, ", ")))
	}

	if err := validateIDs(req.AppName, req.UserID, req.SessionID); err != nil {
		return err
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

// Validate has the same field rules as [SaveRequest.Validate], without the part.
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
		return invalidInput(fmt.Sprintf("invalid get artifact version request: missing required fields: %s", strings.Join(missingFields, ", ")))
	}

	if err := validateIDs(req.AppName, req.UserID, req.SessionID); err != nil {
		return err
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
