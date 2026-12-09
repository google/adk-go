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

package artifact

import (
	"context"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
)

// Artifacts implements Artifacts
type Artifacts struct {
	Service   artifact.Service
	AppName   string
	UserID    string
	SessionID string
}

func (a *Artifacts) Save(ctx context.Context, name string, data *genai.Part) (*artifact.SaveResponse, error) {
	return a.SaveWithMetadata(ctx, name, data, nil)
}

// SaveWithMetadata persists a new version of name under a's session scope,
// attaching customMetadata to the SaveRequest (nil or empty omits metadata).
// Backing artifact.Service implementations convert metadata values to strings
// on storage per artifact.SaveRequest.
func (a *Artifacts) SaveWithMetadata(ctx context.Context, name string, data *genai.Part, customMetadata map[string]any) (*artifact.SaveResponse, error) {
	return a.Service.Save(ctx, &artifact.SaveRequest{
		AppName:        a.AppName,
		UserID:         a.UserID,
		SessionID:      a.SessionID,
		FileName:       name,
		Part:           data,
		CustomMetadata: customMetadata,
	})
}

func (a *Artifacts) Load(ctx context.Context, name string) (*artifact.LoadResponse, error) {
	return a.Service.Load(ctx, &artifact.LoadRequest{
		AppName:   a.AppName,
		UserID:    a.UserID,
		SessionID: a.SessionID,
		FileName:  name,
	})
}

func (a *Artifacts) LoadVersion(ctx context.Context, name string, version *int64) (*artifact.LoadResponse, error) {
	return a.Service.Load(ctx, &artifact.LoadRequest{
		AppName:   a.AppName,
		UserID:    a.UserID,
		SessionID: a.SessionID,
		FileName:  name,
		Version:   version,
	})
}

func (a *Artifacts) List(ctx context.Context) (*artifact.ListResponse, error) {
	return a.Service.List(ctx, &artifact.ListRequest{
		AppName:   a.AppName,
		UserID:    a.UserID,
		SessionID: a.SessionID,
	})
}

func (a *Artifacts) Versions(ctx context.Context, name string) (*artifact.VersionsResponse, error) {
	return a.Service.Versions(ctx, &artifact.VersionsRequest{
		AppName:   a.AppName,
		UserID:    a.UserID,
		SessionID: a.SessionID,
		FileName:  name,
	})
}

func (a *Artifacts) GetArtifactVersion(ctx context.Context, name string, version int64) (*artifact.GetArtifactVersionResponse, error) {
	return a.Service.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{
		AppName:   a.AppName,
		UserID:    a.UserID,
		SessionID: a.SessionID,
		FileName:  name,
		Version:   &version,
	})
}

type versionedArtifacts interface {
	Versions(ctx context.Context, name string) (*artifact.VersionsResponse, error)
	GetArtifactVersion(ctx context.Context, name string, version int64) (*artifact.GetArtifactVersionResponse, error)
}

// Versions lists all versions of the named artifact using the backing service
// of a, unwrapping any decorator that implements Unwrap() agent.Artifacts.
func Versions(ctx context.Context, a agent.Artifacts, name string) (*artifact.VersionsResponse, error) {
	v, err := unwrapVersioned(a)
	if err != nil {
		return nil, err
	}
	return v.Versions(ctx, name)
}

// GetArtifactVersion returns the metadata for a specific version of the named
// artifact using the backing service of a, unwrapping any decorator that
// implements Unwrap() agent.Artifacts.
func GetArtifactVersion(ctx context.Context, a agent.Artifacts, name string, version int64) (*artifact.GetArtifactVersionResponse, error) {
	v, err := unwrapVersioned(a)
	if err != nil {
		return nil, err
	}
	return v.GetArtifactVersion(ctx, name, version)
}

func unwrapVersioned(parent agent.Artifacts) (versionedArtifacts, error) {
	if parent == nil {
		return nil, errArtifactServiceNotSet
	}
	for {
		switch a := parent.(type) {
		case versionedArtifacts:
			return a, nil
		case interface{ Unwrap() agent.Artifacts }:
			parent = a.Unwrap()
		default:
			return nil, unwrapUnsupportedErr()
		}
	}
}

type metadataSaver interface {
	SaveWithMetadata(ctx context.Context, name string, data *genai.Part, customMetadata map[string]any) (*artifact.SaveResponse, error)
}

// SaveWithMetadata saves data under name through a, forwarding customMetadata
// when non-empty and a implements SaveWithMetadata. It does not unwrap
// decorators so wrappers that record saves (such as EventActions.ArtifactDelta)
// are never bypassed.
func SaveWithMetadata(ctx context.Context, a agent.Artifacts, name string, data *genai.Part, customMetadata map[string]any) (*artifact.SaveResponse, error) {
	if a == nil {
		return nil, errArtifactServiceNotSet
	}
	if len(customMetadata) > 0 {
		if saver, ok := a.(metadataSaver); ok {
			return saver.SaveWithMetadata(ctx, name, data, customMetadata)
		}
	}
	return a.Save(ctx, name, data)
}

var (
	_ agent.Artifacts = (*Artifacts)(nil)
	_ metadataSaver   = (*Artifacts)(nil)
)
