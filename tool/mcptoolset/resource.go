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

package mcptoolset

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"google.golang.org/adk/v2/tool"
)

// ErrResourceNotFound indicates that no resource with the requested name was
// listed by the MCP server. Callers match it with errors.Is.
var ErrResourceNotFound = errors.New("mcptoolset: resource not found")

// ResourceToolset is implemented by the toolset returned from [New] to provide
// direct access to the MCP server's resources over the toolset's managed
// sessions.
//
// All methods are safe for concurrent use and respect the lifetime of the
// toolset: calls after Close fail with [mcp.ErrConnectionClosed]. Passing a nil
// ctx runs without an identity or cancellation, as [tool.Toolset.Tools] does.
type ResourceToolset interface {
	tool.Toolset

	// ListResources returns the names of all resources available on the MCP
	// server, across all pagination pages, in server order. When zero resources
	// are listed and err is nil, it returns a non-nil empty slice ([]string{}).
	// Passing a nil ctx runs without an identity or cancellation.
	ListResources(ctx context.Context) ([]string, error)

	// GetResourceInfo returns a deep-cloned copy of the metadata of the first
	// listed resource whose Name equals name; callers may safely inspect or
	// modify the returned value and its Meta, Annotations, and Icons fields.
	// When no listed resource has Name == name, it returns an error wrapping
	// [ErrResourceNotFound]. Passing a nil ctx runs without an identity or
	// cancellation.
	GetResourceInfo(ctx context.Context, name string) (*mcp.Resource, error)

	// ReadResource resolves name via the server's resource listing and reads
	// the URI of the first matching resource, returning deep-cloned copies of
	// its content items; callers may safely inspect or modify the returned
	// elements and their Blob and Meta fields. When zero items are returned and
	// err is nil, it returns a non-nil empty slice. When no listed resource has
	// Name == name, it returns an error wrapping [ErrResourceNotFound]. Passing
	// a nil ctx runs without an identity or cancellation.
	ReadResource(ctx context.Context, name string) ([]*mcp.ResourceContents, error)
}

var _ ResourceToolset = (*set)(nil)

func resourceContext(ctx context.Context) context.Context {
	if ctx == nil {
		return identityContext{}
	}
	return ctx
}

func (s *set) ListResources(ctx context.Context) ([]string, error) {
	rc, ok := s.mcpClient.(resourceClient)
	if !ok {
		return nil, errors.New("mcptoolset: client does not support resources")
	}
	resources, err := rc.listResources(resourceContext(ctx))
	if err != nil {
		return nil, err
	}
	names := make([]string, 0, len(resources))
	for _, r := range resources {
		if r != nil {
			names = append(names, r.Name)
		}
	}
	return names, nil
}

func (s *set) findResource(ctx context.Context, name string) (resourceClient, *mcp.Resource, error) {
	rc, ok := s.mcpClient.(resourceClient)
	if !ok {
		return nil, nil, errors.New("mcptoolset: client does not support resources")
	}
	resources, err := rc.listResources(ctx)
	if err != nil {
		return nil, nil, err
	}
	for _, r := range resources {
		if r != nil && r.Name == name {
			return rc, r, nil
		}
	}
	return nil, nil, fmt.Errorf("%w: %q", ErrResourceNotFound, name)
}

func (s *set) GetResourceInfo(ctx context.Context, name string) (*mcp.Resource, error) {
	_, r, err := s.findResource(resourceContext(ctx), name)
	if err != nil {
		return nil, err
	}
	return cloneResource(r), nil
}

func (s *set) ReadResource(ctx context.Context, name string) ([]*mcp.ResourceContents, error) {
	rctx := resourceContext(ctx)
	rc, r, err := s.findResource(rctx, name)
	if err != nil {
		return nil, err
	}
	if r.URI == "" {
		return nil, fmt.Errorf("mcptoolset: resource %q has no URI", name)
	}
	contents, err := rc.readResource(rctx, r.URI)
	if err != nil {
		return nil, fmt.Errorf("failed to get resource %q from MCP server: %w", name, err)
	}
	out := make([]*mcp.ResourceContents, len(contents))
	for i, c := range contents {
		out[i] = cloneResourceContents(c)
	}
	return out, nil
}

func cloneResource(r *mcp.Resource) *mcp.Resource {
	if r == nil {
		return nil
	}
	cp := *r
	cp.Meta = cloneMeta(r.Meta)
	if r.Annotations != nil {
		ann := *r.Annotations
		ann.Audience = slices.Clone(r.Annotations.Audience)
		cp.Annotations = &ann
	}
	if r.Icons != nil {
		cp.Icons = slices.Clone(r.Icons)
		for i := range cp.Icons {
			cp.Icons[i].Sizes = slices.Clone(r.Icons[i].Sizes)
		}
	}
	return &cp
}

func cloneResourceContents(c *mcp.ResourceContents) *mcp.ResourceContents {
	if c == nil {
		return nil
	}
	cp := *c
	cp.Blob = slices.Clone(c.Blob)
	cp.Meta = cloneMeta(c.Meta)
	return &cp
}

func cloneMeta(m mcp.Meta) mcp.Meta {
	if m == nil {
		return nil
	}
	out := make(mcp.Meta, len(m))
	for k, v := range m {
		out[k] = cloneJSONValue(v)
	}
	return out
}

func cloneJSONValue(v any) any {
	switch val := v.(type) {
	case map[string]any:
		cp := make(map[string]any, len(val))
		for k, elem := range val {
			cp[k] = cloneJSONValue(elem)
		}
		return cp
	case []any:
		cp := make([]any, len(val))
		for i, elem := range val {
			cp[i] = cloneJSONValue(elem)
		}
		return cp
	case []string:
		return slices.Clone(val)
	case []byte:
		return slices.Clone(val)
	default:
		return v
	}
}
