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

package skill

import (
	"context"
	"fmt"
	"io"
	"path"
	"slices"
	"strings"
	"sync/atomic"
)

const maxResourceSize = 10 * 1024 * 1024 // 10MB

// readCapped reads r to the end, up to maxResourceSize bytes. A longer stream
// is an error.
func readCapped(r io.Reader) ([]byte, error) {
	data, err := io.ReadAll(io.LimitReader(r, maxResourceSize+1))
	if err != nil {
		return nil, fmt.Errorf("read resource: %w", err)
	}
	if len(data) > maxResourceSize {
		return nil, fmt.Errorf("resource exceeds %d bytes limit", maxResourceSize)
	}
	return data, nil
}

type completePreloadSnapshot struct {
	source *inMemorySource
	// resources maps skill name -> cleaned resource path -> typed Resource.
	resources map[string]map[string]Resource
}

// completePreloadSource serves every call from an in-memory copy of base's
// skills, which reload replaces as a whole.
type completePreloadSource struct {
	base    Source
	preload atomic.Pointer[completePreloadSnapshot]
}

// WithCompletePreloadSource returns a Source proxy that wraps the given source
// and fully preloads all skill data (Frontmatters, Instructions, and Resources)
// into memory upon creation.
// This offers the fastest access speed after initialization, at the expense of
// higher initial load time and memory usage.
// Additionally, 'reload' callback is returned: calling it actualizes data by
// loading all the data anew.
//
// Resources are loaded with [ReadResource]: a source that implements
// [ResourceReader] keeps each resource's kind, which the returned Source also
// reports through ReadResource, and a source that only streams bytes is
// limited to 10 MiB per resource.
//
// NOTE: source.ListResources must list all resources for subpath ".".
func WithCompletePreloadSource(ctx context.Context, source Source) (Source, func(context.Context) error, error) {
	s := &completePreloadSource{base: source}
	if err := s.reload(ctx); err != nil {
		return nil, nil, err
	}
	return s, s.reload, nil
}

func (s *completePreloadSource) ListFrontmatters(ctx context.Context) ([]*Frontmatter, error) {
	return s.preload.Load().source.ListFrontmatters(ctx)
}

func (s *completePreloadSource) LoadFrontmatter(ctx context.Context, name string) (*Frontmatter, error) {
	return s.preload.Load().source.LoadFrontmatter(ctx, name)
}

func (s *completePreloadSource) LoadInstructions(ctx context.Context, name string) (string, error) {
	return s.preload.Load().source.LoadInstructions(ctx, name)
}

func (s *completePreloadSource) LoadResource(ctx context.Context, name, resourcePath string) (io.ReadCloser, error) {
	resource, err := s.resource(name, resourcePath)
	if err != nil {
		return nil, err
	}
	return io.NopCloser(strings.NewReader(resource.Text())), nil
}

func (s *completePreloadSource) ReadResource(ctx context.Context, name, resourcePath string) (Resource, error) {
	return s.resource(name, resourcePath)
}

func (s *completePreloadSource) resource(name, resourcePath string) (Resource, error) {
	snap := s.preload.Load()
	skillResources, ok := snap.resources[name]
	if !ok {
		return Resource{}, fmt.Errorf("%w: %q", ErrSkillNotFound, name)
	}
	cleanPath := path.Clean(resourcePath)
	resource, ok := skillResources[cleanPath]
	if !ok {
		return Resource{}, fmt.Errorf("%w: %q", ErrResourceNotFound, cleanPath)
	}
	return resource, nil
}

func (s *completePreloadSource) ListResources(ctx context.Context, name, subpath string) ([]string, error) {
	return s.preload.Load().source.ListResources(ctx, name, subpath)
}

func (s *completePreloadSource) reload(ctx context.Context) error {
	frontmatters, err := s.base.ListFrontmatters(ctx)
	if err != nil {
		return fmt.Errorf("list frontmatters: %w", err)
	}
	frontmatters = slices.Clone(frontmatters)
	slices.SortFunc(frontmatters, func(a, b *Frontmatter) int {
		return strings.Compare(a.Name, b.Name)
	})

	skills := make([]InMemorySkill, 0, len(frontmatters))
	typedBySkill := make(map[string]map[string]Resource, len(frontmatters))
	for i, frontmatter := range frontmatters {
		if err := ctx.Err(); err != nil {
			return err
		}

		// The frontmatters are sorted by name, so a repeated name follows
		// its first use.
		if i > 0 && frontmatters[i-1].Name == frontmatter.Name {
			return fmt.Errorf("%w: %q", ErrDuplicateSkill, frontmatter.Name)
		}

		instructions, err := s.base.LoadInstructions(ctx, frontmatter.Name)
		if err != nil {
			return fmt.Errorf("load instructions for skill %q: %w", frontmatter.Name, err)
		}

		resourcePaths, err := s.base.ListResources(ctx, frontmatter.Name, ".")
		if err != nil {
			return fmt.Errorf("list resources for skill %q: %w", frontmatter.Name, err)
		}

		// resourceKeys records cleaned paths for inMemorySource.ListResources
		// without duplicating resource bytes; typed holds the actual content
		// and kind.
		resourceKeys := make(map[string][]byte, len(resourcePaths))
		typed := make(map[string]Resource, len(resourcePaths))
		for _, resourcePath := range resourcePaths {
			if err := ctx.Err(); err != nil {
				return err
			}
			// Bases that only stream bytes are read with the size limit of
			// ReadResource; a ResourceReader base keeps each resource's kind.
			resource, err := ReadResource(ctx, s.base, frontmatter.Name, resourcePath)
			if err != nil {
				return fmt.Errorf("resource path %q in skill %q: %w", resourcePath, frontmatter.Name, err)
			}
			cleanPath := path.Clean(resourcePath)
			resourceKeys[cleanPath] = nil
			typed[cleanPath] = resource
		}

		skills = append(skills, InMemorySkill{
			Frontmatter:  frontmatter,
			Instructions: instructions,
			Resources:    resourceKeys,
		})
		typedBySkill[frontmatter.Name] = typed
	}

	s.preload.Store(&completePreloadSnapshot{
		source:    newInMemorySource(skills),
		resources: typedBySkill,
	})
	return nil
}
