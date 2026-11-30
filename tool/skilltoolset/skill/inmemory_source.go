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
	"maps"
	"path"
	"slices"
	"strings"
)

type skillsSource struct {
	skills map[string]*inMemorySkill
	// names lists the skill names in the order given to NewSourceFromSkills.
	names []string
}

// NewSourceFromSkills returns a Source, and ResourceReader, over skills held in memory.
//
// Every skill's frontmatter must pass [Validate] and every name must be unique.
// The first skill that fails validation gives an error that names the skill
// and wraps [ErrInvalidFrontmatter] and the validation error; a repeated name
// gives an error that wraps [ErrDuplicateSkill]. No source is returned on
// error. Zero skills give a valid empty source. ListFrontmatters lists the
// skills in the order given.
//
// The source copies each Skill and its three resource maps, so later changes
// to those maps do not show in it. It does not copy the values nested in a
// frontmatter: the caller must not modify a frontmatter's Metadata map or
// AllowedTools slice after the call. The source is immutable and safe for
// concurrent use.
//
// A resource path is the directory prefix "references/", "assets/" or
// "scripts/" followed by the exact key of [Resources]; the path is not
// cleaned, so "references/./a.md" does not find the key "a.md". Any other
// prefix gives [ErrInvalidResourcePath], a missing key [ErrResourceNotFound],
// and an unknown skill [ErrSkillNotFound], which is checked first. A script
// is read as a text resource of its source. ListResources returns sorted
// paths with their prefixes.
func NewSourceFromSkills(skills ...Skill) (Source, error) {
	byName := make(map[string]*inMemorySkill, len(skills))
	names := make([]string, 0, len(skills))
	for _, s := range skills {
		name := s.Frontmatter.Name
		if err := Validate(&s.Frontmatter); err != nil {
			return nil, fmt.Errorf("skill %q: %w: %w", name, ErrInvalidFrontmatter, err)
		}
		if _, exists := byName[name]; exists {
			return nil, fmt.Errorf("%w: %q", ErrDuplicateSkill, name)
		}
		s.Resources = Resources{
			References: maps.Clone(s.Resources.References),
			Assets:     maps.Clone(s.Resources.Assets),
			Scripts:    maps.Clone(s.Resources.Scripts),
		}
		byName[name] = &inMemorySkill{Skill: s, resourcePaths: resourcePaths(s.Resources)}
		names = append(names, name)
	}
	return &skillsSource{skills: byName, names: names}, nil
}

func (s *skillsSource) ListFrontmatters(ctx context.Context) ([]*Frontmatter, error) {
	frontmatters := make([]*Frontmatter, 0, len(s.names))
	for _, name := range s.names {
		frontmatter := s.skills[name].Frontmatter
		frontmatters = append(frontmatters, &frontmatter)
	}
	return frontmatters, nil
}

func (s *skillsSource) LoadFrontmatter(ctx context.Context, name string) (*Frontmatter, error) {
	sk, err := s.skill(name)
	if err != nil {
		return nil, err
	}
	frontmatter := sk.Frontmatter
	return &frontmatter, nil
}

func (s *skillsSource) LoadInstructions(ctx context.Context, name string) (string, error) {
	sk, err := s.skill(name)
	if err != nil {
		return "", err
	}
	return sk.Instructions, nil
}

func (s *skillsSource) ListResources(ctx context.Context, name, subpath string) ([]string, error) {
	sk, err := s.skill(name)
	if err != nil {
		return nil, err
	}
	cleanPath := path.Clean(subpath)
	if cleanPath == "." {
		return slices.Clone(sk.resourcePaths), nil
	}
	switch dir, _, _ := strings.Cut(cleanPath, "/"); dir {
	case "references", "assets", "scripts":
	default:
		return nil, fmt.Errorf("%w: %q", ErrInvalidResourcePath, subpath)
	}
	var result []string
	for _, resourcePath := range sk.resourcePaths {
		if resourcePath == cleanPath || strings.HasPrefix(resourcePath, cleanPath+"/") {
			result = append(result, resourcePath)
		}
	}
	return result, nil
}

func (s *skillsSource) LoadResource(ctx context.Context, name, resourcePath string) (io.ReadCloser, error) {
	resource, err := s.ReadResource(ctx, name, resourcePath)
	if err != nil {
		return nil, err
	}
	return io.NopCloser(strings.NewReader(resource.content)), nil
}

func (s *skillsSource) ReadResource(ctx context.Context, name, resourcePath string) (Resource, error) {
	sk, err := s.skill(name)
	if err != nil {
		return Resource{}, err
	}
	dir, key, hasSlash := strings.Cut(resourcePath, "/")
	if !hasSlash {
		return Resource{}, fmt.Errorf("%w: %q", ErrInvalidResourcePath, resourcePath)
	}
	var resource Resource
	var found bool
	switch dir {
	case "references":
		resource, found = sk.Resources.References[key]
	case "assets":
		resource, found = sk.Resources.Assets[key]
	case "scripts":
		var script Script
		script, found = sk.Resources.Scripts[key]
		resource = TextResource(script.Src)
	default:
		return Resource{}, fmt.Errorf("%w: %q", ErrInvalidResourcePath, resourcePath)
	}
	if !found {
		return Resource{}, fmt.Errorf("%w: %q", ErrResourceNotFound, resourcePath)
	}
	return resource, nil
}

func (s *skillsSource) skill(name string) (*inMemorySkill, error) {
	sk, ok := s.skills[name]
	if !ok {
		return nil, fmt.Errorf("%w: %q", ErrSkillNotFound, name)
	}
	return sk, nil
}

type inMemorySkill struct {
	Skill
	// resourcePaths lists the paths of all resources, with their directory
	// prefixes, in sorted order.
	resourcePaths []string
}

func resourcePaths(r Resources) []string {
	paths := make([]string, 0, len(r.References)+len(r.Assets)+len(r.Scripts))
	for key := range r.References {
		paths = append(paths, "references/"+key)
	}
	for key := range r.Assets {
		paths = append(paths, "assets/"+key)
	}
	for key := range r.Scripts {
		paths = append(paths, "scripts/"+key)
	}
	slices.Sort(paths)
	return paths
}
