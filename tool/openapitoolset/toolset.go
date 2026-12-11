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

package openapitoolset

import (
	"fmt"
	"net/http"
	"slices"
	"strconv"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/tool"
)

// Toolset is an immutable collection of [RESTAPITool] tools parsed from an OpenAPI 3 specification.
// It implements [tool.Toolset]. On a zero-value *Toolset, Name returns "openapi_toolset",
// Tools returns (nil, nil), Tool returns (nil, false), and Unwrap returns nil.
// Safe for concurrent use after construction.
//
// Toolset does not implement [tool.AuthenticatedToolset]: listing its tools
// needs no credential, and each tool gets the credential its operation needs
// when it is called, as the package documentation describes.
type Toolset struct {
	// tools holds every tool, unprefixed and unfiltered, in spec order.
	tools []*RESTAPITool
	// inner lists tools, with Config.ToolFilter applied when set.
	inner  tool.Toolset
	prefix string
}

// New parses an OpenAPI 3 specification from cfg and returns a [Toolset].
//
// Preconditions: cfg must supply either a non-empty JSON-serializable Spec map or a non-empty SpecText.
// When Spec is non-empty, New normalizes and deep-copies it without modifying caller data and ignores SpecType.
// When Spec is empty, SpecType must be empty, SpecTypeJSON, or SpecTypeYAML, and SpecText must parse
// to a JSON/YAML object. All internal $ref pointers must be resolvable or dangling (no external $ref).
// Every operation must have a valid non-empty operationId (if the key is present) and valid
// parameters, requestBody, and 2xx response schemas.
//
// Postconditions: returns an immutable *Toolset containing one RESTAPITool per path/method in spec order.
// Colliding unprefixed tool names are disambiguated in spec order within 60 runes before ToolFilter
// and ToolNamePrefix are applied.
// A tool's auth scheme is cfg.AuthScheme when set, and otherwise the scheme the operation's security
// requirement selects (the specification's global requirement when the operation has none).
// Failures: returns (nil, err) wrapping ErrNoSpec, ErrUnsupportedSpecType, ErrInvalidSpec,
// ErrExternalRef, ErrInvalidOperation, or ErrInvalidToolConfig.
func New(cfg Config) (*Toolset, error) {
	if err := validateTLSConfig(cfg.InsecureSkipVerify, cfg.CABundlePath, cfg.TLSConfig); err != nil {
		return nil, err
	}
	if cfg.HTTPClient != nil {
		if tr, ok := cfg.HTTPClient.Transport.(*http.Transport); ok && tr == nil {
			return nil, fmt.Errorf("%w: HTTPClient.Transport is a nil *http.Transport", ErrInvalidToolConfig)
		}
	}
	spec, err := parseSpecInput(cfg)
	if err != nil {
		return nil, err
	}
	resolved, err := resolveReferences(spec)
	if err != nil {
		return nil, err
	}
	ops, err := collectOperations(sanitizeSchemaTypes(resolved), cfg.PreservePropertyNames)
	if err != nil {
		return nil, err
	}
	scheme := cloneAuthScheme(cfg.AuthScheme)
	cred := cloneAuthCredential(cfg.AuthCredential)
	tlsCfg := cloneTLSConfig(cfg.TLSConfig)
	saCache := newServiceAccountCache()
	tools := make([]*RESTAPITool, 0, len(ops))
	for _, op := range ops {
		t := newRESTAPITool(op.name, op.description, op.endpoint, op.op, op.details)
		t.authScheme = op.scheme
		if scheme != nil {
			t.authScheme = scheme
		}
		t.authCredential = cred
		t.credKey = cfg.CredentialKey
		t.saCache = saCache
		t.httpClient = cfg.HTTPClient
		t.headerProvider = cfg.HeaderProvider
		t.allowPrivateNetworkAccess = cfg.AllowPrivateNetworkAccess
		t.lookupHost = cfg.LookupHost
		t.proxy = cfg.Proxy
		t.insecureSkipVerify = cfg.InsecureSkipVerify
		t.caBundlePath = cfg.CABundlePath
		t.tlsConfig = tlsCfg
		tools = append(tools, t)
	}
	disambiguateToolNames(tools)
	var inner tool.Toolset = &specToolset{tools: tools}
	if cfg.ToolFilter != nil {
		inner = tool.FilterToolset(inner, cfg.ToolFilter)
	}
	return &Toolset{tools: tools, inner: inner, prefix: cfg.ToolNamePrefix}, nil
}

// toolsetName is the name of every Toolset.
const toolsetName = "openapi_toolset"

// Name returns "openapi_toolset". Safe for concurrent use.
func (s *Toolset) Name() string {
	return toolsetName
}

// Tools returns the tools selected by Config.ToolFilter (evaluated on unprefixed names via
// [tool.FilterToolset]) and prefixed by Config.ToolNamePrefix ("<prefix>_<name>", without
// re-truncating at 60 runes), in spec order. Prefixed entries are shallow copies of the
// underlying *RESTAPITool whose Name(), Declaration().Name, User-Agent, and error text all
// carry the prefixed name. Returns a new slice on each call, or (nil, nil) on a zero-value
// *Toolset. Safe for concurrent use.
func (s *Toolset) Tools(ctx agent.ReadonlyContext) ([]tool.Tool, error) {
	if s == nil || s.inner == nil {
		return nil, nil
	}
	tools, err := s.inner.Tools(ctx)
	if err != nil {
		return nil, err
	}
	if s.prefix == "" {
		return slices.Clone(tools), nil
	}
	out := make([]tool.Tool, 0, len(tools))
	for _, tl := range tools {
		if rt, ok := tl.(*RESTAPITool); ok {
			// Each tool is renamed on a copy, so the tool reports the prefixed
			// name in its User-Agent and error messages too.
			cp := *rt
			cp.name = s.prefix + "_" + rt.name
			tl = &cp
		}
		out = append(out, tl)
	}
	return out, nil
}

// Tool returns the first [RESTAPITool] in the toolset's unprefixed, unfiltered listing
// whose Name() equals name, or (nil, false) when no tool matches or on a zero-value *Toolset.
// Safe for concurrent use.
func (s *Toolset) Tool(name string) (*RESTAPITool, bool) {
	if s == nil {
		return nil, false
	}
	for _, t := range s.tools {
		if t.name == name {
			return t, true
		}
	}
	return nil, false
}

// Unwrap returns the unprefixed inner toolset (with Config.ToolFilter applied if set),
// or nil on a zero-value *Toolset. Safe for concurrent use.
func (s *Toolset) Unwrap() tool.Toolset {
	if s == nil {
		return nil
	}
	return s.inner
}

// specToolset lists a specification's tools under their unprefixed names.
type specToolset struct {
	tools []*RESTAPITool
}

func (s *specToolset) Name() string { return toolsetName }

func (s *specToolset) Tools(agent.ReadonlyContext) ([]tool.Tool, error) {
	out := make([]tool.Tool, len(s.tools))
	for i, t := range s.tools {
		out[i] = t
	}
	return out, nil
}

// disambiguateToolNames renames colliding tools in-place within maxToolNameLen
// runes, skipping both already-assigned names and all initial truncated names
// reserved by tools in the specification.
func disambiguateToolNames(tools []*RESTAPITool) {
	reserved := make(map[string]bool, len(tools))
	for _, t := range tools {
		reserved[t.name] = true
	}
	assigned := make(map[string]bool, len(tools))
	for _, t := range tools {
		if assigned[t.name] {
			base := t.name
			for n := 2; ; n++ {
				suffix := "_" + strconv.Itoa(n)
				candidate := truncateRunes(base, maxToolNameLen-len(suffix)) + suffix
				if !assigned[candidate] && !reserved[candidate] {
					t.name = candidate
					break
				}
			}
		}
		assigned[t.name] = true
	}
}
