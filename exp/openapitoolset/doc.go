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

// Package openapitoolset turns an OpenAPI 3 spec into tools: a [Toolset] with
// one [RESTAPITool] per operation, which an agent offers to its model like any
// other tools. It is a port of adk-python's OpenAPIToolset and RestApiTool, and
// names the tools and their arguments the same way, except as listed below, so
// a spec gives the model the same function declarations in both.
//
// This package is experimental; its API and behavior may change or be removed
// in a later version without notice.
//
// Calling a tool sends the HTTP request to the spec's first server URL and
// returns the decoded response. The toolset does not authenticate requests:
// the spec's security requirements and schemes are ignored. A caller that
// needs a credential adds it in [Config.HTTPClient]'s transport or through
// [Config.HeaderProvider].
//
// A toolset is made from the spec text and given to an agent:
//
//	tools, err := openapitoolset.New(openapitoolset.Config{
//		Spec: specYAML,
//		HTTPClient: &http.Client{
//			Timeout: time.Minute,
//			// Required: refuse redirects, as adk-python does.
//			CheckRedirect: func(*http.Request, []*http.Request) error {
//				return http.ErrUseLastResponse
//			},
//		},
//	})
//	if err != nil {
//		return err
//	}
//	a, err := llmagent.New(llmagent.Config{
//		Name:     "calendar_agent",
//		Model:    model,
//		Toolsets: []tool.Toolset{tools},
//	})
//
// A single operation can be used without the spec around it, through
// [NewRESTAPITool].
//
// Where this package differs from adk-python:
//
//   - The spec is read with kin-openapi
//     ([github.com/getkin/kin-openapi/openapi3]), which takes JSON or YAML
//     text without a format argument and resolves local $ref references. A
//     reference that points at nothing is an error, where adk-python leaves it
//     in place. A schema that refers back to one it is nested in is cut at the
//     repeat and becomes the empty schema.
//   - A document whose "openapi" version kin-openapi does not know as 3.0,
//     3.1 or 3.2 is an error: a Swagger 2.0 spec, a document without a
//     version, or a newer release kin-openapi does not list yet. adk-python
//     reads any document as OpenAPI 3, which drops a Swagger spec's parameter
//     types, host and body parameters.
//   - A spec is refused when reading it would cost more than these limits
//     allow, so that a small spec cannot exhaust memory or time: its objects
//     and arrays may nest at most 64 levels deep; its YAML aliases may add at
//     most 100,000 nodes or 1 MiB of keys and values when expanded; and the
//     argument schemas of the whole spec, with their references inlined, may
//     hold at most 100,000 nodes or 16 MiB of keywords together. Real specs
//     use a small fraction of each. adk-python has none of these limits.
//   - A local $ref must name a whole component, as
//     #/components/schemas/Pet, and may not point inside one, into paths or
//     into an extension. OpenAPI 3.1's components/pathItems does not count,
//     since kin-openapi keeps it as untyped data. kin-openapi decodes the untyped data such a $ref can
//     reach anew for each reference, which a small spec can make take minutes;
//     adk-python follows any local JSON pointer. Real specs refer to whole
//     components only.
//   - [RESTAPITool.Operation] leaves the operation's $ref references in place,
//     where adk-python inlines them.
//   - A cookie parameter whose value has a '"', ';', '\', control or
//     non-ASCII character is an error the model sees, where adk-python sends
//     it raw and a ';' adds a cookie.
//   - In a multipart/form-data body, a file is sent as one, an object as JSON,
//     an array as one part per item, and anything else as a plain field. An
//     encoding with explode set to false joins an object or array with commas,
//     but not a list of files. adk-python sends every property as a file, and
//     fails on one that is not a string.
//   - A 2xx response body larger than 10 MiB is not read; the model gets an
//     error instead. adk-python reads the whole body.
//   - A JSON number in a 2xx response that a float64 cannot hold without
//     losing a digit is returned as a string of its digits, such as
//     "1730000000000000001" or "1e400", because the session services store a
//     tool result as JSON read back into float64s. adk-python returns a
//     Python int, exact, or infinity for a number beyond the float64 range.
//   - Security schemes are not applied, where adk-python authenticates with
//     them and can start an interactive OAuth2 flow.
//   - [Config.SpecMap] has no key order, so its keys are taken in sorted
//     order, where a Python dict keeps the order it was built in.
//   - An argument whose snake_case name is a Python keyword, such as "from"
//     or "class", keeps that name, where adk-python prefixes it with
//     "param_". The names are map keys here, not Python identifiers.
//   - The properties of a declaration's parameter schema are a Go map, so
//     they are written in sorted order rather than in the order of the spec.
//   - The prefix of [Config.ToolNamePrefix] is applied by [Toolset.Tools].
//     adk-python applies it in a wrapper around the toolset, which ADK Go
//     does not have.
//   - An operation with two header parameters that differ only in case is an
//     error, where adk-python sends both values. A header parameter named
//     User-Agent in any case replaces the tool's default User-Agent when the
//     model gives a value; adk-python does so only for the exact name and
//     otherwise sends both. A call in which two exploded object
//     query parameters produce the same key is an error the model sees,
//     where adk-python sends the value of the argument it reads last.
//   - adk-python logs each tool it makes; this package logs nothing.
//   - Every tool is sent to the first server at the root of the spec. The
//     servers a path item or an operation declares are ignored, where
//     adk-python sends the operation to the nearest of them, resolved against
//     the enclosing one. To call such an operation on its own server, make
//     its tool with [NewRESTAPITool] and that server as [Endpoint.BaseURL],
//     or split the spec so that each part has its server at the root.
//   - There is no allow_private_network_access, and requests are not checked
//     against private, loopback or metadata targets. Restrict egress in
//     [Config.HTTPClient] instead. adk-python resolves the host and pins the
//     address it checked; Go cannot swap the dialer inside a caller's
//     RoundTripper, so doing the same would mean replacing the caller's
//     transport, which [Config.HTTPClient] promises to use as given.
//     tool/mcptoolset and agent/remoteagent leave egress to the caller too.
//   - An OpenAPI 3.2 query operation gets a tool, sent with the QUERY
//     method, where adk-python ignores it. Custom methods in a 3.2 path
//     item's additionalOperations get none, in both.
//   - adk-python never follows redirects. Here [Config.HTTPClient] must set
//     CheckRedirect, and redirects are followed as it decides; returning
//     [http.ErrUseLastResponse] matches adk-python.
package openapitoolset
