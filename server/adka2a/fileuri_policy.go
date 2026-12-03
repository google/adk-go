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

package adka2a

import (
	"context"

	v2 "google.golang.org/adk/v2/server/adka2a/v2"
)

// FileURIPolicy decides which file URIs in incoming A2A parts reach the model.
// See [v2.FileURIPolicy]. Its methods take the parts of the v2 A2A API.
type FileURIPolicy = v2.FileURIPolicy

// FileURIRequest describes a file URI a [FileURIPolicy] is asked about.
type FileURIRequest = v2.FileURIRequest

// AllowFileURIPrefixes returns a policy that admits the URIs under one of the
// given prefixes. See [v2.AllowFileURIPrefixes].
func AllowFileURIPrefixes(prefixes ...string) (*FileURIPolicy, error) {
	return v2.AllowFileURIPrefixes(prefixes...)
}

// AllowAllFileURIs returns a policy that admits every gs, http and https URI
// and Gemini Files API name. See [v2.AllowAllFileURIs].
func AllowAllFileURIs() *FileURIPolicy {
	return v2.AllowAllFileURIs()
}

// FileURIPredicate returns a policy that admits a URI when allow returns true.
// See [v2.FileURIPredicate].
func FileURIPredicate(allow func(context.Context, FileURIRequest) bool) *FileURIPolicy {
	return v2.FileURIPredicate(allow)
}
