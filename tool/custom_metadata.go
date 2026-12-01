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

package tool

// CustomMetadataProvider is implemented by a tool that carries free-form
// metadata for its host, such as the A2A agent card's skill security.
//
// CustomMetadata returns the tool's own map: the caller must not modify it,
// and the tool must not modify it after the tool is first used. A nil or
// empty map means no metadata. Values should be JSON-shaped (string,
// float64, bool, []any, map[string]any) or the typed values a consumer
// documents; the A2A agent card builder of server/adka2a/v2 reads the key
// "security". A tool without the method has no metadata.
//
// A tool wrapper that stands for another tool, such as the tools of
// [WithConfirmation], forwards the method through [CustomMetadata].
// functiontool.Config.CustomMetadata sets it for a function tool.
type CustomMetadataProvider interface {
	CustomMetadata() map[string]any
}

// CustomMetadata returns the metadata of t, or nil when t has none, including
// when t is nil or does not implement [CustomMetadataProvider]. It is safe for
// concurrent use when t's method is.
func CustomMetadata(t Tool) map[string]any {
	p, ok := t.(CustomMetadataProvider)
	if !ok {
		return nil
	}
	return p.CustomMetadata()
}
