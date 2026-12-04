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
	"fmt"
	"maps"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/converters"
)

// The transport keys of the media control fields. The inbound conversion
// turns each into its genai.Part field and removes it from PartMetadata.
var (
	a2aVideoMetadataKey   = ToA2AMetaKey("video_metadata")
	a2aMediaResolutionKey = ToA2AMetaKey("media_resolution")
)

// isVertexBackend reports whether part metadata must be left out of parts
// converted for backend b. Only genai.BackendGeminiAPI accepts PartMetadata;
// the genai client rejects it for Vertex AI. Every other value, including
// genai.BackendUnspecified, is treated as Vertex AI, so converted parts are
// accepted by either backend.
func isVertexBackend(b genai.Backend) bool {
	return b != genai.BackendGeminiAPI
}

// genAIPartMetadata returns the PartMetadata for a part converted from A2A
// metadata meta: nil when vertex is true or meta is empty, otherwise a
// shallow copy of meta (the caller's map is never aliased or modified).
func genAIPartMetadata(meta map[string]any, vertex bool) map[string]any {
	if vertex || len(meta) == 0 {
		return nil
	}
	return maps.Clone(meta)
}

// a2aPartMetadata returns the A2A metadata for a converted GenAI part: a
// fresh map holding adk, then every entry of partMetadata (which overwrites
// an equal key of adk). Returns nil when both are empty, so a part without
// metadata keeps a nil Metadata map.
func a2aPartMetadata(adk, partMetadata map[string]any) map[string]any {
	if len(adk) == 0 && len(partMetadata) == 0 {
		return nil
	}
	result := make(map[string]any, len(adk)+len(partMetadata))
	maps.Copy(result, adk)
	maps.Copy(result, partMetadata)
	return result
}

// mediaControlMetadata returns the transport entries for part's
// VideoMetadata and MediaResolution: each set field becomes a JSON object
// under its key. Returns nil when neither is set.
func mediaControlMetadata(part *genai.Part) (map[string]any, error) {
	var meta map[string]any
	if part.VideoMetadata != nil {
		// A pointer, so that genai's VideoMetadata.MarshalJSON writes the
		// offsets as duration strings.
		v, err := converters.ToMapStructure(part.VideoMetadata)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", a2aVideoMetadataKey, err)
		}
		meta = map[string]any{a2aVideoMetadataKey: v}
	}
	if part.MediaResolution != nil {
		v, err := converters.ToMapStructure(part.MediaResolution)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", a2aMediaResolutionKey, err)
		}
		if meta == nil {
			meta = map[string]any{}
		}
		meta[a2aMediaResolutionKey] = v
	}
	return meta, nil
}

// restoreMediaControl sets part.VideoMetadata and part.MediaResolution from
// the transport keys of meta and returns meta without the keys it read.
// A key whose value is absent or null is not read and stays in the result.
// Returns meta itself (not a copy) when no key was read.
func restoreMediaControl(meta map[string]any, part *genai.Part) (rest map[string]any, err error) {
	vm, err := mediaControlValue[genai.VideoMetadata](meta, a2aVideoMetadataKey)
	if err != nil {
		return nil, err
	}
	mr, err := mediaControlValue[genai.PartMediaResolution](meta, a2aMediaResolutionKey)
	if err != nil {
		return nil, err
	}
	if vm == nil && mr == nil {
		return meta, nil
	}

	rest = maps.Clone(meta)
	if vm != nil {
		part.VideoMetadata = vm
		delete(rest, a2aVideoMetadataKey)
	}
	if mr != nil {
		part.MediaResolution = mr
		delete(rest, a2aMediaResolutionKey)
	}
	return rest, nil
}

// mediaControlValue parses the JSON object under key into a T. It returns
// nil, with a nil error, when the value is absent or null, and an error when
// the value is not a JSON object or genai cannot parse it.
func mediaControlValue[T any](meta map[string]any, key string) (*T, error) {
	raw := meta[key]
	if raw == nil {
		return nil, nil
	}
	obj, ok := raw.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("%s: want a JSON object, got %T", key, raw)
	}
	v, err := converters.FromMapStructure[T](obj)
	if err != nil {
		// Not wrapped: the parse error quotes the value, which is the peer's
		// data and must not reach an error message.
		return nil, fmt.Errorf("%s: cannot parse as %T", key, *new(T))
	}
	return v, nil
}
