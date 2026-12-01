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
	"encoding/json"
	"maps"
	"strings"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/internal/plugininternal"
	"google.golang.org/adk/v2/session"
)

const (
	internalMetadataPrefix = "__adk_internal_"
	workflowMetadataPrefix = "adk.workflow."
)

func isInternalCustomMetadataKey(key string) bool {
	return strings.HasPrefix(key, internalMetadataPrefix) ||
		key == plugininternal.BeforeRunReplyKey ||
		strings.HasPrefix(key, workflowMetadataPrefix)
}

func withoutInternalCustomMetadata(metadata map[string]any) map[string]any {
	var kept map[string]any
	for k, v := range metadata {
		if isInternalCustomMetadataKey(k) {
			continue
		}
		if kept == nil {
			kept = make(map[string]any, len(metadata))
		}
		kept[k] = v
	}
	return kept
}

var metadataActionsKey = ToA2AMetaKey("actions")

// peerActions is the part of EventActions an A2A peer may set: escalate and
// skip summarization. Every other action changes the caller's own session or
// control flow, so it is never restored from metadata the peer controls. A nil
// field is absent; an explicit false is an action.
type peerActions struct{ escalate, skipSummarization *bool }

// readPeerActions reads the peer actions of one metadata map. A valid
// adk_actions value (a map, or a JSON string of a map) is the only source, and
// the flat adk_escalate key of the same map is then ignored. When adk_actions is
// absent or invalid, a flat adk_escalate set to true gives escalate; adk-go
// peers write that key. Invalid input never fails the conversion.
func readPeerActions(meta map[string]any) peerActions {
	if actions, ok := parsePeerActions(meta[metadataActionsKey]); ok {
		return actions
	}
	if escalate, _ := meta[metadataEscalateKey].(bool); escalate {
		return peerActions{escalate: &escalate}
	}
	return peerActions{}
}

// parsePeerActions reports false for a value that is ignored: nil, not a map
// after JSON parsing, a value that is not a boolean, or a map holding both
// spellings of skip summarization.
func parsePeerActions(raw any) (peerActions, bool) {
	m, ok := parseMetadataValue(raw).(map[string]any)
	if !ok {
		return peerActions{}, false
	}
	_, hasSnake := m["skip_summarization"]
	_, hasCamel := m["skipSummarization"]
	if hasSnake && hasCamel {
		return peerActions{}, false
	}
	var result peerActions
	for key, dst := range map[string]**bool{
		"escalate":           &result.escalate,
		"skip_summarization": &result.skipSummarization,
		"skipSummarization":  &result.skipSummarization,
	} {
		v, present := m[key]
		if !present || v == nil {
			continue
		}
		b, ok := laxBool(v)
		if !ok {
			return peerActions{}, false
		}
		*dst = &b
	}
	return result, true
}

// laxBool converts v to a boolean and reports whether it could. It accepts a
// bool; a string that is, in any letter case, "true", "yes", "on", "t", "y" or
// "1" (true), or "false", "no", "off", "f", "n" or "0" (false); and a float64
// or int equal to 1 (true) or 0 (false).
func laxBool(v any) (bool, bool) {
	switch v := v.(type) {
	case bool:
		return v, true
	case string:
		switch strings.ToLower(v) {
		case "true", "yes", "on", "t", "y", "1":
			return true, true
		case "false", "no", "off", "f", "n", "0":
			return false, true
		}
	case float64:
		return laxBoolNumber(v)
	case int:
		return laxBoolNumber(float64(v))
	}
	return false, false
}

func laxBoolNumber(v float64) (bool, bool) {
	switch v {
	case 0:
		return false, true
	case 1:
		return true, true
	}
	return false, false
}

// merge returns a with every field that later sets overwritten by later.
func (a peerActions) merge(later peerActions) peerActions {
	if later.escalate != nil {
		a.escalate = later.escalate
	}
	if later.skipSummarization != nil {
		a.skipSummarization = later.skipSummarization
	}
	return a
}

func (a peerActions) isZero() bool {
	return a.escalate == nil && a.skipSummarization == nil
}

func (a peerActions) apply(dst *session.EventActions) {
	if a.escalate != nil {
		dst.Escalate = *a.escalate
	}
	if a.skipSummarization != nil {
		dst.SkipSummarization = *a.skipSummarization
	}
}

// genaiFields is what readGenAIFields restores from one metadata map.
type genaiFields struct {
	grounding *genai.GroundingMetadata
	custom    map[string]any
	usage     *genai.GenerateContentResponseUsageMetadata
	errorCode string
	citation  *genai.CitationMetadata
}

// readGenAIFields reads the five GenAI fields of one metadata map. A value is a
// map or a JSON string of a map; a value that is neither, or that does not
// decode into its GenAI type, is dropped. Custom metadata never holds internal
// keys, and the error code is read by decodeErrorCode.
func readGenAIFields(meta map[string]any) genaiFields {
	var f genaiFields
	f.grounding = decodeMetadataValue[genai.GroundingMetadata](meta[metadataGroundingKey])
	f.usage = decodeMetadataValue[genai.GenerateContentResponseUsageMetadata](meta[metadataUsageKey])
	f.citation = decodeMetadataValue[genai.CitationMetadata](meta[metadataCitationKey])
	if custom, ok := parseMetadataValue(meta[metadataCustomMetaKey]).(map[string]any); ok {
		f.custom = withoutInternalCustomMetadata(custom)
	}
	f.errorCode = decodeErrorCode(meta[metadataErrorCodeKey])
	return f
}

// decodeErrorCode returns the error code a peer wrote: the string a JSON string
// literal encodes ("\"SAFETY\"" gives "SAFETY"), or any other string as it is
// ("SAFETY", "500"). A value that is not a string gives no code.
func decodeErrorCode(raw any) string {
	s, ok := raw.(string)
	if !ok {
		return ""
	}
	var code string
	if err := json.Unmarshal([]byte(s), &code); err != nil {
		return s // not a JSON string literal: a plain code
	}
	return code
}

func (f genaiFields) isZero() bool {
	return f.grounding == nil && f.custom == nil && f.usage == nil && f.errorCode == "" && f.citation == nil
}

// parseMetadataValue parses a string as JSON and returns any other value as it
// is. A string that is not JSON stays a string.
func parseMetadataValue(raw any) any {
	s, ok := raw.(string)
	if !ok {
		return raw
	}
	var parsed any
	if err := json.Unmarshal([]byte(s), &parsed); err != nil {
		return s
	}
	return parsed
}

func decodeMetadataValue[T any](raw any) *T {
	m, ok := parseMetadataValue(raw).(map[string]any)
	if !ok {
		return nil
	}
	v, err := converters.FromMapStructure[T](m)
	if err != nil {
		return nil
	}
	return v
}

// applyPeerFields sets the event's five GenAI fields from f, and its custom
// metadata to f's custom metadata plus the A2A task and context ids of info.
// The ids are set last, so a peer cannot replace them.
func applyPeerFields(event *session.Event, f genaiFields, info a2a.TaskInfo) {
	event.GroundingMetadata = f.grounding
	event.UsageMetadata = f.usage
	event.CitationMetadata = f.citation
	event.ErrorCode = f.errorCode
	ids := ToCustomMetadata(info.TaskID, info.ContextID)
	if len(f.custom) == 0 {
		event.CustomMetadata = ids
		return
	}
	custom := maps.Clone(f.custom)
	maps.Copy(custom, ids)
	event.CustomMetadata = custom
}
