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

package adka2a

import (
	"context"
	"maps"
	"strings"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"

	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/internal/plugininternal"
	"google.golang.org/adk/v2/session"
)

const internalMetadataPrefix = "__adk_internal_"

func withoutInternalMetadata(meta map[string]any) map[string]any {
	if len(meta) == 0 {
		return nil
	}
	filtered := make(map[string]any, len(meta))
	for k, v := range meta {
		if strings.HasPrefix(k, internalMetadataPrefix) {
			continue
		}
		filtered[k] = v
	}
	if len(filtered) == 0 {
		return nil
	}
	return filtered
}

var (
	customMetaTaskIDKey    = ToADKMetaKey("task_id")
	customMetaContextIDKey = ToADKMetaKey("context_id")
	customMetaResponseKey  = ToADKMetaKey("response")

	metadataEscalateKey        = ToA2AMetaKey("escalate")
	metadataTransferToAgentKey = ToA2AMetaKey("transfer_to_agent")
	metadataErrorCodeKey       = ToA2AMetaKey("error_code")
	metadataCitationKey        = ToA2AMetaKey("citation_metadata")
	metadataGroundingKey       = ToA2AMetaKey("grounding_metadata")
	metadataUsageKey           = ToA2AMetaKey("usage_metadata")
	metadataCustomMetaKey      = ToA2AMetaKey("custom_metadata")
	metadataPartialKey         = ToA2AMetaKey("partial")
	metadataPartialResetKey    = ToA2AMetaKey("partial_reset")
	metadataIsErrMessageKey    = ToA2AMetaKey("is_error_message")
)

// ToA2AMetaKey adds a prefix used to differentiate ADK-related values stored in Metadata an A2A event.
func ToA2AMetaKey(key string) string {
	return "adk_" + key
}

// ToADKMetaKey adds a prefix used to differentiate A2A-related values stored in custom metadata of an ADK session event.
func ToADKMetaKey(key string) string {
	return "a2a:" + key
}

type invocationMeta struct {
	userID    string
	sessionID string
	agentName string
	reqCtx    *a2asrv.ExecutorContext
	eventMeta map[string]any
}

func toInvocationMeta(ctx context.Context, config RunnerConfig, reqCtx *a2asrv.ExecutorContext) invocationMeta {
	userID, sessionID := "A2A_USER_"+reqCtx.ContextID, reqCtx.ContextID

	// The user ID scopes the session, user-prefixed state, artifacts and memory,
	// so it comes only from a caller the server authenticated. A name on an
	// unauthenticated user is a claim the caller made, not one the server
	// checked, so such a request runs as the anonymous user for its context, as
	// adk-python and adk-js do.
	if name, ok := authenticatedCaller(ctx); ok {
		userID = name
	}

	meta := map[string]any{
		ToA2AMetaKey("app_name"):   config.AppName,
		ToA2AMetaKey("user_id"):    userID,
		ToA2AMetaKey("session_id"): sessionID,
	}

	return invocationMeta{
		userID:    userID,
		sessionID: sessionID,
		agentName: config.Agent.Name(),
		eventMeta: meta,
		reqCtx:    reqCtx,
	}
}

// authenticatedCaller returns the name of the user the A2A server
// authenticated for the request on ctx. ok is false when the server
// authenticated nobody, including a user marked authenticated without a name.
// The ADK user ID and [ExecutorConfig.RejectUnauthenticatedToolConfirmations]
// both use it, so they never disagree about whether a request is
// authenticated.
func authenticatedCaller(ctx context.Context) (name string, ok bool) {
	callCtx, found := a2asrv.CallContextFrom(ctx)
	if !found {
		return "", false
	}
	if u := callCtx.User; u != nil && u.Authenticated && u.Name != "" {
		return u.Name, true
	}
	return "", false
}

func toEventMeta(meta invocationMeta, event *session.Event) (map[string]any, error) {
	result := make(map[string]any)
	maps.Copy(result, meta.eventMeta)

	for k, v := range map[string]string{
		"invocation_id": event.InvocationID,
		"author":        event.Author,
		"branch":        event.Branch,
	} {
		if v != "" {
			result[ToA2AMetaKey(k)] = v
		}
	}

	if err := addMeta(result, metadataCitationKey, event.CitationMetadata); err != nil {
		return nil, err
	}
	if err := addMeta(result, metadataGroundingKey, event.GroundingMetadata); err != nil {
		return nil, err
	}
	if err := addMeta(result, metadataUsageKey, event.UsageMetadata); err != nil {
		return nil, err
	}
	if publicMeta := withoutInternalMetadata(event.CustomMetadata); len(publicMeta) > 0 {
		result[metadataCustomMetaKey] = publicMeta
	}
	if event.LLMResponse.ErrorCode != "" {
		result[metadataErrorCodeKey] = event.LLMResponse.ErrorCode
	}

	return result, nil
}

func setActionsMeta(meta map[string]any, actions session.EventActions) map[string]any {
	if actions.TransferToAgent == "" && !actions.Escalate { // if meta was nil, it should remain nil
		return meta
	}
	if meta == nil {
		meta = map[string]any{}
	}
	if actions.Escalate {
		meta[metadataEscalateKey] = true
	}
	if actions.TransferToAgent != "" {
		meta[metadataTransferToAgentKey] = actions.TransferToAgent
	}
	return meta
}

func processA2AMeta(a2aEvent a2a.Event, event *session.Event) error {
	taskInfo, meta := a2aEvent.TaskInfo(), a2aEvent.Meta()

	if au, ok := a2aEvent.(*a2a.TaskArtifactUpdateEvent); ok && au.Artifact != nil && len(au.Artifact.Metadata) > 0 {
		if len(meta) == 0 {
			meta = au.Artifact.Metadata
		} else {
			merged := make(map[string]any, len(meta)+len(au.Artifact.Metadata))
			maps.Copy(merged, meta)
			maps.Copy(merged, au.Artifact.Metadata)
			meta = merged
		}
	}

	if err := processMeta(metadataCitationKey, meta, &event.CitationMetadata); err != nil {
		return err
	}
	if err := processMeta(metadataGroundingKey, meta, &event.GroundingMetadata); err != nil {
		return err
	}
	if err := processMeta(metadataUsageKey, meta, &event.UsageMetadata); err != nil {
		return err
	}

	event.CustomMetadata = ToCustomMetadata(taskInfo.TaskID, taskInfo.ContextID)
	if um, ok := meta[metadataCustomMetaKey].(map[string]any); ok {
		if publicMeta := withoutInternalMetadata(um); len(publicMeta) > 0 {
			if event.CustomMetadata == nil {
				event.CustomMetadata = make(map[string]any)
			}
			maps.Copy(event.CustomMetadata, publicMeta)
			// BeforeRun origin is local to the runner that created the event.
			delete(event.CustomMetadata, plugininternal.BeforeRunReplyKey)
		}
	}

	if ec, ok := meta[metadataErrorCodeKey].(string); ok {
		event.LLMResponse.ErrorCode = ec
	}

	event.Actions = toEventActions(meta)
	return nil
}

// TransferToAgentFromMeta extracts the transfer_to_agent value a remote A2A
// peer set on its response metadata, if present. This value drives the
// local orchestrator's own control flow (which agent runs next), so
// [ToSessionEvent] and [ToSessionEventWithParts] never restore it
// automatically. A caller that has made its own trust decision about the
// remote peer -- see [remoteagent.A2AConfig.AllowTransferToAgent] -- can use
// this to restore it explicitly after conversion.
func TransferToAgentFromMeta(meta map[string]any) (agentName string, ok bool) {
	if meta == nil {
		return "", false
	}
	agentName, ok = meta[metadataTransferToAgentKey].(string)
	return agentName, ok
}

func addMeta(result map[string]any, key string, data any) error {
	if data == nil {
		return nil
	}
	v, err := converters.ToMapStructure(data)
	if err != nil {
		return err
	}
	if v == nil {
		return nil
	}

	result[key] = v
	return nil
}

func processMeta[T any](key string, meta map[string]any, target **T) error {
	if m, ok := meta[key].(map[string]any); ok {
		converted, err := converters.FromMapStructure[T](m)
		if err != nil {
			return err
		}
		*target = converted
	}
	return nil
}
