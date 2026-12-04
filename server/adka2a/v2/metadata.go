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

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"

	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/session"
)

var (
	customMetaTaskIDKey    = ToADKMetaKey("task_id")
	customMetaContextIDKey = ToADKMetaKey("context_id")

	metadataEscalateKey        = ToA2AMetaKey("escalate")
	metadataTransferToAgentKey = ToA2AMetaKey("transfer_to_agent")
	metadataErrorCodeKey       = ToA2AMetaKey("error_code")
	metadataCitationKey        = ToA2AMetaKey("citation_metadata")
	metadataGroundingKey       = ToA2AMetaKey("grounding_metadata")
	metadataUsageKey           = ToA2AMetaKey("usage_metadata")
	metadataCustomMetaKey      = ToA2AMetaKey("custom_metadata")
	metadataPartialKey         = ToA2AMetaKey("partial")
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
	appName         string
	userID          string
	sessionID       string
	agentName       string
	artifactService artifact.Service
	reqCtx          *a2asrv.ExecutorContext
	eventMeta       map[string]any
}

// toInvocationMeta returns the invocation metadata of a run under the default user and session ids.
func toInvocationMeta(ctx context.Context, config RunnerConfig, reqCtx *a2asrv.ExecutorContext) invocationMeta {
	userID, sessionID := defaultRunIDs(ctx, reqCtx)
	return newInvocationMeta(config, reqCtx, userID, sessionID)
}

// defaultRunIDs returns the user and session ids of the default request conversion: the session id is the
// context id, and the user id is the name of the authenticated caller, else "A2A_USER_" followed by the
// context id.
func defaultRunIDs(ctx context.Context, reqCtx *a2asrv.ExecutorContext) (userID, sessionID string) {
	userID, sessionID = "A2A_USER_"+reqCtx.ContextID, reqCtx.ContextID

	// a2a sdk attaches authn info to the call context, use it when provided
	if callCtx, ok := a2asrv.CallContextFrom(ctx); ok {
		if callCtx.User != nil && callCtx.User.Authenticated && callCtx.User.Name != "" {
			userID = callCtx.User.Name
		}
	}
	return userID, sessionID
}

func newInvocationMeta(config RunnerConfig, reqCtx *a2asrv.ExecutorContext, userID, sessionID string) invocationMeta {
	meta := map[string]any{
		ToA2AMetaKey("app_name"):   config.AppName,
		ToA2AMetaKey("user_id"):    userID,
		ToA2AMetaKey("session_id"): sessionID,
	}

	return invocationMeta{
		appName:         config.AppName,
		userID:          userID,
		sessionID:       sessionID,
		agentName:       config.Agent.Name(),
		artifactService: config.ArtifactService,
		eventMeta:       meta,
		reqCtx:          reqCtx,
	}
}

// mergeMeta returns a new map holding the entries of base and then those of overlay, so overlay wins on a
// shared key. It never writes base or overlay, whose maps can be shared with other events. It returns nil
// when both are empty.
func mergeMeta(base, overlay map[string]any) map[string]any {
	if len(base) == 0 && len(overlay) == 0 {
		return nil
	}
	result := make(map[string]any, len(base)+len(overlay))
	maps.Copy(result, base)
	maps.Copy(result, overlay)
	return result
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
	if custom := withoutInternalCustomMetadata(event.CustomMetadata); custom != nil {
		result[metadataCustomMetaKey] = custom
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

// processA2AMeta sets the event's peer actions, GenAI fields and custom
// metadata from the metadata of a2aEvent itself, which is the lowest-priority
// source of a converted event. The peer actions come from that map alone, so
// that the caller can apply the actions of the artifact, message or status
// message over them field by field. For the GenAI fields and custom metadata
// of an artifact update, the artifact's metadata keys win over the update's.
// The A2A task and context ids are added to the custom metadata last. It sets
// event.Actions to the peer actions alone, discarding any other action. It
// never writes to a map of a2aEvent, drops invalid values, and returns nil.
func processA2AMeta(a2aEvent a2a.Event, event *session.Event) error {
	meta := a2aEvent.Meta()
	var actions session.EventActions
	readPeerActions(meta).apply(&actions)
	event.Actions = actions
	if au, ok := a2aEvent.(*a2a.TaskArtifactUpdateEvent); ok && au.Artifact != nil && len(au.Artifact.Metadata) > 0 {
		merged := make(map[string]any, len(meta)+len(au.Artifact.Metadata))
		maps.Copy(merged, meta)
		maps.Copy(merged, au.Artifact.Metadata)
		meta = merged
	}
	applyPeerFields(event, readGenAIFields(meta), a2aEvent.TaskInfo())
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
