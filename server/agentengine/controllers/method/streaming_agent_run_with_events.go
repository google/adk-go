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

package method

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"log"
	"net/http"
	"strings"

	"google.golang.org/genai"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/types/known/structpb"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/internal/fileuriinternal"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/agentengine/internal/helper"
	"google.golang.org/adk/v2/server/agentengine/internal/models"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

type streamingAgentRunWithEventsHandler struct {
	config        *launcher.Config
	methodName    string
	apiMode       string
	agentEngineID string
}

// NewStreamingAgentRunWithEventsHandler creates a new handler for streaming_agent_run_with_events.
func NewStreamingAgentRunWithEventsHandler(config *launcher.Config, agentEngineID, methodName, apiMode string) *streamingAgentRunWithEventsHandler {
	return &streamingAgentRunWithEventsHandler{config: config, agentEngineID: agentEngineID, methodName: methodName, apiMode: apiMode}
}

// Handle generates stream of json-encoded responses based on the payload. Errors are also emitted as errors.
func (s *streamingAgentRunWithEventsHandler) Handle(ctx context.Context, rw http.ResponseWriter, payload []byte) error {
	streamErr := s.streamJSONL(ctx, rw, payload)
	// streamJSONL will return error only before streaming. In that case we can handle it with HTTP Status, which is done in upstream.
	if streamErr != nil {
		err := fmt.Errorf("s.streamJSONL() failed: %w", streamErr)
		return err
	}
	return nil
}

// streamJSONL streams a single line for each event or error.
func (s *streamingAgentRunWithEventsHandler) streamJSONL(ctx context.Context, rw http.ResponseWriter, payload []byte) error {
	var req models.StreamingAgentRunWithEventsRequest
	if err := json.Unmarshal(payload, &req); err != nil {
		err = fmt.Errorf("%w: json.Unmarshal() failed for models.StreamingAgentRunWithEventsRequest: %w", helper.ErrInvalidRequest, err)
		log.Print(err.Error()) //nolint:forbidigo // pre-slog call site
		return err
	}

	runReq, requestedSessionID, err := decodeStreamingAgentRunWithEventsRequest(&req)
	if err != nil {
		err = fmt.Errorf("%w: decodeStreamingAgentRunWithEventsRequest() failed: %w", helper.ErrInvalidRequest, err)
		log.Print(err.Error()) //nolint:forbidigo // pre-slog call site
		return err
	}
	// The Python Agent Engine template substitutes "default-user-id" when
	// request_json names no user. This handler never did and rejects it
	// instead, so that no request runs without naming its user.
	if err := requireUserID(runReq.UserID); err != nil {
		return err
	}
	if err := s.ensureBackendSession(ctx, runReq, requestedSessionID); err != nil {
		err = fmt.Errorf("s.ensureBackendSession() failed: %w", err)
		log.Print(err.Error()) //nolint:forbidigo // pre-slog call site
		return err
	}

	events, err := s.run(ctx, runReq, &runReq.Message, s.config)
	if err != nil {
		err = fmt.Errorf("s.run() failed: %w", err)
		log.Print(err.Error()) //nolint:forbidigo // pre-slog call site
		return err
	}

	rw.Header().Set("Content-Type", "application/json")
	rw.Header().Set("Cache-Control", "no-cache")
	rw.Header().Set("Connection", "keep-alive")
	// from this moment on we must not return error. Instead, it should be handled by using helper.EmitJSONError

	for event, err := range events {
		if err != nil {
			// A compaction failure is bookkeeping, not the turn. The events are
			// already persisted and the agent has already answered, so emitting
			// an error and closing the stream would tell the client its request
			// failed after it has received the response, in order to report
			// that a later prompt will be larger. The other three serving
			// surfaces log and carry on, and this one was the outlier.
			if errors.Is(err, compaction.ErrCompaction) {
				log.Printf("agentengine: %v", err) //nolint:forbidigo // pre-slog call site
				continue
			}
			log.Printf("error in events: %v\n", err) //nolint:forbidigo // pre-slog call site
			e := helper.EmitJSONError(rw, err)
			if e != nil {
				e = fmt.Errorf("helper.EmitJSONError() failed: %w", e)
				log.Print(e.Error()) //nolint:forbidigo // pre-slog call site
			}
			break
		}
		if event == nil {
			continue
		}

		err = helper.EmitJSON(rw, models.StreamingAgentRunWithEventsResponse{
			Events:    []*session.Event{helper.EventForStream(event)},
			SessionID: runReq.SessionID,
		})
		if err != nil {
			if errors.Is(err, helper.ErrEventEncoding) {
				// An error frame would end iteration in Agent Engine clients.
				continue
			}
			e := fmt.Errorf("helper.EmitJSON() failed: %w", err)
			log.Print(e.Error()) //nolint:forbidigo // pre-slog call site
			e = helper.EmitJSONError(rw, e)
			if e != nil {
				e = fmt.Errorf("helper.EmitJSONError() failed: %w", e)
				log.Print(e.Error()) //nolint:forbidigo // pre-slog call site
			}
			break
		}
	}
	return nil
}

// decodeStreamingAgentRunWithEventsRequest decodes input.request_json and returns
// the caller-requested session_id before backend ADK session normalization.
func decodeStreamingAgentRunWithEventsRequest(req *models.StreamingAgentRunWithEventsRequest) (*models.StreamingAgentRunWithEventsRunRequest, string, error) {
	var runReq models.StreamingAgentRunWithEventsRunRequest
	if err := json.Unmarshal([]byte(req.Input.RequestJSON), &runReq); err != nil {
		return nil, "", fmt.Errorf("json.Unmarshal(input.request_json) failed: %w", err)
	}
	return &runReq, runReq.SessionID, nil
}

// ensureBackendSession normalizes Gemini Enterprise requests so
// the runner always receives a backend ADK session ID.
//
// On the first turn, the embedded session_id is usually a Gemini Enterprise /
// Discovery Engine session resource:
//
//	projects/{project}/locations/global/collections/default_collection/engines/{engine}/sessions/{session}
//
// VertexAISessionService cannot use that resource name as a caller-provided
// backend session ID. This method treats the incoming session_id as either a
// backend ADK session ID returned by a previous response, or an external
// first-turn resource that needs a newly-created backend session. A failure to
// look up any other ID is returned, unless it reports the session as missing
// (session.ErrNotFound) or the ID as invalid (INVALID_ARGUMENT).
func (s *streamingAgentRunWithEventsHandler) ensureBackendSession(ctx context.Context, req *models.StreamingAgentRunWithEventsRunRequest, requestedSessionID string) error {
	if requestedSessionID == "" {
		return nil
	}
	if req.UserID == "" {
		return fmt.Errorf("user_id is required for backend session handling")
	}
	if s.config == nil || s.config.SessionService == nil {
		return fmt.Errorf("session service is required for backend session handling")
	}

	// The runner reads the events when the run starts, so this read skips them.
	getResp, err := s.config.SessionService.Get(ctx, &session.GetRequest{
		AppName:       s.agentEngineID,
		UserID:        req.UserID,
		SessionID:     requestedSessionID,
		ExcludeEvents: true,
	})
	if err == nil && getResp.Session != nil {
		req.SessionID = getResp.Session.ID()
		return nil
	}
	// Creating a session after any other failure would leave the caller's history
	// behind without telling them. Vertex AI answers a malformed session name with
	// INVALID_ARGUMENT. A resource name gets a new session on any failure: a
	// backend may reject it locally, and it names no backend session whose history
	// could be lost.
	if err != nil && !errors.Is(err, session.ErrNotFound) && status.Code(err) != codes.InvalidArgument && !strings.HasPrefix(requestedSessionID, "projects/") {
		return fmt.Errorf("sessionService.Get() failed: %w", err)
	}

	createResp, err := s.config.SessionService.Create(ctx, &session.CreateRequest{
		AppName: s.agentEngineID,
		UserID:  req.UserID,
	})
	if err != nil {
		return fmt.Errorf("sessionService.Create() failed: %w", err)
	}

	req.SessionID = createResp.Session.ID()
	return nil
}

// Name implements MethodHandler.
func (s *streamingAgentRunWithEventsHandler) Name() string {
	return s.methodName
}

var _ MethodHandler = (*streamingAgentRunWithEventsHandler)(nil)

// Metadata implements MethodHandler.
func (s *streamingAgentRunWithEventsHandler) Metadata() (*structpb.Struct, error) {
	classAsyncMethod, err := structpb.NewStruct(map[string]any{
		"api_mode": s.apiMode,
		"name":     s.methodName,
		"parameters": map[string]any{
			"properties": map[string]any{
				"request_json": map[string]any{
					"type": "string",
				},
			},
			"required": []any{
				"request_json",
			},
			"type": "object",
		},
		"description": `Streams responses asynchronously from the ADK application.

This method is primarily meant for invocation from Gemini Enterprise.

Args:
    request_json (str):
        Required. A JSON-encoded request object with:
        - user_id (str): Required. The user ID to run the agent for.
        - session_id (str): Optional. The session ID. Gemini Enterprise may
          send its Discovery Engine session resource on the first turn; later
          turns should use the backend ADK session ID returned in the response.
        - message (Content): Required. The user message, using the genai
          Content JSON shape, for example:
          {"role":"user","parts":[{"text":"Hi"}]}

`,
	})
	if err != nil {
		return nil, fmt.Errorf("cannot create %s: %w", s.Name(), err)
	}
	return classAsyncMethod, nil
}

func (s *streamingAgentRunWithEventsHandler) run(ctx context.Context, req *models.StreamingAgentRunWithEventsRunRequest, message *genai.Content, config *launcher.Config) (iter.Seq2[*session.Event, error], error) {
	rootAgent := config.AgentLoader.RootAgent()

	r, err := runner.New(runner.Config{
		AppName:           s.agentEngineID,
		Agent:             rootAgent,
		SessionService:    config.SessionService,
		ArtifactService:   config.ArtifactService,
		CredentialService: config.CredentialService,
		MemoryService:     config.MemoryService,
		PluginConfig:      config.PluginConfig,
		Compaction:        config.Compaction,
		AutoCreateSession: true,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create runner: %w", err)
	}

	// The path mirrors Python AdkApp.streaming_agent_run_with_events,
	// which does not force SSE mode. Sending both partial and final events here
	// causes Gemini Enterprise to render duplicate answer text.
	message = fileuriinternal.CheckContent(ctx, message, config.FileURIPolicy.CheckPart)
	return r.Run(ctx, req.UserID, req.SessionID, message, agent.RunConfig{
		StreamingMode: agent.StreamingModeNone,
	}), nil
}
