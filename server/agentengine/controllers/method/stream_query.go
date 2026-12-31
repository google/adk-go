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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"log"
	"net/http"

	"google.golang.org/genai"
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

type streamQueryHandler struct {
	config        *launcher.Config
	methodName    string
	apiMode       string
	agentEngineID string
}

// NewStreamQueryHandler creates a new streamQueryHandler. It can be used to serve "async_stream_query" method
func NewStreamQueryHandler(config *launcher.Config, agentEngineID, methodName, apiMode string) *streamQueryHandler {
	return &streamQueryHandler{config: config, agentEngineID: agentEngineID, methodName: methodName, apiMode: apiMode}
}

// Handle generates stream of json-encoded responses based on the payload. Error are also emitted as errors
func (s *streamQueryHandler) Handle(ctx context.Context, rw http.ResponseWriter, payload []byte) error {
	streamErr := s.streamJSONL(ctx, rw, payload)
	// streamJSONL will return error only before streaming. In that case we can handle it with HTTP Status, which is done in upstream
	if streamErr != nil {
		err := fmt.Errorf("s.streamJSONL() failed: %w", streamErr)
		return err
	}
	return nil
}

// streamJSONL streams a single line for each event or error
func (s *streamQueryHandler) streamJSONL(ctx context.Context, rw http.ResponseWriter, payload []byte) error {
	req, err := decodeStreamQueryRequest(payload, messageStartsWithQuote(payload))
	if err != nil {
		log.Print(err.Error()) //nolint:forbidigo // pre-slog call site
		return err
	}

	if err := requireUserID(req.Input.UserID); err != nil {
		return err
	}

	events, err := s.run(ctx, &req, &req.Input.Message, s.config)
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

		err = helper.EmitJSON(rw, *helper.EventForStream(event))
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

// Name implements MethodHandler.
func (s *streamQueryHandler) Name() string {
	return s.methodName
}

var _ MethodHandler = (*streamQueryHandler)(nil)

// Metadata implements MethodHandler.
func (s *streamQueryHandler) Metadata() (*structpb.Struct, error) {
	classAsyncMethod, err := structpb.NewStruct(map[string]any{
		"api_mode": s.apiMode,
		"name":     s.methodName,
		"parameters": map[string]any{
			"properties": map[string]any{
				"user_id": map[string]any{
					"type": "string",
				},
				"session_id": map[string]any{
					"nullable": true,
					"type":     "string",
				},
				"message": map[string]any{
					"anyOf": []any{
						map[string]any{
							"type": "string",
						},
						map[string]any{
							"additionalProperties": true,
							"type":                 "object",
						},
					},
				},
			},
			"required": []any{
				"message",
				"user_id",
			},
			"type": "object",
		},
		"description": `Streams responses asynchronously from the ADK application.
Args:
    message (genai.Content):
        Required. The message to stream responses for.
    user_id (str):
        Required. The ID of the user.
    session_id (str):
        Optional. The ID of the session. If not provided, a new session will be created for the user.

Yields:
    Single lines with JSON encoded event each. Errors are also emitted as JSON.

`,
	})
	if err != nil {
		return nil, fmt.Errorf("cannot create %s: %w", s.Name(), err)
	}
	return classAsyncMethod, nil
}

func (s *streamQueryHandler) run(ctx context.Context, req *models.StreamQueryRequest, message *genai.Content, config *launcher.Config) (iter.Seq2[*session.Event, error], error) {
	rootAgent := config.AgentLoader.RootAgent()

	r, err := runner.New(runner.Config{
		AppName:           s.agentEngineID,
		Agent:             rootAgent,
		SessionService:    config.SessionService,
		MemoryService:     config.MemoryService,
		ArtifactService:   config.ArtifactService,
		PluginConfig:      config.PluginConfig,
		Compaction:        config.Compaction,
		AutoCreateSession: true,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create runner: %w", err)
	}

	message = fileuriinternal.CheckContent(ctx, message, config.FileURIPolicy.CheckPart)
	return r.Run(ctx, req.Input.UserID, req.Input.SessionID, message, agent.RunConfig{
		StreamingMode: agent.StreamingModeSSE,
	}), nil
}

func streamQueryRequestFromText(reqText models.StreamQueryTextRequest) models.StreamQueryRequest {
	return models.StreamQueryRequest{
		ClassMethod: reqText.ClassMethod,
		Input: models.StreamQueryInput{
			UserID:    reqText.Input.UserID,
			SessionID: reqText.Input.SessionID,
			Message:   *genai.NewContentFromText(reqText.Input.Message, genai.RoleUser),
		},
	}
}

// decodeStreamQueryRequest decodes payload into models.StreamQueryRequest,
// accepting either a genai.Content object or a plain string for input.message.
// Missing or null message remains the zero genai.Content, preserving existing
// Go behavior rather than rejecting like Python AdkApp.async_stream_query.
//
// When textFirst is true, StreamQueryTextRequest is tried first and returned
// early only when errText == nil and Message != "". Because StreamQueryRequest
// and StreamQueryTextRequest differ only in Message (genai.Content vs string)
// and encoding/json records a sticky error when a JSON string targets a plain
// struct, that guarantees the struct decode would fail, so output is identical
// regardless of textFirst.
func decodeStreamQueryRequest(payload []byte, textFirst bool) (models.StreamQueryRequest, error) {
	// Allocate reqText lazily so structured payloads do not pay its heap escape.
	var reqText *models.StreamQueryTextRequest
	var errText error
	if textFirst {
		reqText = new(models.StreamQueryTextRequest)
		errText = json.Unmarshal(payload, reqText)
		if errText == nil && reqText.Input.Message != "" {
			return streamQueryRequestFromText(*reqText), nil
		}
	}

	var req models.StreamQueryRequest
	err := json.Unmarshal(payload, &req)
	if err == nil {
		return req, nil
	}
	if reqText == nil {
		reqText = new(models.StreamQueryTextRequest)
		errText = json.Unmarshal(payload, reqText)
	}
	if errText != nil {
		return req, fmt.Errorf("%w: json.Unmarshal() failed both for models.StreamQueryRequest (%w) and models.StreamQueryTextRequest (%w)", helper.ErrInvalidRequest, err, errText)
	}
	return streamQueryRequestFromText(*reqText), nil
}

var messageKey = []byte(`"message"`)

// messageStartsWithQuote reports whether the first "message" member in b
// begins with '"'. It is only an ordering hint: decodeStreamQueryRequest
// guarantees identical results on any false positive (such as a nested
// "message" field or quoted text) or false negative.
func messageStartsWithQuote(b []byte) bool {
	for s := b; ; {
		_, after, ok := bytes.Cut(s, messageKey)
		if !ok {
			return false
		}
		after = bytes.TrimLeft(after, " \t\r\n")
		if len(after) == 0 || after[0] != ':' {
			s = after
			continue
		}
		after = bytes.TrimLeft(after[1:], " \t\r\n")
		return len(after) > 0 && after[0] == '"'
	}
}
