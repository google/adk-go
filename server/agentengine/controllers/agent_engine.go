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

// Package controllers implements the HTTP controllers for the Agent
// Engine API, dispatching query requests to registered method handlers.
package controllers

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"time"

	"google.golang.org/adk/v2/server/agentengine/controllers/method"
	"google.golang.org/adk/v2/server/agentengine/internal/helper"
	"google.golang.org/adk/v2/server/agentengine/internal/models"
	"google.golang.org/adk/v2/session"
)

// AgentEngineAPIController holds information about the supported methods
type AgentEngineAPIController struct {
	handlers       map[string]method.MethodHandler
	service        session.Service
	maxPayloadSize int64
	sseTimeout     time.Duration
}

// defaultSSETimeout is the write deadline for a response when none is
// configured. It matches the launcher's --sse-write-timeout default.
const defaultSSETimeout = 120 * time.Second

// NewAgentEngineAPIController creates a new AgentEngineAPIController. Verifies if registered methods are unique by name.
// A zero sseTimeout means 120 seconds. A negative one means no write deadline,
// which also clears the http.Server's WriteTimeout.
func NewAgentEngineAPIController(service session.Service, sseTimeout time.Duration, maxPayloadSize int64, handlers []method.MethodHandler) (*AgentEngineAPIController, error) {
	methodHandlers := map[string]method.MethodHandler{}
	for _, handler := range handlers {
		if _, ok := methodHandlers[handler.Name()]; ok {
			return nil, fmt.Errorf("duplicate method name: %v", handler.Name())
		}
		methodHandlers[handler.Name()] = handler
	}
	if sseTimeout == 0 {
		sseTimeout = defaultSSETimeout
	}
	return &AgentEngineAPIController{service: service, handlers: methodHandlers, maxPayloadSize: maxPayloadSize, sseTimeout: sseTimeout}, nil
}

// Query provides a way to invoke all the methods
func (c *AgentEngineAPIController) Query(rw http.ResponseWriter, req *http.Request) {
	var deadline time.Time // the zero time clears any deadline
	if c.sseTimeout > 0 {
		deadline = time.Now().Add(c.sseTimeout)
	}
	rc := http.NewResponseController(rw)
	err := rc.SetWriteDeadline(deadline)
	if err != nil {
		// ignore the error
		log.Printf("SetWriteDeadline failed: %v", err) //nolint:forbidigo // pre-slog call site
	}
	query := models.Query{}
	var payload []byte

	if req.Body != nil && req.Body != http.NoBody {
		var err error

		payload, err = io.ReadAll(io.LimitReader(req.Body, c.maxPayloadSize))
		if err != nil {
			err = fmt.Errorf("io.ReadAll with LimitReader failed: %w", err)
			http.Error(rw, err.Error(), http.StatusBadRequest)
			return
		}

		err = json.Unmarshal(payload, &query)
		if err != nil {
			http.Error(rw, err.Error(), http.StatusBadRequest)
			return
		}
	}

	err = c.handleQuery(req.Context(), rw, payload, query.ClassMethod)
	if errors.Is(err, helper.ErrInvalidRequest) {
		http.Error(rw, err.Error(), http.StatusBadRequest)
		return
	}
	if err != nil {
		log.Printf("handleQuery failed: %v", err) //nolint:forbidigo // pre-slog call site
		http.Error(rw, err.Error(), http.StatusInternalServerError)
		return
	}
}

func (c *AgentEngineAPIController) handleQuery(context context.Context, rw http.ResponseWriter, payload []byte, classMethod string) error {
	handler, ok := c.handlers[classMethod]
	if !ok {
		return fmt.Errorf("%w: unrecognized class method: %v", helper.ErrInvalidRequest, classMethod)
	}
	return handler.Handle(context, rw, payload)
}
