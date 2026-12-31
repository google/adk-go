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
	"bytes"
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

		err = unmarshalQuery(payload, &query)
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
		return fmt.Errorf("%w: unrecognized class method", helper.ErrInvalidRequest)
	}
	return handler.Handle(context, rw, payload)
}

type queryClassMethod struct {
	ClassMethod string `json:"class_method"`
}

// unmarshalQuery decodes only class_method unless payload may contain a JSON
// number that overflows float64, which encoding/json rejects when decoding into
// any. Fast-path errors are re-run against models.Query so error messages,
// struct names, and precedence match json.Unmarshal(payload, query) verbatim.
func unmarshalQuery(payload []byte, query *models.Query) error {
	if mayContainOverflowNumber(payload) {
		return json.Unmarshal(payload, query)
	}
	var fast queryClassMethod
	if err := json.Unmarshal(payload, &fast); err != nil {
		return json.Unmarshal(payload, query)
	}
	query.ClassMethod = fast.ClassMethod
	return nil
}

// mayContainOverflowNumber reports whether b could contain a nested JSON number
// (after ':', ',', or '[') whose value overflows float64. False positives are
// safe and route the payload through models.Query. Underflow is ignored because
// strconv.ParseFloat returns (0, nil) rather than ErrRange.
func mayContainOverflowNumber(b []byte) bool {
	for _, delim := range [3]byte{':', ',', '['} {
		for s := b; len(s) > 0; {
			off := bytes.IndexByte(s, delim)
			if off < 0 {
				break
			}
			s = s[off+1:]
			j := 0
			for j < len(s) && (s[j] == ' ' || s[j] == '\t' || s[j] == '\r' || s[j] == '\n') {
				j++
			}
			if j < len(s) && s[j] == '-' {
				j++
			}
			intStart := j
			for j < len(s) && s[j] >= '0' && s[j] <= '9' {
				j++
			}
			if j == intStart {
				continue
			}
			if j-intStart > 300 {
				return true
			}
			if j < len(s) && s[j] == '.' {
				j++
				for j < len(s) && s[j] >= '0' && s[j] <= '9' {
					j++
				}
			}
			if j < len(s) && (s[j] == 'e' || s[j] == 'E') && !(j+1 < len(s) && s[j+1] == '-') {
				return true
			}
			s = s[j:]
		}
	}
	return false
}
