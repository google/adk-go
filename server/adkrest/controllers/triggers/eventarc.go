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

package triggers

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"strings"
	"unicode/utf8"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/server/adkrest/internal/models"
	"google.golang.org/adk/v2/session"
)

const eventArcDefaultUserID = "eventarc-caller"

// EventarcController handles the Eventarc trigger endpoints.
type EventarcController struct {
	runner    *RetriableRunner
	semaphore chan struct{}
}

// NewEventarcController creates a new EventarcController.
// Deprecated: use [NewEventarcControllerWithConfig], which does not have to grow a
// parameter every time the controller gains a setting, and which surfaces a
// configuration error instead of discarding it. This one is kept because it is
// released API and every existing call site still compiles; it is a candidate
// for removal at the next major version.
func NewEventarcController(sessionService session.Service, agentLoader agent.Loader, memoryService memory.Service, artifactService artifact.Service, pluginConfig runner.PluginConfig, triggerConfig TriggerConfig) *EventarcController {
	// No compaction, so nothing that can be rejected. The error return exists
	// for the config form, which can be handed a configuration that cannot
	// serve the apps behind this controller.
	c, _ := NewEventarcControllerWithConfig(ControllerConfig{
		SessionService:  sessionService,
		AgentLoader:     agentLoader,
		MemoryService:   memoryService,
		ArtifactService: artifactService,
		PluginConfig:    pluginConfig,
		TriggerConfig:   triggerConfig,
	})
	return c
}

// NewEventarcControllerWithConfig creates the controller from a config struct.
//
// A separate constructor rather than a variadic parameter on the one above:
// adding a parameter would change that function's type, which breaks any caller
// holding it as a value even though ordinary call sites still compile, and it
// is released API.
func NewEventarcControllerWithConfig(cfg ControllerConfig) (*EventarcController, error) {
	retriable := newRetriableRunner(cfg)
	if err := retriable.validateCompaction(); err != nil {
		return nil, err
	}
	// A non-positive MaxConcurrentRuns means "no limit": leave semaphore nil so
	// the guard in EventarcTriggerHandler is skipped. make(chan, 0) would be an
	// unbuffered channel (not nil), which would make every request block forever.
	var semaphore chan struct{}
	if cfg.TriggerConfig.MaxConcurrentRuns > 0 {
		semaphore = make(chan struct{}, cfg.TriggerConfig.MaxConcurrentRuns)
	}
	return &EventarcController{
		runner:    retriable,
		semaphore: semaphore,
	}, nil
}

// EventarcTriggerHandler handles the Eventarc trigger endpoint.
func (c *EventarcController) EventarcTriggerHandler(w http.ResponseWriter, r *http.Request) {
	var event models.EventarcTriggerRequest
	contentType := r.Header.Get("Content-Type")
	// The HTTP Content-Type header MUST be set to the media type of an event format for structured mode.
	// https://github.com/cloudevents/spec/blob/main/cloudevents/bindings/http-protocol-binding.md#321-http-content-type
	if contentType == "application/cloudevents+json" {
		// --- STRUCTURED MODE ---
		// The entire event is in the body. Decode it.
		// The payload (Storage or Pub/Sub) gets safely trapped in event.Data as bytes.
		if err := json.NewDecoder(r.Body).Decode(&event); err != nil {
			respondError(w, http.StatusBadRequest, fmt.Sprintf("failed to unmarshal eventarc request: %v", err))
			return
		}
	} else {
		// --- BINARY MODE ---
		// Metadata is in the headers.
		event.ID = r.Header.Get("ce-id")
		event.Type = r.Header.Get("ce-type")
		event.Source = r.Header.Get("ce-source")
		event.SpecVersion = r.Header.Get("ce-specversion")
		event.Time = r.Header.Get("ce-time")

		// The entire body is the payload.
		// We just read it as raw bytes into event.Data.
		bodyBytes, err := io.ReadAll(r.Body)
		if err != nil {
			// A body over the limit set by MaxBytesMiddleware is a client
			// error, reported the same way as in the structured branch above.
			if _, ok := errors.AsType[*http.MaxBytesError](err); ok {
				respondError(w, http.StatusBadRequest, fmt.Sprintf("failed to read body: %v", err))
				return
			}
			respondError(w, http.StatusInternalServerError, fmt.Sprintf("failed to read body: %v", err))
			return
		}
		event.Data = bodyBytes
	}

	var messageContent string

	// Handle Pub/Sub Specifically ---
	if event.Type == "google.cloud.pubsub.topic.v1.messagePublished" {
		var pubsub models.PubSubTriggerRequest
		var err error
		// Unmarshal the raw bytes into our specific Pub/Sub struct
		if err := json.Unmarshal(event.Data, &pubsub); err != nil {
			respondError(w, http.StatusInternalServerError, fmt.Sprintf("failed to unmarshal pubsub data: %v", err))
			return
		}
		messageContent, err = messageContentFromPubSub(pubsub)
		if err != nil {
			respondError(w, http.StatusBadRequest, fmt.Sprintf("failed to retrieve message content: %v", err))
			return
		}
	} else {
		// Otherwise just marshal the whole event as an input data.
		// E.g. as https://googleapis.github.io/google-cloudevents/examples/binary/storage/StorageObjectData-simple.json
		var err error
		messageContent, err = messageContentFromEvent(event, contentType)
		if err != nil {
			respondError(w, http.StatusInternalServerError, fmt.Sprintf("failed to marshal agent message: %v", err))
			return
		}
	}

	appName, err := appName(r)
	if err != nil {
		respondError(w, http.StatusInternalServerError, fmt.Sprintf("failed to retrieve app name: %v", err))
		return
	}

	userID := event.Source
	if userID == "" {
		userID = eventArcDefaultUserID
	}

	// Semaphore limits concurrent agent calls based on the TriggerConfig.
	if c.semaphore != nil {
		c.semaphore <- struct{}{}
		defer func() { <-c.semaphore }()
	}

	if _, err := c.runner.RunAgent(r.Context(), appName, userID, messageContent); err != nil {
		respondError(w, http.StatusInternalServerError, fmt.Sprintf("failed to run agent: %v", err))
		return
	}

	respondSuccess(w)
}

// nonJSONEvent is the agent message for an event whose data is not JSON. The
// added fields are the ones the CloudEvents JSON format defines for such data.
// https://github.com/cloudevents/spec/blob/main/cloudevents/formats/json-format.md#31-handling-of-data
type nonJSONEvent struct {
	models.EventarcTriggerRequest
	DataContentType string `json:"datacontenttype,omitempty"`
	DataBase64      []byte `json:"data_base64,omitempty"`
}

// messageContentFromEvent returns event as the JSON text given to the agent.
// contentType is the media type of the event data in binary mode, where the
// data need not be JSON. Text is then passed as a JSON string in data, and
// anything else in data_base64. adk-python accepts only JSON bodies here, but
// CloudEvents allows any media type in binary mode.
func messageContentFromEvent(event models.EventarcTriggerRequest, contentType string) (string, error) {
	var message any = event
	if len(event.Data) > 0 && !json.Valid(event.Data) {
		nonJSON := nonJSONEvent{EventarcTriggerRequest: event, DataContentType: contentType}
		if isTextMediaType(contentType) && utf8.Valid(event.Data) {
			text, err := json.Marshal(string(event.Data))
			if err != nil {
				return "", err
			}
			nonJSON.Data = text
		} else {
			nonJSON.Data = nil
			nonJSON.DataBase64 = event.Data
		}
		message = nonJSON
	}
	messageBytes, err := json.Marshal(message)
	if err != nil {
		return "", err
	}
	return string(messageBytes), nil
}

// isTextMediaType reports whether contentType names a text format. A missing
// content type counts as text. The bytes alone cannot decide this: a protobuf
// message can happen to be valid UTF-8, and one event type would then reach
// the agent in two encodings.
func isTextMediaType(contentType string) bool {
	if contentType == "" {
		return true
	}
	// The media type is still returned with mime.ErrInvalidMediaParameter. On
	// any other error it is empty, which counts as not text.
	mediaType, _, _ := mime.ParseMediaType(contentType)
	return strings.HasPrefix(mediaType, "text/") ||
		mediaType == "application/json" || strings.HasSuffix(mediaType, "+json") ||
		mediaType == "application/xml" || strings.HasSuffix(mediaType, "+xml")
}
