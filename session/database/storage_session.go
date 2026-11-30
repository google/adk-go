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

package database

import (
	"context"
	"encoding/json"
	"fmt"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

// storageSession corresponds to the 'sessions' table.
type storageSession struct {
	AppName    string `gorm:"primaryKey;"`
	UserID     string `gorm:"primaryKey;"`
	ID         string `gorm:"primaryKey;"`
	State      stateMap
	CreateTime time.Time `gorm:"precision:6"`
	UpdateTime time.Time `gorm:"precision:6"`

	// Has-Many relationship: A session has many events.
	Events []storageEvent `gorm:"foreignKey:AppName,UserID,SessionID;references:AppName,UserID,ID;constraint:OnDelete:CASCADE"`
}

// TableName explicitly sets the table name for the storageSession struct.
func (storageSession) TableName() string {
	return "sessions"
}

// Helper to map from internal struct to GORM struct
func createStorageSession(ctx context.Context, s *localSession) (*storageSession, error) {
	// Keep only microseconds. MySQL stores no more and by default rounds the
	// rest, and rounding up would make the row newer than the session Create
	// returns, so the first AppendEvent on that session would fail as stale.
	now := platform.Now(ctx).Truncate(time.Microsecond)
	return &storageSession{
		UserID:     s.userID,
		AppName:    s.appName,
		ID:         s.sessionID,
		State:      s.state,
		CreateTime: now,
		UpdateTime: now,
	}, nil
}

// Helper to map from GORM struct to internal struct
func createSessionFromStorageSession(storage *storageSession) (*localSession, error) {
	return &localSession{
		appName:   storage.AppName,
		userID:    storage.UserID,
		sessionID: storage.ID,
		state:     storage.State,
		updatedAt: storage.UpdateTime,
	}, nil
}

// storageEvent corresponds to the 'events' table.
type storageEvent struct {
	// On SQLite and PostgreSQL the primary key leads with id, so Get's
	// per-session read cannot use it and scans the whole table. On MySQL,
	// InnoDB already indexes (app_name, user_id, session_id) for the foreign
	// key, so this index removes the filesort. idx_events_app_user_session_ts_id
	// matches Get's filter and ORDER BY timestamp DESC, id DESC, and uses the
	// same name and columns as adk-python. The priorities are explicit because
	// GORM otherwise orders index columns by field position, which would put
	// id first. On MySQL, InnoDB adopts this index for fk_sessions_events and
	// drops its own FK index, so rolling back with DROP INDEX fails with
	// Error 1553 unless another index on (app_name, user_id, session_id) is
	// created first.
	ID        string `gorm:"primaryKey;index:idx_events_app_user_session_ts_id,priority:5,sort:desc"`
	AppName   string `gorm:"primaryKey;index:idx_events_app_user_session_ts_id,priority:1"`
	UserID    string `gorm:"primaryKey;index:idx_events_app_user_session_ts_id,priority:2"`
	SessionID string `gorm:"primaryKey;index:idx_events_app_user_session_ts_id,priority:3"`

	InvocationID string
	Author       string
	// In Python, this is a pickled object. In Go, the raw bytes are the closest
	// equivalent. Unpickling would require a custom library or service.
	Actions                []byte
	LongRunningToolIDsJSON dynamicJSON
	RoutesJSON             dynamicJSON
	OutputJSON             dynamicJSON
	NodeInfoJSON           dynamicJSON
	RequestedInputJSON     dynamicJSON
	Branch                 *string
	IsolationScope         *string
	Timestamp              time.Time `gorm:"precision:6;index:idx_events_app_user_session_ts_id,priority:4,sort:desc"`

	// Fields from llm_response
	Content           dynamicJSON
	GroundingMetadata dynamicJSON
	CustomMetadata    dynamicJSON
	UsageMetadata     dynamicJSON
	CitationMetadata  dynamicJSON

	InputTranscription  dynamicJSON
	OutputTranscription dynamicJSON

	// CacheMetadata carries a context cache from one invocation to the next.
	// Without it every invocation creates a cache that the next cannot find.
	CacheMetadata dynamicJSON

	Partial      *bool
	TurnComplete *bool
	ErrorCode    *string
	ErrorMessage *string
	Interrupted  *bool

	// The model's finish reason, model version, log probabilities and
	// resumption handle. Rows written before these columns existed hold NULL
	// and read back with the fields empty.
	FinishReason            *string
	ModelVersion            *string
	AvgLogprobs             *float64
	LogprobsResult          dynamicJSON
	SessionResumptionHandle *string

	// Belongs-To relationship: An event belongs to a session.
	Session storageSession `gorm:"foreignKey:AppName,UserID,SessionID;references:AppName,UserID,ID"`
}

// TableName explicitly sets the table name for the storageEvent struct.
func (storageEvent) TableName() string {
	return "events"
}

// createStorageEvent translates the application-level Session and Event models
// into a GORM-compatible storageEvent struct, ready for database insertion.
func createStorageEvent(session session.Session, event *session.Event) (*storageEvent, error) {
	// Initialize the base storageEvent with direct field mappings.
	storageEv := &storageEvent{
		ID:           event.ID,
		InvocationID: event.InvocationID,
		Author:       event.Author,
		SessionID:    session.ID(),
		AppName:      session.AppName(),
		UserID:       session.UserID(),
		Timestamp:    event.Timestamp,
	}

	// --- Handle complex or nullable fields ---
	// Serialize the entire Actions struct into a JSON byte slice.
	actionsJSON, err := json.Marshal(event.Actions)
	if err != nil {
		return nil, fmt.Errorf("failed to marshal event actions: %w", err)
	}
	storageEv.Actions = actionsJSON

	// Serialize the list of tool IDs into a JSON string
	if len(event.LongRunningToolIDs) > 0 {
		toolIDsJSON, err := json.Marshal(event.LongRunningToolIDs)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal long running tool IDs: %w", err)
		}
		storageEv.LongRunningToolIDsJSON = toolIDsJSON
	}

	if len(event.Routes) > 0 {
		routesJSON, err := json.Marshal(event.Routes)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal event route: %w", err)
		}
		storageEv.RoutesJSON = routesJSON
	}

	if event.Output != nil {
		outputJSON, err := json.Marshal(event.Output)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal output: %w", err)
		}
		storageEv.OutputJSON = outputJSON
	}

	if event.NodeInfo != nil {
		nodeInfoJSON, err := json.Marshal(event.NodeInfo)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal node info: %w", err)
		}
		storageEv.NodeInfoJSON = nodeInfoJSON
	}

	if event.RequestedInput != nil {
		reqInputJSON, err := json.Marshal(event.RequestedInput)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal requested input: %w", err)
		}
		storageEv.RequestedInputJSON = reqInputJSON
	}

	// Handle optional fields by taking the address of the value.
	// An empty string from the event becomes a nil pointer in storage.
	if event.Branch != "" {
		storageEv.Branch = &event.Branch
	}
	if event.IsolationScope != "" {
		storageEv.IsolationScope = &event.IsolationScope
	}
	if event.ErrorCode != "" {
		storageEv.ErrorCode = &event.ErrorCode
	}
	if event.ErrorMessage != "" {
		storageEv.ErrorMessage = &event.ErrorMessage
	}
	if event.FinishReason != "" {
		finishReason := string(event.FinishReason)
		storageEv.FinishReason = &finishReason
	}
	if event.ModelVersion != "" {
		storageEv.ModelVersion = &event.ModelVersion
	}
	if event.AvgLogprobs != 0 {
		storageEv.AvgLogprobs = &event.AvgLogprobs
	}
	if event.SessionResumptionHandle != "" {
		storageEv.SessionResumptionHandle = &event.SessionResumptionHandle
	}

	// For booleans, we can assign pointers directly.
	storageEv.Partial = &event.Partial
	storageEv.TurnComplete = &event.TurnComplete
	storageEv.Interrupted = &event.Interrupted

	// --- Handle JSON content fields ---
	if event.Content != nil {
		storageEv.Content, err = json.Marshal(event.Content)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal content: %w", err)
		}
	}
	if event.GroundingMetadata != nil {
		storageEv.GroundingMetadata, err = json.Marshal(event.GroundingMetadata)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal grounding metadata: %w", err)
		}
	}
	if len(event.CustomMetadata) > 0 {
		storageEv.CustomMetadata, err = json.Marshal(event.CustomMetadata)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal custom metadata: %w", err)
		}
	}
	if event.UsageMetadata != nil {
		storageEv.UsageMetadata, err = json.Marshal(event.UsageMetadata)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal usage metadata: %w", err)
		}
	}
	if event.CitationMetadata != nil {
		storageEv.CitationMetadata, err = json.Marshal(event.CitationMetadata)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal citation metadata: %w", err)
		}
	}
	if event.LogprobsResult != nil {
		storageEv.LogprobsResult, err = json.Marshal(event.LogprobsResult)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal logprobs result: %w", err)
		}
	}
	if event.InputTranscription != nil {
		storageEv.InputTranscription, err = json.Marshal(event.InputTranscription)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal input transcription: %w", err)
		}
	}
	if event.OutputTranscription != nil {
		storageEv.OutputTranscription, err = json.Marshal(event.OutputTranscription)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal output transcription: %w", err)
		}
	}
	if event.CacheMetadata != nil {
		storageEv.CacheMetadata, err = json.Marshal(event.CacheMetadata)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal cache metadata: %w", err)
		}
	}

	return storageEv, nil
}

// derefOrZero safely dereferences a pointer, returning the zero value
// of its type if the pointer is nil.
func derefOrZero[T any](p *T) T {
	if p == nil {
		var zero T
		return zero
	}
	return *p
}

// createEventFromStorageEvent translates a GORM storageEvent back into an
// application-level Event model.
func createEventFromStorageEvent(se *storageEvent) (*session.Event, error) {
	var actions session.EventActions
	if len(se.Actions) > 0 {
		if err := json.Unmarshal(se.Actions, &actions); err != nil {
			return nil, fmt.Errorf("failed to unmarshal actions: %w", err)
		}
	}

	var content *genai.Content
	if len(se.Content) > 0 {
		if err := json.Unmarshal(se.Content, &content); err != nil {
			return nil, fmt.Errorf("failed to unmarshal content: %w", err)
		}
	}

	var groundingMetadata *genai.GroundingMetadata
	if len(se.GroundingMetadata) > 0 {
		if err := json.Unmarshal(se.GroundingMetadata, &groundingMetadata); err != nil {
			return nil, fmt.Errorf("failed to unmarshal grounding metadata: %w", err)
		}
	}

	var customMetadata map[string]any
	if len(se.CustomMetadata) > 0 {
		if err := json.Unmarshal(se.CustomMetadata, &customMetadata); err != nil {
			return nil, fmt.Errorf("failed to unmarshal custom metadata: %w", err)
		}
	}

	var usageMetadata *genai.GenerateContentResponseUsageMetadata
	if len(se.UsageMetadata) > 0 {
		if err := json.Unmarshal(se.UsageMetadata, &usageMetadata); err != nil {
			return nil, fmt.Errorf("failed to unmarshal usage metadata: %w", err)
		}
	}

	var citationMetadata *genai.CitationMetadata
	if len(se.CitationMetadata) > 0 {
		if err := json.Unmarshal(se.CitationMetadata, &citationMetadata); err != nil {
			return nil, fmt.Errorf("failed to unmarshal citation metadata: %w", err)
		}
	}

	var logprobsResult *genai.LogprobsResult
	if len(se.LogprobsResult) > 0 {
		if err := json.Unmarshal(se.LogprobsResult, &logprobsResult); err != nil {
			return nil, fmt.Errorf("failed to unmarshal logprobs result: %w", err)
		}
	}

	var inputTranscription *genai.Transcription
	if len(se.InputTranscription) > 0 {
		if err := json.Unmarshal(se.InputTranscription, &inputTranscription); err != nil {
			return nil, fmt.Errorf("failed to unmarshal input transcription: %w", err)
		}
	}

	var outputTranscription *genai.Transcription
	if len(se.OutputTranscription) > 0 {
		if err := json.Unmarshal(se.OutputTranscription, &outputTranscription); err != nil {
			return nil, fmt.Errorf("failed to unmarshal output transcription: %w", err)
		}
	}

	var cacheMetadata *model.CacheMetadata
	if len(se.CacheMetadata) > 0 {
		if err := json.Unmarshal(se.CacheMetadata, &cacheMetadata); err != nil {
			return nil, fmt.Errorf("failed to unmarshal cache metadata: %w", err)
		}
	}

	// --- Handle JSON-encoded *string field ---
	var toolIDs []string
	if se.LongRunningToolIDsJSON != nil {
		if err := json.Unmarshal([]byte(se.LongRunningToolIDsJSON), &toolIDs); err != nil {
			return nil, fmt.Errorf("failed to unmarshal long running tool IDs: %w", err)
		}
	}

	var routes []string
	if se.RoutesJSON != nil {
		if err := json.Unmarshal([]byte(se.RoutesJSON), &routes); err != nil {
			return nil, fmt.Errorf("failed to unmarshal event route: %w", err)
		}
	}

	var output any
	if se.OutputJSON != nil {
		if err := json.Unmarshal([]byte(se.OutputJSON), &output); err != nil {
			return nil, fmt.Errorf("failed to unmarshal output: %w", err)
		}
	}

	var nodeInfo *session.NodeInfo
	if se.NodeInfoJSON != nil {
		if err := json.Unmarshal([]byte(se.NodeInfoJSON), &nodeInfo); err != nil {
			return nil, fmt.Errorf("failed to unmarshal node info: %w", err)
		}
	}

	var requestedInput *session.RequestInput
	if se.RequestedInputJSON != nil {
		if err := json.Unmarshal([]byte(se.RequestedInputJSON), &requestedInput); err != nil {
			return nil, fmt.Errorf("failed to unmarshal requested input: %w", err)
		}
	}

	// --- Handle simple pointer fields (dereference or use zero value) ---
	// Use the helper to safely get the value or its zero-value default
	branch := derefOrZero(se.Branch)
	isolationScope := derefOrZero(se.IsolationScope)
	errorCode := derefOrZero(se.ErrorCode)
	errorMessage := derefOrZero(se.ErrorMessage)
	partial := derefOrZero(se.Partial)
	turnComplete := derefOrZero(se.TurnComplete)
	interrupted := derefOrZero(se.Interrupted)

	// --- Assemble the final Event struct ---
	event := &session.Event{
		ID:                 se.ID,
		InvocationID:       se.InvocationID,
		Author:             se.Author,
		Timestamp:          se.Timestamp,
		Actions:            actions,
		LongRunningToolIDs: toolIDs,
		Routes:             routes,
		Branch:             branch,
		IsolationScope:     isolationScope,
		Output:             output,
		NodeInfo:           nodeInfo,
		RequestedInput:     requestedInput,
		LLMResponse: model.LLMResponse{
			Content:             content,
			GroundingMetadata:   groundingMetadata,
			CustomMetadata:      customMetadata,
			UsageMetadata:       usageMetadata,
			CitationMetadata:    citationMetadata,
			InputTranscription:  inputTranscription,
			OutputTranscription: outputTranscription,
			CacheMetadata:       cacheMetadata,
			ErrorCode:           errorCode,
			ErrorMessage:        errorMessage,
			Partial:             partial,
			TurnComplete:        turnComplete,
			Interrupted:         interrupted,
			FinishReason:        genai.FinishReason(derefOrZero(se.FinishReason)),
			ModelVersion:        derefOrZero(se.ModelVersion),
			AvgLogprobs:         derefOrZero(se.AvgLogprobs),
			LogprobsResult:      logprobsResult,

			SessionResumptionHandle: derefOrZero(se.SessionResumptionHandle),
		},
	}

	return event, nil
}

// AppState corresponds to the 'app_states' table.
type storageAppState struct {
	AppName    string `gorm:"primaryKey;"`
	State      stateMap
	UpdateTime time.Time `gorm:"precision:6"`
}

// TableName explicitly sets the table name for the AppState struct.
func (storageAppState) TableName() string {
	return "app_states"
}

// UserState corresponds to the 'user_states' table.
type storageUserState struct {
	AppName    string `gorm:"primaryKey;"`
	UserID     string `gorm:"primaryKey;"`
	State      stateMap
	UpdateTime time.Time `gorm:"precision:6"`
}

// TableName explicitly sets the table name for the UserState struct.
func (storageUserState) TableName() string {
	return "user_states"
}
