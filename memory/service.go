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

// Package memory defines the entities to interact with agent memory (long-term knowledge).
package memory

import (
	"context"
	"errors"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/session"
)

// Service is a definition of the memory service.
//
// The service ingests sessions into memory so that it can be used for
// user queries across user-scoped sessions.
type Service interface {
	// AddSession adds a session to the memory service.
	//
	// A session can be added multiple times during its lifetime.
	AddSessionToMemory(ctx context.Context, s session.Session) error
	// SearchMemory returns memory entries relevant to the given query.
	// Empty slice is returned if there are no matches.
	SearchMemory(ctx context.Context, req *SearchRequest) (*SearchResponse, error)
	// AddEventsToMemory appends an incremental batch of events to the scope
	// named by req, without re-ingesting a full session.
	//
	// req must not be nil. Events already stored for the scope are kept: the
	// batch never replaces them. Implementations document how they treat
	// events that repeat an ID already stored. A service that cannot add
	// events returns [ErrAddEventsUnsupported].
	AddEventsToMemory(ctx context.Context, req *AddEventsRequest) error
	// AddMemory adds the entries of req.Memories to the scope of req.AppName
	// and req.UserID as they are, without deriving them from events.
	//
	// req must not be nil. A service that cannot store entries directly
	// returns [ErrAddMemoryUnsupported].
	AddMemory(ctx context.Context, req *AddMemoryRequest) error
	// DeleteMemory removes the entry req.MemoryID from the scope of
	// req.AppName and req.UserID.
	//
	// req must not be nil. Deleting an ID that is not stored in the scope, or
	// an empty ID, is not an error and changes nothing. A service that cannot
	// delete entries returns [ErrDeleteUnsupported].
	DeleteMemory(ctx context.Context, req *DeleteRequest) error
}

// SearchRequest represents a request for memory search.
type SearchRequest struct {
	Query   string
	UserID  string
	AppName string
}

// SearchResponse represents the response from a memory search.
type SearchResponse struct {
	Memories []Entry
}

// Entry represents a single memory entry.
type Entry struct {
	// ID is the unique identifier of the memory.
	ID string
	// Content contains the main content of the memory.
	Content *genai.Content
	// Author of the memory.
	Author string
	// Timestamp shows when the original content of this memory happened.
	// It is forwarded to the LLM formatted as ISO 8601.
	Timestamp time.Time
	// CustomMetadata contains optional custom metadata associated with the memory.
	CustomMetadata map[string]any
}

// ErrAddEventsUnsupported is returned by [Service.AddEventsToMemory] when the
// service does not support adding events. It wraps [errors.ErrUnsupported]. A
// caller that receives it can ingest the full session with
// [Service.AddSessionToMemory] instead, as its message says.
var ErrAddEventsUnsupported error = &unsupportedError{
	msg: "memory: service does not support adding event deltas; call Service.AddSessionToMemory to ingest the full session",
}

// ErrAddMemoryUnsupported is returned by [Service.AddMemory] when the service
// does not support adding entries directly. It wraps [errors.ErrUnsupported].
var ErrAddMemoryUnsupported error = &unsupportedError{
	msg: "memory: service does not support adding memories directly",
}

// ErrDeleteUnsupported is returned by [Service.DeleteMemory] when the service
// does not support deleting entries. It wraps [errors.ErrUnsupported].
var ErrDeleteUnsupported error = &unsupportedError{
	msg: "memory: service does not support deleting memories",
}

// unsupportedError is an error that wraps [errors.ErrUnsupported] with a
// specific message.
type unsupportedError struct {
	msg string
}

func (e *unsupportedError) Error() string { return e.msg }

func (e *unsupportedError) Unwrap() error { return errors.ErrUnsupported }

// AddEventsRequest is the parameter for [Service.AddEventsToMemory].
type AddEventsRequest struct {
	// AppName is the application name for memory scope.
	AppName string
	// UserID is the user ID for memory scope.
	UserID string
	// SessionID is the optional session ID for memory partitioning.
	// In the in-memory service, an empty SessionID ("") places the events in a
	// shared default bucket per (AppName, UserID). The default bucket is
	// distinct from the bucket of every session, including a session whose ID
	// is "" added with AddSessionToMemory. Implementations for which session
	// partitioning does not apply may ignore SessionID.
	SessionID string
	// Events is the ordered slice of events to add to memory.
	Events []*session.Event
	// CustomMetadata holds optional, implementation-defined metadata for memory
	// generation. The in-memory service ignores CustomMetadata.
	CustomMetadata map[string]any
}

// AddMemoryRequest is the parameter for [Service.AddMemory].
type AddMemoryRequest struct {
	// AppName is the application name for memory scope.
	AppName string
	// UserID is the user ID for memory scope.
	UserID string
	// Memories holds the entries to add.
	Memories []Entry
	// CustomMetadata holds optional, implementation-defined metadata for the
	// write.
	CustomMetadata map[string]any
}

// DeleteRequest is the parameter for [Service.DeleteMemory].
type DeleteRequest struct {
	// AppName is the application name for memory scope.
	AppName string
	// UserID is the user ID for memory scope.
	UserID string
	// MemoryID is the [Entry.ID] of the memory to delete, as returned by
	// [Service.SearchMemory].
	MemoryID string
}
