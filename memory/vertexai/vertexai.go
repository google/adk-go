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

// Package vertexai provides support for using MemoryBank provided by VertexAI
package vertexai

import (
	"context"
	"fmt"
	"time"

	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/session"
	vertexaiutil "google.golang.org/adk/v2/util/vertexai"
)

type vertexAIService struct {
	client                        *vertexAIClient
	stateKeySessionLastUpdateTime string
}

// ServiceConfig allows you to specify the instance of MemoryBank (by specifying an AgentEngine instance).
// Specifies also a way to convert session events to memories (see StateKeySessionLastUpdateTime)
type ServiceConfig struct {
	vertexaiutil.AgentEngineData
	// StateKeySessionLastUpdateTime controls the process of the generation of memories.
	// If set to "", the whole session is used to generate the memories.
	// If provided, the value is treated as a key for Session State. Retrieved value (time.Time or an RFC3339 string) is used to filter the events to the most recent ones.
	// Warning! The value for State under this key should be set as soon as possible (for instance, during the BeforeRunCallback)
	StateKeySessionLastUpdateTime string
	WaitForCompletion             bool
}

// NewService creates a new instance of Memory Service supported by VertexAI MemoryBank.
func NewService(ctx context.Context, config *ServiceConfig) (memory.Service, error) {
	if config == nil {
		return nil, fmt.Errorf("config cannot be nil")
	}
	client, err := newVertexAIClient(ctx, &vertexAIClientConfig{
		AgentEngineData:   config.AgentEngineData,
		waitForCompletion: config.WaitForCompletion,
	})
	if err != nil {
		return nil, fmt.Errorf("newVertexAIClient failed: %w", err)
	}
	return &vertexAIService{
		client:                        client,
		stateKeySessionLastUpdateTime: config.StateKeySessionLastUpdateTime,
	}, nil
}

var _ memory.Service = &vertexAIService{}

// AddSessionToMemory implements [memory.Service].
func (v *vertexAIService) AddSessionToMemory(ctx context.Context, s session.Session) error {
	if s == nil {
		return fmt.Errorf("session is nil")
	}
	var err error
	if v.stateKeySessionLastUpdateTime == "" {
		// add the whole session
		err = v.client.addWholeSession(ctx, s)
		if err != nil {
			return fmt.Errorf("v.client.addWholeSession failed: %w", err)
		}
		return nil
	}

	// add only events newer than given
	t, err := s.State().Get(v.stateKeySessionLastUpdateTime)
	if err != nil {
		return fmt.Errorf("state.Get(%s) failed: %w", v.stateKeySessionLastUpdateTime, err)
	}

	var tm time.Time
	switch val := t.(type) {
	case time.Time:
		tm = val
	case string:
		// Session backends using JSON/structpb persistence reload time.Time values as RFC3339 strings.
		parsed, err := time.Parse(time.RFC3339Nano, val)
		if err != nil {
			// time.Parse returns a *time.ParseError containing the input string, so return a constant diagnostic without wrapping it.
			return fmt.Errorf("invalid last-update timestamp: expected RFC3339 string")
		}
		tm = parsed
	default:
		return fmt.Errorf("want type time.Time or RFC3339 string, got %T", t)
	}
	err = v.client.addEventsNewerThan(ctx, s, tm)
	if err != nil {
		return fmt.Errorf("v.client.addEventsNewerThan failed: %w", err)
	}

	return nil
}

// AddEventsToMemory implements [memory.Service]. It is not supported.
func (v *vertexAIService) AddEventsToMemory(context.Context, *memory.AddEventsRequest) error {
	return memory.ErrAddEventsUnsupported
}

// AddMemory implements [memory.Service]. It is not supported.
func (v *vertexAIService) AddMemory(context.Context, *memory.AddMemoryRequest) error {
	return memory.ErrAddMemoryUnsupported
}

// DeleteMemory implements [memory.Service]. It is not supported.
func (v *vertexAIService) DeleteMemory(context.Context, *memory.DeleteRequest) error {
	return memory.ErrDeleteUnsupported
}

// SearchMemory implements [memory.Service].
func (v *vertexAIService) SearchMemory(ctx context.Context, req *memory.SearchRequest) (*memory.SearchResponse, error) {
	return v.client.searchMemory(ctx, req)
}
