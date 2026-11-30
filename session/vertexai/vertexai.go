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

// Package vertexai provides a session.Service backed by the Vertex AI
// Agent Engine runtime.
package vertexai

import (
	"context"
	"fmt"

	"golang.org/x/sync/errgroup"
	"google.golang.org/api/option"

	"google.golang.org/adk/v2/session"
)

// VertexAiSessionService
type vertexAiService struct {
	client *vertexAiClient
}

// VertexAIServiceConfig configures a Vertex AI-backed session service.
type VertexAIServiceConfig struct {
	// ProjectID with VertexAI API enabled.
	ProjectID string
	// Location where the reasoningEngine is running.
	Location string
	// ReasoningEngine is the runtime in the agent engine which will store the
	// sessions.
	// Optimal way is to create reasoningEngine per app.
	// For example, a reasoningEngine can be created via the Vertex AI REST
	// API's 'projects.locations.reasoningEngines.create' method.
	ReasoningEngine string
}

// NewSessionService returns a [session.Service] that stores sessions in the
// Vertex AI Agent Engine runtime cfg names.
//
// A session ID must be a short ID matching ^[A-Za-z0-9_-]+$, or a resource
// name ending in "/sessions/<id>", which is reduced to <id>; a resource name
// of another reasoning engine is an error. Create, Get, Delete and
// AppendEvent return an error for any other ID, the empty one included in
// Get, Delete and AppendEvent, before any request is sent. Create with an
// empty session ID has Agent Engine assign one.
func NewSessionService(ctx context.Context, cfg VertexAIServiceConfig, opts ...option.ClientOption) (session.Service, error) {
	client, err := newVertexAiClient(ctx, cfg.Location, cfg.ProjectID, cfg.ReasoningEngine, opts...)
	if err != nil {
		return nil, fmt.Errorf("failed to create Vertex AI client: %w", err)
	}

	return &vertexAiService{client: client}, nil
}

func (s *vertexAiService) Create(ctx context.Context, req *session.CreateRequest) (*session.CreateResponse, error) {
	if req.AppName == "" || req.UserID == "" {
		return nil, fmt.Errorf("app_name and user_id are required, got app_name: %q, user_id: %q", req.AppName, req.UserID)
	}
	// Without an ID Agent Engine assigns one, so only a given ID is checked.
	if req.SessionID != "" {
		id, err := s.client.resolveSessionID(req.AppName, req.SessionID)
		if err != nil {
			return nil, err
		}
		r := *req
		r.SessionID = id
		req = &r
	}
	sess, err := s.client.createSession(ctx, req)
	if err != nil {
		return nil, fmt.Errorf("failed to create session: %w", err)
	}
	return &session.CreateResponse{Session: sess}, nil
}

func (s *vertexAiService) Get(ctx context.Context, req *session.GetRequest) (*session.GetResponse, error) {
	if req.AppName == "" || req.UserID == "" || req.SessionID == "" {
		return nil, fmt.Errorf("app_name, user_id and session_id are required, got app_name: %q, user_id: %q, session_id: %q", req.AppName, req.UserID, req.SessionID)
	}
	id, err := s.client.resolveSessionID(req.AppName, req.SessionID)
	if err != nil {
		return nil, err
	}
	r := *req
	r.SessionID = id
	req = &r

	// gCtx will be canceled if either function returns an error
	g, gCtx := errgroup.WithContext(ctx)

	var (
		sess      *localSession
		events    []*session.Event
		getErr    error
		eventsErr error
	)

	g.Go(func() error {
		sess, getErr = s.client.getSession(gCtx, req)
		if getErr != nil {
			return fmt.Errorf("failed to get session: %w", getErr)
		}
		return nil
	})

	if !req.ExcludeEvents {
		g.Go(func() error {
			events, eventsErr = s.client.listSessionEvents(gCtx, req.AppName, req.SessionID, req.After, req.NumRecentEvents)
			if eventsErr != nil {
				return fmt.Errorf("failed to list session events: %w", eventsErr)
			}
			return nil
		})
	}

	if err := g.Wait(); err != nil {
		// Without ExcludeEvents both calls run concurrently against the same
		// session, so a missing one can surface from either, and whichever
		// loses the race reports the context cancellation instead. Report the
		// missing session whenever a call saw it, so callers can rely on
		// errors.Is(err, session.ErrNotFound).
		for _, callErr := range []error{getErr, eventsErr} {
			if callErr != nil && isNotFoundError(callErr) {
				return nil, fmt.Errorf("%w: %q: %w", session.ErrNotFound, req.SessionID, callErr)
			}
		}
		return nil, err
	}
	sess.events = events
	return &session.GetResponse{Session: sess}, nil
}

func (s *vertexAiService) List(ctx context.Context, req *session.ListRequest) (*session.ListResponse, error) {
	if req.AppName == "" {
		return nil, fmt.Errorf("app_name is required, got app_name: %q", req.AppName)
	}
	sessions, err := s.client.listSessions(ctx, req)
	if err != nil {
		return nil, fmt.Errorf("failed to request sessions list: %w", err)
	}
	return &session.ListResponse{Sessions: sessions}, nil
}

func (s *vertexAiService) Delete(ctx context.Context, req *session.DeleteRequest) error {
	if req.AppName == "" || req.UserID == "" || req.SessionID == "" {
		return fmt.Errorf("app_name, user_id and session_id are required, got app_name: %q, user_id: %q, session_id: %q", req.AppName, req.UserID, req.SessionID)
	}
	id, err := s.client.resolveSessionID(req.AppName, req.SessionID)
	if err != nil {
		return err
	}
	r := *req
	r.SessionID = id
	err = s.client.deleteSession(ctx, &r)
	if err != nil {
		return fmt.Errorf("failed to delete session: %w", err)
	}
	return nil
}

func (s *vertexAiService) AppendEvent(ctx context.Context, sess session.Session, event *session.Event) error {
	if sess == nil {
		return fmt.Errorf("session is nil")
	}
	if sess.ID() == "" || event == nil {
		return fmt.Errorf("session_id and event are required, got session_id: %q, event_id: %t", sess.ID(), event == nil)
	}
	if err := checkSessionID(sess.ID()); err != nil {
		return err
	}
	// temp: keys are scoped to the current invocation and must not reach storage.
	// The local session below still receives the untrimmed event, which is what
	// keeps them readable for the rest of the invocation.
	err := s.client.appendEvent(ctx, sess.AppName(), sess.ID(), trimTempDeltaState(event))
	if err != nil {
		return fmt.Errorf("failed to append event: %w", err)
	}
	sessInt, ok := sess.(*localSession)
	if !ok {
		return fmt.Errorf("AppendEvent for Vertex AI service only supports sessions created by it, got %T", sess)
	}
	err = sessInt.appendEvent(event)
	if err != nil {
		return fmt.Errorf("failed to append event: %w", err)
	}
	return nil
}
