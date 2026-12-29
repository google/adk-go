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

package controllers

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"net/url"
	"reflect"
	"slices"
	"strings"

	"github.com/gorilla/mux"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/fileuriinternal"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/server/adkrest/internal/models"
	"google.golang.org/adk/v2/server/authz"
	"google.golang.org/adk/v2/server/fileuri"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
	"google.golang.org/adk/v2/tool/toolconfirmation"
	"google.golang.org/adk/v2/workflow"
)

// TODO: Confirm error handling and target semantic for REST API.

// SessionsAPIController is the controller for the Sessions API.
type SessionsAPIController struct {
	service       session.Service
	authorizer    authz.Authorizer
	fileURIPolicy *fileuri.Policy
}

// NewSessionsAPIController creates a new SessionsAPIController.
func NewSessionsAPIController(service session.Service) *SessionsAPIController {
	return &SessionsAPIController{service: service, authorizer: authz.NewNoop()}
}

// WithAuthorizer sets the authorizer for the Controller. Provided in order not to change NewSessionsAPIController.
func (c *SessionsAPIController) WithAuthorizer(authorizer authz.Authorizer) {
	c.authorizer = authorizer
}

// WithFileURIPolicy sets the policy that decides which file URIs in the events
// of a new session are stored, and so reach the model on a later run. A denied
// file part is stored as a text placeholder. A nil policy, the default, denies
// every file URI, unless the ADK_ALLOW_ALL_FILE_URIS environment variable is
// "1" or "true". See [fileuri.Policy].
func (c *SessionsAPIController) WithFileURIPolicy(policy *fileuri.Policy) {
	c.fileURIPolicy = policy
}

// CreateSessionHandler is an HTTP handler for the create session API.
//
// The request's state seeds the new session's own state. "app:" and "user:"
// keys in it are ignored: they would write state that other sessions read.
func (c *SessionsAPIController) CreateSessionHandler(rw http.ResponseWriter, req *http.Request) {
	params := mux.Vars(req)
	sessionID, err := models.SessionIDFromHTTPParameters(params)
	if err != nil {
		http.Error(rw, err.Error(), http.StatusBadRequest)
		return
	}

	if c.authorizer != nil {
		if err := c.authorizer.CanActAsUser(req.Context(), sessionID.UserID); err != nil {
			authz.WriteHTTPStatusForAuthError(rw, err)
			return
		}
	}

	createSessionRequest := models.CreateSessionRequest{}
	if req.Body != nil {
		err := json.NewDecoder(req.Body).Decode(&createSessionRequest)
		if err != nil && !errors.Is(err, io.EOF) {
			http.Error(rw, err.Error(), http.StatusBadRequest)
			return
		}
	}
	if sessionID.ID == "" {
		if err := validateBodySessionID(sessionID.AppName, sessionID.UserID, createSessionRequest.SessionID); err != nil {
			http.Error(rw, err.Error(), http.StatusBadRequest)
			return
		}
		sessionID.ID = createSessionRequest.SessionID
	} else if createSessionRequest.SessionID != "" && createSessionRequest.SessionID != sessionID.ID {
		http.Error(rw, "sessionId in request body does not match session_id in URL path", http.StatusBadRequest)
		return
	}
	// Null parts are dropped rather than rejected; see decodeRequestBody.
	for _, event := range createSessionRequest.Events {
		if event.Content != nil {
			event.Content.Parts = slices.DeleteFunc(event.Content.Parts, func(p *genai.Part) bool {
				return p == nil
			})
		}
	}
	// Validate before anything is created, so a rejected request leaves no
	// session behind.
	if err := validateSessionInitializationEvents(createSessionRequest.Events); err != nil {
		http.Error(rw, err.Error(), http.StatusBadRequest)
		return
	}
	// Convert every event before creating anything, so an event the request
	// cannot carry is a 400 with no session left behind, rather than a 500
	// after the session is already stored.
	events := make([]*session.Event, 0, len(createSessionRequest.Events))
	for i, event := range createSessionRequest.Events {
		sessionEvent, err := models.ToSessionEvent(event)
		if err != nil {
			http.Error(rw, fmt.Sprintf("events[%d]: %v", i, err), http.StatusBadRequest)
			return
		}
		events = append(events, sessionEvent)
	}
	// After validation, so a denied file part replaced by placeholder text
	// cannot hide anything else the part carried from it, and after
	// conversion, so a request refused by either never reaches the policy.
	for _, event := range events {
		event.Content = fileuriinternal.CheckContent(req.Context(), event.Content, c.fileURIPolicy.CheckPart)
	}
	// A client may seed the new session's own state, but not state that
	// other sessions read. See isSharedStateKey.
	//
	// Such keys are dropped rather than refused, as UpdateSessionHandler
	// refuses them, because the web UI imports a session by posting an
	// exported session's whole state, and a read merges app- and user-scoped
	// state into it. A create has no stored session to tell that echo from a
	// write, and dropping the keys leaves the shared state as stored, which
	// the new session reads anyway. adk-python writes these keys as sent;
	// adk-js refuses them with 400, which breaks that import.
	maps.DeleteFunc(createSessionRequest.State, func(key string, _ any) bool {
		return isSharedStateKey(key)
	})
	respSession, err := c.createSession(req.Context(), sessionID, createSessionRequest.State, events)
	if err != nil {
		http.Error(rw, err.Error(), http.StatusInternalServerError)
		return
	}
	EncodeJSONResponse(respSession, http.StatusOK, rw)
}

// validateBodySessionID refuses a sessionId from the create request body that
// the /sessions/{session_id} routes could not address afterwards.
//
// Those routes match {session_id} as one segment of the decoded, cleaned path.
// An ID containing "/" spans several segments however it is encoded, and the
// router redirects a "." or ".." segment to the path with it resolved away, so
// a session created under any of them could be listed but never read, updated
// or deleted; an ID ending in "/" even made DELETE remove the session without
// the slash. A {session_id} taken from the URL cannot take these values, so only
// the body needs the check. An empty ID is allowed and means "generate one".
//
// The routes also carry the ID in the request line, which net/http refuses with
// 431 Request Header Fields Too Large once the request line and headers exceed
// the server's MaxHeaderBytes. The percent-encoded app name, user ID and session
// ID are therefore capped together at maxSessionPathParamBytes. The app name and
// user ID count because every later URL carries them too. The body itself may be
// far larger than the cap, and one byte of the ID can take three in the URL.
// The cap counts the lengths url.PathEscape produces; a client that also escapes
// the reserved characters url.PathEscape leaves alone, such as ":" or "@",
// builds a longer URL and has only the headroom above the cap to absorb it.
//
// Neither error echoes the ID back: it is client data, and the body limit lets
// it run to megabytes.
func validateBodySessionID(appName, userID, id string) error {
	if id == "" {
		return nil
	}
	if strings.Contains(id, "/") || id == "." || id == ".." {
		return errors.New(`sessionId in request body cannot be used in a URL path: it must not contain "/" or be "." or ".."`)
	}
	// Percent-encoding never shortens a string, so parameters already over the
	// cap unencoded are refused without building their encoded copies, which
	// can be three times their size.
	if len(appName)+len(userID)+len(id) > maxSessionPathParamBytes ||
		len(url.PathEscape(appName))+len(url.PathEscape(userID))+len(url.PathEscape(id)) > maxSessionPathParamBytes {
		return fmt.Errorf("sessionId in request body cannot be used in a URL path: percent-encoded together with the app name and user ID, it is longer than the limit of %d bytes", maxSessionPathParamBytes)
	}
	return nil
}

// maxSessionPathParamBytes is the longest the percent-encoded app name, user ID
// and body sessionId may be together when the create session endpoint takes the
// session ID from its request body.
//
// It is half of http.DefaultMaxHeaderBytes, the limit the web launcher's server
// runs with. The other half is deliberate headroom for the method, the fixed
// parts of the path, any prefix the server is mounted under and the request
// headers of a later GET, PATCH or DELETE on the session. An ID somewhat over
// the cap would still fit a default server's request line, but is refused all
// the same.
const maxSessionPathParamBytes = http.DefaultMaxHeaderBytes / 2

func (c *SessionsAPIController) createSession(ctx context.Context, sessionID models.SessionID, state map[string]any, events []*session.Event) (models.Session, error) {
	session, err := c.service.Create(ctx, &session.CreateRequest{
		AppName:   sessionID.AppName,
		UserID:    sessionID.UserID,
		SessionID: sessionID.ID,
		State:     state,
	})
	if err != nil {
		return models.Session{}, err
	}
	for _, event := range events {
		// An event sent without a timestamp arrives with the zero time. Stored
		// as it is, it moves the session's last update back to year 1, so the
		// session reports lastUpdateTime -62135596800 and sorts as the oldest
		// in the list, and session/database reads it back ahead of any event
		// that has a timestamp. adk-python's Event defaults the timestamp to
		// the current time, and the runner stamps the events it stores the
		// same way, so stamp the time the event is stored.
		if event.Timestamp.IsZero() {
			event.Timestamp = platform.Now(ctx)
		}
		err = c.service.AppendEvent(ctx, session.Session, event)
		if err != nil {
			return models.Session{}, err
		}
	}
	return models.FromSession(session.Session)
}

// adkProtocolFunctionNames are the function calls ADK generates itself to drive
// human-in-the-loop flows, as opposed to calls to a tool.
var adkProtocolFunctionNames = []string{
	toolconfirmation.FunctionCallName,
	toolauth.RequestCredentialFunctionCallName,
	workflow.WorkflowInputFunctionCallName,
}

// validateSessionInitializationEvents rejects events submitted with a new
// session that claim to be ADK-generated: ones carrying event actions,
// long-running tool IDs, workflow routes, an input request, or a call to or
// response from one of [adkProtocolFunctionNames].
//
// Those fields are runtime output. Accepting them from a client would let it
// write app- and user-scoped state through Actions.StateDelta, which other
// sessions and users read, or plant the calls ADK reserves for its own
// confirmation, credential and input requests. Ordinary messages, tool calls
// and tool responses are allowed, so a conversation that used tools can still
// be restored.
//
// This mirrors adk-python's _validate_session_initialization_events. Routes
// and RequestedInput have no counterpart there because Python carries them
// elsewhere — the route in EventActions, the input request in the
// adk_request_input call — where its check already rejects them. Go keeps
// them on the event, so they are checked explicitly.
func validateSessionInitializationEvents(events []models.Event) error {
	for i, event := range events {
		var disallowed string
		switch {
		case len(event.LongRunningToolIDs) > 0:
			disallowed = "long-running tool IDs"
		case hasEventActions(event.Actions):
			disallowed = "event actions"
		case len(event.Routes) > 0:
			disallowed = "workflow routes"
		case event.RequestedInput != nil:
			disallowed = "an input request"
		case callsADKProtocolFunction(event.Content):
			disallowed = "ADK protocol function calls"
		default:
			continue
		}
		return fmt.Errorf("session initialization event %d cannot include %s", i, disallowed)
	}
	return nil
}

// hasEventActions reports whether any field of actions is set. It checks every
// field by reflection rather than by name, so a field added to
// [models.EventActions] is covered without changing this function. An empty
// map counts as unset: every event the runtime writes reads back with
// "stateDelta": {} and "artifactDelta": {}.
func hasEventActions(actions models.EventActions) bool {
	for _, field := range reflect.ValueOf(actions).Fields() {
		switch field.Kind() {
		case reflect.Map, reflect.Slice:
			if field.Len() > 0 {
				return true
			}
		default:
			if !field.IsZero() {
				return true
			}
		}
	}
	return false
}

// callsADKProtocolFunction reports whether content holds a function call or
// function response named in [adkProtocolFunctionNames].
func callsADKProtocolFunction(content *genai.Content) bool {
	for _, call := range utils.FunctionCalls(content) {
		if slices.Contains(adkProtocolFunctionNames, call.Name) {
			return true
		}
	}
	for _, response := range utils.FunctionResponses(content) {
		if slices.Contains(adkProtocolFunctionNames, response.Name) {
			return true
		}
	}
	return false
}

// DeleteSessionHandler handles deleting a specific session.
func (c *SessionsAPIController) DeleteSessionHandler(rw http.ResponseWriter, req *http.Request) {
	params := mux.Vars(req)
	sessionID, err := models.SessionIDFromHTTPParameters(params)
	if err != nil {
		http.Error(rw, err.Error(), http.StatusBadRequest)
		return
	}
	if sessionID.ID == "" {
		http.Error(rw, "session_id parameter is required", http.StatusBadRequest)
		return
	}
	if c.authorizer != nil {
		if err := c.authorizer.CanActAsUser(req.Context(), sessionID.UserID); err != nil {
			authz.WriteHTTPStatusForAuthError(rw, err)
			return
		}
	}

	err = c.service.Delete(req.Context(), &session.DeleteRequest{
		AppName:   sessionID.AppName,
		UserID:    sessionID.UserID,
		SessionID: sessionID.ID,
	})
	if err != nil {
		http.Error(rw, err.Error(), http.StatusInternalServerError)
		return
	}
	EncodeJSONResponse(nil, http.StatusOK, rw)
}

// GetSessionHandler retrieves a specific session by its ID.
func (c *SessionsAPIController) GetSessionHandler(rw http.ResponseWriter, req *http.Request) {
	params := mux.Vars(req)
	sessionID, err := models.SessionIDFromHTTPParameters(params)
	if err != nil {
		http.Error(rw, err.Error(), http.StatusBadRequest)
		return
	}
	if sessionID.ID == "" {
		http.Error(rw, "session_id parameter is required", http.StatusBadRequest)
		return
	}

	if c.authorizer != nil {
		if err := c.authorizer.CanActAsUser(req.Context(), sessionID.UserID); err != nil {
			authz.WriteHTTPStatusForAuthError(rw, err)
			return
		}
	}

	storedSession, err := c.service.Get(req.Context(), &session.GetRequest{
		AppName:   sessionID.AppName,
		UserID:    sessionID.UserID,
		SessionID: sessionID.ID,
	})
	if err != nil {
		writeSessionServiceError(rw, err)
		return
	}
	session, err := models.FromSession(storedSession.Session)
	if err != nil {
		http.Error(rw, err.Error(), http.StatusInternalServerError)
		return
	}
	EncodeJSONResponse(session, http.StatusOK, rw)
}

// UpdateSessionHandler applies a state delta to an existing session and returns
// the updated session.
//
// The ADK web UI PATCHes this route to rename a session — the new name is
// written to state as __session_metadata__.displayName — and to edit session
// state by hand. The delta is applied through [session.Service] by appending an
// event carrying it in Actions.StateDelta, the same path an agent turn takes,
// so every backend persists and scopes the change identically.
func (c *SessionsAPIController) UpdateSessionHandler(rw http.ResponseWriter, req *http.Request) {
	params := mux.Vars(req)
	sessionID, err := models.SessionIDFromHTTPParameters(params)
	if err != nil {
		http.Error(rw, err.Error(), http.StatusBadRequest)
		return
	}
	if sessionID.ID == "" {
		http.Error(rw, "session_id parameter is required", http.StatusBadRequest)
		return
	}
	if c.authorizer != nil {
		if err := c.authorizer.CanActAsUser(req.Context(), sessionID.UserID); err != nil {
			authz.WriteHTTPStatusForAuthError(rw, err)
			return
		}
	}

	updateRequest := models.UpdateSessionRequest{}
	if req.Body != nil {
		err := json.NewDecoder(req.Body).Decode(&updateRequest)
		if err != nil && !errors.Is(err, io.EOF) {
			http.Error(rw, err.Error(), http.StatusBadRequest)
			return
		}
	}

	getRequest := &session.GetRequest{
		AppName:   sessionID.AppName,
		UserID:    sessionID.UserID,
		SessionID: sessionID.ID,
	}
	storedSession, err := c.service.Get(req.Context(), getRequest)
	if err != nil {
		writeSessionServiceError(rw, err)
		return
	}

	// Reject scoped keys before they reach the service. A state delta is
	// split by prefix on the way to storage: "app:" lands in app-wide state
	// shared by every user, and "user:" in state shared by every session that
	// user owns. Passing a client's delta through unfiltered would make this
	// the one REST route that writes outside the session it names — a caller
	// could PATCH their own session and change what every other user of the
	// app sees.
	//
	// What the client echoes back is not a write, so drop that first. See
	// dropEchoedKeys.
	stateDelta := dropEchoedKeys(updateRequest.StateDelta, storedSession.Session.State())
	if scoped := keysMatching(stateDelta, isScopedStateKey); len(scoped) > 0 {
		http.Error(rw, fmt.Sprintf(
			"stateDelta may only contain session-scoped keys; remove %v (the %q, %q and %q prefixes write outside this session)",
			scoped, session.KeyPrefixApp, session.KeyPrefixUser, session.KeyPrefixTemp),
			http.StatusBadRequest)
		return
	}

	// An empty or absent delta is a no-op: return the session as it stands
	// rather than record an event that changes nothing.
	if len(stateDelta) > 0 {
		event := session.NewEvent(req.Context(), platform.NewUUID(req.Context()))
		event.Author = "user"
		event.Actions.StateDelta = stateDelta
		if err := c.service.AppendEvent(req.Context(), storedSession.Session, event); err != nil {
			writeSessionServiceError(rw, err)
			return
		}
		// Re-read: app- and user-scoped keys are merged back in only on read,
		// so this is what a follow-up GET would show.
		storedSession, err = c.service.Get(req.Context(), getRequest)
		if err != nil {
			writeSessionServiceError(rw, err)
			return
		}
	}

	respSession, err := models.FromSession(storedSession.Session)
	if err != nil {
		http.Error(rw, err.Error(), http.StatusInternalServerError)
		return
	}
	EncodeJSONResponse(respSession, http.StatusOK, rw)
}

// writeSessionServiceError answers a [session.Service] failure. A session the
// service cannot find means the client asked for something that is not there,
// which is a 404; anything else is the server's fault.
func writeSessionServiceError(rw http.ResponseWriter, err error) {
	if errors.Is(err, session.ErrNotFound) {
		http.Error(rw, err.Error(), http.StatusNotFound)
		return
	}
	http.Error(rw, err.Error(), http.StatusInternalServerError)
}

// ListSessionsHandler handles listing all sessions for a given app and user.
func (c *SessionsAPIController) ListSessionsHandler(rw http.ResponseWriter, req *http.Request) {
	params := mux.Vars(req)
	sessionID, err := models.SessionIDFromHTTPParameters(params)
	if err != nil {
		http.Error(rw, err.Error(), http.StatusBadRequest)
		return
	}

	if c.authorizer != nil {
		if err := c.authorizer.CanActAsUser(req.Context(), sessionID.UserID); err != nil {
			authz.WriteHTTPStatusForAuthError(rw, err)
			return
		}
	}

	// Not `var sessions []models.Session`: a nil slice encodes as JSON null,
	// and clients expect an empty list for a user with no sessions.
	sessions := []models.Session{}
	resp, err := c.service.List(req.Context(), &session.ListRequest{
		AppName: sessionID.AppName,
		UserID:  sessionID.UserID,
	})
	if err != nil {
		http.Error(rw, err.Error(), http.StatusInternalServerError)
		return
	}
	for _, session := range resp.Sessions {
		respSession, err := models.FromSession(session)
		if err != nil {
			http.Error(rw, err.Error(), http.StatusInternalServerError)
			return
		}
		sessions = append(sessions, respSession)
	}
	EncodeJSONResponse(sessions, http.StatusOK, rw)
}

// keysMatching returns the keys of delta for which match reports true, in a
// stable order.
func keysMatching(delta map[string]any, match func(key string) bool) []string {
	var keys []string
	for key := range delta {
		if match(key) {
			keys = append(keys, key)
		}
	}
	slices.Sort(keys)
	return keys
}

// isSharedStateKey reports whether key writes state that other sessions read:
// "app:" into state shared by every user of the app, "user:" into state shared
// by every session that user owns.
func isSharedStateKey(key string) bool {
	return strings.HasPrefix(key, session.KeyPrefixApp) ||
		strings.HasPrefix(key, session.KeyPrefixUser)
}

// isScopedStateKey reports whether key writes outside the session that names
// it: into shared state (see isSharedStateKey), or "temp:" into per-invocation
// state.
func isScopedStateKey(key string) bool {
	return isSharedStateKey(key) || strings.HasPrefix(key, session.KeyPrefixTemp)
}

// dropEchoedKeys returns delta without the keys a client sent back as a read
// returned them: scoped keys, and keys whose value a read returns with
// credential secrets stripped.
//
// The web UI posts back the whole state map it read, with one key changed: its
// session list does so to rename a session through UpdateSessionHandler, and
// its "Update state" dialog as the next run's state delta. A read merges app-
// and user-scoped state in and strips credential secrets, so that payload
// carries scoped keys the user never touched and credentials without their
// secrets. Refusing the scoped keys breaks both for every agent that uses
// scoped state, and writing the redacted credentials back overwrites the
// stored secrets.
//
// Dropping such a key leaves the session as it stands. A scoped key carrying a
// different value is still a write outside this session, and the caller
// decides what to do with it. Every other key is written as submitted, changed
// or not. A nil stored state, as for a session that does not exist yet, drops
// nothing.
func dropEchoedKeys(delta map[string]any, stored session.ReadonlyState) map[string]any {
	read := models.RedactedState(stored)
	kept := make(map[string]any, len(delta))
	for key, value := range delta {
		readValue, ok := read[key]
		if ok && sameJSON(readValue, value) && (isScopedStateKey(key) || strippedOnRead(stored, key, readValue)) {
			continue
		}
		kept[key] = value
	}
	return kept
}

// strippedOnRead reports whether readValue, the value a read returns for key,
// lacks credential secrets that the stored value holds.
func strippedOnRead(stored session.ReadonlyState, key string, readValue json.RawMessage) bool {
	value, err := stored.Get(key)
	return err == nil && !sameJSON(readValue, value)
}

// sameJSON reports whether encoded and value are the same JSON value once both
// are decoded the way a request body is. A number then compares as the float64
// a client sends back: an echo matches a stored 1.0, 1e3 or 9007199254740993,
// which a read writes as it was stored, and an agent's int64(5) matches the
// float64(5) the client returns. A value that will not encode or decode counts
// as different, so the caller treats it as a write.
func sameJSON(encoded json.RawMessage, value any) bool {
	b, err := json.Marshal(value)
	if err != nil {
		return false
	}
	var want, got any
	if json.Unmarshal(encoded, &want) != nil || json.Unmarshal(b, &got) != nil {
		return false
	}
	return reflect.DeepEqual(want, got)
}
