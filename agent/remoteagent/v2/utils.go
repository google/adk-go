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

package remoteagent

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"maps"
	"reflect"
	"slices"
	"unicode/utf8"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/log"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	iremoteagent "google.golang.org/adk/v2/internal/agent/remoteagent"
	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/internal/plugininternal"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolauth"
)

type userFunctionCall struct {
	response *session.Event
	// call is the pause event that holds the function call response answers.
	call      *session.Event
	taskID    a2a.TaskID
	contextID string
}

// getUserFunctionCallAt returns a non-nil struct when the event at index has a FunctionResponse
// with user-provided data. The struct contains both call and response events.
// agentName is the remote peer's name; when non-empty, only function calls authored by that peer match
// (aligned with adk-python's event.author == self.name check). Calls produced
// by BeforeRun callbacks do not resume the named peer.
// scope is the invocation IsolationScope so a sibling-scope function call cannot
// leak its TaskID or contextID into this invocation.
func getUserFunctionCallAt(events session.Events, index int, agentName, scope string) *userFunctionCall {
	if events == nil || index < 0 || index >= events.Len() {
		return nil
	}
	candidate := events.At(index)
	if candidate == nil || candidate.Author != "user" || candidate.Content == nil {
		return nil
	}
	// Drop credential parts before matching a pending peer call so a stripped
	// credential answer cannot select a task or force the resume path for the
	// remaining parts.
	candidate = withoutCredentialParts(candidate, agentFunctionCallNamesByID(events, index, agentName, scope))
	for _, part := range candidate.Content.Parts {
		if part == nil || part.FunctionResponse == nil {
			continue
		}
		fnCallID := part.FunctionResponse.ID
		for i := index - 1; i >= 0; i-- {
			request := events.At(i)
			if request == nil || request.IsolationScope != scope || !isFunctionCallEvent(request, fnCallID, agentName) {
				continue
			}
			if agentName != "" && request.CustomMetadata[plugininternal.BeforeRunReplyKey] == true {
				// This cached call owns the ID; an older remote task must not resume.
				break
			}
			result := &userFunctionCall{response: candidate, call: request}
			tid, ctxID := adka2a.GetA2ATaskInfo(request)
			result.taskID = tid
			result.contextID = ctxID
			return result
		}
	}
	return nil
}

// agentCallNameTracker tracks the active function call names authored by
// agentName in scope up to the event currently being filtered. A non-empty call
// ID's mapping is replaced (or cleared on another agent's call) only after a
// user response has answered that ID; an unanswered ID accumulates names so a
// colliding call cannot weaken filtering. ID-less calls remain active across
// consecutive user events until a later non-user event begins a new turn.
type agentCallNameTracker struct {
	agentName        string
	scope            string
	names            map[string][]string
	answered         map[string]bool
	seenUserSinceID0 bool
}

func newAgentCallNameTracker(agentName, scope string) *agentCallNameTracker {
	return &agentCallNameTracker{
		agentName: agentName,
		scope:     scope,
		names:     make(map[string][]string),
		answered:  make(map[string]bool),
	}
}

func (t *agentCallNameTracker) observe(event *session.Event) {
	if event == nil || event.IsolationScope != t.scope {
		return
	}
	if event.Author == "user" {
		if len(t.names[""]) > 0 {
			t.seenUserSinceID0 = true
		}
		if event.Content != nil {
			for _, part := range event.Content.Parts {
				if part == nil || part.FunctionResponse == nil || part.FunctionResponse.ID == "" {
					continue
				}
				if _, tracked := t.names[part.FunctionResponse.ID]; tracked {
					t.answered[part.FunctionResponse.ID] = true
				}
			}
		}
		return
	}
	if t.seenUserSinceID0 {
		delete(t.names, "")
		t.seenUserSinceID0 = false
	}
	if event.Content == nil {
		return
	}
	if t.agentName != "" && event.Author != t.agentName {
		for _, part := range event.Content.Parts {
			if part != nil && part.FunctionCall != nil && part.FunctionCall.ID != "" && t.answered[part.FunctionCall.ID] {
				delete(t.names, part.FunctionCall.ID)
				delete(t.answered, part.FunctionCall.ID)
			}
		}
		return
	}
	var perEvent map[string][]string
	for _, part := range event.Content.Parts {
		if part == nil || part.FunctionCall == nil || part.FunctionCall.Name == "" {
			continue
		}
		if perEvent == nil {
			perEvent = make(map[string][]string)
		}
		perEvent[part.FunctionCall.ID] = append(perEvent[part.FunctionCall.ID], part.FunctionCall.Name)
	}
	for id, callNames := range perEvent {
		if id != "" && t.answered[id] {
			t.names[id] = callNames
			delete(t.answered, id)
		} else {
			t.names[id] = append(t.names[id], callNames...)
		}
	}
}

// agentFunctionCallNamesByID maps the ID of each active named function call
// that agentName made in scope before beforeIndex to the call names under that
// ID, for withoutCredentialParts. Unanswered calls accumulate names per ID; a
// later call reusing an already-answered non-empty ID replaces the prior
// mapping. An empty agentName skips the author gate, as in
// collectRemoteFunctionCallIDs. BeforeRun replies count too: a name can only
// make the filter drop more while a call is unanswered.
func agentFunctionCallNamesByID(events session.Events, beforeIndex int, agentName, scope string) map[string][]string {
	tracker := newAgentCallNameTracker(agentName, scope)
	if events == nil {
		return tracker.names
	}
	limit := min(beforeIndex, events.Len())
	for i := range limit {
		tracker.observe(events.At(i))
	}
	return tracker.names
}

// appendCallNames records every named function call of event in names, keyed
// by call ID ("" for an ID-less call). A call without a name is skipped. A nil
// event or one without content adds nothing.
func appendCallNames(names map[string][]string, event *session.Event) {
	if event == nil || event.Content == nil {
		return
	}
	for _, part := range event.Content.Parts {
		if part == nil || part.FunctionCall == nil || part.FunctionCall.Name == "" {
			continue
		}
		names[part.FunctionCall.ID] = append(names[part.FunctionCall.ID], part.FunctionCall.Name)
	}
}

func isFunctionCallEvent(event *session.Event, callID, agentName string) bool {
	if event == nil || event.Content == nil || callID == "" {
		return false
	}
	// Empty agentName skips the author gate (anonymous wrappers / harnesses).
	if agentName != "" && event.Author != agentName {
		return false
	}
	return slices.ContainsFunc(event.Content.Parts, func(part *genai.Part) bool {
		return part != nil && part.FunctionCall != nil && part.FunctionCall.ID == callID
	})
}

// collectRemoteFunctionCallIDs returns call IDs this remote peer itself emitted
// within the given IsolationScope. Function responses whose IDs are not in this
// set must not be forwarded as A2A function responses — the peer has no
// invocation to resume for a call it never made in this scope.
// When agentName is empty, the author gate is skipped (same as isFunctionCallEvent),
// so calls from any author — including coordinators — are collected.
// Events whose IsolationScope differs from scope are skipped (aligned with
// toMissingRemoteSessionParts and adk-python's task_scope filter).
func collectRemoteFunctionCallIDs(events session.Events, agentName, scope string) map[string]struct{} {
	ids := make(map[string]struct{})
	if events == nil {
		return ids
	}
	for i := range events.Len() {
		event := events.At(i)
		if event == nil || event.Content == nil {
			continue
		}
		if event.IsolationScope != scope {
			continue
		}
		// Empty agentName skips the author gate (anonymous wrappers / harnesses).
		if agentName != "" && event.Author != agentName {
			continue
		}
		remoteCall := agentName == "" || event.CustomMetadata[plugininternal.BeforeRunReplyKey] != true
		for _, part := range event.Content.Parts {
			if part == nil {
				continue
			}
			if part.FunctionCall != nil && part.FunctionCall.ID != "" {
				// A cache can reuse an older call's ID. The latest call owns
				// the response, even when that call was produced locally.
				if remoteCall {
					ids[part.FunctionCall.ID] = struct{}{}
				} else {
					delete(ids, part.FunctionCall.ID)
				}
			}
		}
	}
	return ids
}

// marshalFunctionResponseJSON encodes a function-response payload without HTML
// escaping. On encode failure it returns a fixed placeholder that does not
// embed the payload (cyclic or non-JSON values such as NaN).
func marshalFunctionResponseJSON(v any) string {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return "<unserializable>"
	}
	return string(bytes.TrimSuffix(buf.Bytes(), []byte("\n")))
}

func unmatchedFunctionResponseText(fr *genai.FunctionResponse) string {
	name := fr.Name
	if name == "" {
		name = "<unnamed>"
	}
	return fmt.Sprintf("Tool %s returned: %s", name, marshalFunctionResponseJSON(fr.Response))
}

// credentialResponseCallNames are the calls whose response carries credential
// material. A call by the mock name is not dropped: its arguments hold the
// peer's own sign-in prompt.
var credentialResponseCallNames = []string{
	iremoteagent.RequiredAuthCallName,
	toolauth.RequestCredentialFunctionCallName,
}

// credentialPayloadKeys are the top-level keys of a serialized toolauth.Config,
// in both the snake_case and the camelCase form.
var credentialPayloadKeys = []string{
	"auth_scheme",
	"authScheme",
	"exchanged_auth_credential",
	"exchangedAuthCredential",
	"raw_auth_credential",
	"rawAuthCredential",
}

// authConfigArgKeys are the call arguments that hold a serialized
// toolauth.Config, as in toolauth.ToolArguments.
var authConfigArgKeys = []string{"authConfig", "auth_config"}

// payloadIsAuthConfig reports whether payload looks like a toolauth.Config:
// a toolauth.Config value, a non-nil *toolauth.Config, or a map holding any of
// credentialPayloadKeys, either directly or as the only "result" entry of a
// map. It is a shape check and fails closed: any tool whose response has that
// shape is treated as a credential.
func payloadIsAuthConfig(payload any) bool {
	candidate := payload
	if m, ok := payload.(map[string]any); ok && len(m) == 1 {
		if inner, ok := m["result"]; ok {
			candidate = inner
		}
	}
	switch v := candidate.(type) {
	case toolauth.Config:
		return true
	case *toolauth.Config:
		return v != nil
	case map[string]any:
		return slices.ContainsFunc(credentialPayloadKeys, func(key string) bool {
			_, ok := v[key]
			return ok
		})
	default:
		return false
	}
}

// isCredentialFunctionResponse reports whether fr carries credential material:
// it answers a call named in credentialResponseCallNames, under its own name or
// under one of matchedCallNames (the names of the calls with fr's ID, when the
// caller knows them), or its payload has the toolauth.Config shape.
func isCredentialFunctionResponse(fr *genai.FunctionResponse, matchedCallNames []string) bool {
	isCredentialName := func(name string) bool { return slices.Contains(credentialResponseCallNames, name) }
	if slices.ContainsFunc(matchedCallNames, isCredentialName) || isCredentialName(fr.Name) {
		return true
	}
	return payloadIsAuthConfig(fr.Response)
}

// isCredentialFunctionCall reports whether fc carries credential material: it
// is an adk_request_credential call, or one of authConfigArgKeys holds a
// toolauth.Config. Top-level arguments are not checked, so an ordinary call
// that takes an auth_scheme argument is kept.
func isCredentialFunctionCall(fc *genai.FunctionCall) bool {
	if fc.Name == toolauth.RequestCredentialFunctionCallName {
		return true
	}
	return slices.ContainsFunc(authConfigArgKeys, func(key string) bool {
		return payloadIsAuthConfig(fc.Args[key])
	})
}

// isCredentialPart reports whether part is a function call or a function
// response that carries credential material. matchedCallNames is as for
// withoutCredentialParts.
func isCredentialPart(part *genai.Part, matchedCallNames map[string][]string) bool {
	switch {
	case part == nil:
		return false
	case part.FunctionResponse != nil:
		return isCredentialFunctionResponse(part.FunctionResponse, matchedCallNames[part.FunctionResponse.ID])
	case part.FunctionCall != nil:
		return isCredentialFunctionCall(part.FunctionCall)
	default:
		return false
	}
}

// withoutCredentialParts returns event without the parts that carry credential
// material, so that no adk_request_credential call, no answer to it and no
// response shaped like a toolauth.Config reaches the peer. matchedCallNames
// maps a function call ID to the names of the calls under that ID, as
// agentFunctionCallNamesByID returns; it lets the filter drop an answer to a
// credential call that the user sent under another name. It may be nil.
//
// When no part is dropped, event itself is returned. Otherwise the result is a
// copy of event with its own Content, and event is left unchanged: it is the
// stored session event.
func withoutCredentialParts(event *session.Event, matchedCallNames map[string][]string) *session.Event {
	if event == nil || event.Content == nil {
		return event
	}
	kept := make([]*genai.Part, 0, len(event.Content.Parts))
	for _, part := range event.Content.Parts {
		if !isCredentialPart(part, matchedCallNames) {
			kept = append(kept, part)
		}
	}
	if len(kept) == len(event.Content.Parts) {
		return event
	}
	return withParts(event, kept)
}

// withParts returns a copy of event whose Content holds parts; event is not
// changed. event and event.Content must be non-nil. The copy shares every
// other field with event.
func withParts(event *session.Event, parts []*genai.Part) *session.Event {
	copied := *event
	content := *event.Content
	content.Parts = parts
	copied.Content = &content
	return &copied
}

func isOwnCredentialRequest(event *session.Event) bool {
	if event == nil || event.Content == nil || len(event.Content.Parts) == 0 {
		return false
	}
	for _, part := range event.Content.Parts {
		if part == nil || part.FunctionCall == nil || part.FunctionCall.Name != toolauth.RequestCredentialFunctionCallName {
			return false
		}
	}
	taskID, contextID := adka2a.GetA2ATaskInfo(event)
	return taskID == "" && contextID == ""
}

func isHistoryBoundaryEvent(event *session.Event, agentName, scope string) bool {
	if event == nil || event.CustomMetadata[plugininternal.BeforeRunReplyKey] == true {
		return false
	}
	if isRemoteResponse(event, agentName, scope) {
		return true
	}
	return event.Author == agentName &&
		!isOwnCredentialRequest(event) &&
		!(isFailedRequestEvent(event, agentName) && !isRelayedPeerEvent(event, agentName))
}

// toMissingRemoteSessionParts returns content parts for all events we think are not present in the remote session
// and a2a contextID if it was found in a remote agent event metadata.
func toMissingRemoteSessionParts(ctx agent.InvocationContext, events session.Events, cfg A2AConfig) ([]*a2a.Part, string) {
	parts, contextID, _ := toMissingRemoteSessionPartsChecked(ctx, events, cfg)
	return parts, contextID
}

func toMissingRemoteSessionPartsChecked(ctx agent.InvocationContext, events session.Events, cfg A2AConfig) ([]*a2a.Part, string, error) {
	fullHistory := cfg.FullHistoryWhenStateless
	scope := ctx.IsolationScope()
	agentName := ctx.Agent().Name()

	type indexedEvent struct {
		idx   int
		event *session.Event
	}
	var (
		eventsToProcess []indexedEvent
		contextID       string
		partCount       int
		boundaryIndex   = -1
	)

	if events != nil {
		for i := events.Len() - 1; i >= 0; i-- {
			event := events.At(i)
			if event == nil || event.IsolationScope != scope {
				continue
			}
			if isHistoryBoundaryEvent(event, agentName, scope) {
				_, contextID = adka2a.GetA2ATaskInfo(event)
				if !fullHistory || contextID != "" {
					boundaryIndex = i
					break
				}
			}
			eventsToProcess = append(eventsToProcess, indexedEvent{idx: i, event: event})
			if event.Content != nil {
				partCount += len(event.Content.Parts)
			}
		}
	}

	remoteFCIDs := collectRemoteFunctionCallIDs(events, agentName, scope)
	callNames := newAgentCallNameTracker(agentName, scope)
	if events != nil {
		for i := 0; i <= boundaryIndex; i++ {
			callNames.observe(events.At(i))
		}
	}
	result := make([]*a2a.Part, 0, partCount)
	for _, item := range slices.Backward(eventsToProcess) {
		rawEvent := item.event
		// Drop credential parts before presentAsUserMessage inlines call
		// arguments and payloads into text.
		event := withoutCredentialParts(rawEvent, callNames.names)
		callNames.observe(rawEvent)
		if agentName != "" && event.Author != "user" && (event.Author != agentName || event.CustomMetadata[plugininternal.BeforeRunReplyKey] == true) {
			event = presentAsUserMessage(ctx, event)
		}
		if event.Content == nil || len(event.Content.Parts) == 0 {
			continue
		}
		parts, err := convertParts(ctx, cfg, event, remoteFCIDs)
		if err != nil {
			log.Warn(ctx, "failed to convert parts for session event", "event_id", event.ID, "error", err)
			continue
		}
		if event.Author == "user" {
			markUserInput(parts)
		}
		result = append(result, parts...)
	}
	return result, contextID, nil
}

// userInputMetaKey is the A2A part metadata key that tells the peer a part
// came from the user. Another agent's turn counts once presentAsUserMessage
// has rewritten it as a user message.
const userInputMetaKey = "is_user_input"

// markUserInput sets userInputMetaKey on every part, keeping the metadata a
// part already has. The resume path does not call it: a resume is sent
// without part metadata.
func markUserInput(parts []*a2a.Part) {
	for _, p := range parts {
		p.SetMeta(userInputMetaKey, true)
	}
}

// hasIsolationScopeHistory reports whether the session already holds at
// least one event in the given scope. A scoped node dispatch seeds its first
// turn from UserContent because AgentNode.Run seeds it without appending an
// event, so the shared session has nothing in scope yet on that first
// dispatch. Once the scope has any history, further seeding is wrong even if
// every in-scope event has already been sent to the remote agent -- that
// case should produce an empty message so run() short-circuits, not a resend
// of the original input.
func hasIsolationScopeHistory(events session.Events, scope string) bool {
	if events == nil {
		return false
	}
	for i := range events.Len() {
		event := events.At(i)
		if event == nil {
			continue
		}
		if event.IsolationScope == scope {
			return true
		}
	}
	return false
}

func presentAsUserMessage(ctx agent.InvocationContext, agentEvent *session.Event) *session.Event {
	event := session.NewEvent(ctx, ctx.InvocationID())
	event.Author = "user"

	if agentEvent.Content == nil {
		return event
	}

	parts := make([]*genai.Part, 0, len(agentEvent.Content.Parts)+1)
	parts = append(parts, &genai.Part{Text: "For context:"})
	for _, part := range agentEvent.Content.Parts {
		if part == nil {
			continue
		}
		if part.Thought {
			continue
		}
		if part.Text != "" {
			text := fmt.Sprintf("[%s] said: %s", agentEvent.Author, part.Text)
			parts = append(parts, genai.NewPartFromText(text))
		} else if part.FunctionCall != nil {
			call := part.FunctionCall
			text := fmt.Sprintf("[%s] called tool %s with parameters: %v", agentEvent.Author, call.Name, call.Args)
			parts = append(parts, genai.NewPartFromText(text))
		} else if part.FunctionResponse != nil {
			resp := part.FunctionResponse
			text := fmt.Sprintf("[%s] %s tool returned result: %v", agentEvent.Author, resp.Name, resp.Response)
			parts = append(parts, genai.NewPartFromText(text))
		} else {
			parts = append(parts, part)
		}
	}
	if len(parts) > 1 { // not only "For context:" part
		event.Content = genai.NewContentFromParts(parts, genai.RoleUser)
	}
	return event
}

// convertParts converts genai parts to A2A parts. When remoteFCIDs is non-nil
// (history path), function responses whose IDs are not in the set are rewritten
// as text. A nil remoteFCIDs skips rewrite entirely (resume path), because a
// resume message must not mix a function response sent as data with one
// flattened to text.
// A part the default converter drops (adka2a.ToA2APart returns nil) is left
// out. With cfg.GenAIPartConverter, every part it returns for a part is
// added in order, and a nil or empty result adds nothing; a nil element fails
// with "part <i>: part converter returned a nil part at index <j>", i being
// the part's index in the event's content.
func convertParts(ctx agent.InvocationContext, cfg A2AConfig, event *session.Event, remoteFCIDs map[string]struct{}) ([]*a2a.Part, error) {
	parts := make([]*a2a.Part, 0, len(event.Content.Parts))
	for i, part := range event.Content.Parts {
		if part == nil {
			continue
		}
		if remoteFCIDs != nil && part.FunctionResponse != nil {
			if _, ok := remoteFCIDs[part.FunctionResponse.ID]; !ok {
				text := unmatchedFunctionResponseText(part.FunctionResponse)
				log.Warn(ctx, "rewrote unmatched function response as text for remote peer",
					"tool", part.FunctionResponse.Name, "id", part.FunctionResponse.ID)
				parts = append(parts, a2a.NewTextPart(text))
				continue
			}
		}
		if cfg.GenAIPartConverter != nil {
			converted, err := cfg.GenAIPartConverter(ctx, event, part)
			if err != nil {
				return nil, err
			}
			parts, err = converters.AppendConverted(parts, converted)
			if err != nil {
				return nil, fmt.Errorf("part %d: %w", i, err)
			}
			continue
		}
		converted, err := adka2a.ToA2APart(part, event.LongRunningToolIDs)
		if err != nil {
			return nil, fmt.Errorf("event part conversion failed: %w", err)
		}
		if converted == nil {
			continue
		}
		parts = append(parts, converted)
	}
	return parts, nil
}

// contextBuilderPartConverter wraps cfg.GenAIPartConverter (or adka2a.ToA2APart)
// so local credential-bearing parts are dropped before conversion whether the
// caller supplies a stored *session.Event or nil. Its result never holds a nil
// element: a cfg.GenAIPartConverter result that does fails with "part
// converter returned a nil part at index <j>".
func contextBuilderPartConverter(cfg A2AConfig, callNames map[string][]string) adka2a.GenAIPartConverter {
	return func(ctx context.Context, adkEvent *session.Event, part *genai.Part) ([]*a2a.Part, error) {
		if part == nil {
			return nil, nil
		}
		var names map[string][]string
		if len(callNames) > 0 || (adkEvent != nil && adkEvent.Content != nil) {
			names = make(map[string][]string, len(callNames))
			maps.Copy(names, callNames)
			appendCallNames(names, adkEvent)
		}
		if isCredentialPart(part, names) {
			return nil, nil
		}
		if cfg.GenAIPartConverter != nil {
			converted, err := cfg.GenAIPartConverter(ctx, adkEvent, part)
			if err != nil {
				return nil, err
			}
			return converters.AppendConverted(nil, converted)
		}
		var longRunning []string
		if adkEvent != nil {
			longRunning = adkEvent.LongRunningToolIDs
		}
		return converters.Single(adka2a.ToA2APart(part, longRunning))
	}
}

func namespacedSessionContextID(sess session.Session) string {
	if sess == nil {
		return ""
	}
	sid := sess.ID()
	if sid == "" {
		return ""
	}
	appName := sess.AppName()
	userID := sess.UserID()
	input := fmt.Sprintf("%d:%s\x1f%d:%s\x1f%d:%s",
		utf8.RuneCountInString(appName), appName,
		utf8.RuneCountInString(userID), userID,
		utf8.RuneCountInString(sid), sid,
	)
	sum := sha256.Sum256([]byte(input))
	return hex.EncodeToString(sum[:])
}

func derivedSessionContextID(sess session.Session, mode SessionContextIDForwarding) string {
	if sess == nil {
		return ""
	}
	switch mode {
	case SessionContextIDRaw:
		return sess.ID()
	case SessionContextIDNamespaced:
		return namespacedSessionContextID(sess)
	default:
		return ""
	}
}

// hasDefaultResponsePersistence reports whether automatic history-path task
// continuation can safely rely on recorded remote responses.
func hasDefaultResponsePersistence(cfg A2AConfig) bool {
	if cfg.Converter != nil ||
		cfg.TaskConverter != nil ||
		cfg.StatusUpdateConverter != nil ||
		cfg.ArtifactUpdateConverter != nil ||
		cfg.MessageConverter != nil ||
		cfg.A2APartConverter != nil ||
		len(cfg.AfterRequestCallbacks) > 0 {
		return false
	}
	return !slices.ContainsFunc(cfg.RequestInterceptors, func(ri RequestInterceptor) bool {
		return ri.AfterRequest != nil
	})
}

func isTruthy(v any) bool {
	if v == nil {
		return false
	}
	rv := reflect.ValueOf(v)
	switch rv.Kind() {
	case reflect.Bool:
		return rv.Bool()
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64,
		reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr,
		reflect.Float32, reflect.Float64, reflect.Complex64, reflect.Complex128:
		return !rv.IsZero()
	case reflect.String, reflect.Slice, reflect.Array, reflect.Map:
		return rv.Len() > 0
	}
	return true
}

func isFailedRequestEvent(event *session.Event, agentName string) bool {
	if event == nil {
		return false
	}
	return event.Author == agentName &&
		event.ErrorMessage != "" &&
		isTruthy(event.CustomMetadata[adka2a.ToADKMetaKey("request")])
}

func hasFunctionCallID(event *session.Event, id string) bool {
	if event == nil || event.Content == nil || id == "" {
		return false
	}
	return slices.ContainsFunc(event.Content.Parts, func(part *genai.Part) bool {
		return part != nil && part.FunctionCall != nil && part.FunctionCall.ID == id
	})
}

func hasFunctionResponseName(event *session.Event, name string) bool {
	if event == nil || event.Content == nil || name == "" {
		return false
	}
	return slices.ContainsFunc(event.Content.Parts, func(part *genai.Part) bool {
		return part != nil && part.FunctionResponse != nil && part.FunctionResponse.Name == name
	})
}

func isRemoteResponse(event *session.Event, agentName, scope string) bool {
	if event == nil {
		return false
	}
	if isRelayedPeerEvent(event, agentName) {
		return true
	}
	return scope != "" && agentName != "" && hasFunctionResponseName(event, agentName)
}

func extractTaskState(response any) (string, bool) {
	respMap, ok := response.(map[string]any)
	if !ok {
		return "", false
	}
	statusMap, ok := respMap["status"].(map[string]any)
	if !ok {
		return "", false
	}
	switch s := statusMap["state"].(type) {
	case string:
		return s, true
	case a2a.TaskState:
		return string(s), true
	default:
		return "", false
	}
}

func isResumableTaskState(state string) bool {
	switch state {
	case "input-required", "auth-required", string(a2a.TaskStateInputRequired), string(a2a.TaskStateAuthRequired):
		return true
	default:
		return false
	}
}

// resumableTaskID returns the task ID of the latest paused remote response in
// the current scope and contextID, or "" if none should be continued.
func resumableTaskID(ctx agent.InvocationContext, cfg A2AConfig, contextID string) a2a.TaskID {
	sess := ctx.Session()
	if contextID == "" || !hasDefaultResponsePersistence(cfg) || sess == nil {
		return ""
	}
	events := sess.Events()
	if events == nil {
		return ""
	}
	agentName := ctx.Agent().Name()
	scope := ctx.IsolationScope()
	for i := events.Len() - 1; i >= 0; i-- {
		event := events.At(i)
		if event == nil {
			continue
		}
		if event.IsolationScope != scope {
			if scope != "" && hasFunctionCallID(event, scope) {
				return ""
			}
			continue
		}
		if isFailedRequestEvent(event, agentName) {
			return ""
		}
		if !isRemoteResponse(event, agentName, scope) {
			continue
		}
		taskID, msgContextID := adka2a.GetA2ATaskInfo(event)
		if msgContextID != contextID {
			return ""
		}
		state, ok := extractTaskState(event.CustomMetadata[adka2a.ToADKMetaKey("response")])
		if !ok || !isResumableTaskState(state) {
			return ""
		}
		return taskID
	}
	return ""
}
