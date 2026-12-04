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

package remoteagent

import (
	"slices"

	"google.golang.org/genai"

	iremoteagent "google.golang.org/adk/v2/internal/agent/remoteagent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool/toolconfirmation"
	"google.golang.org/adk/v2/workflow"
)

// mockInputCallNames and clientCallNames make up the human-input call names.
// Both are read-only after initialization.
var (
	mockInputCallNames = []string{iremoteagent.RequiredInputCallName}
	clientCallNames    = []string{toolconfirmation.FunctionCallName, workflow.WorkflowInputFunctionCallName}
)

// isRelayedPeerEvent reports whether event is a pause this agent copied into
// the session from its peer: its author is agentName and its custom metadata
// holds a truthy a2a:response: a value other than nil, false, a zero number,
// "", or an empty slice, array or map. event must be non-nil. An empty
// agentName matches only an empty author.
func isRelayedPeerEvent(event *session.Event, agentName string) bool {
	return event.Author == agentName && isTruthy(event.CustomMetadata[adka2a.ToADKMetaKey("response")])
}

// humanInputCallNames returns the call names whose answers are sent as text:
// the mock input name for a relayed pause, and the mock input name plus
// adk_request_confirmation and adk_request_input for any other pause. pause
// must be non-nil. The caller must not modify the result.
//
// The sets leave out mock_function_call_for_required_user_auth and
// adk_request_credential, because withoutCredentialParts has already dropped
// every answer that names either one, by its own name or by the name of its
// call. That holds only while the credential filter sees
// the calls of the matched pause: getUserFunctionCallAt and
// agentFunctionCallNamesByID apply the same author and scope gate. A lookup
// that accepts a pause the credential filter does not read needs the two names
// back in the sets.
func humanInputCallNames(pause *session.Event, agentName string) []string {
	if isRelayedPeerEvent(pause, agentName) {
		return mockInputCallNames
	}
	return slices.Concat(mockInputCallNames, clientCallNames)
}

// renderHumanInputAnswer returns the text for a human-input answer, and false
// when there is nothing to send: response is nil or empty, or its only key is
// "result" with a nil value. A lone string "result" is returned as it is. A
// lone "result" of any other type is written on its own, and any other
// response is written whole, both as marshalFunctionResponseJSON writes JSON
// text. A value that cannot be encoded gives "<unserializable>".
func renderHumanInputAnswer(response map[string]any) (string, bool) {
	if len(response) == 0 {
		return "", false
	}
	if v, ok := response["result"]; ok && len(response) == 1 {
		switch v := v.(type) {
		case nil:
			return "", false
		case string:
			return v, true
		default:
			return marshalFunctionResponseJSON(v), true
		}
	}
	return marshalFunctionResponseJSON(response), true
}

// sanitizeResumeAnswer returns a copy of answer, rewritten for the peer. pause
// is the event getUserFunctionCallAt matched to answer; both must be
// non-nil. answer must already have been through withoutCredentialParts: a
// credential answer left in it would count as an answer that stays data. See
// humanInputCallNames for why the credential call names are not recognized
// here.
//
// A function response is a human-input answer when a call with its ID in
// pause has a name from humanInputCallNames. Names are read from pause alone,
// not from other events. An ID-less response whose own name is not a
// human-input name is not a human-input answer when pause also holds an
// ID-less call under another name.
//
// When any response is not a human-input answer, every response is kept as
// it is, and for a relayed pause every part that would become an A2A text part
// (utils.IsTextPart) is dropped. Otherwise each human-input answer becomes one
// text part from renderHumanInputAnswer, or nothing, and the other parts are
// kept. Nil parts are dropped.
//
// The result has its own Content; answer is not changed. When answer has no
// Content, answer itself is returned.
func sanitizeResumeAnswer(answer, pause *session.Event, agentName string) *session.Event {
	if answer.Content == nil {
		return answer
	}
	names := humanInputCallNames(pause, agentName)
	inSet := func(name string) bool { return slices.Contains(names, name) }
	byID := make(map[string][]string)
	appendCallNames(byID, pause)
	relayed := isRelayedPeerEvent(pause, agentName)
	ambiguous := slices.ContainsFunc(byID[""], func(name string) bool { return !inSet(name) })
	isHumanInput := func(fr *genai.FunctionResponse) bool {
		if !slices.ContainsFunc(byID[fr.ID], inSet) {
			return false
		}
		return !(ambiguous && fr.ID == "" && !inSet(fr.Name))
	}
	parts := answer.Content.Parts
	preserve := slices.ContainsFunc(parts, func(p *genai.Part) bool {
		return p != nil && p.FunctionResponse != nil && !isHumanInput(p.FunctionResponse)
	})
	kept := make([]*genai.Part, 0, len(parts))
	for _, part := range parts {
		switch {
		case part == nil:
		case part.FunctionResponse == nil:
			if !(preserve && relayed && utils.IsTextPart(part)) {
				kept = append(kept, part)
			}
		case preserve || !isHumanInput(part.FunctionResponse):
			kept = append(kept, part)
		default:
			if text, ok := renderHumanInputAnswer(part.FunctionResponse.Response); ok {
				kept = append(kept, &genai.Part{Text: text})
			}
		}
	}
	return withParts(answer, kept)
}
