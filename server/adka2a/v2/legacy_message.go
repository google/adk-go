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

package adka2a

import (
	"context"
	"fmt"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/session"
)

// LegacyEventToMessage converts one event to one A2A message by the legacy
// rules, the rules for a peer that does not read [ADKExtensionURI] metadata:
// the message has a fresh id, role and parts, and no metadata, task id or
// context id. It is the outbound counterpart of [LegacyMessageToSessionEvent].
// [EventToMessage] is the conversion that writes ADK's event metadata and takes
// no part converter.
//
// The parts of event's content convert in order. partConverter receives ctx,
// event and the part; every part it returns is added in the order returned,
// and a nil or empty result leaves the part out. When partConverter is nil,
// each part converts with [ToA2APart] and event.LongRunningToolIDs, and a part
// that carries nothing is left out. Then every function-call data part of the
// message whose data id is in event.LongRunningToolIDs gets adk_is_long_running
// set to true; no other part is marked. Marking modifies the parts the
// converter returned, so a converter must not return a part it shares.
//
// The result is (nil, nil), meaning there is nothing to send, when event has no
// content or no parts, or when no part is left after the conversion; role is
// not read then. Otherwise role must be [a2a.MessageRoleUser] or
// [a2a.MessageRoleAgent].
//
// It returns an error and no message for a nil event ("event not provided"); a
// nil element of the content's parts ("part <i> is nil"), before any converter
// call; a converter error ("part conversion failed: " and the converter's
// error, which it wraps); a converter result that holds a nil part ("part
// conversion failed: part <i>: part converter returned a nil part at index
// <j>", where i is the index of the event part and j the index in the result);
// and any other role, the zero value included ("unsupported message role" and
// the quoted role). event is never modified. Safe for concurrent use when
// partConverter is.
//
// EXPERIMENTAL: LegacyEventToMessage is experimental; its API and behavior may change or be removed in a later version.
func LegacyEventToMessage(ctx context.Context, event *session.Event, role a2a.MessageRole, partConverter GenAIPartConverter) (*a2a.Message, error) {
	if event == nil {
		return nil, errNoEvent
	}
	if event.Content == nil || len(event.Content.Parts) == 0 {
		return nil, nil
	}
	for i, part := range event.Content.Parts {
		if part == nil {
			return nil, fmt.Errorf("part %d is nil", i)
		}
	}
	conv := partConverter
	if conv == nil {
		conv = func(_ context.Context, event *session.Event, part *genai.Part) ([]*a2a.Part, error) {
			return converters.Single(ToA2APart(part, event.LongRunningToolIDs))
		}
	}
	var parts []*a2a.Part
	for i, part := range event.Content.Parts {
		converted, err := conv(ctx, event, part)
		if err != nil {
			return nil, fmt.Errorf("part conversion failed: %w", err)
		}
		if parts, err = converters.AppendConverted(parts, converted); err != nil {
			return nil, fmt.Errorf("part conversion failed: part %d: %w", i, err)
		}
	}
	if len(parts) == 0 {
		return nil, nil
	}
	if role != a2a.MessageRoleUser && role != a2a.MessageRoleAgent {
		return nil, fmt.Errorf("unsupported message role %q", string(role))
	}
	markLongRunningByID(parts, event.LongRunningToolIDs)
	return a2a.NewMessage(role, parts...), nil
}
