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

package adka2a_test

import (
	"context"
	"errors"
	"testing"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	adka2a "google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

// genAITexts returns the text of each part.
func genAITexts(parts []*genai.Part) []string {
	var texts []string
	for _, p := range parts {
		texts = append(texts, p.Text)
	}
	return texts
}

// describeGenAIParts names each part as "call:<id>:<name>" or "text:<text>".
func describeGenAIParts(parts []*genai.Part) []string {
	var out []string
	for _, p := range parts {
		if p.FunctionCall != nil {
			out = append(out, "call:"+p.FunctionCall.ID+":"+p.FunctionCall.Name)
			continue
		}
		out = append(out, "text:"+p.Text)
	}
	return out
}

// Fails if: only the first part of a converter's result is kept, an empty
// non-nil result is not a drop, or the parts of a result are reordered.
func TestToSessionEventWithParts_ConverterResultsFlattenInSourceOrder(t *testing.T) {
	var calls []string
	conv := func(_ context.Context, _ a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
		calls = append(calls, part.Text())
		switch part.Text() {
		case "p1":
			return []*genai.Part{genai.NewPartFromText("a"), genai.NewPartFromText("b")}, nil
		case "p2":
			return []*genai.Part{}, nil
		default:
			return []*genai.Part{genai.NewPartFromText("c")}, nil
		}
	}
	input := &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{
		a2a.NewTextPart("p1"), a2a.NewTextPart("p2"), a2a.NewTextPart("p3"),
	}}

	got := convertPeer(t, input, conv)

	if got.Content.Role != genai.RoleModel {
		t.Errorf("content role = %q, want %q", got.Content.Role, genai.RoleModel)
	}
	if diff := cmp.Diff([]string{"a", "b", "c"}, genAITexts(got.Content.Parts)); diff != "" {
		t.Errorf("part texts mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{"p1", "p2", "p3"}, calls); diff != "" {
		t.Errorf("converter calls mismatch (-want +got):\n%s", diff)
	}
}

// Fails if: the long-running id is read from only the first returned part, the
// function calls returned for an unflagged part become long-running, whether
// that part comes before or after the flagged one, or an empty function call id
// is recorded.
func TestPartConverterLongRunningIDsFromEveryReturnedCall(t *testing.T) {
	conv := func(_ context.Context, _ a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
		if part.Data() != nil {
			return []*genai.Part{
				{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "f"}},
				genai.NewPartFromText("t"),
				{FunctionCall: &genai.FunctionCall{ID: "c2", Name: "g"}},
				{FunctionCall: &genai.FunctionCall{ID: "", Name: "h"}},
			}, nil
		}
		return []*genai.Part{{FunctionCall: &genai.FunctionCall{ID: "c3", Name: "k"}}}, nil
	}
	message := func() *a2a.Message {
		flagged := a2a.NewDataPart(map[string]any{"v": "x"})
		flagged.Metadata = map[string]any{"adk_is_long_running": true}
		return &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{a2a.NewTextPart("unflagged"), flagged}}
	}
	testCases := []struct {
		name    string
		convert func(t *testing.T) (*session.Event, error)
	}{
		{
			name: "ToSessionEventWithParts",
			convert: func(t *testing.T) (*session.Event, error) {
				return adka2a.ToSessionEventWithParts(peerTestContext(t), message(), conv)
			},
		},
		{
			name: "LegacyMessageToSessionEvent",
			convert: func(t *testing.T) (*session.Event, error) {
				return adka2a.LegacyMessageToSessionEvent(peerTestContext(t), message(), "", conv)
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := tc.convert(t)
			if err != nil {
				t.Fatalf("conversion error = %v, want nil", err)
			}

			if diff := cmp.Diff([]string{"c1", "c2"}, got.LongRunningToolIDs); diff != "" {
				t.Errorf("LongRunningToolIDs mismatch (-want +got):\n%s", diff)
			}
			want := []string{"call:c3:k", "call:c1:f", "text:t", "call:c2:g", "call::h"}
			if diff := cmp.Diff(want, describeGenAIParts(got.Content.Parts)); diff != "" {
				t.Errorf("parts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// Fails if: the parts a converter returns along with an error are used instead
// of failing the conversion.
func TestPartConverterErrorDiscardsReturnedParts(t *testing.T) {
	boom := errors.New("boom")
	testCases := []struct {
		name    string
		convert func(t *testing.T) (resultIsNil bool, err error)
	}{
		{
			name: "ToSessionEventWithParts",
			convert: func(t *testing.T) (bool, error) {
				conv := func(context.Context, a2a.Event, *a2a.Part) ([]*genai.Part, error) {
					return []*genai.Part{genai.NewPartFromText("a")}, boom
				}
				input := &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{a2a.NewTextPart("x")}}
				event, err := adka2a.ToSessionEventWithParts(peerTestContext(t), input, conv)
				return event == nil, err
			},
		},
		{
			name: "EventToA2AEvents",
			convert: func(t *testing.T) (bool, error) {
				conv := func(context.Context, *session.Event, *genai.Part) ([]*a2a.Part, error) {
					return []*a2a.Part{a2a.NewTextPart("a")}, boom
				}
				event := &session.Event{Author: "a", LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("x", genai.RoleModel)}}
				events, err := adka2a.EventToA2AEvents(t.Context(), event, map[string]a2a.ArtifactID{}, testTask, conv)
				return events == nil, err
			},
		},
		{
			name: "DefaultRequestConverter",
			convert: func(t *testing.T) (bool, error) {
				conv := func(context.Context, a2a.Event, *a2a.Part) ([]*genai.Part, error) {
					return []*genai.Part{genai.NewPartFromText("a")}, boom
				}
				execCtx := &a2asrv.ExecutorContext{ContextID: "c", Message: a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("q"))}
				req, err := adka2a.DefaultRequestConverter(agent.RunConfig{})(t.Context(), execCtx, conv)
				return cmp.Equal(adka2a.RunRequest{}, req), err
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			resultIsNil, err := tc.convert(t)

			if !resultIsNil {
				t.Error("result is not empty, want nil")
			}
			if !errors.Is(err, boom) {
				t.Errorf("error = %v, want it to wrap %v", err, boom)
			}
		})
	}
}

// Fails if: a conversion keeps a converter's result that holds a nil part, or
// keeps the parts before the nil one, instead of failing with the index of the
// source part and of the nil element.
func TestPartConverterNilElementFails(t *testing.T) {
	inbound := func(_ context.Context, _ a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
		if part.Text() == "y" {
			return []*genai.Part{genai.NewPartFromText("a"), nil}, nil
		}
		return []*genai.Part{genai.NewPartFromText(part.Text())}, nil
	}
	inboundMessage := func() *a2a.Message {
		return &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{a2a.NewTextPart("x"), a2a.NewTextPart("y")}}
	}
	outboundEvent := func(texts ...string) *session.Event {
		parts := make([]*genai.Part, 0, len(texts))
		for _, text := range texts {
			parts = append(parts, genai.NewPartFromText(text))
		}
		return &session.Event{Author: "a", LLMResponse: model.LLMResponse{Content: &genai.Content{Role: genai.RoleModel, Parts: parts}}}
	}
	testCases := []struct {
		name    string
		convert func(t *testing.T) (resultIsNil bool, err error)
		wantErr string
	}{
		{
			name: "ToSessionEventWithParts",
			convert: func(t *testing.T) (bool, error) {
				event, err := adka2a.ToSessionEventWithParts(peerTestContext(t), inboundMessage(), inbound)
				return event == nil, err
			},
			wantErr: "convert message: part 1: part converter returned a nil part at index 1",
		},
		{
			name: "LegacyMessageToSessionEvent",
			convert: func(t *testing.T) (bool, error) {
				event, err := adka2a.LegacyMessageToSessionEvent(peerTestContext(t), inboundMessage(), "", inbound)
				return event == nil, err
			},
			wantErr: "convert message: part 1: part converter returned a nil part at index 1",
		},
		{
			name: "EventToA2AEvents",
			convert: func(t *testing.T) (bool, error) {
				artifacts := map[string]a2a.ArtifactID{}
				conv := func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
					if part.Text == "y" {
						return []*a2a.Part{nil}, nil
					}
					return []*a2a.Part{a2a.NewTextPart(part.Text)}, nil
				}
				events, err := adka2a.EventToA2AEvents(t.Context(), outboundEvent("x", "y"), artifacts, testTask, conv)
				if len(artifacts) != 0 {
					t.Errorf("artifacts = %v, want an empty map", artifacts)
				}
				return events == nil, err
			},
			wantErr: "part conversion failed: part 1: part converter returned a nil part at index 0",
		},
		{
			name: "LegacyEventToMessage",
			convert: func(t *testing.T) (bool, error) {
				conv := func(_ context.Context, _ *session.Event, part *genai.Part) ([]*a2a.Part, error) {
					if part.Text == "y" {
						return []*a2a.Part{nil, a2a.NewTextPart("b")}, nil
					}
					return []*a2a.Part{a2a.NewTextPart(part.Text)}, nil
				}
				msg, err := adka2a.LegacyEventToMessage(t.Context(), outboundEvent("x", "y"), a2a.MessageRoleAgent, conv)
				return msg == nil, err
			},
			wantErr: "part conversion failed: part 1: part converter returned a nil part at index 0",
		},
		{
			name: "DefaultRequestConverter",
			convert: func(t *testing.T) (bool, error) {
				conv := func(_ context.Context, _ a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
					if part.Text() == "r" {
						return []*genai.Part{nil}, nil
					}
					return []*genai.Part{genai.NewPartFromText(part.Text())}, nil
				}
				execCtx := &a2asrv.ExecutorContext{ContextID: "c", Message: a2a.NewMessage(a2a.MessageRoleUser, a2a.NewTextPart("q"), a2a.NewTextPart("r"))}
				req, err := adka2a.DefaultRequestConverter(agent.RunConfig{})(t.Context(), execCtx, conv)
				return cmp.Equal(adka2a.RunRequest{}, req), err
			},
			wantErr: "a2a message conversion failed: part 1: part converter returned a nil part at index 0",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			resultIsNil, err := tc.convert(t)

			if !resultIsNil {
				t.Error("result is not empty, want nil")
			}
			if err == nil || err.Error() != tc.wantErr {
				t.Errorf("error = %v, want %q", err, tc.wantErr)
			}
		})
	}
}

// Fails if: the default conversion of a part that carries nothing becomes a
// nil element, which fails the conversion, instead of dropping the part.
func TestToSessionEventWithParts_DefaultConverterDropsEmptyPart(t *testing.T) {
	message := func() *a2a.Message {
		return &a2a.Message{ID: "m", Role: a2a.MessageRoleAgent, Parts: a2a.ContentParts{a2a.NewTextPart("a"), &a2a.Part{}}}
	}
	testCases := []struct {
		name    string
		convert func(t *testing.T) (*session.Event, error)
	}{
		{
			name: "ToSessionEventWithParts",
			convert: func(t *testing.T) (*session.Event, error) {
				return adka2a.ToSessionEventWithParts(peerTestContext(t), message(), nil)
			},
		},
		{
			name: "LegacyMessageToSessionEvent",
			convert: func(t *testing.T) (*session.Event, error) {
				return adka2a.LegacyMessageToSessionEvent(peerTestContext(t), message(), "", nil)
			},
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := tc.convert(t)
			if err != nil {
				t.Fatalf("conversion error = %v, want nil", err)
			}

			if diff := cmp.Diff([]string{"a"}, genAITexts(got.Content.Parts)); diff != "" {
				t.Errorf("part texts mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
