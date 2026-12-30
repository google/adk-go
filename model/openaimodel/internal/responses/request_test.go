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

package responses

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/param"
	oairesponses "github.com/openai/openai-go/v3/responses"
	oaishared "github.com/openai/openai-go/v3/shared"
	"github.com/openai/openai-go/v3/shared/constant"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"

	"google.golang.org/adk/v2/model/openaimodel/internal/shared"
)

func TestBuildParams_Text(t *testing.T) {
	req := &model.LLMRequest{
		Model: "gpt-4o-mini",
		Contents: []*genai.Content{
			genai.NewContentFromText("ping", genai.RoleUser),
		},
	}
	params, err := buildParams("fallback", req)
	if err != nil {
		t.Fatalf("buildParams() err = %v", err)
	}
	if got, want := params.Model, "gpt-4o-mini"; got != want {
		t.Fatalf("Model mismatch got=%q want=%q", got, want)
	}
	items := params.Input.OfInputItemList
	if len(items) != 1 || items[0].OfMessage == nil {
		t.Fatalf("unexpected input items: %+v", items)
	}
	textParts := items[0].OfMessage.Content.OfInputItemContentList
	if len(textParts) != 1 {
		t.Fatalf("unexpected message parts: %+v", textParts)
	}
	if got, want := textParts[0].OfInputText.Text, "ping"; got != want {
		t.Fatalf("text mismatch got=%q want=%q", got, want)
	}
}

// TestBuildParams_MultiTurnAssistantUsesOutputText guards that a replayed
// assistant turn is serialized as an output message with content type
// "output_text". Sending "input_text" for the assistant role makes the OpenAI
// Responses API reject every multi-turn request with HTTP 400 from the second
// message onward.
func TestBuildParams_MultiTurnAssistantUsesOutputText(t *testing.T) {
	req := &model.LLMRequest{
		Model: "gpt-4o-mini",
		Contents: []*genai.Content{
			genai.NewContentFromText("hi", genai.RoleUser),
			genai.NewContentFromText("hello there", genai.RoleModel),
			genai.NewContentFromText("can you code", genai.RoleUser),
		},
	}
	params, err := buildParams("fallback", req)
	if err != nil {
		t.Fatalf("buildParams() err = %v", err)
	}

	items := params.Input.OfInputItemList
	if len(items) != 3 {
		t.Fatalf("got %d input items, want 3: %+v", len(items), items)
	}

	// User turns remain easy input messages using input_text.
	if items[0].OfMessage == nil || items[2].OfMessage == nil {
		t.Fatalf("user turns should be easy input messages: %+v", items)
	}
	if got := items[0].OfMessage.Content.OfInputItemContentList[0].OfInputText.Type; got != constant.InputText("input_text") {
		t.Errorf("user content type = %q, want input_text", got)
	}

	// The assistant turn must be an output message using output_text.
	out := items[1].OfOutputMessage
	if out == nil {
		t.Fatalf("assistant turn should be an output message, got %+v", items[1])
	}
	if len(out.Content) != 1 || out.Content[0].OfOutputText == nil {
		t.Fatalf("assistant output message content malformed: %+v", out.Content)
	}
	if got, want := out.Content[0].OfOutputText.Text, "hello there"; got != want {
		t.Errorf("assistant text = %q, want %q", got, want)
	}
	// Verify the wire format OpenAI actually receives. Asserting the marshaled
	// JSON rather than the structs is what makes these checks meaningful: Type
	// elides its zero value to "output_text", ID is dropped when empty, and
	// Status is `omitzero`, so none of the three is observable on the struct.
	raw, err := json.Marshal(items[1])
	if err != nil {
		t.Fatalf("marshal assistant item: %v", err)
	}
	if !strings.Contains(string(raw), `"output_text"`) {
		t.Errorf("assistant item JSON missing output_text: %s", raw)
	}
	if strings.Contains(string(raw), `"input_text"`) {
		t.Errorf("assistant item JSON must not contain input_text: %s", raw)
	}
	var wire map[string]any
	if err := json.Unmarshal(raw, &wire); err != nil {
		t.Fatalf("unmarshal assistant item: %v", err)
	}
	// OpenAI mints message IDs on output; a replayed turn has none to echo back
	// and must omit the field rather than invent one, or the request is rejected.
	if v, ok := wire["id"]; ok {
		t.Errorf("assistant item must not carry an id, got %v: %s", v, raw)
	}
	if got := wire["status"]; got != "completed" {
		t.Errorf("assistant item status = %v, want completed: %s", got, raw)
	}
	if got := wire["role"]; got != "assistant" {
		t.Errorf("assistant item role = %v, want assistant: %s", got, raw)
	}
}

// TestBuildParams_ItemOrdering pins the order in which a model turn's
// parts become input items. Text is buffered and flushed by convertContents
// immediately before a function call or response is appended; dropping that
// flush does not lose the text but does emit it after the call, silently
// reordering the history. Assistant text became a third item kind with the
// output_text fix, so the ordering needs a guard.
func TestBuildParams_ItemOrdering(t *testing.T) {
	call := &genai.Part{FunctionCall: &genai.FunctionCall{Name: "lookup", ID: "call_1"}}
	tests := []struct {
		name  string
		parts []*genai.Part
		want  []string
	}{
		{
			name:  "text before call is flushed first",
			parts: []*genai.Part{{Text: "Let me check."}, call},
			want:  []string{"output_message", "function_call"},
		},
		{
			name:  "text after call is flushed last",
			parts: []*genai.Part{call, {Text: "Checking now."}},
			want:  []string{"function_call", "output_message"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			req := &model.LLMRequest{Contents: []*genai.Content{
				{Role: string(genai.RoleModel), Parts: tc.parts},
			}}
			params, err := buildParams("fallback", req)
			if err != nil {
				t.Fatalf("buildParams() err = %v", err)
			}
			var got []string
			for _, item := range params.Input.OfInputItemList {
				switch {
				case item.OfOutputMessage != nil:
					got = append(got, "output_message")
				case item.OfMessage != nil:
					got = append(got, "message")
				case item.OfFunctionCall != nil:
					got = append(got, "function_call")
				case item.OfFunctionCallOutput != nil:
					got = append(got, "function_call_output")
				default:
					got = append(got, "unknown")
				}
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("item order = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestBuildParams_FunctionCall(t *testing.T) {
	req := &model.LLMRequest{
		Contents: []*genai.Content{
			{
				Role: string(genai.RoleModel),
				Parts: []*genai.Part{
					{FunctionCall: &genai.FunctionCall{Name: "lookup", Args: map[string]any{"city": "Paris"}}},
					{FunctionResponse: &genai.FunctionResponse{Name: "lookup", Response: map[string]any{"temp": 72}}},
				},
			},
		},
	}
	params, err := buildParams("fallback", req)
	if err != nil {
		t.Fatalf("buildParams() err = %v", err)
	}
	var call *oairesponses.ResponseFunctionToolCallParam
	var response *oairesponses.ResponseInputItemFunctionCallOutputParam
	for _, item := range params.Input.OfInputItemList {
		switch {
		case item.OfFunctionCall != nil:
			call = item.OfFunctionCall
		case item.OfFunctionCallOutput != nil:
			response = item.OfFunctionCallOutput
		}
	}
	if call == nil || response == nil {
		t.Fatalf("missing function call/response in %+v", params.Input.OfInputItemList)
		return
	}
	if call.CallID == "" || !response.CallID.Valid() {
		t.Fatalf("call IDs must be populated: call=%+v response=%+v", call, response)
		return
	}
	if call.CallID != response.CallID.Value {
		t.Fatalf("call IDs mismatch: %q vs %q", call.CallID, response.CallID.Value)
	}
}

func TestBuildParams_JSONSchema(t *testing.T) {
	req := &model.LLMRequest{
		Contents: []*genai.Content{genai.NewContentFromText("respond JSON", genai.RoleUser)},
		Config: &genai.GenerateContentConfig{
			ResponseMIMEType: "application/json",
			ResponseSchema: &genai.Schema{
				Type: genai.TypeObject,
				Properties: map[string]*genai.Schema{
					"answer": {Type: genai.TypeString},
				},
			},
		},
	}
	params, err := buildParams("fallback", req)
	if err != nil {
		t.Fatalf("buildParams() err = %v", err)
	}
	if params.Text.Format.OfJSONSchema == nil {
		t.Fatalf("expected json schema format, got: %+v", params.Text.Format)
	}
	if got := params.Text.Format.OfJSONSchema.Schema["type"]; got != "object" {
		t.Fatalf("schema mismatch got=%v", got)
	}
}

// TestBuildParams_JSONSchemaPropertylessObjectOnTheWire checks the
// serialized body rather than the schema map, because omitzero and the SDK's
// union arms decide what the API actually receives. A property-less object
// reaching OpenAI without all three keys is rejected with a 400.
func TestBuildParams_JSONSchemaPropertylessObjectOnTheWire(t *testing.T) {
	req := &model.LLMRequest{
		Contents: []*genai.Content{genai.NewContentFromText("respond JSON", genai.RoleUser)},
		Config: &genai.GenerateContentConfig{
			ResponseMIMEType: "application/json",
			ResponseSchema: &genai.Schema{
				Type: genai.TypeObject,
				Properties: map[string]*genai.Schema{
					"city":  {Type: genai.TypeString},
					"audit": {Type: genai.TypeObject},
				},
			},
		},
	}
	params, err := buildParams("fallback", req)
	if err != nil {
		t.Fatalf("buildParams() err = %v", err)
	}
	data, err := json.Marshal(params)
	if err != nil {
		t.Fatalf("json.Marshal() err = %v", err)
	}
	var payload struct {
		Text struct {
			Format struct {
				Schema map[string]any `json:"schema"`
			} `json:"format"`
		} `json:"text"`
	}
	if err := json.Unmarshal(data, &payload); err != nil {
		t.Fatalf("json.Unmarshal() err = %v", err)
	}
	// Failures report the schema alone, never the marshaled request, which
	// carries the prompt.
	sent := payload.Text.Format.Schema
	props, _ := sent["properties"].(map[string]any)
	audit, ok := props["audit"].(map[string]any)
	if !ok {
		t.Fatalf("audit missing from the request schema: %v", sent)
	}
	if got := audit["type"]; got != "object" {
		t.Fatalf("audit.type = %v, want object", got)
	}
	// The two-value index tells an absent key from an empty value, which is the
	// whole point here: the API rejects the request when a key is missing.
	if got, ok := audit["properties"]; !ok {
		t.Errorf("audit.properties missing from the request schema: %v", sent)
	} else if m, isMap := got.(map[string]any); !isMap || len(m) != 0 {
		t.Errorf("audit.properties = %v, want an empty object", got)
	}
	if got, ok := audit["additionalProperties"]; !ok {
		t.Errorf("audit.additionalProperties missing from the request schema: %v", sent)
	} else if got != false {
		t.Errorf("audit.additionalProperties = %v, want false", got)
	}
	if got, ok := audit["required"]; !ok {
		t.Errorf("audit.required missing from the request schema: %v", sent)
	} else if s, isSlice := got.([]any); !isSlice || len(s) != 0 {
		t.Errorf("audit.required = %v, want an empty array", got)
	}
}

// TestBuildParams_ToolsPinStrictOff checks the strict flag on the request
// body rather than on the converted tool, because that is what decides the
// validation mode. The declaration below is already strict-compatible, which is
// the case the Responses API would otherwise normalize into strict mode.
func TestBuildParams_ToolsPinStrictOff(t *testing.T) {
	req := &model.LLMRequest{
		Contents: []*genai.Content{genai.NewContentFromText("weather?", genai.RoleUser)},
		Config: &genai.GenerateContentConfig{
			Tools: []*genai.Tool{{
				FunctionDeclarations: []*genai.FunctionDeclaration{{
					Name: "get_weather",
					ParametersJsonSchema: map[string]any{
						"type":                 "object",
						"properties":           map[string]any{"city": map[string]any{"type": "string"}},
						"required":             []any{"city"},
						"additionalProperties": false,
					},
				}},
			}},
		},
	}
	params, err := buildParams("fallback", req)
	if err != nil {
		t.Fatalf("buildParams() err = %v", err)
	}
	data, err := json.Marshal(params)
	if err != nil {
		t.Fatalf("json.Marshal() err = %v", err)
	}
	var payload struct {
		Tools []struct {
			Strict *bool `json:"strict"`
		} `json:"tools"`
	}
	if err := json.Unmarshal(data, &payload); err != nil {
		t.Fatalf("json.Unmarshal() err = %v", err)
	}
	if len(payload.Tools) != 1 {
		t.Fatalf("tools = %d, want 1: %s", len(payload.Tools), data)
	}
	if payload.Tools[0].Strict == nil {
		t.Fatalf("strict missing from the request body: %s", data)
	}
	if *payload.Tools[0].Strict {
		t.Errorf("strict = true, want false")
	}
}

func TestBuildParams_UnsupportedPart(t *testing.T) {
	// The leading turn is what makes this test bite: on its own the
	// unsupported part leaves the request empty, so a build that skipped it
	// silently would still fail with shared.ErrNoContents and look like a rejection.
	//
	// The part carries a server-side tool call rather than media or code:
	// both of those have a way out of this endpoint now, and the walk below
	// covers what is left.
	req := &model.LLMRequest{
		Contents: []*genai.Content{
			genai.NewContentFromText("q", genai.RoleUser),
			{
				Role: string(genai.RoleUser),
				Parts: []*genai.Part{
					{ToolCall: &genai.ToolCall{ID: "t1"}},
				},
			},
		},
	}
	_, err := buildParams("fallback", req)
	if err == nil {
		t.Fatalf("expected error for a tool call part")
	}
	if errors.Is(err, shared.ErrNoContents) || !strings.Contains(err.Error(), "unsupported content part") {
		t.Errorf("buildParams() err = %v, want an unsupported-content-part error", err)
	}
}

// TestBuildParams_CodeExecutionAsText pins the regression for a Gemini
// code-execution turn replayed into an OpenAI request: the parts used to
// fail the whole request, and now go out as the fenced text adk-python sends.
func TestBuildParams_CodeExecutionAsText(t *testing.T) {
	tests := []struct {
		name     string
		contents []*genai.Content
		want     []string
	}{
		{
			name: "code_and_result_on_a_model_turn",
			contents: []*genai.Content{
				modelContent(&genai.Part{ExecutableCode: &genai.ExecutableCode{Code: "print(1)", Language: genai.LanguagePython}}),
				modelContent(&genai.Part{CodeExecutionResult: &genai.CodeExecutionResult{Outcome: genai.OutcomeOK, Output: "1"}}),
			},
			want: []string{
				"out/assistant:Code:```python\nprint(1)\n```",
				"out/assistant:Execution Result:```code_output\n1\n```",
			},
		},
		{
			name: "text_keeps_its_place_ahead_of_the_code",
			contents: []*genai.Content{
				userContent(
					&genai.Part{Text: "For context:"},
					&genai.Part{ExecutableCode: &genai.ExecutableCode{Code: "print(1)"}},
				),
			},
			want: []string{"in/user:For context:|Code:```python\nprint(1)\n```"},
		},
		{
			name: "code_keeps_its_place_on_a_media_message",
			contents: []*genai.Content{
				userContent(
					&genai.Part{ExecutableCode: &genai.ExecutableCode{Code: "print(1)"}},
					&genai.Part{InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{1}}},
				),
			},
			want: []string{"in/user:Code:```python\nprint(1)\n```|img/auto:image_url=data:image/png;base64,AQ=="},
		},
		{
			name: "both_fields_on_one_part_render_code_then_result",
			contents: []*genai.Content{
				userContent(&genai.Part{
					ExecutableCode:      &genai.ExecutableCode{Code: "print(1)"},
					CodeExecutionResult: &genai.CodeExecutionResult{Output: "1"},
				}),
			},
			want: []string{"in/user:Code:```python\nprint(1)\n```\nExecution Result:```code_output\n1\n```"},
		},
		{
			name: "empty_code_is_still_sent",
			contents: []*genai.Content{
				userContent(&genai.Part{ExecutableCode: &genai.ExecutableCode{}}),
			},
			want: []string{"in/user:Code:```python\n\n```"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			params, err := buildParams("fallback", &model.LLMRequest{Contents: tt.contents})
			if err != nil {
				t.Fatalf("buildParams() err = %v", err)
			}
			if got := describeInput(params.Input.OfInputItemList); !reflect.DeepEqual(got, tt.want) {
				t.Errorf("input items = %q, want %q", got, tt.want)
			}
		})
	}
}

// describeInput renders converted input items compactly, so a table case can
// state the entire request body: "in/user:hi", "out/assistant:A|B" for an
// assistant output message carrying two text items, "call:name/id",
// "output:id".
//
// Input and output messages are rendered distinctly on purpose: they differ in
// the content type they carry — "input_text" against "output_text" — and the
// Responses API rejects the former on the assistant role, so a replayed
// assistant turn emitted as an input message would be a real defect that a
// shared "assistant:" rendering would hide.
func describeInput(items oairesponses.ResponseInputParam) []string {
	got := make([]string, 0, len(items))
	for _, item := range items {
		switch {
		case item.OfMessage != nil:
			texts := make([]string, 0, len(item.OfMessage.Content.OfInputItemContentList))
			for _, c := range item.OfMessage.Content.OfInputItemContentList {
				switch {
				case c.OfInputText != nil:
					texts = append(texts, c.OfInputText.Text)
				case c.OfInputImage != nil:
					texts = append(texts, describeImage(c.OfInputImage))
				case c.OfInputFile != nil:
					texts = append(texts, describeFile(c.OfInputFile))
				default:
					texts = append(texts, "<non-text>")
				}
			}
			got = append(got, "in/"+string(item.OfMessage.Role)+":"+strings.Join(texts, "|"))
		case item.OfOutputMessage != nil:
			texts := make([]string, 0, len(item.OfOutputMessage.Content))
			for _, c := range item.OfOutputMessage.Content {
				if c.OfOutputText == nil {
					texts = append(texts, "<non-text>")
					continue
				}
				texts = append(texts, c.OfOutputText.Text)
			}
			got = append(got, "out/assistant:"+strings.Join(texts, "|"))
		case item.OfFunctionCall != nil:
			got = append(got, "call:"+item.OfFunctionCall.Name+"/"+item.OfFunctionCall.CallID)
		case item.OfFunctionCallOutput != nil:
			got = append(got, "output:"+item.OfFunctionCallOutput.CallID.Or(""))
		default:
			got = append(got, "<unrecognized item>")
		}
	}
	return got
}

// describeImage renders an image content part as
// "img/<detail>:<field>=<value>".
//
// The field is named rather than just its value, because a mix-up between
// fields moves a value without altering it: an uploaded image sent as
// image_url carries the very same "file-…" string that file_id would carry,
// so a rendering that showed only the value would pass either way.
//
// The detail is included in every case rather than tested once: the field is
// api:"required" and omitzero at the same time, so a value that goes missing
// is dropped from the request instead of failing to build, and only reading it
// back off the param catches that.
func describeImage(image *oairesponses.ResponseInputImageParam) string {
	ref := "<no reference>"
	switch {
	case image.FileID.Valid():
		ref = "file_id=" + image.FileID.Or("")
	case image.ImageURL.Valid():
		ref = "image_url=" + image.ImageURL.Or("")
	}
	return "img/" + string(image.Detail) + ":" + ref
}

// describeFile renders a file content part as "file:<field>=<value>", with
// "#<name>" appended when a filename rode along, so a case can state which of
// the three references carried the file and whether it was named.
//
// Presence is read off Valid rather than off the string, because an empty
// filename that was set is sent as "filename":"" while one that was never set
// is dropped from the request — a difference the value alone cannot show, and
// the second mutation this renderer missed on its first pass.
func describeFile(file *oairesponses.ResponseInputFileParam) string {
	ref := "<no reference>"
	switch {
	case file.FileID.Valid():
		ref = "file_id=" + file.FileID.Or("")
	case file.FileData.Valid():
		ref = "file_data=" + file.FileData.Or("")
	case file.FileURL.Valid():
		ref = "file_url=" + file.FileURL.Or("")
	}
	if file.Filename.Valid() {
		ref += "#" + file.Filename.Or("")
	}
	return "file:" + ref
}

func TestBuildParams_DropsReplayedThoughts(t *testing.T) {
	thought := func(text string) *genai.Part { return &genai.Part{Text: text, Thought: true} }
	modelTurn := func(parts ...*genai.Part) *genai.Content {
		return &genai.Content{Role: string(genai.RoleModel), Parts: parts}
	}
	userTurn := func(parts ...*genai.Part) *genai.Content {
		return &genai.Content{Role: string(genai.RoleUser), Parts: parts}
	}

	tests := []struct {
		name        string
		contents    []*genai.Content
		want        []string
		wantErr     error
		wantErrText string
	}{
		{
			name: "thought_before_answer",
			contents: []*genai.Content{
				genai.NewContentFromText("what is 2+2?", genai.RoleUser),
				modelTurn(thought("do not reveal the scratchpad"), &genai.Part{Text: "4"}),
				genai.NewContentFromText("and 3+3?", genai.RoleUser),
			},
			want: []string{"in/user:what is 2+2?", "out/assistant:4", "in/user:and 3+3?"},
		},
		{
			// A turn that produced only reasoning contributes nothing, rather
			// than an assistant message the model never said.
			name: "thought_only_turn",
			contents: []*genai.Content{
				genai.NewContentFromText("q", genai.RoleUser),
				modelTurn(thought("still thinking")),
				genai.NewContentFromText("q2", genai.RoleUser),
			},
			want: []string{"in/user:q", "in/user:q2"},
		},
		{
			// The blank-skip is per text item, not per message: it is what
			// makes dropping blank reasoning a no-op, so it is pinned here.
			name:     "blank_text_is_skipped_beside_real_text",
			contents: []*genai.Content{modelTurn(&genai.Part{Text: "   "}, &genai.Part{Text: "real"})},
			want:     []string{"out/assistant:real"},
		},
		{
			// The same on the user path, which builds an input message through
			// newMessage rather than newOutputMessage.
			name:     "blank_text_is_skipped_beside_real_text_in_user_turn",
			contents: []*genai.Content{userTurn(&genai.Part{Text: "   "}, &genai.Part{Text: "real"})},
			want:     []string{"in/user:real"},
		},
		{
			name:     "thought_between_answers",
			contents: []*genai.Content{modelTurn(&genai.Part{Text: "A"}, thought("T"), &genai.Part{Text: "B"})},
			want:     []string{"out/assistant:A|B"},
		},
		{
			// Sub-agents and A2A peers can hand back a thought on a user turn.
			name:     "thought_in_user_turn",
			contents: []*genai.Content{userTurn(thought("leaked"), &genai.Part{Text: "real"})},
			want:     []string{"in/user:real"},
		},
		{
			// A thought carrying only a signature has no text to leak, but it
			// used to reach the default arm and fail the whole request.
			name: "signature_only_thought",
			contents: []*genai.Content{
				genai.NewContentFromText("q", genai.RoleUser),
				modelTurn(&genai.Part{Thought: true, ThoughtSignature: []byte("sig")}),
			},
			want: []string{"in/user:q"},
		},
		{
			// Dropping a thought-marked call would strand its response and
			// fail the request in shared.CallTracker.
			name: "thought_marked_call_and_response_survive",
			contents: []*genai.Content{
				modelTurn(&genai.Part{
					Thought:      true,
					FunctionCall: &genai.FunctionCall{Name: "lookup", ID: "c1"},
				}),
				userTurn(&genai.Part{
					Thought:          true,
					FunctionResponse: &genai.FunctionResponse{Name: "lookup", ID: "c1", Response: map[string]any{"ok": true}},
				}),
			},
			want: []string{"call:lookup/c1", "output:c1"},
		},
		{
			// One part carrying both: the reasoning must not reach the wire and
			// the call must still be emitted.
			name: "thought_text_riding_on_a_call",
			contents: []*genai.Content{
				genai.NewContentFromText("q", genai.RoleUser),
				modelTurn(&genai.Part{
					Thought:      true,
					Text:         "scratchpad",
					FunctionCall: &genai.FunctionCall{Name: "lookup", ID: "c1"},
				}),
				userTurn(&genai.Part{
					FunctionResponse: &genai.FunctionResponse{Name: "lookup", ID: "c1", Response: map[string]any{"ok": true}},
				}),
			},
			want: []string{"in/user:q", "call:lookup/c1", "output:c1"},
		},
		{
			// Same shape on the response side: the reasoning is dropped and the
			// tool output survives, rather than the reverse.
			name: "thought_text_riding_on_a_response",
			contents: []*genai.Content{
				modelTurn(&genai.Part{FunctionCall: &genai.FunctionCall{Name: "lookup", ID: "c1"}}),
				userTurn(&genai.Part{
					Thought:          true,
					Text:             "scratchpad",
					FunctionResponse: &genai.FunctionResponse{Name: "lookup", ID: "c1", Response: map[string]any{"ok": true}},
				}),
			},
			want: []string{"call:lookup/c1", "output:c1"},
		},
		{
			// Ordinary text riding on a call is not reasoning, so nothing is
			// dropped: the text keeps its place ahead of the call.
			name: "plain_text_riding_on_a_call_keeps_both",
			contents: []*genai.Content{
				modelTurn(&genai.Part{
					Text:         "on it",
					FunctionCall: &genai.FunctionCall{Name: "lookup", ID: "c1"},
				}),
			},
			want: []string{"out/assistant:on it", "call:lookup/c1"},
		},
		{
			// A bare thought signature has nowhere to go in a Responses
			// request, but it is not a reason to fail the conversation.
			name: "signature_without_thought_marker_is_dropped",
			contents: []*genai.Content{
				genai.NewContentFromText("q", genai.RoleUser),
				modelTurn(&genai.Part{ThoughtSignature: []byte("sig")}),
			},
			want: []string{"in/user:q"},
		},
		{
			// Marking media as a thought must not make the media vanish with
			// the reasoning: the drop is about text, and an image on a thought
			// part is still an image the model is meant to see.
			name: "thought_marked_media_is_still_sent",
			contents: []*genai.Content{
				genai.NewContentFromText("q", genai.RoleUser),
				userTurn(&genai.Part{
					Thought:    true,
					InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{1}},
				}),
			},
			want: []string{"in/user:q", "in/user:img/auto:image_url=data:image/png;base64,AQ=="},
		},
		{
			// The same part with reasoning text riding on it: the text is
			// dropped and the image is not, which is the one shape where the
			// two halves of a part part ways.
			name: "thought_text_riding_on_media_drops_only_the_text",
			contents: []*genai.Content{
				genai.NewContentFromText("q", genai.RoleUser),
				userTurn(&genai.Part{
					Thought:    true,
					Text:       "scratch",
					InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{1}},
				}),
			},
			want: []string{"in/user:q", "in/user:img/auto:image_url=data:image/png;base64,AQ=="},
		},
		{
			// Marking the part as a thought drops the scratchpad and leaves
			// the code, the same split media already gets.
			name: "thought_text_riding_on_code_drops_only_the_text",
			contents: []*genai.Content{
				genai.NewContentFromText("q", genai.RoleUser),
				modelTurn(&genai.Part{
					Thought:        true,
					Text:           "scratch",
					ExecutableCode: &genai.ExecutableCode{Code: "print(1)"},
				}),
			},
			want: []string{"in/user:q", "out/assistant:Code:```python\nprint(1)\n```"},
		},
		{
			// Dropping the reasoning must not swallow the role error the same
			// turn would have raised had its text been an answer: nothing
			// buffers, so flushText returns before normalizeRole runs.
			name: "unsupported_role_still_reported_on_a_thought_only_turn",
			contents: []*genai.Content{
				genai.NewContentFromText("q", genai.RoleUser),
				{Role: "assistant", Parts: []*genai.Part{thought("scratch")}},
			},
			wantErrText: `unsupported role "assistant"`,
		},
		{
			// The same turn with the marker off, showing the error is reported
			// identically either way.
			name: "unsupported_role_reported_on_an_ordinary_turn",
			contents: []*genai.Content{
				genai.NewContentFromText("q", genai.RoleUser),
				{Role: "assistant", Parts: []*genai.Part{{Text: "answer"}}},
			},
			wantErrText: `unsupported role "assistant"`,
		},
		{
			// And on a thought with no text to drop: the part still leaves the
			// request, so the turn is still one the package cannot send.
			name: "unsupported_role_still_reported_on_a_textless_thought",
			contents: []*genai.Content{
				genai.NewContentFromText("q", genai.RoleUser),
				{Role: "assistant", Parts: []*genai.Part{{Thought: true}}},
			},
			wantErrText: `unsupported role "assistant"`,
		},
		{
			// Same for a bare signature, which reaches the drop by the other
			// door — the marker unset, the signature alone.
			name: "unsupported_role_still_reported_on_a_bare_signature",
			contents: []*genai.Content{
				genai.NewContentFromText("q", genai.RoleUser),
				{Role: "assistant", Parts: []*genai.Part{{ThoughtSignature: []byte("sig")}}},
			},
			wantErrText: `unsupported role "assistant"`,
		},
		{
			// An image riding on ordinary text keeps its place behind it: the
			// words introduce the picture, and a content list that reordered
			// them would change what was asked.
			name: "media_riding_on_plain_text_keeps_its_place",
			contents: []*genai.Content{
				userTurn(&genai.Part{
					Text:       "describe this",
					InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{1}},
				}),
			},
			want: []string{"in/user:describe this|img/auto:image_url=data:image/png;base64,AQ=="},
		},
		{
			// A model turn replays as an output message, whose content is
			// output_text or a refusal — there is no field for an image, so
			// this one is refused rather than dropped on the way out.
			name: "media_on_a_replayed_assistant_turn_is_refused",
			contents: []*genai.Content{
				modelTurn(&genai.Part{
					Text:       "here it is",
					InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{1}},
				}),
			},
			wantErr:     shared.ErrMediaOnAssistantTurn,
			wantErrText: "image/png",
		},
		{
			// A part that carries only bookkeeping reaches nothing: it is not
			// reasoning, so it is reported rather than dropped.
			name: "metadata_only_part_is_reported",
			contents: []*genai.Content{
				genai.NewContentFromText("q", genai.RoleUser),
				userTurn(&genai.Part{PartMetadata: map[string]any{"src": "a"}}),
			},
			wantErrText: "unsupported content part: carries nothing to send",
		},
		{
			// buildContentsDefault filters these out upstream, so this is the
			// contract for a caller reaching convertContents directly: an
			// empty part is reported, not quietly skipped.
			name: "empty_part_is_reported",
			contents: []*genai.Content{
				genai.NewContentFromText("q", genai.RoleUser),
				userTurn(&genai.Part{}),
			},
			wantErrText: "unsupported content part: carries nothing to send",
		},
		{
			// Text riding on a response that pairs with nothing. The response
			// used to be discarded because the text matched an arm first, so
			// the pairing the API requires went unchecked; it is now enforced
			// wherever the response appears.
			name: "orphan_response_riding_on_text_is_reported",
			contents: []*genai.Content{
				userTurn(&genai.Part{
					Text:             "here you go",
					FunctionResponse: &genai.FunctionResponse{Name: "lookup"},
				}),
			},
			wantErrText: "missing call id",
		},
		{
			// Same shape on the call arm: a call with no name is unsendable,
			// and riding on text no longer hides it.
			name: "nameless_call_riding_on_text_is_reported",
			contents: []*genai.Content{
				modelTurn(&genai.Part{
					Text:         "on it",
					FunctionCall: &genai.FunctionCall{},
				}),
			},
			wantErr: shared.ErrFunctionCallMissingName,
		},
		{
			// A request left empty by the drop is reported rather than sent,
			// and says the drop emptied it rather than that nothing was sent.
			name:        "only_thoughts",
			contents:    []*genai.Content{modelTurn(thought("scratch"))},
			wantErr:     shared.ErrNoContents,
			wantErrText: "every part was dropped as replayed reasoning",
		},
		{
			// The wrap is keyed on a part having been dropped, not on the
			// request being empty for any reason, so a turn that mixes the two
			// still reports the drop.
			name:        "thought_and_blank_answer",
			contents:    []*genai.Content{modelTurn(thought("scratch"), &genai.Part{Text: "   "})},
			wantErr:     shared.ErrNoContents,
			wantErrText: "every part was dropped as replayed reasoning",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			params, err := buildParams("fallback", &model.LLMRequest{Contents: tt.contents})
			if tt.wantErr != nil || tt.wantErrText != "" {
				if err == nil {
					t.Fatalf("buildParams() err = nil, want an error")
				}
				if tt.wantErr != nil && !errors.Is(err, tt.wantErr) {
					t.Fatalf("buildParams() err = %v, want %v", err, tt.wantErr)
				}
				if tt.wantErrText != "" && !strings.Contains(err.Error(), tt.wantErrText) {
					t.Errorf("buildParams() err = %q, want it to mention %q", err, tt.wantErrText)
				}
				return
			}
			if err != nil {
				t.Fatalf("buildParams() err = %v", err)
			}
			if got := describeInput(params.Input.OfInputItemList); !reflect.DeepEqual(got, tt.want) {
				t.Errorf("input items = %q, want %q", got, tt.want)
			}
		})
	}
}

// userContent and modelContent wrap parts in a turn of the given role.
func userContent(parts ...*genai.Part) *genai.Content {
	return &genai.Content{Role: string(genai.RoleUser), Parts: parts}
}

func modelContent(parts ...*genai.Part) *genai.Content {
	return &genai.Content{Role: string(genai.RoleModel), Parts: parts}
}

// TestBuildParams_Media drives every kind-and-source pair the classifier can
// produce through the content field this endpoint has for it.
//
// Kind and source are crossed rather than sampled because they vary
// independently and the pairing is what matters: an image behind a file id
// must not go out as a location for the server to fetch, which would be a
// request for a string that is not a URL.
func TestBuildParams_Media(t *testing.T) {
	const secretURL = "https://example.com/report.pdf?X-Amz-Signature=SECRET"
	tests := []struct {
		name        string
		role        string
		part        *genai.Part
		want        []string
		wantErr     error
		wantNotErr  error
		wantErrText string
	}{
		{
			name: "inline_image_becomes_a_data_url",
			part: &genai.Part{InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{1}}},
			want: []string{"in/user:img/auto:image_url=data:image/png;base64,AQ=="},
		},
		{
			// The pairing the old code got wrong: an uploaded image stays a
			// file id instead of being handed over as a location.
			name: "uploaded_image_stays_a_file_id",
			part: &genai.Part{FileData: &genai.FileData{MIMEType: "image/png", FileURI: "file-abc123"}},
			want: []string{"in/user:img/auto:file_id=file-abc123"},
		},
		{
			name: "remote_image_becomes_an_image_url",
			part: &genai.Part{FileData: &genai.FileData{MIMEType: "image/jpeg", FileURI: "https://example.test/cat.jpg"}},
			want: []string{"in/user:img/auto:image_url=https://example.test/cat.jpg"},
		},
		{
			name: "inline_file_carries_its_display_name",
			part: &genai.Part{InlineData: &genai.Blob{MIMEType: "application/pdf", Data: []byte{1}, DisplayName: "report.pdf"}},
			want: []string{"in/user:file:file_data=data:application/pdf;base64,AQ==#report.pdf"},
		},
		{
			// Match adk-python's fallback for unnamed inline files.
			name: "inline_file_without_a_display_name_falls_back_to_inline_data",
			part: &genai.Part{InlineData: &genai.Blob{MIMEType: "application/pdf", Data: []byte{1}}},
			want: []string{"in/user:file:file_data=data:application/pdf;base64,AQ==#inline_data"},
		},
		{
			name: "uploaded_file_stays_a_file_id",
			part: &genai.Part{FileData: &genai.FileData{MIMEType: "application/pdf", FileURI: "file-xyz"}},
			want: []string{"in/user:file:file_id=file-xyz"},
		},
		{
			// The filename rides only with inline data, as in adk-python: a
			// file id already names the file.
			name: "a_display_name_is_not_sent_with_a_file_id",
			part: &genai.Part{FileData: &genai.FileData{MIMEType: "application/pdf", FileURI: "file-xyz", DisplayName: "report.pdf"}},
			want: []string{"in/user:file:file_id=file-xyz"},
		},
		{
			// The one asymmetry between the two fields: input_file has a URL
			// of its own, input_image reuses image_url.
			name: "remote_file_becomes_a_file_url",
			part: &genai.Part{FileData: &genai.FileData{MIMEType: "application/pdf", FileURI: "https://example.test/doc.pdf"}},
			want: []string{"in/user:file:file_url=https://example.test/doc.pdf"},
		},
		{
			// An unknown MIME type is a file rather than an error: the kind is
			// read off the top-level type, and "file" is the endpoint's
			// catch-all field, not a guess about the bytes.
			name: "an_unrecognized_type_travels_as_a_file",
			part: &genai.Part{InlineData: &genai.Blob{MIMEType: "application/x-tar", Data: []byte{1}}},
			want: []string{"in/user:file:file_data=data:application/x-tar;base64,AQ==#inline_data"},
		},
		{
			// Classified by the shared code, refused here: the rejection names
			// the type the part declared, which says more than naming the
			// field it arrived in.
			name:        "audio_is_refused_by_its_declared_type",
			part:        &genai.Part{InlineData: &genai.Blob{MIMEType: "audio/mpeg", Data: []byte{1}}},
			wantErr:     shared.ErrUnsupportedMIMEType,
			wantErrText: "audio/mpeg",
		},
		{
			name:        "video_is_refused_by_its_declared_type",
			part:        &genai.Part{FileData: &genai.FileData{MIMEType: "video/mp4", FileURI: "file-v1"}},
			wantErr:     shared.ErrUnsupportedMIMEType,
			wantErrText: "video/mp4",
		},
		{
			// Unlabeled bytes are refused rather than called
			// application/octet-stream, which would tell the server they were
			// opaque when in truth nobody had looked.
			name:    "inline_media_without_a_mime_type_is_refused",
			part:    &genai.Part{InlineData: &genai.Blob{Data: []byte{1}}},
			wantErr: shared.ErrMediaMIMETypeRequired,
		},
		{
			name:    "file_data_without_a_mime_type_is_refused",
			part:    &genai.Part{FileData: &genai.FileData{FileURI: "file-abc"}},
			wantErr: shared.ErrMediaMIMETypeRequired,
		},
		{
			name:    "inline_media_without_bytes_is_refused",
			part:    &genai.Part{InlineData: &genai.Blob{MIMEType: "image/png"}},
			wantErr: shared.ErrMediaDataRequired,
		},
		{
			name:    "file_data_without_a_uri_is_refused",
			part:    &genai.Part{FileData: &genai.FileData{MIMEType: "image/png"}},
			wantErr: shared.ErrMediaURIRequired,
		},
		{
			// Both fields on one part are both sent, inline first, because
			// that is the order genai presents them and the content list has
			// to keep it.
			name: "a_part_carrying_both_fields_sends_both_in_order",
			part: &genai.Part{
				InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{1}},
				FileData:   &genai.FileData{MIMEType: "application/pdf", FileURI: "file-p1"},
			},
			want: []string{"in/user:img/auto:image_url=data:image/png;base64,AQ==|file:file_id=file-p1"},
		},
		{
			// System and developer messages take input_text only. The
			// Completions path already refuses media in those roles; sending
			// input_image here would be a 400 from the API instead.
			name:        "image_in_a_system_message_is_refused",
			role:        "system",
			part:        &genai.Part{InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{1}}},
			wantErrText: "media in a system message is not supported: image/png",
		},
		{
			name:        "image_in_a_developer_message_is_refused",
			role:        "developer",
			part:        &genai.Part{InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{1}}},
			wantErrText: "media in a developer message is not supported: image/png",
		},
		{
			name:        "file_in_a_developer_message_is_refused",
			role:        "developer",
			part:        &genai.Part{FileData: &genai.FileData{MIMEType: "application/pdf", FileURI: secretURL}},
			wantErrText: "media in a developer message is not supported: application/pdf",
		},
		{
			// The role is checked before the media type, as in Completions,
			// so audio gets the role error and not ErrUnsupportedMIMEType.
			name:        "audio_in_a_system_message_gets_the_role_error",
			role:        "system",
			part:        &genai.Part{InlineData: &genai.Blob{MIMEType: "audio/mpeg", Data: []byte{1}}},
			wantNotErr:  shared.ErrUnsupportedMIMEType,
			wantErrText: "media in a system message is not supported: audio/mpeg",
		},
		{
			name: "text_in_a_system_message_is_kept",
			role: "system",
			part: &genai.Part{Text: "be terse"},
			want: []string{"in/system:be terse"},
		},
		{
			name: "text_in_a_developer_message_is_kept",
			role: "developer",
			part: &genai.Part{Text: "be terse"},
			want: []string{"in/developer:be terse"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			role := tt.role
			if role == "" {
				role = string(genai.RoleUser)
			}
			params, err := buildParams("fallback", &model.LLMRequest{
				Contents: []*genai.Content{{Role: role, Parts: []*genai.Part{tt.part}}},
			})
			if tt.wantErr != nil || tt.wantErrText != "" {
				if err == nil {
					t.Fatalf("buildParams() err = nil, want an error")
				}
				if tt.wantErr != nil && !errors.Is(err, tt.wantErr) {
					t.Fatalf("buildParams() err = %v, want %v", err, tt.wantErr)
				}
				if tt.wantNotErr != nil && errors.Is(err, tt.wantNotErr) {
					t.Errorf("buildParams() err = %v, want it not to match %v", err, tt.wantNotErr)
				}
				if tt.wantErrText != "" && !strings.Contains(err.Error(), tt.wantErrText) {
					t.Errorf("buildParams() err = %q, want it to mention %q", err, tt.wantErrText)
				}
				if strings.Contains(err.Error(), "SECRET") {
					t.Errorf("buildParams() err = %q leaks the file uri", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("buildParams() err = %v", err)
			}
			if got := describeInput(params.Input.OfInputItemList); !reflect.DeepEqual(got, tt.want) {
				t.Errorf("input items = %q, want %q", got, tt.want)
			}
		})
	}
}

// TestBuildParams_MediaKeepsItsPlaceAroundACall pins the order a flush has to
// preserve: an image buffered in a turn leaves ahead of the call that follows
// it, rather than after it or not at all.
func TestBuildParams_MediaKeepsItsPlaceAroundACall(t *testing.T) {
	params, err := buildParams("fallback", &model.LLMRequest{Contents: []*genai.Content{
		userContent(
			&genai.Part{Text: "look at this"},
			&genai.Part{InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{1}}},
		),
		modelContent(&genai.Part{FunctionCall: &genai.FunctionCall{Name: "lookup", ID: "c1"}}),
	}})
	if err != nil {
		t.Fatalf("buildParams() err = %v", err)
	}
	want := []string{"in/user:look at this|img/auto:image_url=data:image/png;base64,AQ==", "call:lookup/c1"}
	if got := describeInput(params.Input.OfInputItemList); !reflect.DeepEqual(got, want) {
		t.Errorf("input items = %q, want %q", got, want)
	}
}

// TestBuildParams_MediaInOnePartKeepsItsPlace pins the order for a single part
// that carries text, media and a call or a response together: the text, then
// the media, in one message, then the call or its result. The cases before
// this one put the media and the call in different contents, so the flush at
// the end of a content would order them whatever the media loop did.
func TestBuildParams_MediaInOnePartKeepsItsPlace(t *testing.T) {
	image := &genai.Blob{MIMEType: "image/png", Data: []byte{1}}
	tests := []struct {
		name  string
		prior []*genai.Content
		part  *genai.Part
		want  []string
	}{
		{
			name: "call",
			part: &genai.Part{
				Text:         "look at this",
				InlineData:   image,
				FunctionCall: &genai.FunctionCall{Name: "lookup", ID: "c1"},
			},
			want: []string{"in/user:look at this|img/auto:image_url=data:image/png;base64,AQ==", "call:lookup/c1"},
		},
		{
			name:  "response",
			prior: []*genai.Content{modelContent(&genai.Part{FunctionCall: &genai.FunctionCall{Name: "lookup", ID: "c1"}})},
			part: &genai.Part{
				Text:             "look at this",
				InlineData:       image,
				FunctionResponse: &genai.FunctionResponse{Name: "lookup", ID: "c1", Response: map[string]any{"ok": true}},
			},
			want: []string{"call:lookup/c1", "in/user:look at this|img/auto:image_url=data:image/png;base64,AQ==", "output:c1"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			params, err := buildParams("fallback", &model.LLMRequest{Contents: append(tt.prior, userContent(tt.part))})
			if err != nil {
				t.Fatalf("buildParams() err = %v", err)
			}
			if got := describeInput(params.Input.OfInputItemList); !reflect.DeepEqual(got, tt.want) {
				t.Errorf("input items = %q, want %q", got, tt.want)
			}
		})
	}
}

// TestBuildParams_ImageDetailReachesTheWire reads the detail off the marshaled
// request rather than off the param.
//
// Detail is tagged api:"required" and omitzero together, so a value left
// unset disappears during marshaling and the server, not the compiler, decides
// what was meant. This test checks the bytes that would be sent.
func TestBuildParams_ImageDetailReachesTheWire(t *testing.T) {
	params, err := buildParams("fallback", &model.LLMRequest{Contents: []*genai.Content{
		userContent(&genai.Part{InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{1}}}),
	}})
	if err != nil {
		t.Fatalf("buildParams() err = %v", err)
	}
	body, err := json.Marshal(params)
	if err != nil {
		t.Fatalf("json.Marshal() err = %v", err)
	}
	if want := `"detail":"auto"`; !strings.Contains(string(body), want) {
		t.Errorf("marshaled request is missing %s", want)
	}
	if want := `"type":"input_image"`; !strings.Contains(string(body), want) {
		t.Errorf("marshaled request is missing %s", want)
	}
}

// TestBuildParams_NoContentsSentinelIdentity pins which requests get the
// bare shared.ErrNoContents and which get it wrapped, because a caller comparing with
// == rather than errors.Is sees only the bare one. Only a drop that suppressed
// text the model would otherwise have seen earns the wrap.
func TestBuildParams_NoContentsSentinelIdentity(t *testing.T) {
	tests := []struct {
		name     string
		contents []*genai.Content
		wantBare bool
	}{
		{"nil_contents", nil, true},
		{"empty_contents", []*genai.Content{}, true},
		{"content_with_no_parts", []*genai.Content{{Role: string(genai.RoleUser)}}, true},
		{"content_with_only_nil_parts", []*genai.Content{
			{Role: string(genai.RoleUser), Parts: []*genai.Part{nil}},
		}, true},
		{
			// Nothing was dropped as reasoning here: the text was accepted and
			// then skipped as blank, exactly as it is without this change.
			"only_blank_text",
			[]*genai.Content{{Role: string(genai.RoleModel), Parts: []*genai.Part{{Text: "   "}}}},
			true,
		},
		{
			// The two together, which is where the rule earns its keep: the
			// part is reasoning, so it is dropped, but its text was blank and
			// would have been skipped anyway, so the drop is not what emptied
			// the request and the bare sentinel stands.
			"only_blank_reasoning",
			[]*genai.Content{{Role: string(genai.RoleModel), Parts: []*genai.Part{{Text: "   ", Thought: true}}}},
			true,
		},
		{
			// A thought with nothing to suppress: it leaves the request, but
			// no text of it would ever have reached the model.
			"only_bare_thought",
			[]*genai.Content{{Role: string(genai.RoleModel), Parts: []*genai.Part{{Thought: true}}}},
			true,
		},
		{
			"only_signature",
			[]*genai.Content{{Role: string(genai.RoleModel), Parts: []*genai.Part{{ThoughtSignature: []byte("sig")}}}},
			true,
		},
		{
			"only_reasoning",
			[]*genai.Content{{Role: string(genai.RoleModel), Parts: []*genai.Part{{Text: "scratch", Thought: true}}}},
			false,
		},
		{
			// The drop still earns the wrap when it suppressed real text, even
			// though a blank sibling is what the request was left with.
			"reasoning_and_blank_answer",
			[]*genai.Content{{Role: string(genai.RoleModel), Parts: []*genai.Part{
				{Text: "scratch", Thought: true}, {Text: "   "},
			}}},
			false,
		},
		{
			// The flag accumulates rather than tracking the last part, so a
			// blank thought after a real one cannot talk it back down.
			"real_reasoning_then_blank_reasoning",
			[]*genai.Content{{Role: string(genai.RoleModel), Parts: []*genai.Part{
				{Text: "scratch", Thought: true}, {Text: "   ", Thought: true},
			}}},
			false,
		},
		{
			// The real turn comes first, so a flag reset per content block
			// would show up here where the reverse order would hide it.
			"real_reasoning_turn_then_blank_one",
			[]*genai.Content{
				{Role: string(genai.RoleModel), Parts: []*genai.Part{{Text: "scratch", Thought: true}}},
				{Role: string(genai.RoleModel), Parts: []*genai.Part{{Text: "   ", Thought: true}}},
			},
			false,
		},
		{
			// The user path builds an input message rather than an output one,
			// and skips blank text through a different function.
			"only_blank_text_user_turn",
			[]*genai.Content{{Role: string(genai.RoleUser), Parts: []*genai.Part{{Text: "   "}}}},
			true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := buildParams("fallback", &model.LLMRequest{Contents: tt.contents})
			if !errors.Is(err, shared.ErrNoContents) {
				t.Fatalf("buildParams() err = %v, want it to wrap %v", err, shared.ErrNoContents)
			}
			//nolint:errorlint // the point of the test is the identity, not the chain.
			if gotBare := err == shared.ErrNoContents; gotBare != tt.wantBare {
				t.Errorf("err == shared.ErrNoContents is %v, want %v (err = %q)", gotBare, tt.wantBare, err)
			}
		})
	}
}

func TestReplayedReasoning(t *testing.T) {
	tests := []struct {
		name string
		part *genai.Part
		want bool
	}{
		{"nil_part", nil, false},
		// Nothing marks these as reasoning, so there is no reason to drop
		// them: convertContents reports them instead.
		{"empty_part", &genai.Part{}, false},
		{"metadata_only", &genai.Part{PartMetadata: map[string]any{"src": "a"}}, false},
		{"thought_text", &genai.Part{Text: "scratch", Thought: true}, true},
		{"thought_signature_only", &genai.Part{Thought: true, ThoughtSignature: []byte("sig")}, true},
		{"bare_thought", &genai.Part{Thought: true}, true},
		{"signature_without_thought_marker", &genai.Part{ThoughtSignature: []byte("sig")}, true},
		{"plain_text", &genai.Part{Text: "answer"}, false},
		{"signature_on_answer", &genai.Part{Text: "answer", ThoughtSignature: []byte("sig")}, false},
		// Marking content as a thought must not make it vanish.
		{
			"thought_marked_inline_data",
			&genai.Part{Thought: true, InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{1}}},
			false,
		},
		{
			"thought_marked_file_data",
			&genai.Part{Thought: true, FileData: &genai.FileData{FileURI: "gs://b/o"}},
			false,
		},
		{
			"thought_marked_executable_code",
			&genai.Part{Thought: true, ExecutableCode: &genai.ExecutableCode{Code: "print(1)"}},
			false,
		},
		{
			"thought_marked_code_result",
			&genai.Part{Thought: true, CodeExecutionResult: &genai.CodeExecutionResult{Output: "1"}},
			false,
		},
		{
			"thought_marked_call",
			&genai.Part{Thought: true, FunctionCall: &genai.FunctionCall{Name: "f"}},
			false,
		},
		{
			"thought_marked_response",
			&genai.Part{Thought: true, FunctionResponse: &genai.FunctionResponse{Name: "f"}},
			false,
		},
		// Server-side tool traffic and transcription are payload too, even
		// though nothing in the repo populates them today.
		{
			"thought_marked_tool_call",
			&genai.Part{Thought: true, ToolCall: &genai.ToolCall{ID: "t1"}},
			false,
		},
		{
			"thought_marked_tool_response",
			&genai.Part{Thought: true, ToolResponse: &genai.ToolResponse{ID: "t1"}},
			false,
		},
		{
			"thought_marked_audio_transcription",
			&genai.Part{Thought: true, AudioTranscription: &genai.Transcription{Text: "hello"}},
			false,
		},
		// These three only qualify media carried in another field, so on a
		// thought they hold nothing back.
		{
			"thought_with_video_metadata",
			&genai.Part{Thought: true, Text: "scratch", VideoMetadata: &genai.VideoMetadata{FPS: new(2.0)}},
			true,
		},
		{
			"thought_with_media_resolution",
			&genai.Part{Thought: true, Text: "scratch", MediaResolution: &genai.PartMediaResolution{
				Level: genai.PartMediaResolutionLevelMediaResolutionLow,
			}},
			true,
		},
		{
			"thought_with_part_metadata",
			&genai.Part{Thought: true, Text: "scratch", PartMetadata: map[string]any{"src": "a"}},
			true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := shared.ReplayedReasoning(tt.part); got != tt.want {
				t.Errorf("ReplayedReasoning() = %v, want %v", got, tt.want)
			}
		})
	}
}

// accountedForFields is the specification shared.UnsupportedPayload
// implements for THIS endpoint: the genai.Part fields its request converter
// knows what to do with, and why.
//
// Each endpoint opts into shared.PartFieldMedia when it emits media. Both
// Responses and Chat Completions now do; the shared package separately tests
// the default rejection when a converter does not opt in. Both endpoints also
// pass shared.PartFieldCodeExecution, so executable code and its result are
// accounted for here.
//
// The list is deliberately restated here instead of derived from the
// production code, so a field genai adds later is absent from it by
// construction and the walk below demands it be reported instead of silently
// accepted — the failure a denylist would not produce.
var accountedForFields = map[string]string{
	"Text":                "sent, or dropped when it is reasoning",
	"Thought":             "the marker deciding which",
	"ThoughtSignature":    "no request field on either endpoint carries one",
	"FunctionCall":        "sent as a call",
	"FunctionResponse":    "sent as the call's result",
	"VideoMetadata":       "qualifies media carried in another field",
	"MediaResolution":     "qualifies media carried in another field",
	"PartMetadata":        "caller bookkeeping, never content",
	"InlineData":          "sent as an input_image or input_file carrying the bytes",
	"FileData":            "sent as an input_image or input_file naming an upload or a location",
	"ExecutableCode":      "sent as a fenced python block",
	"CodeExecutionResult": "sent as a fenced code_output block",
}

func TestUnsupportedPayload_WalksEveryPartField(t *testing.T) {
	partType := reflect.TypeFor[genai.Part]()
	for i := range partType.NumField() {
		field := partType.Field(i)
		t.Run(field.Name, func(t *testing.T) {
			if !field.IsExported() {
				t.Fatalf("genai.Part gained unexported field %s, which this walk cannot set; "+
					"check by hand whether UnsupportedPayload should report it", field.Name)
			}
			part := &genai.Part{}
			reflect.ValueOf(part).Elem().Field(i).Set(nonZero(t, field.Type))

			got := shared.UnsupportedPayload(part, shared.PartFieldMedia, shared.PartFieldCodeExecution)
			if why, accounted := accountedForFields[field.Name]; accounted {
				if got != "" {
					t.Errorf("UnsupportedPayload() = %q for a part carrying only %s, want %q: %s",
						got, field.Name, "", why)
				}
				return
			}
			if got != field.Name {
				t.Fatalf("UnsupportedPayload() = %q for a part carrying only %s, want %q: "+
					"a field the package cannot send must be reported, not dropped",
					got, field.Name, field.Name)
			}
			// The predicate agreeing is not enough: the caller has to see the
			// error, and it has to see it for the shape this change is about —
			// the field riding on something sendable, which is what used to
			// carry it out of the request unnoticed.
			want := "unsupported content part: " + field.Name
			for _, ride := range ridingShapes(part) {
				req := &model.LLMRequest{Contents: []*genai.Content{
					{Role: string(genai.RoleModel), Parts: []*genai.Part{ride.part}},
				}}
				_, err := buildParams("fallback", req)
				// HasSuffix rather than Contains: one field name can prefix
				// another, and reporting the shorter one must not pass.
				if err == nil || !strings.HasSuffix(err.Error(), want) {
					t.Errorf("buildParams() err = %v for %s carried %s, want it to end with %q",
						err, field.Name, ride.name, want)
				}
			}
		})
	}
}

// ridingShapes returns part as it arrives alone and alongside each thing that
// would otherwise be emitted for it, so a field cannot be reported on its own
// and slip through on a part that also had something to send.
func ridingShapes(part *genai.Part) []struct {
	name string
	part *genai.Part
} {
	withText := *part
	withText.Text = "here you go"

	withThought := *part
	withThought.Text = "scratchpad"
	withThought.Thought = true

	withCall := *part
	withCall.FunctionCall = &genai.FunctionCall{Name: "lookup", ID: "c1"}

	return []struct {
		name string
		part *genai.Part
	}{
		{"alone", part},
		{"on text", &withText},
		{"on reasoning text", &withThought},
		{"on a function call", &withCall},
	}
}

// TestReplayedReasoning_EveryUnaccountedFieldDisqualifies is the same walk seen
// from the drop: reasoning is droppable only when the part holds nothing else,
// so a field the package cannot send has to keep the part out of the drop and
// on to the rejection.
func TestReplayedReasoning_EveryUnaccountedFieldDisqualifies(t *testing.T) {
	partType := reflect.TypeFor[genai.Part]()
	for i := range partType.NumField() {
		field := partType.Field(i)
		if _, accounted := accountedForFields[field.Name]; accounted || !field.IsExported() {
			continue
		}
		t.Run(field.Name, func(t *testing.T) {
			part := &genai.Part{Thought: true, Text: "scratch"}
			reflect.ValueOf(part).Elem().Field(i).Set(nonZero(t, field.Type))
			if shared.ReplayedReasoning(part) {
				t.Errorf("ReplayedReasoning() = true for a thought carrying %s; "+
					"it would be dropped instead of rejected as unsupported", field.Name)
			}
		})
	}
}

// nonZero builds a non-zero value of typ, for the field walk above.
func nonZero(t *testing.T, typ reflect.Type) reflect.Value {
	t.Helper()
	switch typ.Kind() {
	case reflect.Pointer:
		return reflect.New(typ.Elem())
	case reflect.Map:
		return reflect.MakeMap(typ)
	case reflect.Slice:
		return reflect.MakeSlice(typ, 1, 1)
	case reflect.String:
		return reflect.ValueOf("x").Convert(typ)
	case reflect.Bool:
		return reflect.ValueOf(true).Convert(typ)
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return reflect.ValueOf(int64(1)).Convert(typ)
	case reflect.Float32, reflect.Float64:
		return reflect.ValueOf(1.0).Convert(typ)
	default:
		t.Fatalf("genai.Part gained a %s field; teach nonZero how to fill it", typ.Kind())
		return reflect.Value{}
	}
}

func TestCallTrackerNewFunctionResponse_UnknownCallID(t *testing.T) {
	tracker := shared.CallTracker{Pending: []string{"call-1"}}
	fr := &genai.FunctionResponse{
		Name:     "lookup",
		ID:       "call-missing",
		Response: map[string]any{"ok": true},
	}
	if _, err := newFunctionResponse(&tracker, fr); err == nil || !strings.Contains(err.Error(), "unknown or already completed") {
		t.Fatalf("expected error for unknown call id, got %v", err)
	}
	if len(tracker.Pending) != 1 || tracker.Pending[0] != "call-1" {
		t.Fatalf("pending calls should remain untouched, got %+v", tracker.Pending)
	}
}

func TestApplyGenerationConfig(t *testing.T) {
	topK := float32(5)
	p := float32(0.5)
	temp := float32(0.8)
	topP := float32(0.9)
	logprobs := int32(2)

	tests := []struct {
		name       string
		cfg        *genai.GenerateContentConfig
		wantErr    error
		wantParams *oairesponses.ResponseNewParams
	}{
		{
			name: "nil config",
			cfg:  nil,
		},
		{
			name:    "TopK not supported",
			cfg:     &genai.GenerateContentConfig{TopK: &topK},
			wantErr: shared.ErrTopKNotSupported,
		},
		{
			name:    "StopSequences not supported",
			cfg:     &genai.GenerateContentConfig{StopSequences: []string{"stop"}},
			wantErr: shared.ErrStopSequencesNotSupported,
		},
		{
			name:    "Multiple candidates not supported",
			cfg:     &genai.GenerateContentConfig{CandidateCount: 2},
			wantErr: shared.ErrMultipleCandidatesNotSupported,
		},
		{
			name:    "Penalties not supported",
			cfg:     &genai.GenerateContentConfig{FrequencyPenalty: &p},
			wantErr: shared.ErrPenaltiesNotSupported,
		},
		{
			name:    "Labels not supported",
			cfg:     &genai.GenerateContentConfig{Labels: map[string]string{"a": "b"}},
			wantErr: shared.ErrLabelsNotSupported,
		},
		{
			name:    "Safety settings not supported",
			cfg:     &genai.GenerateContentConfig{SafetySettings: []*genai.SafetySetting{{}}},
			wantErr: shared.ErrSafetySettingsNotSupported,
		},
		{
			name:    "Unsupported MIME type",
			cfg:     &genai.GenerateContentConfig{ResponseMIMEType: "image/png"},
			wantErr: shared.ErrUnsupportedMIMEType,
		},
		{
			name: "success fully configured",
			cfg: &genai.GenerateContentConfig{
				Temperature:       &temp,
				TopP:              &topP,
				MaxOutputTokens:   100,
				ResponseLogprobs:  true,
				Logprobs:          &logprobs,
				SystemInstruction: genai.NewContentFromText("sys", "system"),
				ResponseMIMEType:  "application/json",
				ResponseSchema:    &genai.Schema{Type: genai.TypeObject},
			},
			wantParams: &oairesponses.ResponseNewParams{
				Temperature:     param.NewOpt(float64(float32(temp))),
				TopP:            param.NewOpt(float64(float32(topP))),
				MaxOutputTokens: param.NewOpt(int64(100)),
				TopLogprobs:     param.NewOpt(int64(logprobs)),
				Include:         []oairesponses.ResponseIncludable{oairesponses.ResponseIncludableMessageOutputTextLogprobs},
				Instructions:    param.NewOpt("sys"),
				Text: oairesponses.ResponseTextConfigParam{
					Format: oairesponses.ResponseFormatTextConfigUnionParam{
						OfJSONSchema: &oairesponses.ResponseFormatTextJSONSchemaConfigParam{
							Name:   "adk_response",
							Strict: param.NewOpt(true),
							Type:   constant.JSONSchema("json_schema"),
							Schema: map[string]any{
								"type":                 "object",
								"properties":           map[string]any{},
								"additionalProperties": false,
								"required":             []string{},
							},
						},
					},
				},
			},
		},
		{
			name: "success application/json without schema falls back to json_object",
			cfg: &genai.GenerateContentConfig{
				ResponseMIMEType: "application/json",
			},
			wantParams: &oairesponses.ResponseNewParams{
				Text: oairesponses.ResponseTextConfigParam{
					Format: oairesponses.ResponseFormatTextConfigUnionParam{
						OfJSONObject: &oaishared.ResponseFormatJSONObjectParam{
							Type: constant.JSONObject("json_object"),
						},
					},
				},
			},
		},
		{
			name: "success logprobs only",
			cfg: &genai.GenerateContentConfig{
				ResponseLogprobs: true,
			},
			wantParams: &oairesponses.ResponseNewParams{
				TopLogprobs: param.NewOpt(int64(1)),
				Include:     []oairesponses.ResponseIncludable{oairesponses.ResponseIncludableMessageOutputTextLogprobs},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			params := &oairesponses.ResponseNewParams{}
			err := applyGenerationConfig(params, tc.cfg)
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("applyGenerationConfig() error = %v, wantErr %v", err, tc.wantErr)
			}
			if tc.wantParams != nil && !reflect.DeepEqual(params, tc.wantParams) {
				t.Errorf("applyGenerationConfig() params = %+v, want %+v", params, tc.wantParams)
			}
		})
	}
}

// Each case sets exactly one previously-dropped field and expects the request
// to fail naming it.
func TestApplyGenerationConfigRejectsUnsupportedFields(t *testing.T) {
	tests := []struct {
		field string
		cfg   *genai.GenerateContentConfig
	}{
		{"Seed", &genai.GenerateContentConfig{Seed: new(int32(7))}},
		{"RoutingConfig", &genai.GenerateContentConfig{RoutingConfig: &genai.GenerationConfigRoutingConfig{}}},
		{"ModelSelectionConfig", &genai.GenerateContentConfig{ModelSelectionConfig: &genai.ModelSelectionConfig{}}},
		{"CachedContent", &genai.GenerateContentConfig{CachedContent: "cached"}},
		{"ResponseModalities", &genai.GenerateContentConfig{ResponseModalities: []string{"AUDIO"}}},
		{"MediaResolution", &genai.GenerateContentConfig{MediaResolution: genai.MediaResolutionLow}},
		{"SpeechConfig", &genai.GenerateContentConfig{SpeechConfig: &genai.SpeechConfig{}}},
		{"AudioTimestamp", &genai.GenerateContentConfig{AudioTimestamp: true}},
		{"ImageConfig", &genai.GenerateContentConfig{ImageConfig: &genai.ImageConfig{}}},
		{"EnableEnhancedCivicAnswers", &genai.GenerateContentConfig{EnableEnhancedCivicAnswers: new(true)}},
		{"ModelArmorConfig", &genai.GenerateContentConfig{ModelArmorConfig: &genai.ModelArmorConfig{}}},
		{"AudioTranscriptionConfig", &genai.GenerateContentConfig{AudioTranscriptionConfig: &genai.AudioTranscriptionConfig{}}},
		{"ContinuationToken", &genai.GenerateContentConfig{ContinuationToken: []byte("token")}},
	}

	for _, tc := range tests {
		t.Run(tc.field, func(t *testing.T) {
			err := applyGenerationConfig(&oairesponses.ResponseNewParams{}, tc.cfg)
			if !errors.Is(err, shared.ErrUnsupportedConfigField) {
				t.Fatalf("applyGenerationConfig() error = %v, want %v", err, shared.ErrUnsupportedConfigField)
			}
			if !strings.Contains(err.Error(), tc.field) {
				t.Errorf("applyGenerationConfig() error = %q, want it to name %q", err, tc.field)
			}
		})
	}
}

// systemInstructionAcceptedFields are the genai.Part fields a system-instruction
// part may carry beside its text. Like accountedForFields, the list is restated
// rather than derived from the code, so a field genai adds later is absent from
// it and the walk below demands it be refused.
var systemInstructionAcceptedFields = map[string]string{
	"Thought":          "a marker no wire field carries; the text is sent, as adk-python does",
	"ThoughtSignature": "no request field on either endpoint carries one",
	"PartMetadata":     "caller bookkeeping, never content",
	"VideoMetadata":    "qualifies media, and the part carries none",
	"MediaResolution":  "qualifies media, and the part carries none",
}

// Every genai.Part field riding on a system-instruction text part is either
// accepted above or refused by name, because instructions carries text only.
func TestBuildParams_SystemInstructionWalksEveryPartField(t *testing.T) {
	partType := reflect.TypeFor[genai.Part]()
	for i := range partType.NumField() {
		field := partType.Field(i)
		if field.Name == "Text" {
			continue
		}
		t.Run(field.Name, func(t *testing.T) {
			if !field.IsExported() {
				t.Fatalf("genai.Part gained unexported field %s, which this walk cannot set; "+
					"check by hand whether a system instruction should refuse it", field.Name)
			}
			part := &genai.Part{Text: "describe it"}
			reflect.ValueOf(part).Elem().Field(i).Set(nonZero(t, field.Type))
			params, err := buildParams("fallback", &model.LLMRequest{
				Contents: []*genai.Content{userContent(&genai.Part{Text: "hi"})},
				Config: &genai.GenerateContentConfig{
					SystemInstruction: &genai.Content{Parts: []*genai.Part{part}},
				},
			})
			if why, accepted := systemInstructionAcceptedFields[field.Name]; accepted {
				if err != nil {
					t.Fatalf("buildParams() err = %v for a text part carrying %s, want nil: %s", err, field.Name, why)
				}
				if got, want := params.Instructions, param.NewOpt("describe it"); got != want {
					t.Errorf("Instructions = %q for a text part carrying %s, want %q: %s", got.Value, field.Name, want.Value, why)
				}
				return
			}
			// HasSuffix rather than Contains: one field name can prefix another.
			want := "unsupported system instruction part: " + field.Name
			if err == nil || !strings.HasSuffix(err.Error(), want) {
				t.Errorf("buildParams() err = %v for a text part carrying %s, want it to end with %q", err, field.Name, want)
			}
		})
	}
}

// A set field outside the supported lists is refused by name, whatever genai
// adds. Dropping a name from a list stands in for a field genai adds later. It
// swaps package variables, so it must not run in parallel with other tests.
func TestApplyGenerationConfigRefusesFieldsOutsideTheSupportedLists(t *testing.T) {
	savedTop, savedHTTP, savedThinking := supportedConfigFields, shared.SupportedHTTPOptionFields, shared.SupportedThinkingConfigFields
	t.Cleanup(func() {
		supportedConfigFields, shared.SupportedHTTPOptionFields, shared.SupportedThinkingConfigFields = savedTop, savedHTTP, savedThinking
	})
	supportedConfigFields = slices.DeleteFunc(slices.Clone(savedTop), func(name string) bool { return name == "Temperature" })
	shared.SupportedHTTPOptionFields = nil
	shared.SupportedThinkingConfigFields = []string{"IncludeThoughts", "ThinkingBudget"}

	tests := []struct {
		field string
		cfg   *genai.GenerateContentConfig
	}{
		{"Temperature", &genai.GenerateContentConfig{Temperature: new(float32(0.5))}},
		{"HTTPOptions.Timeout", &genai.GenerateContentConfig{HTTPOptions: &genai.HTTPOptions{Timeout: new(time.Second)}}},
		{"ThinkingConfig.ThinkingLevel", &genai.GenerateContentConfig{
			ThinkingConfig: &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelLow},
		}},
	}
	for _, tc := range tests {
		t.Run(tc.field, func(t *testing.T) {
			err := applyGenerationConfig(&oairesponses.ResponseNewParams{}, tc.cfg)
			if want := shared.ErrUnsupportedConfigField.Error() + ": " + tc.field; !errors.Is(err, shared.ErrUnsupportedConfigField) || err.Error() != want {
				t.Errorf("applyGenerationConfig() error = %v, want %q", err, want)
			}
		})
	}
}

// AutomaticContinuation has no effect on these APIs, which never pause a
// generation with CONTINUATION, so a config shared with a Gemini model that
// sets it must be accepted.
func TestApplyGenerationConfigAcceptsAutomaticContinuation(t *testing.T) {
	for _, on := range []bool{false, true} {
		t.Run(fmt.Sprint(on), func(t *testing.T) {
			if err := applyGenerationConfig(&oairesponses.ResponseNewParams{}, &genai.GenerateContentConfig{AutomaticContinuation: new(on)}); err != nil {
				t.Errorf("applyGenerationConfig() error = %v, want nil", err)
			}
		})
	}
}

// ThinkingConfig is honored rather than rejected, mapping onto effort-based
// reasoning. Summary rides on IncludeThoughts alone: it requires a verified
// OpenAI organization, so sending it unasked would fail every reasoning call an
// unverified org makes.
func TestApplyGenerationConfigThinkingConfig(t *testing.T) {
	tests := []struct {
		name     string
		thinking *genai.ThinkingConfig
		want     oaishared.ReasoningParam
	}{
		{"minimal level", &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelMinimal}, oaishared.ReasoningParam{Effort: oaishared.ReasoningEffortMinimal}},
		{"low level", &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelLow}, oaishared.ReasoningParam{Effort: oaishared.ReasoningEffortLow}},
		{"medium level", &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelMedium}, oaishared.ReasoningParam{Effort: oaishared.ReasoningEffortMedium}},
		{"high level", &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelHigh}, oaishared.ReasoningParam{Effort: oaishared.ReasoningEffortHigh}},
		// Explicitly unspecified is distinct from unset, and resolves to medium.
		{"unspecified level", &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelUnspecified}, oaishared.ReasoningParam{Effort: oaishared.ReasoningEffortMedium}},
		// Responses has no token budget, so only zero/non-zero survives. Zero is
		// none rather than minimal: minimal is the least thinking, not none of it.
		{"zero budget", &genai.ThinkingConfig{ThinkingBudget: new(int32(0))}, oaishared.ReasoningParam{Effort: oaishared.ReasoningEffortNone}},
		{"positive budget", &genai.ThinkingConfig{ThinkingBudget: new(int32(2048))}, oaishared.ReasoningParam{Effort: oaishared.ReasoningEffortMedium}},
		// -1 is genai's "you decide", and the way to say that to Responses is to
		// send no effort at all rather than to pick one on the caller's behalf.
		{"dynamic budget", &genai.ThinkingConfig{ThinkingBudget: new(int32(shared.DynamicThinkingBudget))}, oaishared.ReasoningParam{}},
		{"dynamic budget with thoughts", &genai.ThinkingConfig{
			ThinkingBudget:  new(int32(shared.DynamicThinkingBudget)),
			IncludeThoughts: true,
		}, oaishared.ReasoningParam{Summary: oaishared.ReasoningSummaryAuto}},
		// A level wins over a budget, so an explicit MINIMAL still means minimal
		// even alongside the zero budget that would otherwise mean none.
		{"level wins over budget", &genai.ThinkingConfig{
			ThinkingLevel:  genai.ThinkingLevelMinimal,
			ThinkingBudget: new(int32(0)),
		}, oaishared.ReasoningParam{Effort: oaishared.ReasoningEffortMinimal}},
		// IncludeThoughts is what asks for summaries, and only it.
		{"thoughts with level", &genai.ThinkingConfig{
			ThinkingLevel:   genai.ThinkingLevelHigh,
			IncludeThoughts: true,
		}, oaishared.ReasoningParam{Effort: oaishared.ReasoningEffortHigh, Summary: oaishared.ReasoningSummaryAuto}},
		{"thoughts with budget", &genai.ThinkingConfig{
			ThinkingBudget:  new(int32(2048)),
			IncludeThoughts: true,
		}, oaishared.ReasoningParam{Effort: oaishared.ReasoningEffortMedium, Summary: oaishared.ReasoningSummaryAuto}},
		// Thoughts alone leave the effort to the model rather than inventing one.
		{"thoughts alone", &genai.ThinkingConfig{IncludeThoughts: true}, oaishared.ReasoningParam{Summary: oaishared.ReasoningSummaryAuto}},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			params := &oairesponses.ResponseNewParams{}
			if err := applyGenerationConfig(params, &genai.GenerateContentConfig{ThinkingConfig: tc.thinking}); err != nil {
				t.Fatalf("applyGenerationConfig() error = %v, want nil", err)
			}
			if !reflect.DeepEqual(params.Reasoning, tc.want) {
				t.Errorf("params.Reasoning = %+v, want %+v", params.Reasoning, tc.want)
			}
		})
	}
}

// A summary costs a verified organization, so no caller gets one without
// asking. This is the regression guard for the unconditional summary that made
// every translated ThinkingConfig a 400.
func TestApplyGenerationConfigOmitsReasoningSummaryUnlessAsked(t *testing.T) {
	tests := []struct {
		name     string
		thinking *genai.ThinkingConfig
	}{
		{"high level", &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelHigh}},
		{"zero budget", &genai.ThinkingConfig{ThinkingBudget: new(int32(0))}},
		{"positive budget", &genai.ThinkingConfig{ThinkingBudget: new(int32(4096))}},
		{"dynamic budget", &genai.ThinkingConfig{ThinkingBudget: new(int32(shared.DynamicThinkingBudget))}},
		{"level with thoughts off", &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelLow, IncludeThoughts: false}},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			params := &oairesponses.ResponseNewParams{}
			if err := applyGenerationConfig(params, &genai.GenerateContentConfig{ThinkingConfig: tc.thinking}); err != nil {
				t.Fatalf("applyGenerationConfig() error = %v, want nil", err)
			}
			if params.Reasoning.Summary != "" {
				t.Errorf("applyGenerationConfig() set Summary = %q, want it unset", params.Reasoning.Summary)
			}
		})
	}
}

// A budget below the dynamic sentinel means nothing in genai and cannot be
// translated, so it is named rather than rounded into some effort.
func TestApplyGenerationConfigRejectsNegativeThinkingBudget(t *testing.T) {
	tests := []struct {
		name     string
		thinking *genai.ThinkingConfig
	}{
		{"budget alone", &genai.ThinkingConfig{ThinkingBudget: new(int32(-2))}},
		// A level wins over a budget, and must not carry a nonsense one past
		// unmentioned on its way through.
		{"budget behind a winning level", &genai.ThinkingConfig{
			ThinkingLevel:  genai.ThinkingLevelLow,
			ThinkingBudget: new(int32(-2)),
		}},
		{"budget behind thoughts", &genai.ThinkingConfig{
			ThinkingBudget:  new(int32(-100)),
			IncludeThoughts: true,
		}},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := applyGenerationConfig(&oairesponses.ResponseNewParams{}, &genai.GenerateContentConfig{
				ThinkingConfig: tc.thinking,
			})
			if !errors.Is(err, shared.ErrUnsupportedConfigField) {
				t.Fatalf("applyGenerationConfig() error = %v, want %v", err, shared.ErrUnsupportedConfigField)
			}
			if !strings.Contains(err.Error(), "ThinkingBudget") {
				t.Errorf("applyGenerationConfig() error = %q, want it to name ThinkingBudget", err)
			}
		})
	}
}

// THINKING_LEVEL_UNSPECIFIED is the caller declining to name a level, so it
// stands in for medium only when no budget says something more specific. Alone
// it still means "think", which is why it is not simply treated as unset.
func TestApplyGenerationConfigUnspecifiedLevelYieldsToABudget(t *testing.T) {
	tests := []struct {
		name     string
		thinking *genai.ThinkingConfig
		want     oaishared.ReasoningParam
	}{
		{"unspecified alone", &genai.ThinkingConfig{
			ThinkingLevel: genai.ThinkingLevelUnspecified,
		}, oaishared.ReasoningParam{Effort: oaishared.ReasoningEffortMedium}},
		{"unspecified yields to zero budget", &genai.ThinkingConfig{
			ThinkingLevel:  genai.ThinkingLevelUnspecified,
			ThinkingBudget: new(int32(0)),
		}, oaishared.ReasoningParam{Effort: oaishared.ReasoningEffortNone}},
		{"unspecified yields to dynamic budget", &genai.ThinkingConfig{
			ThinkingLevel:  genai.ThinkingLevelUnspecified,
			ThinkingBudget: new(int32(shared.DynamicThinkingBudget)),
		}, oaishared.ReasoningParam{}},
		// A named level is a choice, so it keeps winning.
		{"named level still wins over zero budget", &genai.ThinkingConfig{
			ThinkingLevel:  genai.ThinkingLevelHigh,
			ThinkingBudget: new(int32(0)),
		}, oaishared.ReasoningParam{Effort: oaishared.ReasoningEffortHigh}},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			params := &oairesponses.ResponseNewParams{}
			if err := applyGenerationConfig(params, &genai.GenerateContentConfig{ThinkingConfig: tc.thinking}); err != nil {
				t.Fatalf("applyGenerationConfig() error = %v, want nil", err)
			}
			if !reflect.DeepEqual(params.Reasoning, tc.want) {
				t.Errorf("params.Reasoning = %+v, want %+v", params.Reasoning, tc.want)
			}
		})
	}
}

// A thinking level genai grows later must be named in an error, not lowercased
// into an effort string the API rejects with a message pointing nowhere useful.
func TestApplyGenerationConfigRejectsUnknownThinkingLevel(t *testing.T) {
	err := applyGenerationConfig(&oairesponses.ResponseNewParams{}, &genai.GenerateContentConfig{
		ThinkingConfig: &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevel("EXHAUSTIVE")},
	})
	if !errors.Is(err, shared.ErrUnsupportedConfigField) {
		t.Fatalf("applyGenerationConfig() error = %v, want %v", err, shared.ErrUnsupportedConfigField)
	}
	if !strings.Contains(err.Error(), "EXHAUSTIVE") {
		t.Errorf("applyGenerationConfig() error = %q, want it to name the level", err)
	}
}

// Every level genai declares today maps to an effort, so a caller setting a
// valid one gets reasoning rather than an error.
//
// Go cannot enumerate a string enum's constants, so a level genai adds later is
// caught at runtime by name instead, and the length check below only catches an
// entry added to the map that this list forgot.
func TestReasoningEffortsCoverEveryThinkingLevel(t *testing.T) {
	levels := []genai.ThinkingLevel{
		genai.ThinkingLevelUnspecified,
		genai.ThinkingLevelMinimal,
		genai.ThinkingLevelLow,
		genai.ThinkingLevelMedium,
		genai.ThinkingLevelHigh,
	}
	for _, level := range levels {
		if _, ok := shared.ReasoningEfforts[level]; !ok {
			t.Errorf("shared.ReasoningEfforts is missing genai.ThinkingLevel %q", level)
		}
	}
	if len(shared.ReasoningEfforts) != len(levels) {
		t.Errorf("shared.ReasoningEfforts has %d entries, want %d: it gained one this test does not list", len(shared.ReasoningEfforts), len(levels))
	}

	// And the mapping is reachable end to end, not just present in the map: a
	// map entry nothing reads would pass the loop above and still drop the level.
	for _, level := range levels {
		params := &oairesponses.ResponseNewParams{}
		cfg := &genai.GenerateContentConfig{ThinkingConfig: &genai.ThinkingConfig{ThinkingLevel: level}}
		if err := applyGenerationConfig(params, cfg); err != nil {
			t.Errorf("applyGenerationConfig(ThinkingLevel %q) error = %v, want nil", level, err)
			continue
		}
		if params.Reasoning.Effort != shared.ReasoningEfforts[level] {
			t.Errorf("ThinkingLevel %q produced effort %q, want %q", level, params.Reasoning.Effort, shared.ReasoningEfforts[level])
		}
	}
}

// A ThinkingConfig with nothing set asks for nothing, so nothing is sent and
// nothing is dropped. IncludeThoughts false in particular is a request this
// package satisfies — by not including thoughts — rather than one it cannot
// honor, so erroring would fail a caller who got precisely what they asked for.
func TestApplyGenerationConfigAcceptsEmptyThinkingConfig(t *testing.T) {
	tests := []struct {
		name     string
		thinking *genai.ThinkingConfig
	}{
		{"zero value", &genai.ThinkingConfig{}},
		{"thoughts explicitly off", &genai.ThinkingConfig{IncludeThoughts: false}},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			params := &oairesponses.ResponseNewParams{}
			if err := applyGenerationConfig(params, &genai.GenerateContentConfig{ThinkingConfig: tc.thinking}); err != nil {
				t.Fatalf("applyGenerationConfig() error = %v, want nil", err)
			}
			if !reflect.DeepEqual(params.Reasoning, oaishared.ReasoningParam{}) {
				t.Errorf("params.Reasoning = %+v, want zero: nothing was asked for", params.Reasoning)
			}
		})
	}
}

// Reasoning stays unset when the caller asks for nothing, so non-reasoning
// models are not sent a reasoning block they would reject.
func TestApplyGenerationConfigOmitsReasoningByDefault(t *testing.T) {
	params := &oairesponses.ResponseNewParams{}
	if err := applyGenerationConfig(params, &genai.GenerateContentConfig{}); err != nil {
		t.Fatalf("applyGenerationConfig() error = %v, want nil", err)
	}
	if !reflect.DeepEqual(params.Reasoning, oaishared.ReasoningParam{}) {
		t.Errorf("params.Reasoning = %+v, want zero", params.Reasoning)
	}
}

// A field can be translated and still be handed a value that is not. These are
// the values that would otherwise slip through the presence check, since the
// field they belong to is one the package does support.
func TestApplyGenerationConfigRejectsUntranslatableValues(t *testing.T) {
	tests := []struct {
		name  string
		cfg   *genai.GenerateContentConfig
		names string
	}{
		// Logprobs only sizes the list ResponseLogprobs asks for.
		{"orphan Logprobs", &genai.GenerateContentConfig{Logprobs: new(int32(5))}, "Logprobs"},
		{"negative MaxOutputTokens", &genai.GenerateContentConfig{MaxOutputTokens: -1}, "MaxOutputTokens"},
		{"negative CandidateCount", &genai.GenerateContentConfig{CandidateCount: -1}, "CandidateCount"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := applyGenerationConfig(&oairesponses.ResponseNewParams{}, tc.cfg)
			if !errors.Is(err, shared.ErrUnsupportedConfigField) {
				t.Fatalf("applyGenerationConfig() error = %v, want %v", err, shared.ErrUnsupportedConfigField)
			}
			if !strings.Contains(err.Error(), tc.names) {
				t.Errorf("applyGenerationConfig() error = %q, want it to name %q", err, tc.names)
			}
		})
	}
}

// The values either side of the rejected ones still work, so tightening the
// check did not turn ordinary configs into errors.
func TestApplyGenerationConfigAcceptsBoundaryValues(t *testing.T) {
	tests := []struct {
		name string
		cfg  *genai.GenerateContentConfig
	}{
		{"unset MaxOutputTokens", &genai.GenerateContentConfig{}},
		{"positive MaxOutputTokens", &genai.GenerateContentConfig{MaxOutputTokens: 1}},
		{"unset CandidateCount", &genai.GenerateContentConfig{}},
		// Zero and one both mean the single candidate Responses returns.
		{"single CandidateCount", &genai.GenerateContentConfig{CandidateCount: 1}},
		// An empty list asks for no stop sequences, so there is nothing to refuse.
		{"empty StopSequences", &genai.GenerateContentConfig{StopSequences: []string{}}},
		{"Logprobs alongside ResponseLogprobs", &genai.GenerateContentConfig{
			ResponseLogprobs: true,
			Logprobs:         new(int32(5)),
		}},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if err := applyGenerationConfig(&oairesponses.ResponseNewParams{}, tc.cfg); err != nil {
				t.Errorf("applyGenerationConfig() error = %v, want nil", err)
			}
		})
	}
}

// Presence, not value: an off value still means the caller expected the knob to
// be wired up. Sniffing for no-op values would need re-deciding per new field.
func TestApplyGenerationConfigRejectsExplicitOff(t *testing.T) {
	err := applyGenerationConfig(&oairesponses.ResponseNewParams{}, &genai.GenerateContentConfig{
		EnableEnhancedCivicAnswers: new(false),
	})
	if !errors.Is(err, shared.ErrUnsupportedConfigField) {
		t.Fatalf("applyGenerationConfig() error = %v, want %v", err, shared.ErrUnsupportedConfigField)
	}
	if !strings.Contains(err.Error(), "EnableEnhancedCivicAnswers") {
		t.Errorf("applyGenerationConfig() error = %q, want it to name EnableEnhancedCivicAnswers", err)
	}
}

// Every tier genai names has a Responses equivalent, so setting one is honored
// rather than refused. OpenAI offers tiers genai cannot name; that is fine, the
// mapping only has to be total in this direction.
func TestApplyGenerationConfigServiceTier(t *testing.T) {
	tests := []struct {
		tier genai.ServiceTier
		want oairesponses.ResponseNewParamsServiceTier
	}{
		{genai.ServiceTierFlex, oairesponses.ResponseNewParamsServiceTierFlex},
		{genai.ServiceTierPriority, oairesponses.ResponseNewParamsServiceTierPriority},
		// genai's "standard" is what OpenAI calls "default".
		{genai.ServiceTierStandard, oairesponses.ResponseNewParamsServiceTierDefault},
		// genai calls this one "Default service tier, which is standard", so it
		// lands where standard does rather than on auto, which would hand the
		// caller whichever tier their project happens to have configured.
		{genai.ServiceTierUnspecified, oairesponses.ResponseNewParamsServiceTierDefault},
	}

	for _, tc := range tests {
		t.Run(string(tc.tier), func(t *testing.T) {
			params := &oairesponses.ResponseNewParams{}
			if err := applyGenerationConfig(params, &genai.GenerateContentConfig{ServiceTier: tc.tier}); err != nil {
				t.Fatalf("applyGenerationConfig() error = %v, want nil", err)
			}
			if params.ServiceTier != tc.want {
				t.Errorf("params.ServiceTier = %q, want %q", params.ServiceTier, tc.want)
			}
		})
	}

	// A tier genai adds later is named rather than passed through as a string
	// the API would refuse for reasons the caller cannot act on.
	err := applyGenerationConfig(&oairesponses.ResponseNewParams{}, &genai.GenerateContentConfig{
		ServiceTier: genai.ServiceTier("platinum"),
	})
	if !errors.Is(err, shared.ErrUnsupportedConfigField) {
		t.Fatalf("unknown tier: error = %v, want %v", err, shared.ErrUnsupportedConfigField)
	}
	if !strings.Contains(err.Error(), "platinum") {
		t.Errorf("unknown tier: error = %q, want it to name the tier", err)
	}
}

// serviceTiers must cover every tier genai declares, or a caller setting a
// valid one gets an error instead of the tier they asked for.
func TestServiceTiersCoverEveryGenaiTier(t *testing.T) {
	tiers := []genai.ServiceTier{
		genai.ServiceTierUnspecified,
		genai.ServiceTierStandard,
		genai.ServiceTierFlex,
		genai.ServiceTierPriority,
	}
	for _, tier := range tiers {
		if _, ok := serviceTiers[tier]; !ok {
			t.Errorf("serviceTiers is missing genai.ServiceTier %q", tier)
		}
	}
	if len(serviceTiers) != len(tiers) {
		t.Errorf("serviceTiers has %d entries, want %d: it gained one this test does not list", len(serviceTiers), len(tiers))
	}
}

// A positive Timeout is the one part of HTTPOptions that crosses to Responses:
// a duration means the same thing to any HTTP client and can carry nothing
// sensitive. Headers cannot, which the tests below cover.
func TestRequestTimeoutHonorsAPositiveTimeout(t *testing.T) {
	timeout := 45 * time.Second
	cfg := &genai.GenerateContentConfig{HTTPOptions: &genai.HTTPOptions{Timeout: &timeout}}
	if err := applyGenerationConfig(&oairesponses.ResponseNewParams{}, cfg); err != nil {
		t.Fatalf("applyGenerationConfig() error = %v, want nil: a timeout is honored", err)
	}
	if got := shared.RequestTimeout(cfg); got != timeout {
		t.Errorf("shared.RequestTimeout() = %v, want %v", got, timeout)
	}
}

// openai-go reads a zero timeout as "no deadline", so forwarding a non-positive
// one would lift the caller's bound instead of applying it.
func TestApplyGenerationConfigRejectsNonPositiveTimeout(t *testing.T) {
	for _, timeout := range []time.Duration{0, -time.Second} {
		err := applyGenerationConfig(&oairesponses.ResponseNewParams{}, &genai.GenerateContentConfig{
			HTTPOptions: &genai.HTTPOptions{Timeout: &timeout},
		})
		if !errors.Is(err, shared.ErrUnsupportedConfigField) {
			t.Fatalf("timeout %v: error = %v, want %v", timeout, err, shared.ErrUnsupportedConfigField)
		}
		if !strings.Contains(err.Error(), "Timeout") {
			t.Errorf("timeout %v: error = %q, want it to name Timeout", timeout, err)
		}
	}
}

// Pins against the SDK rather than asserting in prose: openai-go records any
// case-insensitive Authorization as an override and then skips attaching the
// configured API key, so forwarding a caller's header would replace the real
// credential rather than accompany it.
//
// It drives openai-go directly, so a future version that stops overriding fails
// this test and Headers can be reconsidered on evidence.
func TestCallerAuthorizationHeaderDisplacesTheAPIKey(t *testing.T) {
	var got string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"r","object":"response","status":"completed","output":[]}`))
	}))
	defer srv.Close()

	client := openai.NewClient(option.WithAPIKey("real-key"), option.WithBaseURL(srv.URL))
	params := oairesponses.ResponseNewParams{Model: oaishared.ResponsesModel("m")}

	// Only the header the stub saw matters here, never the decoded response.
	_, _ = client.Responses.New(context.Background(), params)
	if got != "Bearer real-key" {
		t.Fatalf("baseline Authorization = %s, want the configured key", redact(got))
	}
	_, _ = client.Responses.New(context.Background(), params,
		option.WithHeaderAdd("Authorization", "Bearer caller"))
	if got == "Bearer real-key" {
		t.Fatal("openai-go now keeps the configured key alongside a caller Authorization header; " +
			"the reason HTTPOptions.Headers is rejected no longer holds, so revisit it")
	}
	if got != "Bearer caller" {
		t.Errorf("Authorization = %s, want the caller header to have displaced the key", redact(got))
	}
}

// Headers are ignored rather than refused, so a config that carried them
// against main keeps working here. What must never happen is forwarding them:
// TestCallerAuthorizationHeaderDisplacesTheAPIKey shows what an Authorization header
// would do, and a Gemini credential would simply reach the wrong provider.
func TestHeadersAffectNeitherValidationNorTimeout(t *testing.T) {
	headers := []http.Header{
		{"Authorization": []string{"Bearer caller"}},
		{"authorization": []string{"Bearer lowercase"}},
		{"X-Goog-Api-Key": []string{"gemini-key"}},
		{"X-Trace-Id": []string{"harmless"}},
	}
	// Names, never values: a header value is exactly the thing not to log.
	for _, h := range headers {
		names := slices.Sorted(maps.Keys(h))
		cfg := &genai.GenerateContentConfig{HTTPOptions: &genai.HTTPOptions{Headers: h}}
		if err := applyGenerationConfig(&oairesponses.ResponseNewParams{}, cfg); err != nil {
			t.Fatalf("headers %v: error = %v, want nil: headers are ignored, not refused", names, err)
		}
		if got := shared.RequestTimeout(cfg); got != 0 {
			t.Errorf("headers %v: produced a %v timeout, want none", names, got)
		}
	}
}

// A slice can tell an explicit empty from unset, so it should: asking for no
// modalities at all is still a request this package cannot honor.
func TestApplyGenerationConfigRejectsEmptyResponseModalities(t *testing.T) {
	err := applyGenerationConfig(&oairesponses.ResponseNewParams{}, &genai.GenerateContentConfig{
		ResponseModalities: []string{},
	})
	if !errors.Is(err, shared.ErrUnsupportedConfigField) {
		t.Fatalf("applyGenerationConfig() error = %v, want %v", err, shared.ErrUnsupportedConfigField)
	}
	if !strings.Contains(err.Error(), "ResponseModalities") {
		t.Errorf("applyGenerationConfig() error = %q, want it to name ResponseModalities", err)
	}
}

// Every named error is checked before the sentinel, so an errors.Is call site
// that worked before shared.ErrUnsupportedConfigField existed still works when the
// caller happens to set one of the newly-rejected fields as well.
func TestApplyGenerationConfigKeepsNamedErrorPrecedence(t *testing.T) {
	// Each case pairs a named error with a field that returns the sentinel; the
	// named error must win. Logprobs is here because it is rejected from within
	// the translation order rather than from the trailing sweep, which is
	// exactly where a sentinel can get in front of a named error by accident.
	tests := []struct {
		name string
		cfg  *genai.GenerateContentConfig
		want error
	}{
		{"TopK over Seed", &genai.GenerateContentConfig{
			TopK: new(float32(5)),
			Seed: new(int32(7)),
		}, shared.ErrTopKNotSupported},
		{"Labels over orphan Logprobs", &genai.GenerateContentConfig{
			Logprobs: new(int32(5)),
			Labels:   map[string]string{"team": "search"},
		}, shared.ErrLabelsNotSupported},
		{"SafetySettings over orphan Logprobs", &genai.GenerateContentConfig{
			Logprobs:       new(int32(5)),
			SafetySettings: []*genai.SafetySetting{{Category: genai.HarmCategoryHarassment}},
		}, shared.ErrSafetySettingsNotSupported},
		{"MIME type over orphan Logprobs", &genai.GenerateContentConfig{
			Logprobs:         new(int32(5)),
			ResponseMIMEType: "text/csv",
		}, shared.ErrUnsupportedMIMEType},
		// The budget has to be one applyThinkingConfig actually rejects, or
		// there is no competing error for the named one to win against and the
		// case passes whether precedence works or not.
		{"StopSequences over ThinkingConfig", &genai.GenerateContentConfig{
			StopSequences:  []string{"STOP"},
			ThinkingConfig: &genai.ThinkingConfig{ThinkingBudget: new(int32(-2))},
		}, shared.ErrStopSequencesNotSupported},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := applyGenerationConfig(&oairesponses.ResponseNewParams{}, tc.cfg)
			if !errors.Is(err, tc.want) {
				t.Fatalf("applyGenerationConfig() error = %v, want %v", err, tc.want)
			}
		})
	}
}

func TestNormalizeRole(t *testing.T) {
	tests := []struct {
		role    genai.Role
		want    oairesponses.EasyInputMessageRole
		wantErr bool
	}{
		{"", oairesponses.EasyInputMessageRoleUser, false},
		{genai.RoleUser, oairesponses.EasyInputMessageRoleUser, false},
		{genai.RoleModel, oairesponses.EasyInputMessageRoleAssistant, false},
		{"system", oairesponses.EasyInputMessageRoleSystem, false},
		{"developer", oairesponses.EasyInputMessageRoleDeveloper, false},
		{"invalid", "", true},
	}
	for _, tc := range tests {
		t.Run(string(tc.role), func(t *testing.T) {
			got, err := normalizeRole(tc.role)
			if (err != nil) != tc.wantErr {
				t.Fatalf("normalizeRole() error = %v, wantErr %v", err, tc.wantErr)
			}
			if got != tc.want {
				t.Fatalf("normalizeRole() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestNewJSONSchemaFormat(t *testing.T) {
	tests := []struct {
		name    string
		cfg     *genai.GenerateContentConfig
		want    *oairesponses.ResponseFormatTextJSONSchemaConfigParam
		wantErr bool
	}{
		{
			name:    "no schema",
			cfg:     &genai.GenerateContentConfig{},
			wantErr: true,
		},
		{
			name: "with response schema",
			cfg: &genai.GenerateContentConfig{
				ResponseSchema: &genai.Schema{Title: "CustomTitle", Type: genai.TypeObject},
			},
			want: &oairesponses.ResponseFormatTextJSONSchemaConfigParam{
				Name:   "CustomTitle",
				Strict: param.NewOpt(true),
				Type:   constant.JSONSchema("json_schema"),
				Schema: map[string]any{
					"title":                "CustomTitle",
					"type":                 "object",
					"properties":           map[string]any{},
					"additionalProperties": false,
					"required":             []string{},
				},
			},
		},
		{
			// OpenAI accepts only ^[a-zA-Z0-9_-]{1,64}$ in the name while genai puts
			// no constraint on Title, so an illegal title falls back to the
			// default name and the body keeps the title the caller wrote.
			name: "response schema title that is not a legal format name",
			cfg: &genai.GenerateContentConfig{
				ResponseSchema: &genai.Schema{Title: "Weather Report", Type: genai.TypeObject},
			},
			want: &oairesponses.ResponseFormatTextJSONSchemaConfigParam{
				Name:   shared.DefaultResponseFormatName,
				Strict: param.NewOpt(true),
				Type:   constant.JSONSchema("json_schema"),
				Schema: map[string]any{
					"title":                "Weather Report",
					"type":                 "object",
					"properties":           map[string]any{},
					"additionalProperties": false,
					"required":             []string{},
				},
			},
		},

		{
			name: "with json schema",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{"type": "object"},
			},
			want: &oairesponses.ResponseFormatTextJSONSchemaConfigParam{
				Name:   "adk_response",
				Strict: param.NewOpt(true),
				Type:   constant.JSONSchema("json_schema"),
				Schema: map[string]any{
					"type":                 "object",
					"properties":           map[string]any{},
					"additionalProperties": false,
					"required":             []string{},
				},
			},
		},
		{
			name: "property-less nested object gets the strict keys",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"city":  map[string]any{"type": "string"},
						"audit": map[string]any{"type": "object"},
					},
				},
			},
			want: &oairesponses.ResponseFormatTextJSONSchemaConfigParam{
				Name:   "adk_response",
				Strict: param.NewOpt(true),
				Type:   constant.JSONSchema("json_schema"),
				Schema: map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []string{"audit", "city"},
					"properties": map[string]any{
						"city": map[string]any{"type": "string"},
						"audit": map[string]any{
							"type":                 "object",
							"properties":           map[string]any{},
							"additionalProperties": false,
							"required":             []string{},
						},
					},
				},
			},
		},
		{
			name: "property-less object inside array items and $defs",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"rows": map[string]any{
							"type":  "array",
							"items": map[string]any{"type": "object"},
						},
						"bag": map[string]any{"$ref": "#/$defs/bag"},
					},
					"$defs": map[string]any{"bag": map[string]any{"type": "object"}},
				},
			},
			want: &oairesponses.ResponseFormatTextJSONSchemaConfigParam{
				Name:   "adk_response",
				Strict: param.NewOpt(true),
				Type:   constant.JSONSchema("json_schema"),
				Schema: map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []string{"bag", "rows"},
					"properties": map[string]any{
						"rows": map[string]any{
							"type": "array",
							"items": map[string]any{
								"type":                 "object",
								"properties":           map[string]any{},
								"additionalProperties": false,
								"required":             []string{},
							},
						},
						"bag": map[string]any{"$ref": "#/$defs/bag"},
					},
					"$defs": map[string]any{
						"bag": map[string]any{
							"type":                 "object",
							"properties":           map[string]any{},
							"additionalProperties": false,
							"required":             []string{},
						},
					},
				},
			},
		},
		{
			name: "non-object properties are left alone",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"name": map[string]any{"type": "string"},
						"tags": map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
					},
				},
			},
			want: &oairesponses.ResponseFormatTextJSONSchemaConfigParam{
				Name:   "adk_response",
				Strict: param.NewOpt(true),
				Type:   constant.JSONSchema("json_schema"),
				Schema: map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []string{"name", "tags"},
					"properties": map[string]any{
						"name": map[string]any{"type": "string"},
						"tags": map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
					},
				},
			},
		},
		{
			// The one case where a caller's value is replaced rather than
			// added to. A non-object properties is invalid JSON Schema and the
			// API rejects it whatever we send.
			name: "properties that is not an object becomes empty",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{"type": "object", "properties": "garbage"},
			},
			want: &oairesponses.ResponseFormatTextJSONSchemaConfigParam{
				Name:   "adk_response",
				Strict: param.NewOpt(true),
				Type:   constant.JSONSchema("json_schema"),
				Schema: map[string]any{
					"type":                 "object",
					"properties":           map[string]any{},
					"additionalProperties": false,
					"required":             []string{},
				},
			},
		},
		{
			name: "properties that is null becomes empty",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{"type": "object", "properties": nil},
			},
			want: &oairesponses.ResponseFormatTextJSONSchemaConfigParam{
				Name:   "adk_response",
				Strict: param.NewOpt(true),
				Type:   constant.JSONSchema("json_schema"),
				Schema: map[string]any{
					"type":                 "object",
					"properties":           map[string]any{},
					"additionalProperties": false,
					"required":             []string{},
				},
			},
		},
		{
			name: "property-less object in an anyOf branch",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"m": map[string]any{
							"anyOf": []any{
								map[string]any{"type": "object"},
								map[string]any{"type": "string"},
							},
						},
					},
				},
			},
			want: &oairesponses.ResponseFormatTextJSONSchemaConfigParam{
				Name:   "adk_response",
				Strict: param.NewOpt(true),
				Type:   constant.JSONSchema("json_schema"),
				Schema: map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []string{"m"},
					"properties": map[string]any{
						"m": map[string]any{
							"anyOf": []any{
								map[string]any{
									"type":                 "object",
									"properties":           map[string]any{},
									"additionalProperties": false,
									"required":             []string{},
								},
								map[string]any{"type": "string"},
							},
						},
					},
				},
			},
		},
		{
			// A node that carries properties without declaring type: object is
			// not rewritten itself, but the walk still descends into it.
			name: "properties are walked even when the parent declares no type",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{
					"properties": map[string]any{
						"a": map[string]any{"type": "object"},
					},
				},
			},
			want: &oairesponses.ResponseFormatTextJSONSchemaConfigParam{
				Name:   "adk_response",
				Strict: param.NewOpt(true),
				Type:   constant.JSONSchema("json_schema"),
				Schema: map[string]any{
					"properties": map[string]any{
						"a": map[string]any{
							"type":                 "object",
							"properties":           map[string]any{},
							"additionalProperties": false,
							"required":             []string{},
						},
					},
				},
			},
		},
		{
			// A map spelled as additionalProperties loses its value schema:
			// strict mode accepts only additionalProperties=false, so the map
			// cannot survive in any form.
			name: "a map written as additionalProperties becomes an empty object",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{
					"type":                 "object",
					"additionalProperties": map[string]any{"type": "string"},
				},
			},
			want: &oairesponses.ResponseFormatTextJSONSchemaConfigParam{
				Name:   "adk_response",
				Strict: param.NewOpt(true),
				Type:   constant.JSONSchema("json_schema"),
				Schema: map[string]any{
					"type":                 "object",
					"properties":           map[string]any{},
					"additionalProperties": false,
					"required":             []string{},
				},
			},
		},
		{
			// Sibling stripping runs before the object rewrite, so a nested
			// $ref does not collect the three keys on the way past.
			name: "a $ref keeps no siblings even when it declares type object",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{
					"$defs": map[string]any{"x": map[string]any{"type": "object"}},
					"type":  "object",
					"properties": map[string]any{
						"p": map[string]any{
							"$ref": "#/$defs/x",
							"type": "object",
						},
					},
				},
			},
			want: &oairesponses.ResponseFormatTextJSONSchemaConfigParam{
				Name:   "adk_response",
				Strict: param.NewOpt(true),
				Type:   constant.JSONSchema("json_schema"),
				Schema: map[string]any{
					"$defs": map[string]any{
						"x": map[string]any{
							"type":                 "object",
							"properties":           map[string]any{},
							"additionalProperties": false,
							"required":             []string{},
						},
					},
					"type":                 "object",
					"additionalProperties": false,
					"required":             []string{"p"},
					"properties": map[string]any{
						"p": map[string]any{"$ref": "#/$defs/x"},
					},
				},
			},
		},
		{
			name: "with nested response schema",
			cfg: &genai.GenerateContentConfig{
				ResponseSchema: &genai.Schema{
					Title: "NestedTitle",
					Type:  genai.TypeObject,
					Properties: map[string]*genai.Schema{
						"b_string": {Type: genai.TypeString},
						"a_object": {
							Type: genai.TypeObject,
							Properties: map[string]*genai.Schema{
								"d_int":  {Type: genai.TypeInteger},
								"c_bool": {Type: genai.TypeBoolean},
							},
						},
					},
				},
			},
			want: &oairesponses.ResponseFormatTextJSONSchemaConfigParam{
				Name:   "NestedTitle",
				Strict: param.NewOpt(true),
				Type:   constant.JSONSchema("json_schema"),
				Schema: map[string]any{
					"title":                "NestedTitle",
					"type":                 "object",
					"additionalProperties": false,
					"required":             []string{"a_object", "b_string"},
					"properties": map[string]any{
						"b_string": map[string]any{
							"type": "string",
						},
						"a_object": map[string]any{
							"type":                 "object",
							"additionalProperties": false,
							"required":             []string{"c_bool", "d_int"},
							"properties": map[string]any{
								"d_int": map[string]any{
									"type": "integer",
								},
								"c_bool": map[string]any{
									"type": "boolean",
								},
							},
						},
					},
				},
			},
		},
		{
			name: "with complex json schema for strict output",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{
					"title": "NestedTitle",
					"type":  "object",
					"properties": map[string]any{
						"b_string": map[string]any{"type": "string"},
						"a_object": map[string]any{
							"type": "object",
							"properties": map[string]any{
								"d_int":  map[string]any{"type": "integer"},
								"c_bool": map[string]any{"type": "boolean"},
							},
						},
						"c_array": map[string]any{
							"type": "array",
							"items": map[string]any{
								"type": "object",
								"properties": map[string]any{
									"e_float": map[string]any{"type": "number"},
								},
							},
						},
						"d_ref": map[string]any{
							"$ref":        "#/$defs/my_def",
							"description": "this should be deleted",
						},
					},
					"$defs": map[string]any{
						"my_def": map[string]any{
							"type": "object",
							"properties": map[string]any{
								"f_string": map[string]any{"type": "string"},
							},
						},
					},
					"anyOf": []any{
						map[string]any{
							"type": "object",
							"properties": map[string]any{
								"g_string": map[string]any{"type": "string"},
							},
						},
					},
				},
			},
			want: &oairesponses.ResponseFormatTextJSONSchemaConfigParam{
				Name:   "adk_response",
				Strict: param.NewOpt(true),
				Type:   constant.JSONSchema("json_schema"),
				Schema: map[string]any{
					"title":                "NestedTitle",
					"type":                 "object",
					"additionalProperties": false,
					"required":             []string{"a_object", "b_string", "c_array", "d_ref"},
					"properties": map[string]any{
						"b_string": map[string]any{
							"type": "string",
						},
						"a_object": map[string]any{
							"type":                 "object",
							"additionalProperties": false,
							"required":             []string{"c_bool", "d_int"},
							"properties": map[string]any{
								"d_int": map[string]any{
									"type": "integer",
								},
								"c_bool": map[string]any{
									"type": "boolean",
								},
							},
						},
						"c_array": map[string]any{
							"type": "array",
							"items": map[string]any{
								"type":                 "object",
								"additionalProperties": false,
								"required":             []string{"e_float"},
								"properties": map[string]any{
									"e_float": map[string]any{"type": "number"},
								},
							},
						},
						"d_ref": map[string]any{
							"$ref": "#/$defs/my_def",
						},
					},
					"$defs": map[string]any{
						"my_def": map[string]any{
							"type":                 "object",
							"additionalProperties": false,
							"required":             []string{"f_string"},
							"properties": map[string]any{
								"f_string": map[string]any{"type": "string"},
							},
						},
					},
					"anyOf": []any{
						map[string]any{
							"type":                 "object",
							"additionalProperties": false,
							"required":             []string{"g_string"},
							"properties": map[string]any{
								"g_string": map[string]any{"type": "string"},
							},
						},
					},
				},
			},
		},
		{
			name: "with recursive root ref and defs",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: map[string]any{
					"$ref": "#/$defs/Node",
					"$defs": map[string]any{
						"Node": map[string]any{
							"type": "object",
							"properties": map[string]any{
								"name": map[string]any{"type": "string"},
								"next": map[string]any{"$ref": "#/$defs/Node"},
							},
						},
					},
				},
			},
			want: &oairesponses.ResponseFormatTextJSONSchemaConfigParam{
				Name:   "adk_response",
				Strict: param.NewOpt(true),
				Type:   constant.JSONSchema("json_schema"),
				Schema: map[string]any{
					"type":                 "object",
					"additionalProperties": false,
					"required":             []string{"name", "next"},
					"properties": map[string]any{
						"name": map[string]any{"type": "string"},
						"next": map[string]any{"$ref": "#/$defs/Node"},
					},
					"$defs": map[string]any{
						"Node": map[string]any{
							"type":                 "object",
							"additionalProperties": false,
							"required":             []string{"name", "next"},
							"properties": map[string]any{
								"name": map[string]any{"type": "string"},
								"next": map[string]any{"$ref": "#/$defs/Node"},
							},
						},
					},
				},
			},
		},
		{
			name: "with invalid json schema",
			cfg: &genai.GenerateContentConfig{
				ResponseJsonSchema: func() {}, // unmarshalable
			},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := newJSONSchemaFormat(tc.cfg)
			if (err != nil) != tc.wantErr {
				t.Fatalf("newJSONSchemaFormat() error = %v, wantErr %v", err, tc.wantErr)
			}
			if !tc.wantErr && !reflect.DeepEqual(got, tc.want) {
				t.Fatalf("newJSONSchemaFormat() got = %+v, want %+v", got, tc.want)
			}
		})
	}
}

func TestNewJSONSchemaFormatDoesNotMutateResponseJSONSchema(t *testing.T) {
	schema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"nested": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"value": map[string]any{"type": "string"},
				},
			},
			"reference": map[string]any{
				"$ref":        "#/$defs/item",
				"description": "caller-owned metadata",
			},
		},
		"$defs": map[string]any{
			"item": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"id": map[string]any{"type": "integer"},
				},
			},
		},
	}
	want, err := json.Marshal(schema)
	if err != nil {
		t.Fatalf("json.Marshal(schema) error = %v", err)
	}

	format, err := newJSONSchemaFormat(&genai.GenerateContentConfig{ResponseJsonSchema: schema})
	if err != nil {
		t.Fatalf("newJSONSchemaFormat() error = %v", err)
	}
	if got := format.Schema["additionalProperties"]; got != false {
		t.Fatalf("newJSONSchemaFormat() additionalProperties = %v, want false", got)
	}

	got, err := json.Marshal(schema)
	if err != nil {
		t.Fatalf("json.Marshal(schema) after conversion error = %v", err)
	}
	if string(got) != string(want) {
		t.Fatalf("newJSONSchemaFormat() mutated ResponseJsonSchema: got %s, want %s", got, want)
	}
}

func TestBuildParamsPreservesLargeJSONSchemaIntegers(t *testing.T) {
	const minimum = int64(9007199254740993)
	req := &model.LLMRequest{
		Contents: []*genai.Content{
			genai.NewContentFromText("return a count", genai.RoleUser),
		},
		Config: &genai.GenerateContentConfig{
			ResponseJsonSchema: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"count": map[string]any{
						"type":    "integer",
						"minimum": minimum,
					},
				},
			},
		},
	}

	params, err := buildParams("gpt-4o-mini", req)
	if err != nil {
		t.Fatalf("buildParams() error = %v", err)
	}
	data, err := json.Marshal(params)
	if err != nil {
		t.Fatalf("json.Marshal(params) error = %v", err)
	}
	if got, want := string(data), `"minimum":9007199254740993`; !strings.Contains(got, want) {
		t.Fatalf("json.Marshal(params) = %s, want exact integer constraint %s", got, want)
	}
}

// The timeout has to reach the request, not merely be computed: asserting that
// shared.RequestTimeout returns the right duration says nothing about the
// context.WithTimeout wiring in generate and generateStream, which is the only
// thing HTTPOptions still does.
//
// The server answers slowly but successfully, so a wired timeout fails the call
// quickly while an unwired one waits and succeeds — outcomes differing in kind
// rather than in timing, and so not a function of machine load.
func TestHTTPOptionsTimeoutReachesTheRequest(t *testing.T) {
	const serverDelay = 3 * time.Second

	for _, stream := range []bool{false, true} {
		name := "blocking"
		if stream {
			name = "streaming"
		}
		t.Run(name, func(t *testing.T) {
			// Closed before the server is, so a handler still sleeping when the
			// caller has already given up does not hold up srv.Close.
			release := make(chan struct{})
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				select {
				case <-time.After(serverDelay):
				case <-r.Context().Done():
					return
				case <-release:
					return
				}
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"id":"r","object":"response","status":"completed",` +
					`"output":[{"type":"message","id":"m","role":"assistant","status":"completed",` +
					`"content":[{"type":"output_text","text":"hi","annotations":[]}]}]}`))
			}))
			defer srv.Close()
			defer close(release)

			timeout := 100 * time.Millisecond
			m := newTestModel("gpt-4o-mini",
				&testClientConfig{APIKey: "test", BaseURL: srv.URL})
			req := &model.LLMRequest{
				Contents: []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)},
				Config:   &genai.GenerateContentConfig{HTTPOptions: &genai.HTTPOptions{Timeout: &timeout}},
			}

			start := time.Now()
			var got error
			for _, err := range m.GenerateContent(context.Background(), req, stream) {
				if err != nil {
					got = err
					break
				}
			}
			elapsed := time.Since(start)

			if got == nil {
				t.Fatalf("call succeeded after %v with a %v timeout configured: "+
					"the timeout never reached the request", elapsed, timeout)
			}
			// Secondary: the mutation is already caught by the call succeeding
			// above, so this only has to be loose enough not to flake on a
			// loaded machine while still catching a wildly wrong bound.
			if elapsed >= serverDelay {
				t.Errorf("call took %v, i.e. it waited for the server rather than for its %v timeout", elapsed, timeout)
			}
		})
	}
}

// redact describes a header value without reproducing it. These assertions run
// against stub credentials, but a maintainer debugging a live problem may well
// have swapped a real key in, and a failing test should not put it in the log.
func redact(v string) string {
	if v == "" {
		return "empty"
	}
	return fmt.Sprintf("<%d-byte value>", len(v))
}

// An iter.Seq2 may be ranged more than once, and each range is its own call.
// The timeout is applied inside the returned closure, so it must derive from
// the context the caller passed rather than overwrite it: assigning to the
// captured variable would leave the second range starting from the deadline the
// first one had already canceled, failing instantly and for a reason the
// caller could not see.
func TestGenerateContentIsReRangeableWithATimeout(t *testing.T) {
	for _, stream := range []bool{false, true} {
		name := "blocking"
		if stream {
			name = "streaming"
		}
		t.Run(name, func(t *testing.T) { assertReRangeable(t, stream) })
	}
}

func assertReRangeable(t *testing.T, stream bool) {
	t.Helper()
	var calls int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"r","object":"response","status":"completed",` +
			`"output":[{"type":"message","id":"m","role":"assistant","status":"completed",` +
			`"content":[{"type":"output_text","text":"hi","annotations":[]}]}]}`))
	}))
	defer srv.Close()

	timeout := 30 * time.Second
	m := newTestModel("gpt-4o-mini", &testClientConfig{APIKey: "test", BaseURL: srv.URL})
	req := &model.LLMRequest{
		Contents: []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)},
		Config:   &genai.GenerateContentConfig{HTTPOptions: &genai.HTTPOptions{Timeout: &timeout}},
	}

	seq := m.GenerateContent(context.Background(), req, stream)
	for pass := 1; pass <= 2; pass++ {
		var got error
		for _, err := range seq {
			if err != nil {
				got = err
				break
			}
		}
		if got != nil {
			t.Fatalf("pass %d: error = %v, want nil: the sequence is not reusable, "+
				"which happens when the timeout overwrites the captured context", pass, got)
		}
	}
	if calls != 2 {
		t.Errorf("server saw %d calls, want 2: the second range did not reach it", calls)
	}
}

// geminiShapedHTTPOptions carries realistic values for HTTPOptions fields both
// endpoints refuse. A field genai adds later is covered by
// TestApplyGenerationConfigRefusesFieldsOutsideTheSupportedLists instead.
var geminiShapedHTTPOptions = []struct {
	field string
	opts  *genai.HTTPOptions
}{
	{"BaseURL", &genai.HTTPOptions{BaseURL: "https://example.test"}},
	{"BaseURLResourceScope", &genai.HTTPOptions{BaseURLResourceScope: genai.ResourceScope("global")}},
	{"APIVersion", &genai.HTTPOptions{APIVersion: "v1beta"}},
	{"ExtraBody", &genai.HTTPOptions{ExtraBody: map[string]any{"k": "v"}}},
	{"ExtrasRequestProvider", &genai.HTTPOptions{
		ExtrasRequestProvider: func(m map[string]any) map[string]any { return m },
	}},
	{"RetryOptions", &genai.HTTPOptions{RetryOptions: &genai.HTTPRetryOptions{Attempts: new(int32(3))}}},
}

func TestApplyGenerationConfigRejectsGeminiShapedHTTPOptions(t *testing.T) {
	for _, tc := range geminiShapedHTTPOptions {
		t.Run(tc.field, func(t *testing.T) {
			err := applyGenerationConfig(&oairesponses.ResponseNewParams{}, &genai.GenerateContentConfig{
				HTTPOptions: tc.opts,
			})
			if !errors.Is(err, shared.ErrUnsupportedConfigField) {
				t.Fatalf("applyGenerationConfig() error = %v, want %v", err, shared.ErrUnsupportedConfigField)
			}
			if !strings.Contains(err.Error(), tc.field) {
				t.Errorf("applyGenerationConfig() error = %q, want it to name %q", err, tc.field)
			}
		})
	}
}

// A name in shared.SupportedConfigFields is accepted, so a field listed there but
// not translated would be dropped. Here every translated field has to reach the
// params, with the ones needing a whole subsystem left to their own tests.
func TestTranslatedFieldsAreNotRejected(t *testing.T) {
	tests := []struct {
		field string
		cfg   *genai.GenerateContentConfig
	}{
		{"Temperature", &genai.GenerateContentConfig{Temperature: new(float32(0.5))}},
		{"TopP", &genai.GenerateContentConfig{TopP: new(float32(0.9))}},
		{"MaxOutputTokens", &genai.GenerateContentConfig{MaxOutputTokens: 128}},
		{"SystemInstruction", &genai.GenerateContentConfig{
			SystemInstruction: genai.NewContentFromText("be terse", genai.RoleUser),
		}},
		{"ResponseMIMEType", &genai.GenerateContentConfig{ResponseMIMEType: "application/json"}},
		{"ResponseLogprobs", &genai.GenerateContentConfig{ResponseLogprobs: true}},
		{"Logprobs", &genai.GenerateContentConfig{ResponseLogprobs: true, Logprobs: new(int32(3))}},
		{"ThinkingConfig", &genai.GenerateContentConfig{
			ThinkingConfig: &genai.ThinkingConfig{ThinkingLevel: genai.ThinkingLevelLow},
		}},
		{"ServiceTier", &genai.GenerateContentConfig{ServiceTier: genai.ServiceTierFlex}},
		{"HTTPOptions.Timeout", &genai.GenerateContentConfig{
			HTTPOptions: &genai.HTTPOptions{Timeout: new(30 * time.Second)},
		}},
	}

	for _, tc := range tests {
		t.Run(tc.field, func(t *testing.T) {
			params := &oairesponses.ResponseNewParams{}
			if err := applyGenerationConfig(params, tc.cfg); err != nil {
				t.Fatalf("applyGenerationConfig() error = %v, want nil: %s is listed as translated", err, tc.field)
			}
			// Listed as translated means it reaches the params, not merely that
			// it is tolerated; HTTPOptions.Timeout is the one that lands
			// elsewhere, on the context, so it is checked through shared.RequestTimeout.
			if tc.field == "HTTPOptions.Timeout" {
				if shared.RequestTimeout(tc.cfg) == 0 {
					t.Error("shared.RequestTimeout() = 0, want the configured bound")
				}
				return
			}
			if reflect.DeepEqual(*params, oairesponses.ResponseNewParams{}) {
				t.Errorf("%s left the params untouched, so it is not translated", tc.field)
			}
		})
	}
}

// TestBuildParams_NullableSchemaOnTheWire checks the serialized request: a nullable field
// accepts null in tool parameters and response schemas, whether set as a genai
// schema or a JSON schema, and a nullable nested object is still made strict.
func TestBuildParams_NullableSchemaOnTheWire(t *testing.T) {
	genaiSchema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{"address": {
			Type:       genai.TypeObject,
			Nullable:   new(true),
			Properties: map[string]*genai.Schema{"city": {Type: genai.TypeString, Nullable: new(true)}},
		}},
	}
	jsonSchema := map[string]any{
		"type": "object",
		"properties": map[string]any{"address": map[string]any{
			"type":       "object",
			"nullable":   true,
			"properties": map[string]any{"city": map[string]any{"type": "string", "nullable": true}},
		}},
	}
	wantTool := map[string]any{
		"type": "object",
		"properties": map[string]any{"address": map[string]any{
			"type":       []any{"object", "null"},
			"properties": map[string]any{"city": map[string]any{"type": []any{"string", "null"}}},
		}},
	}
	wantResponse := map[string]any{
		"type":                 "object",
		"required":             []any{"address"},
		"additionalProperties": false,
		"properties": map[string]any{"address": map[string]any{
			"type":                 []any{"object", "null"},
			"required":             []any{"city"},
			"additionalProperties": false,
			"properties":           map[string]any{"city": map[string]any{"type": []any{"string", "null"}}},
		}},
	}
	for _, tc := range []struct {
		name string
		decl *genai.FunctionDeclaration
		cfg  *genai.GenerateContentConfig
	}{
		{
			name: "genai schema",
			decl: &genai.FunctionDeclaration{Name: "save", Parameters: genaiSchema},
			cfg:  &genai.GenerateContentConfig{ResponseSchema: genaiSchema},
		},
		{
			name: "json schema",
			decl: &genai.FunctionDeclaration{Name: "save", ParametersJsonSchema: jsonSchema},
			cfg:  &genai.GenerateContentConfig{ResponseJsonSchema: jsonSchema},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tc.cfg.Tools = []*genai.Tool{{FunctionDeclarations: []*genai.FunctionDeclaration{tc.decl}}}
			params, err := buildParams("fallback", &model.LLMRequest{
				Contents: []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)},
				Config:   tc.cfg,
			})
			if err != nil {
				t.Fatalf("buildParams() err = %v", err)
			}
			data, err := json.Marshal(params)
			if err != nil {
				t.Fatalf("json.Marshal() err = %v", err)
			}
			var wire map[string]any
			if err := json.Unmarshal(data, &wire); err != nil {
				t.Fatalf("json.Unmarshal() err = %v", err)
			}
			tool := wire["tools"].([]any)[0].(map[string]any)
			if got := tool["parameters"]; !reflect.DeepEqual(got, wantTool) {
				t.Errorf("tool parameters = %v, want %v", got, wantTool)
			}
			format := wire["text"].(map[string]any)["format"].(map[string]any)
			if got := format["schema"]; !reflect.DeepEqual(got, wantResponse) {
				t.Errorf("response schema = %v, want %v", got, wantResponse)
			}
		})
	}
}

// TestBuildParams_NullableRootRefOnTheWire checks that a response schema whose
// root is a $ref to a nullable definition is sent with an object root.
func TestBuildParams_NullableRootRefOnTheWire(t *testing.T) {
	req := &model.LLMRequest{
		Contents: []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)},
		Config: &genai.GenerateContentConfig{ResponseJsonSchema: map[string]any{
			"$ref":  "#/$defs/Root",
			"$defs": map[string]any{"Root": map[string]any{"type": "object", "nullable": true}},
		}},
	}
	params, err := buildParams("fallback", req)
	if err != nil {
		t.Fatalf("buildParams() err = %v", err)
	}
	schema := params.Text.Format.OfJSONSchema.Schema
	if got := schema["type"]; got != "object" {
		t.Errorf("root type = %v, want object", got)
	}
}

// TestBuildParams_ToolChoiceNeedsTools pins that tool_choice travels only
// with tools: the Responses API rejects one sent without them, "none"
// included, matching the Chat Completions path.
func TestBuildParams_ToolChoiceNeedsTools(t *testing.T) {
	for _, mode := range []genai.FunctionCallingConfigMode{
		genai.FunctionCallingConfigModeNone,
		genai.FunctionCallingConfigModeAuto,
		genai.FunctionCallingConfigModeAny,
	} {
		t.Run(string(mode), func(t *testing.T) {
			req := &model.LLMRequest{
				Contents: []*genai.Content{genai.NewContentFromText("hi", genai.RoleUser)},
				Config: &genai.GenerateContentConfig{
					ToolConfig: &genai.ToolConfig{
						FunctionCallingConfig: &genai.FunctionCallingConfig{Mode: mode},
					},
				},
			}
			params, err := buildParams("fallback", req)
			if err != nil {
				t.Fatalf("buildParams() err = %v", err)
			}
			data, err := json.Marshal(params)
			if err != nil {
				t.Fatalf("json.Marshal() err = %v", err)
			}
			var wire map[string]any
			if err := json.Unmarshal(data, &wire); err != nil {
				t.Fatalf("json.Unmarshal() err = %v", err)
			}
			if got, ok := wire["tool_choice"]; ok {
				t.Errorf("tool_choice = %v, want it absent without tools", got)
			}
		})
	}
}
