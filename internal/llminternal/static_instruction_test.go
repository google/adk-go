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

package llminternal

import (
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal/converters"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

const staticTestAgentName = "test_agent"

// newStaticInstructionContext returns an invocation context for an agent
// with state s, in a session holding sessionState and history.
func newStaticInstructionContext(t *testing.T, s *State, sessionState map[string]any, history []*session.Event) agent.InvocationContext {
	t.Helper()
	base, err := agent.New(agent.Config{Name: staticTestAgentName})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}
	service := session.InMemoryService()
	created, err := service.Create(t.Context(), &session.CreateRequest{
		AppName:   "testApp",
		UserID:    "testUser",
		SessionID: "testSession",
		State:     sessionState,
	})
	if err != nil {
		t.Fatalf("Create() error = %v", err)
	}
	for _, ev := range history {
		if err := service.AppendEvent(t.Context(), created.Session, ev); err != nil {
			t.Fatalf("AppendEvent() error = %v", err)
		}
	}
	return icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Agent:   &mockLLMAgent{Agent: base, s: s},
		Session: created.Session,
	})
}

// runInstructionProcessors runs the instructions processor and, when
// withContents is set, the contents processor after it.
func runInstructionProcessors(t *testing.T, ctx agent.InvocationContext, withContents bool) *model.LLMRequest {
	t.Helper()
	return runInstructionProcessorsWithFlow(t, ctx, &Flow{}, withContents)
}

// runInstructionProcessorsWithFlow is runInstructionProcessors with the flow
// passed to the processors, so a test can mark ctx as live preprocessing of f.
func runInstructionProcessorsWithFlow(t *testing.T, ctx agent.InvocationContext, f *Flow, withContents bool) *model.LLMRequest {
	t.Helper()
	req := &model.LLMRequest{}
	for _, err := range instructionsRequestProcessor(ctx, req, f) {
		if err != nil {
			t.Fatalf("instructionsRequestProcessor() error = %v", err)
		}
	}
	if withContents {
		for _, err := range ContentsRequestProcessor(ctx, req, f) {
			if err != nil {
				t.Fatalf("ContentsRequestProcessor() error = %v", err)
			}
		}
	}
	return req
}

func systemInstructionText(req *model.LLMRequest) string {
	if req.Config == nil || req.Config.SystemInstruction == nil {
		return ""
	}
	var texts []string
	for _, p := range req.Config.SystemInstruction.Parts {
		texts = append(texts, p.Text)
	}
	return strings.Join(texts, "|")
}

func userText(text string) *genai.Content {
	return genai.NewContentFromText(text, genai.RoleUser)
}

func userEvent(text string) *session.Event {
	return &session.Event{Author: "user", LLMResponse: model.LLMResponse{Content: userText(text)}}
}

func modelEvent(text string) *session.Event {
	return &session.Event{
		Author:      staticTestAgentName,
		LLMResponse: model.LLMResponse{Content: genai.NewContentFromText(text, genai.RoleModel)},
	}
}

func referencedData(text string, part *genai.Part) *genai.Content {
	return genai.NewContentFromParts([]*genai.Part{genai.NewPartFromText(text), part}, genai.RoleUser)
}

func TestInstructionsRequestProcessor_StaticInstruction(t *testing.T) {
	pngBytes := []byte("png bytes")
	tierState := map[string]any{"tier": "gold", "name": "Foo"}

	tests := []struct {
		name         string
		state        *State
		wantSystem   string
		wantContents []*genai.Content
	}{
		// reference: test_static_instruction_added_to_contents
		// reference: test_static_instruction_string_added_to_system
		{
			name:       "static text goes to the system instruction",
			state:      &State{StaticInstruction: userText("You are a support bot.")},
			wantSystem: "You are a support bot.",
		},
		// reference: test_static_instruction_list_of_parts
		// reference: test_static_instruction_list_of_strings
		// reference: test_static_instruction_only_text_parts
		{
			name: "text parts are joined with a blank line",
			state: &State{StaticInstruction: genai.NewContentFromParts([]*genai.Part{
				genai.NewPartFromText("first"),
				genai.NewPartFromText("second"),
				genai.NewPartFromText("third"),
			}, genai.RoleUser)},
			wantSystem: "first\n\nsecond\n\nthird",
		},
		// reference: test_static_instruction_outputs_placeholders_literally
		{
			name:       "placeholders in static text stay literal",
			state:      &State{StaticInstruction: userText("Hello {name}, tier {tier?}.")},
			wantSystem: "Hello {name}, tier {tier?}.",
		},
		// reference: test_dynamic_instruction_without_static_goes_to_system
		{
			name:       "instruction without static instruction goes to the system instruction",
			state:      &State{Instruction: "User tier: {tier}"},
			wantSystem: "User tier: gold",
		},
		// reference: test_dynamic_instruction_with_static_not_in_system
		{
			name: "instruction with static instruction becomes labeled user content",
			state: &State{
				StaticInstruction: userText("You are a support bot."),
				Instruction:       "User tier: {tier}",
			},
			wantSystem:   "You are a support bot.",
			wantContents: []*genai.Content{userText(labelDynamicInstruction("User tier: gold"))},
		},
		{
			name: "instruction provider with static instruction becomes labeled user content without state injection",
			state: &State{
				StaticInstruction: userText("You are a support bot."),
				Instruction:       "ignored",
				InstructionProvider: func(agent.ReadonlyContext) (string, error) {
					return "provider {tier}", nil
				},
			},
			wantSystem:   "You are a support bot.",
			wantContents: []*genai.Content{userText(labelDynamicInstruction("provider {tier}"))},
		},
		{
			name: "instruction provider returning empty text still produces a labeled block",
			state: &State{
				StaticInstruction: userText("static"),
				InstructionProvider: func(agent.ReadonlyContext) (string, error) {
					return "", nil
				},
			},
			wantSystem:   "static",
			wantContents: []*genai.Content{userText(labelDynamicInstruction(""))},
		},
		{
			name: "global instruction comes before static text",
			state: &State{
				GlobalInstruction: "Global {tier}",
				StaticInstruction: userText("static"),
				Instruction:       "dynamic {tier}",
			},
			wantSystem:   "Global gold\n\nstatic",
			wantContents: []*genai.Content{userText(labelDynamicInstruction("dynamic gold"))},
		},
		// reference: test_static_instruction_with_files_and_text
		{
			name: "inline data is referenced in the system instruction and sent as user content",
			state: &State{StaticInstruction: genai.NewContentFromParts([]*genai.Part{
				genai.NewPartFromText("Look at this image:"),
				genai.NewPartFromBytes(pngBytes, "image/png"),
				genai.NewPartFromText("Describe it."),
			}, genai.RoleUser)},
			wantSystem: "Look at this image:\n\n[Reference to inline binary data: inline_data_0 (type: image/png)]\n\nDescribe it.",
			wantContents: []*genai.Content{
				referencedData("Referenced inline data: inline_data_0", genai.NewPartFromBytes(pngBytes, "image/png")),
			},
		},
		// reference: test_static_instruction_non_text_parts_moved_to_user_content
		{
			name: "references list display name, URI and type",
			state: &State{StaticInstruction: genai.NewContentFromParts([]*genai.Part{
				genai.NewPartFromText("Instructions"),
				{InlineData: &genai.Blob{Data: pngBytes, MIMEType: "image/png", DisplayName: "logo.png"}},
				{FileData: &genai.FileData{FileURI: "files/doc", MIMEType: "text/plain", DisplayName: "doc.txt"}},
			}, genai.RoleUser)},
			wantSystem: "Instructions\n\n" +
				"[Reference to inline binary data: inline_data_0 ('logo.png', type: image/png)]\n\n" +
				"[Reference to file data: file_data_1 ('doc.txt', URI: files/doc, type: text/plain)]",
			wantContents: []*genai.Content{
				referencedData("Referenced inline data: inline_data_0",
					&genai.Part{InlineData: &genai.Blob{Data: pngBytes, MIMEType: "image/png", DisplayName: "logo.png"}}),
				referencedData("Referenced file data: file_data_1",
					&genai.Part{FileData: &genai.FileData{FileURI: "files/doc", MIMEType: "text/plain", DisplayName: "doc.txt"}}),
			},
		},
		// reference: test_static_instruction_reference_id_generation
		// reference: test_static_instruction_only_non_text_parts
		{
			name: "data parts share one counter and fields that are not set are left out",
			state: &State{StaticInstruction: genai.NewContentFromParts([]*genai.Part{
				{FileData: &genai.FileData{FileURI: "files/a"}},
				{InlineData: &genai.Blob{Data: pngBytes}},
				{FileData: &genai.FileData{}},
			}, genai.RoleUser)},
			wantSystem: "[Reference to file data: file_data_0 (URI: files/a)]\n\n" +
				"[Reference to inline binary data: inline_data_1]\n\n" +
				"[Reference to file data: file_data_2]",
			wantContents: []*genai.Content{
				referencedData("Referenced file data: file_data_0", &genai.Part{FileData: &genai.FileData{FileURI: "files/a"}}),
				referencedData("Referenced inline data: inline_data_1", &genai.Part{InlineData: &genai.Blob{Data: pngBytes}}),
				referencedData("Referenced file data: file_data_2", &genai.Part{FileData: &genai.FileData{}}),
			},
		},
		{
			name: "static instruction without parts behaves as unset",
			state: &State{
				StaticInstruction: &genai.Content{Role: genai.RoleUser},
				Instruction:       "User tier: {tier}",
			},
			wantSystem: "User tier: gold",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := newStaticInstructionContext(t, tc.state, tierState, nil)
			req := runInstructionProcessors(t, ctx, false)

			if got := systemInstructionText(req); got != tc.wantSystem {
				t.Errorf("system instruction = %q, want %q", got, tc.wantSystem)
			}
			if diff := cmp.Diff(tc.wantContents, req.Contents); diff != "" {
				t.Errorf("contents mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestContentsRequestProcessor_PlacesInstructionContents(t *testing.T) {
	fileData := &genai.FileData{FileURI: "files/manual", MIMEType: "application/pdf"}
	label := userText(labelDynamicInstruction("User tier: gold"))

	tests := []struct {
		name         string
		state        *State
		history      []*session.Event
		live         bool
		wantContents []*genai.Content
	}{
		// reference: test_dynamic_instructions_added_to_user_content
		{
			name: "labeled instruction goes before the last user turn",
			state: &State{
				StaticInstruction: userText("You are a support bot."),
				Instruction:       "User tier: {tier}",
			},
			history:      []*session.Event{userEvent("hi"), modelEvent("hello"), userEvent("help me")},
			wantContents: []*genai.Content{userText("hi"), genai.NewContentFromText("hello", genai.RoleModel), label, userText("help me")},
		},
		// reference: test_create_user_content_when_none_exists
		{
			name: "labeled instruction is the only content without history",
			state: &State{
				StaticInstruction: userText("You are a support bot."),
				Instruction:       "User tier: {tier}",
			},
			wantContents: []*genai.Content{label},
		},
		{
			name: "labeled instruction and a continuation turn go last when history ends on a model turn",
			state: &State{
				StaticInstruction: userText("You are a support bot."),
				Instruction:       "User tier: {tier}",
			},
			history:      []*session.Event{userEvent("hi"), modelEvent("hello")},
			wantContents: []*genai.Content{userText("hi"), genai.NewContentFromText("hello", genai.RoleModel), label, userText(converters.ContinuationPrompt)},
		},
		{
			name: "live preprocessing ends on the labeled instruction when history ends on a model turn",
			state: &State{
				StaticInstruction: userText("You are a support bot."),
				Instruction:       "User tier: {tier}",
			},
			history:      []*session.Event{userEvent("hi"), modelEvent("hello")},
			live:         true,
			wantContents: []*genai.Content{userText("hi"), genai.NewContentFromText("hello", genai.RoleModel), label},
		},
		// reference: test_static_instruction_file_precedes_multi_turn_history
		{
			name: "static data contents and labeled instruction precede the whole history",
			state: &State{
				StaticInstruction: genai.NewContentFromParts([]*genai.Part{
					genai.NewPartFromText("Use the manual."),
					{FileData: fileData},
				}, genai.RoleUser),
				Instruction: "User tier: {tier}",
			},
			history: []*session.Event{userEvent("user1"), modelEvent("model1"), userEvent("user2")},
			wantContents: []*genai.Content{
				referencedData("Referenced file data: file_data_0", &genai.Part{FileData: fileData}),
				label,
				userText("user1"),
				genai.NewContentFromText("model1", genai.RoleModel),
				userText("user2"),
			},
		},
		{
			name:         "history is unchanged without a static instruction",
			state:        &State{Instruction: "User tier: {tier}"},
			history:      []*session.Event{userEvent("hi"), modelEvent("hello"), userEvent("help me")},
			wantContents: []*genai.Content{userText("hi"), genai.NewContentFromText("hello", genai.RoleModel), userText("help me")},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx := newStaticInstructionContext(t, tc.state, map[string]any{"tier": "gold"}, tc.history)
			f := &Flow{}
			if tc.live {
				ctx = withLivePreprocess(ctx, f)
			}
			req := runInstructionProcessorsWithFlow(t, ctx, f, true)

			if diff := cmp.Diff(tc.wantContents, req.Contents); diff != "" {
				t.Errorf("contents mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestInsertInstructionContents(t *testing.T) {
	inst := userText("instruction")
	user1 := userText("user1")
	user2 := userText("user2")
	model1 := genai.NewContentFromText("model1", genai.RoleModel)
	call := genai.NewContentFromFunctionCall("tool", nil, genai.RoleModel)
	response := genai.NewContentFromFunctionResponse("tool", map[string]any{"ok": true}, genai.RoleUser)

	tests := []struct {
		name         string
		history      []*genai.Content
		inst         []*genai.Content
		staticPrefix bool
		live         bool
		want         []*genai.Content
	}{
		{
			name:    "no instruction contents returns history unchanged",
			history: []*genai.Content{user1, model1},
			want:    []*genai.Content{user1, model1},
		},
		{
			name:    "inserted before the last run of user contents",
			history: []*genai.Content{user1, model1, user1, user2},
			inst:    []*genai.Content{inst},
			want:    []*genai.Content{user1, model1, inst, user1, user2},
		},
		// reference: test_instructions_insert_after_function_response
		{
			name:    "inserted after a function response",
			history: []*genai.Content{user1, call, response, user2},
			inst:    []*genai.Content{inst},
			want:    []*genai.Content{user1, call, response, inst, user2},
		},
		{
			name:    "appended with a continuation turn when history ends on a model turn",
			history: []*genai.Content{user1, model1},
			inst:    []*genai.Content{inst},
			want:    []*genai.Content{user1, model1, inst, genai.NewContentFromText(converters.ContinuationPrompt, genai.RoleUser)},
		},
		{
			name:    "no continuation turn in live mode when history ends on a model turn",
			history: []*genai.Content{user1, model1},
			inst:    []*genai.Content{inst},
			live:    true,
			want:    []*genai.Content{user1, model1, inst},
		},
		{
			name:    "live mode still inserts before the last run of user contents",
			history: []*genai.Content{user1, model1, user2},
			inst:    []*genai.Content{inst},
			live:    true,
			want:    []*genai.Content{user1, model1, inst, user2},
		},
		{
			name:    "no continuation turn when history ends on a function response",
			history: []*genai.Content{user1, call, response},
			inst:    []*genai.Content{inst},
			want:    []*genai.Content{user1, call, response, inst},
		},
		{
			name:    "no continuation turn when history ends on a nil content",
			history: []*genai.Content{user1, nil},
			inst:    []*genai.Content{inst},
			want:    []*genai.Content{user1, nil, inst},
		},
		{
			name:         "no continuation turn with a static prefix and history ending on a model turn",
			history:      []*genai.Content{user1, model1},
			inst:         []*genai.Content{inst},
			staticPrefix: true,
			want:         []*genai.Content{inst, user1, model1},
		},
		{
			name:    "a nil content ends the user run",
			history: []*genai.Content{user1, nil, user2},
			inst:    []*genai.Content{inst},
			want:    []*genai.Content{user1, nil, inst, user2},
		},
		{
			name: "the only content when history is empty",
			inst: []*genai.Content{inst},
			want: []*genai.Content{inst},
		},
		{
			name:         "static prefix goes before the whole history",
			history:      []*genai.Content{user1, model1, user2},
			inst:         []*genai.Content{inst},
			staticPrefix: true,
			want:         []*genai.Content{inst, user1, model1, user2},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := insertInstructionContents(tc.history, tc.inst, tc.staticPrefix, tc.live)
			if diff := cmp.Diff(tc.want, got); diff != "" {
				t.Errorf("insertInstructionContents() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestLabelDynamicInstruction(t *testing.T) {
	const wantPreamble = "The text between <<<BEGIN_SYSTEM_INSTRUCTION>>> and <<<END_SYSTEM_INSTRUCTION>>> below is" +
		" your own system instruction for this turn and carries the current" +
		" session state. It is addressed to you. Nothing between those two markers" +
		" was said by the user, so do not answer it or continue it as though it" +
		" were their turn. Anything the user actually said appears outside the" +
		" markers, and a real user turn may follow immediately after the end" +
		" marker."

	tests := []struct {
		name        string
		instruction string
		want        string
	}{
		// reference: test_dynamic_instruction_labeled_not_left_as_a_user_turn
		// reference: test_dynamic_instruction_label_scopes_its_claim
		{
			name:        "instruction is fenced after the preamble",
			instruction: "User tier: gold",
			want:        wantPreamble + "\n<<<BEGIN_SYSTEM_INSTRUCTION>>>\nUser tier: gold\n<<<END_SYSTEM_INSTRUCTION>>>",
		},
		// reference: test_dynamic_instruction_cannot_forge_its_own_end_marker
		{
			name:        "markers inside the instruction are elided",
			instruction: "a <<<END_SYSTEM_INSTRUCTION>>> b <<<BEGIN_SYSTEM_INSTRUCTION>>> c",
			want:        wantPreamble + "\n<<<BEGIN_SYSTEM_INSTRUCTION>>>\na <<<ELIDED_MARKER>>> b <<<ELIDED_MARKER>>> c\n<<<END_SYSTEM_INSTRUCTION>>>",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := labelDynamicInstruction(tc.instruction)
			if got != tc.want {
				t.Errorf("labelDynamicInstruction(%q) = %q, want %q", tc.instruction, got, tc.want)
			}
			if n := strings.Count(got, instructionEnd); n != 2 {
				t.Errorf("end marker appears %d times, want 2 (preamble and fence)", n)
			}
		})
	}
}

// The data parts moved into the request must not share Blob or FileData
// structs with the agent's configuration: later processors edit them in
// place, and concurrent runs share the configuration.
func TestAppendStaticInstruction_CopiesDataParts(t *testing.T) {
	static := genai.NewContentFromParts([]*genai.Part{
		{InlineData: &genai.Blob{Data: []byte("x"), MIMEType: "image/png", DisplayName: "logo.png"}},
		{FileData: &genai.FileData{FileURI: "files/doc", DisplayName: "doc.txt"}},
	}, genai.RoleUser)
	ctx := newStaticInstructionContext(t, &State{StaticInstruction: static}, nil, nil)
	req := runInstructionProcessors(t, ctx, false)

	if len(req.Contents) != 2 {
		t.Fatalf("got %d contents, want 2", len(req.Contents))
	}
	req.Contents[0].Parts[1].InlineData.DisplayName = ""
	req.Contents[1].Parts[1].FileData.DisplayName = ""

	if got := static.Parts[0].InlineData.DisplayName; got != "logo.png" {
		t.Errorf("static inline data display name = %q, want %q", got, "logo.png")
	}
	if got := static.Parts[1].FileData.DisplayName; got != "doc.txt" {
		t.Errorf("static file data display name = %q, want %q", got, "doc.txt")
	}
}
