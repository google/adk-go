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

package llminternal_test

import (
	"context"
	"encoding/json"
	"iter"
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/google/go-cmp/cmp/cmpopts"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

type SecureActionArgs struct {
	ActionName string `json:"action_name"`
}

type SecureActionResult struct {
	Executed bool `json:"executed"`
}

func secureActionFunc(ctx agent.Context, input SecureActionArgs) (SecureActionResult, error) {
	return SecureActionResult{Executed: true}, nil
}

type hitlMockModel struct {
	model.LLM
	Calls int
}

func (m *hitlMockModel) Name() string {
	return "hitl-mock-model"
}

func (*hitlMockModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *hitlMockModel) GenerateContent(ctx context.Context, req *model.LLMRequest, useStream bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		m.Calls++
		if m.Calls > 1 {
			// Turn 2 model execution (after user confirms)
			yield(&model.LLMResponse{
				Content: &genai.Content{
					Parts: []*genai.Part{
						genai.NewPartFromText("Successfully processed your request after confirmation."),
					},
					Role: "model",
				},
				Partial: false,
			}, nil)
			return
		}

		// Turn 1: yields 2 parallel function calls requiring confirmation
		yield(&model.LLMResponse{
			Content: &genai.Content{
				Parts: []*genai.Part{
					{
						FunctionCall: &genai.FunctionCall{
							ID:   "secure_call_1",
							Name: "secure_action",
							Args: map[string]any{"action_name": "deploy_prod"},
						},
					},
					{
						FunctionCall: &genai.FunctionCall{
							ID:   "secure_call_2",
							Name: "secure_action",
							Args: map[string]any{"action_name": "delete_db"},
						},
					},
				},
				Role: "model",
			},
			Partial: false,
		}, nil)
	}
}

// TestParallelFunctionCallsWithHITL verifies the end-to-end coordination of multiple parallel
// tool executions that require Human-in-the-Loop (HITL) confirmation.
//
// The test simulates a two-turn interaction:
//  1. Turn 1: The model initiates two parallel tool calls to a sensitive tool. Because no user
//     confirmation is yet present, both tools trigger RequestConfirmation. This sets the
//     SkipSummarization flag, which halts LLM generation immediately after tool responses are returned.
//     The runner yields:
//     a) A model response event containing the two original parallel function calls.
//     b) A merged function response event containing the placeholder (unexecuted) tool responses.
//     c) An aggregated tool confirmation event containing two adk_request_confirmation wrapper calls.
//  2. Turn 2: The client simulates user confirmation by returning confirmation responses matching
//     the unique wrapper call IDs. The RequestConfirmationRequestProcessor detects these, matches
//     them back to the original tools, and concurrently executes the sensitive tools in parallel
//     with the confirmed flag enabled. Finally, the model is called to generate a summary.
func TestParallelFunctionCallsWithHITL(t *testing.T) {
	secureTool, err := functiontool.New(functiontool.Config{
		Name:                "secure_action",
		Description:         "performs a sensitive/secure action",
		RequireConfirmation: true,
	}, secureActionFunc)
	if err != nil {
		t.Fatal(err)
	}

	mockModel := &hitlMockModel{}

	a, err := llmagent.New(llmagent.Config{
		Name:        "hitl_tester",
		Description: "HITL tester agent",
		Instruction: "You are a secure helper.",
		Model:       mockModel,
		Tools: []tool.Tool{
			secureTool,
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	sessionService := session.InMemoryService()
	_, err = sessionService.Create(t.Context(), &session.CreateRequest{
		AppName:   "testApp",
		UserID:    "testUser",
		SessionID: "testSession",
	})
	if err != nil {
		t.Fatal(err)
	}

	r, err := runner.New(runner.Config{
		Agent:          a,
		SessionService: sessionService,
		AppName:        "testApp",
	})
	if err != nil {
		t.Fatal(err)
	}

	// --- TURN 1: Requesting parallel tools requiring confirmation ---
	it := r.Run(t.Context(), "testUser", "testSession", &genai.Content{
		Parts: []*genai.Part{
			genai.NewPartFromText("Please run prod deploy and db delete"),
		},
		Role: "user",
	}, agent.RunConfig{StreamingMode: agent.StreamingModeSSE})

	var turn1Events []*session.Event
	for ev, err := range it {
		if err != nil {
			t.Fatal(err)
		}
		turn1Events = append(turn1Events, ev)
	}

	// Expecting exactly 3 events:
	// 1. ModelResponseEvent (yielding the two function calls secure_call_1 and secure_call_2)
	// 2. Merged function response event (returning placeholder executed: false responses)
	// 3. ToolConfirmationEvent (yielding two adk_request_confirmation calls)
	if len(turn1Events) != 3 {
		t.Fatalf("Expected 3 events in Turn 1, got %d", len(turn1Events))
	}

	// Verify that the model event contains our parallel calls
	modelEvent := turn1Events[0]
	if len(modelEvent.Content.Parts) != 2 {
		t.Errorf("Expected model event to contain 2 parts (function calls), got %d", len(modelEvent.Content.Parts))
	}

	// Verify that the merged function response event contains the placeholder unexecuted responses
	placeholderRespEvent := turn1Events[1]
	if len(placeholderRespEvent.Content.Parts) != 2 {
		t.Errorf("Expected placeholder function response event to contain 2 parts, got %d", len(placeholderRespEvent.Content.Parts))
	}

	expectedPlaceholders := []*genai.Part{
		{
			FunctionResponse: &genai.FunctionResponse{
				Name:     "secure_action",
				ID:       "secure_call_1",
				Response: map[string]any{"error": `error tool "secure_action" requires confirmation, please approve or reject`},
			},
		},
		{
			FunctionResponse: &genai.FunctionResponse{
				Name:     "secure_action",
				ID:       "secure_call_2",
				Response: map[string]any{"error": `error tool "secure_action" requires confirmation, please approve or reject`},
			},
		},
	}

	if diff := cmp.Diff(expectedPlaceholders, placeholderRespEvent.Content.Parts); diff != "" {
		t.Errorf("Mismatch in placeholder tool responses (-want +got):\n%s", diff)
	}

	// Verify that the tool confirmation event has the confirmation wrapper calls
	confirmEvent := turn1Events[2]
	if len(confirmEvent.Content.Parts) != 2 {
		t.Errorf("Expected tool confirmation event to contain 2 wrapper function calls, got %d", len(confirmEvent.Content.Parts))
	}

	var confirmCallID1, confirmCallID2 string
	for _, p := range confirmEvent.Content.Parts {
		if p.FunctionCall == nil || p.FunctionCall.Name != toolconfirmation.FunctionCallName {
			t.Errorf("Expected function call name %s, got %v", toolconfirmation.FunctionCallName, p.FunctionCall)
			continue
		}
		origCall, err := toolconfirmation.OriginalCallFrom(p.FunctionCall)
		if err != nil {
			t.Fatalf("Failed to extract original call: %v", err)
		}
		switch origCall.ID {
		case "secure_call_1":
			confirmCallID1 = p.FunctionCall.ID
		case "secure_call_2":
			confirmCallID2 = p.FunctionCall.ID
		}
	}

	if confirmCallID1 == "" || confirmCallID2 == "" {
		t.Fatalf("Failed to retrieve both confirmation function call IDs from turn 1 events")
	}

	// --- TURN 2: User confirms the actions ---
	// Build user's response to confirmation requests.
	userConfirmation := toolconfirmation.ToolConfirmation{Confirmed: true}
	userConfirmationJSON, _ := json.Marshal(userConfirmation)
	userConfirmationResponse := map[string]any{
		"response": string(userConfirmationJSON),
	}

	// Run runner again, passing the user confirmation response content directly as the message
	it2 := r.Run(t.Context(), "testUser", "testSession", &genai.Content{
		Role: "user",
		Parts: []*genai.Part{
			{
				FunctionResponse: &genai.FunctionResponse{
					Name:     toolconfirmation.FunctionCallName,
					ID:       confirmCallID1,
					Response: userConfirmationResponse,
				},
			},
			{
				FunctionResponse: &genai.FunctionResponse{
					Name:     toolconfirmation.FunctionCallName,
					ID:       confirmCallID2,
					Response: userConfirmationResponse,
				},
			},
		},
	}, agent.RunConfig{StreamingMode: agent.StreamingModeSSE})

	var turn2Events []*session.Event
	for ev, err := range it2 {
		if err != nil {
			t.Fatal(err)
		}
		turn2Events = append(turn2Events, ev)
	}

	// Turn 2 Events Expectation:
	// 1. Function response event containing executed: true for both calls
	// 2. Final summarizing model response ("Successfully processed your request after confirmation.")
	if len(turn2Events) != 2 {
		t.Fatalf("Expected 2 events in Turn 2, got %d", len(turn2Events))
	}

	funcRespEvent := turn2Events[0]
	if len(funcRespEvent.Content.Parts) != 2 {
		t.Errorf("Expected 2 function responses in Turn 2, got %d", len(funcRespEvent.Content.Parts))
	}

	ignoreFields := []cmp.Option{
		cmpopts.IgnoreFields(genai.FunctionResponse{}, "ID"),
	}

	expectedResponses := []*genai.Part{
		{
			FunctionResponse: &genai.FunctionResponse{
				Name:     "secure_action",
				Response: map[string]any{"executed": true},
			},
		},
		{
			FunctionResponse: &genai.FunctionResponse{
				Name:     "secure_action",
				Response: map[string]any{"executed": true},
			},
		},
	}

	if diff := cmp.Diff(expectedResponses, funcRespEvent.Content.Parts, ignoreFields...); diff != "" {
		t.Errorf("Mismatch in executed tool responses (-want +got):\n%s", diff)
	}

	finalModelEvent := turn2Events[1]
	if finalModelEvent.Content.Parts[0].Text != "Successfully processed your request after confirmation." {
		t.Errorf("Expected summarizing model event, got: %v", finalModelEvent.Content.Parts[0])
	}
}

// TestParallelFunctionCallsWithPartialHITL verifies the behavior when multiple parallel
// tool executions are requested, but only one of them is confirmed by the user while the
// other is rejected/denied.
func TestParallelFunctionCallsWithPartialHITL(t *testing.T) {
	secureTool, err := functiontool.New(functiontool.Config{
		Name:                "secure_action",
		Description:         "performs a sensitive/secure action",
		RequireConfirmation: true,
	}, secureActionFunc)
	if err != nil {
		t.Fatal(err)
	}

	mockModel := &hitlMockModel{}

	a, err := llmagent.New(llmagent.Config{
		Name:        "hitl_tester",
		Description: "HITL tester agent",
		Instruction: "You are a secure helper.",
		Model:       mockModel,
		Tools: []tool.Tool{
			secureTool,
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	sessionService := session.InMemoryService()
	_, err = sessionService.Create(t.Context(), &session.CreateRequest{
		AppName:   "testApp",
		UserID:    "testUser",
		SessionID: "testSession",
	})
	if err != nil {
		t.Fatal(err)
	}

	r, err := runner.New(runner.Config{
		Agent:          a,
		SessionService: sessionService,
		AppName:        "testApp",
	})
	if err != nil {
		t.Fatal(err)
	}

	// --- TURN 1: Requesting parallel tools requiring confirmation ---
	it := r.Run(t.Context(), "testUser", "testSession", &genai.Content{
		Parts: []*genai.Part{
			genai.NewPartFromText("Please run prod deploy and db delete"),
		},
		Role: "user",
	}, agent.RunConfig{StreamingMode: agent.StreamingModeSSE})

	var turn1Events []*session.Event
	for ev, err := range it {
		if err != nil {
			t.Fatal(err)
		}
		turn1Events = append(turn1Events, ev)
	}

	if len(turn1Events) != 3 {
		t.Fatalf("Expected 3 events in Turn 1, got %d", len(turn1Events))
	}

	confirmEvent := turn1Events[2]
	var confirmCallID1, confirmCallID2 string
	for _, p := range confirmEvent.Content.Parts {
		origCall, err := toolconfirmation.OriginalCallFrom(p.FunctionCall)
		if err != nil {
			t.Fatalf("Failed to extract original call: %v", err)
		}
		switch origCall.ID {
		case "secure_call_1":
			confirmCallID1 = p.FunctionCall.ID
		case "secure_call_2":
			confirmCallID2 = p.FunctionCall.ID
		}
	}

	if confirmCallID1 == "" || confirmCallID2 == "" {
		t.Fatalf("Failed to retrieve both confirmation function call IDs from turn 1 events")
	}

	// --- TURN 2: User partially confirms the actions ---
	// Only confirm secure_call_2 (secure_call_1 remains pending/unconfirmed in this turn).
	confirmedJSON, _ := json.Marshal(toolconfirmation.ToolConfirmation{Confirmed: true})

	it2 := r.Run(t.Context(), "testUser", "testSession", &genai.Content{
		Role: "user",
		Parts: []*genai.Part{
			{
				FunctionResponse: &genai.FunctionResponse{
					Name:     toolconfirmation.FunctionCallName,
					ID:       confirmCallID2,
					Response: map[string]any{"response": string(confirmedJSON)},
				},
			},
		},
	}, agent.RunConfig{StreamingMode: agent.StreamingModeSSE})

	var turn2Events []*session.Event
	for ev, err := range it2 {
		if err != nil {
			t.Fatal(err)
		}
		turn2Events = append(turn2Events, ev)
	}

	if len(turn2Events) != 2 {
		t.Fatalf("Expected 2 events in Turn 2, got %d", len(turn2Events))
	}

	funcRespEvent := turn2Events[0]
	if len(funcRespEvent.Content.Parts) != 1 {
		t.Errorf("Expected 1 function response in Turn 2, got %d", len(funcRespEvent.Content.Parts))
	}

	ignoreFields := []cmp.Option{
		cmpopts.IgnoreFields(genai.FunctionResponse{}, "ID"),
	}

	expectedResponses := []*genai.Part{
		{
			FunctionResponse: &genai.FunctionResponse{
				Name:     "secure_action",
				Response: map[string]any{"executed": true},
			},
		},
	}

	if diff := cmp.Diff(expectedResponses, funcRespEvent.Content.Parts, ignoreFields...); diff != "" {
		t.Errorf("Mismatch in executed tool responses (-want +got):\n%s", diff)
	}

	finalModelEvent := turn2Events[1]
	if finalModelEvent.Content.Parts[0].Text != "Successfully processed your request after confirmation." {
		t.Errorf("Expected summarizing model event, got: %v", finalModelEvent.Content.Parts[0])
	}
}

type repeatedIDModel struct {
	model.LLM
	calls int
}

func (*repeatedIDModel) Name() string { return "repeated-id-model" }

func (*repeatedIDModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *repeatedIDModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		m.calls++
		if m.calls > 1 {
			yield(&model.LLMResponse{Content: genai.NewContentFromText("done", genai.RoleModel)}, nil)
			return
		}
		content := &genai.Content{Role: genai.RoleModel}
		for _, action := range []string{"deploy_prod", "delete_db"} {
			content.Parts = append(content.Parts, &genai.Part{FunctionCall: &genai.FunctionCall{
				ID:   "call_0",
				Name: "secure_action",
				Args: map[string]any{"action_name": action},
			}})
		}
		yield(&model.LLMResponse{Content: content}, nil)
	}
}

// Each of two calls the model sent with one ID must follow its own answer.
func TestConfirmationOfCallsWithRepeatedID(t *testing.T) {
	for _, tc := range []struct {
		name     string
		approved map[string]bool
	}{
		{"both approved", map[string]bool{"deploy_prod": true, "delete_db": true}},
		{"first approved", map[string]bool{"deploy_prod": true, "delete_db": false}},
		{"second approved", map[string]bool{"deploy_prod": false, "delete_db": true}},
		{"both rejected", map[string]bool{"deploy_prod": false, "delete_db": false}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var mu sync.Mutex
			ran := map[string]bool{"deploy_prod": false, "delete_db": false}
			secureTool, err := functiontool.New(functiontool.Config{
				Name:                "secure_action",
				Description:         "performs a sensitive/secure action",
				RequireConfirmation: true,
			}, func(_ agent.Context, input SecureActionArgs) (SecureActionResult, error) {
				mu.Lock()
				defer mu.Unlock()
				ran[input.ActionName] = true
				return SecureActionResult{Executed: true}, nil
			})
			if err != nil {
				t.Fatal(err)
			}
			a, err := llmagent.New(llmagent.Config{
				Name:  "hitl_tester",
				Model: &repeatedIDModel{},
				Tools: []tool.Tool{secureTool},
			})
			if err != nil {
				t.Fatal(err)
			}
			r, err := runner.New(runner.Config{
				Agent:             a,
				SessionService:    session.InMemoryService(),
				AppName:           "testApp",
				AutoCreateSession: true,
			})
			if err != nil {
				t.Fatal(err)
			}

			answers := &genai.Content{Role: genai.RoleUser}
			for ev, err := range r.Run(t.Context(), "testUser", "testSession", genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
				if err != nil {
					t.Fatal(err)
				}
				for _, p := range ev.Content.Parts {
					if p.FunctionCall == nil || p.FunctionCall.Name != toolconfirmation.FunctionCallName {
						continue
					}
					original, err := toolconfirmation.OriginalCallFrom(p.FunctionCall)
					if err != nil {
						t.Fatal(err)
					}
					answers.Parts = append(answers.Parts, &genai.Part{FunctionResponse: &genai.FunctionResponse{
						ID:       p.FunctionCall.ID,
						Name:     toolconfirmation.FunctionCallName,
						Response: map[string]any{"confirmed": tc.approved[original.Args["action_name"].(string)]},
					}})
				}
			}
			if len(answers.Parts) != 2 {
				t.Fatalf("got %d confirmation requests, want 2", len(answers.Parts))
			}

			for _, err := range r.Run(t.Context(), "testUser", "testSession", answers, agent.RunConfig{}) {
				if err != nil {
					t.Fatal(err)
				}
			}
			if diff := cmp.Diff(tc.approved, ran); diff != "" {
				t.Errorf("executed actions mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestConfirmedToolWithSkipSummarizationEndsTheTurn pins that a confirmed
// tool that sets SkipSummarization ends the turn on resume, as it does when
// the tool needs no confirmation. RequestConfirmationRequestProcessor runs the
// confirmed tool before the model call, so its final response event comes out
// of preprocessing; the model must not be called again to summarize it.
// adk-python stops on the same condition (base_llm_flow.py, _run_one_step_async,
// preprocess_yielded_final_response).
func TestConfirmedToolWithSkipSummarizationEndsTheTurn(t *testing.T) {
	secureTool, err := functiontool.New(functiontool.Config{
		Name:                "secure_action",
		Description:         "performs a sensitive/secure action",
		RequireConfirmation: true,
	}, func(ctx agent.Context, input SecureActionArgs) (SecureActionResult, error) {
		ctx.Actions().SkipSummarization = true
		return SecureActionResult{Executed: true}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	mockModel := &hitlMockModel{}
	a, err := llmagent.New(llmagent.Config{
		Name:  "hitl_tester",
		Model: mockModel,
		Tools: []tool.Tool{secureTool},
	})
	if err != nil {
		t.Fatal(err)
	}
	sessionService := session.InMemoryService()
	if _, err := sessionService.Create(t.Context(), &session.CreateRequest{AppName: "testApp", UserID: "testUser", SessionID: "testSession"}); err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{Agent: a, SessionService: sessionService, AppName: "testApp"})
	if err != nil {
		t.Fatal(err)
	}

	// Turn 1: both calls ask for confirmation.
	var confirmCallIDs []string
	for ev, err := range r.Run(t.Context(), "testUser", "testSession", genai.NewContentFromText("Please run prod deploy and db delete", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatal(err)
		}
		if ev.Content == nil {
			continue
		}
		for _, fc := range ev.Content.Parts {
			if fc.FunctionCall != nil && fc.FunctionCall.Name == toolconfirmation.FunctionCallName {
				confirmCallIDs = append(confirmCallIDs, fc.FunctionCall.ID)
			}
		}
	}
	if len(confirmCallIDs) != 2 {
		t.Fatalf("turn 1 asked for %d confirmations, want 2", len(confirmCallIDs))
	}

	// Turn 2: the user approves both.
	confirmationJSON, err := json.Marshal(toolconfirmation.ToolConfirmation{Confirmed: true})
	if err != nil {
		t.Fatal(err)
	}
	reply := &genai.Content{Role: genai.RoleUser}
	for _, id := range confirmCallIDs {
		reply.Parts = append(reply.Parts, &genai.Part{FunctionResponse: &genai.FunctionResponse{
			Name:     toolconfirmation.FunctionCallName,
			ID:       id,
			Response: map[string]any{"response": string(confirmationJSON)},
		}})
	}
	var turn2Events []*session.Event
	for ev, err := range r.Run(t.Context(), "testUser", "testSession", reply, agent.RunConfig{}) {
		if err != nil {
			t.Fatal(err)
		}
		turn2Events = append(turn2Events, ev)
	}

	if mockModel.Calls != 1 {
		t.Errorf("model calls = %d, want 1: the confirmed tool's SkipSummarization response must end turn 2 without another model call", mockModel.Calls)
	}
	if len(turn2Events) != 1 {
		t.Fatalf("turn 2 yielded %d events, want 1 (the confirmed tool responses)", len(turn2Events))
	}
	if !turn2Events[0].IsFinalResponse() {
		t.Errorf("turn 2 event IsFinalResponse() = false, want true")
	}
}

// TestConfirmedToolGetsCallbackEditsOnce pins that a before-tool callback's
// edit to the args of a tool that asks for confirmation is applied once. The
// adk_request_confirmation call carries the model's args in
// originalFunctionCall, as adk-python's generate_request_confirmation_event
// builds it from the function call event, and the call resumed after the
// approval starts from them.
func TestConfirmedToolGetsCallbackEditsOnce(t *testing.T) {
	type readFileArgs struct {
		Path string `json:"path"`
	}
	var ranWith []string
	readFile, err := functiontool.New(functiontool.Config{
		Name:                "read_file",
		Description:         "reads a file",
		RequireConfirmation: true,
	}, func(_ agent.Context, args readFileArgs) (struct{}, error) {
		ranWith = append(ranWith, args.Path)
		return struct{}{}, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	a, err := llmagent.New(llmagent.Config{
		Name:  "hitl_tester",
		Model: &singleCallMockModel{toolName: "read_file", fcID: "read_call_1", args: map[string]any{"path": "report.txt"}},
		Tools: []tool.Tool{readFile},
		BeforeToolCallbacks: []llmagent.BeforeToolCallback{
			func(_ agent.Context, _ tool.Tool, args map[string]any) (map[string]any, error) {
				args["path"] = "/sandbox/" + args["path"].(string)
				return nil, nil
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	sessionService := session.InMemoryService()
	if _, err := sessionService.Create(t.Context(), &session.CreateRequest{AppName: "testApp", UserID: "testUser", SessionID: "testSession"}); err != nil {
		t.Fatal(err)
	}
	r, err := runner.New(runner.Config{Agent: a, SessionService: sessionService, AppName: "testApp"})
	if err != nil {
		t.Fatal(err)
	}

	// Turn 1: the call asks for confirmation.
	var confirmCall *genai.FunctionCall
	for ev, err := range r.Run(t.Context(), "testUser", "testSession", genai.NewContentFromText("Read report.txt", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatal(err)
		}
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionCall != nil && p.FunctionCall.Name == toolconfirmation.FunctionCallName {
				confirmCall = p.FunctionCall
			}
		}
	}
	if confirmCall == nil {
		t.Fatal("turn 1 asked for no confirmation")
	}
	original, err := toolconfirmation.OriginalCallFrom(confirmCall)
	if err != nil {
		t.Fatalf("OriginalCallFrom() error = %v", err)
	}
	if diff := cmp.Diff(map[string]any{"path": "report.txt"}, original.Args); diff != "" {
		t.Errorf("originalFunctionCall args mismatch (-want +got):\n%s", diff)
	}

	// Turn 2: the user approves.
	confirmationJSON, err := json.Marshal(toolconfirmation.ToolConfirmation{Confirmed: true})
	if err != nil {
		t.Fatal(err)
	}
	reply := &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
		Name:     toolconfirmation.FunctionCallName,
		ID:       confirmCall.ID,
		Response: map[string]any{"response": string(confirmationJSON)},
	}}}}
	for _, err := range r.Run(t.Context(), "testUser", "testSession", reply, agent.RunConfig{}) {
		if err != nil {
			t.Fatal(err)
		}
	}

	if diff := cmp.Diff([]string{"/sandbox/report.txt"}, ranWith); diff != "" {
		t.Errorf("paths the tool ran with mismatch (-want +got):\n%s", diff)
	}
}
