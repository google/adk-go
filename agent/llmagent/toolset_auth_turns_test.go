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

package llmagent_test

import (
	"maps"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/credentialservice"
	"google.golang.org/adk/v2/exp/authflow"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/toolauth"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

// tsaNamedCalls returns the function calls named name in events.
func tsaNamedCalls(events []*session.Event, name string) []*genai.FunctionCall {
	var calls []*genai.FunctionCall
	for _, ev := range events {
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionCall != nil && p.FunctionCall.Name == name {
				calls = append(calls, p.FunctionCall)
			}
		}
	}
	return calls
}

// tsaNamedResponses returns the function responses named name in events.
func tsaNamedResponses(events []*session.Event, name string) []*genai.FunctionResponse {
	var responses []*genai.FunctionResponse
	for _, ev := range events {
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionResponse != nil && p.FunctionResponse.Name == name {
				responses = append(responses, p.FunctionResponse)
			}
		}
	}
	return responses
}

// tsaRequestFor returns the adk_request_credential call in events whose
// functionCallId is target, or nil.
func tsaRequestFor(t *testing.T, events []*session.Event, target string) *genai.FunctionCall {
	t.Helper()
	for _, call := range tsaRequests(events) {
		if tsaRequestArgs(t, call).FunctionCallID == target {
			return call
		}
	}
	return nil
}

// tsaCredentialPart answers call with the requested config carrying exchanged
// as its exchanged credential.
func tsaCredentialPart(call *genai.FunctionCall, exchanged map[string]any) *genai.Part {
	resp := maps.Clone(call.Args["authConfig"].(map[string]any))
	resp["exchangedAuthCredential"] = exchanged
	return &genai.Part{FunctionResponse: &genai.FunctionResponse{
		ID: call.ID, Name: toolauth.RequestCredentialFunctionCallName, Response: resp,
	}}
}

// tsaApprovalPart approves the adk_request_confirmation call with ID id.
func tsaApprovalPart(id string) *genai.Part {
	return &genai.Part{FunctionResponse: &genai.FunctionResponse{
		ID: id, Name: toolconfirmation.FunctionCallName, Response: map[string]any{"confirmed": true},
	}}
}

func tsaBearer(token string) map[string]any {
	return map[string]any{"authType": "http", "http": map[string]any{
		"scheme": "bearer", "credentials": map[string]any{"token": token},
	}}
}

func tsaAPIKeyCredential(key string) map[string]any {
	return map[string]any{"authType": "apiKey", "apiKey": key}
}

func tsaUserParts(parts ...*genai.Part) *genai.Content {
	return &genai.Content{Role: genai.RoleUser, Parts: parts}
}

// mustRun returns the events of one run of r and fails t when the run fails.
func (r *tsaRunner) mustRun(content *genai.Content) []*session.Event {
	r.t.Helper()
	events, err := r.run(content)
	if err != nil {
		r.t.Fatalf("run: %v", err)
	}
	return events
}

func tsaBearerConfig(key string) func(int) *toolauth.Config {
	return func(int) *toolauth.Config {
		return &toolauth.Config{AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeHTTP, Scheme: "bearer"}, CredentialKey: key}
	}
}

var tsaToolCredential2 = &toolauth.Config{
	AuthScheme:    toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-Tool-2"},
	CredentialKey: "tool-key-2",
}

var tsaLongRunningCredential = &toolauth.Config{
	AuthScheme:    toolauth.Scheme{Type: toolauth.SchemeTypeAPIKey, In: "header", Name: "X-Long"},
	CredentialKey: "long-key",
}

// tsaNeedCredential reports stop when a tool has to wait for cfg's
// credential, with the result to return while it waits. Once the tool has
// the credential, it records doneKey in state so a later run of the same
// call does not ask again.
func tsaNeedCredential(ctx agent.Context, doneKey string, cfg *toolauth.Config) (result map[string]any, stop bool, err error) {
	if _, err := ctx.State().Get(doneKey); err == nil {
		return nil, false, nil
	}
	cred, err := authflow.GetAuthResponse(ctx, cfg)
	if err != nil {
		return nil, true, err
	}
	if cred == nil {
		return map[string]any{"status": "pending_auth"}, true, authflow.RequestCredential(ctx, cfg)
	}
	return nil, false, ctx.State().Set(doneKey, true)
}

// tsaTwoCredentialTool returns plain_auth, which asks for tsaToolCredential
// and then for tsaToolCredential2 before it runs.
func tsaTwoCredentialTool(t *testing.T) tool.Tool {
	t.Helper()
	plain, err := functiontool.New(functiontool.Config{
		Name:        "plain_auth",
		Description: "Needs two tool credentials in sequence.",
	}, func(ctx agent.Context, _ struct{}) (map[string]any, error) {
		if result, stop, err := tsaNeedCredential(ctx, "plain_auth_done", tsaToolCredential); stop || err != nil {
			return result, err
		}
		if result, stop, err := tsaNeedCredential(ctx, "plain_auth_done_2", tsaToolCredential2); stop || err != nil {
			return result, err
		}
		return map[string]any{"status": "plain_ran"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New(plain_auth): %v", err)
	}
	return plain
}

// tsaCredentialTool returns a tool named name that asks for cfg's credential
// and, once it has it, runs and returns {"status": "ran"}, and the counter of
// its runs with the credential.
func tsaCredentialTool(t *testing.T, name string, cfg *toolauth.Config) (tool.Tool, *atomic.Int32) {
	t.Helper()
	runs := &atomic.Int32{}
	tl, err := functiontool.New(functiontool.Config{
		Name:        name,
		Description: "Needs a tool credential.",
	}, func(ctx agent.Context, _ struct{}) (map[string]any, error) {
		cred, err := authflow.GetAuthResponse(ctx, cfg)
		if err != nil {
			return nil, err
		}
		if cred == nil {
			return map[string]any{"status": "pending_auth"}, authflow.RequestCredential(ctx, cfg)
		}
		runs.Add(1)
		return map[string]any{"status": "ran"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New(%s): %v", name, err)
	}
	return tl, runs
}

// tsaLongRunningGated returns gated_lr, a long-running tool that needs a
// confirmation and returns no result, so no response records that it ran,
// and the counter of its runs.
func tsaLongRunningGated(t *testing.T) (tool.Tool, *atomic.Int32) {
	t.Helper()
	runs := &atomic.Int32{}
	gated, err := functiontool.New(functiontool.Config{
		Name:                "gated_lr",
		Description:         "Long-running, needs confirmation.",
		RequireConfirmation: true,
		IsLongRunning:       true,
	}, func(agent.Context, struct{}) (map[string]any, error) {
		runs.Add(1)
		return nil, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New(gated_lr): %v", err)
	}
	return gated, runs
}

// tsaLongRunningAuth returns long_auth, a long-running tool that asks for
// tsaLongRunningCredential and, once it has it, returns no result, so no
// response records that it ran, and the counter of its runs with the
// credential.
func tsaLongRunningAuth(t *testing.T) (tool.Tool, *atomic.Int32) {
	t.Helper()
	runs := &atomic.Int32{}
	long, err := functiontool.New(functiontool.Config{
		Name:          "long_auth",
		Description:   "Long-running, needs a tool credential.",
		IsLongRunning: true,
	}, func(ctx agent.Context, _ struct{}) (map[string]any, error) {
		cred, err := authflow.GetAuthResponse(ctx, tsaLongRunningCredential)
		if err != nil {
			return nil, err
		}
		if cred == nil {
			return map[string]any{"status": "pending_auth"}, authflow.RequestCredential(ctx, tsaLongRunningCredential)
		}
		runs.Add(1)
		return nil, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New(long_auth): %v", err)
	}
	return long, runs
}

// newTsaLongRunningRunner returns a runner without a credential service whose
// agent has tools and the strict_calendar toolset, which needs a bearer
// sign-in and holds one unrelated tool. The model calls the tools named in
// toolNames in one turn, with call IDs "call-" plus the name, and then
// replies with text.
func newTsaLongRunningRunner(t *testing.T, tools []tool.Tool, toolNames ...string) *tsaRunner {
	t.Helper()
	strictTS := &tsaStrictAuthToolsetWithTools{
		name:  "strict_calendar",
		key:   "strict-key",
		tools: []tool.Tool{tsaTool(t, "cal_list", nil)},
		cfg:   tsaBearerConfig("strict-key"),
	}
	calls := &genai.Content{Role: genai.RoleModel}
	for _, name := range toolNames {
		calls.Parts = append(calls.Parts, &genai.Part{FunctionCall: &genai.FunctionCall{ID: "call-" + name, Name: name, Args: map[string]any{}}})
	}
	llm := &testutil.MockModel{Responses: []*genai.Content{
		calls,
		genai.NewContentFromText("done", genai.RoleModel),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	root := tsaAgent(t, llmagent.Config{
		Name:     "assistant",
		Model:    llm,
		Tools:    tools,
		Toolsets: []tool.Toolset{strictTS},
	})
	return newTsaRunner(t, root, nil)
}

func TestToolsetAuth_ToolsetSignInsInSeparateTurns(t *testing.T) {
	// The user signs in to ts1, then to ts2 a turn later. A credential service
	// keeps ts1's sign-in, so the model runs with both toolsets' tools.
	// Without one, ts1's sign-in lasts only for its own turn, so signing in to
	// ts2 brings back the request for ts1.
	tests := []struct {
		name         string
		creds        credentialservice.Service
		wantRequests []tsaCall
		wantDeclared [][]string
	}{
		{
			name:         "credential service",
			creds:        credentialservice.InMemoryService(),
			wantDeclared: [][]string{{"ts1_op", "ts2_op"}},
		},
		{
			name:         "no credential service",
			wantRequests: []tsaCall{{"_adk_toolset_auth_ts1", "k1", ""}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ts1 := &tsaStrictAuthToolsetWithTools{name: "ts1", key: "k1", cfg: tsaBearerConfig("k1"), tools: []tool.Tool{tsaTool(t, "ts1_op", nil)}}
			ts2 := &tsaStrictAuthToolsetWithTools{name: "ts2", key: "k2", cfg: tsaBearerConfig("k2"), tools: []tool.Tool{tsaTool(t, "ts2_op", nil)}}
			llm := &testutil.MockModel{Responses: []*genai.Content{genai.NewContentFromText("done", genai.RoleModel)}}
			r := newTsaRunner(t, tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Toolsets: []tool.Toolset{ts1, ts2}}), tt.creds)

			turn1 := r.mustRun(genai.NewContentFromText("go", genai.RoleUser))
			ts1SignIn := tsaRequestFor(t, turn1, "_adk_toolset_auth_ts1")
			if ts1SignIn == nil || tsaRequestFor(t, turn1, "_adk_toolset_auth_ts2") == nil {
				t.Fatalf("turn 1 did not ask for both ts1 and ts2 sign-in")
			}
			turn2 := r.mustRun(tsaUserParts(tsaCredentialPart(ts1SignIn, tsaBearer("tok-ts1"))))
			ts2SignIn := tsaRequestFor(t, turn2, "_adk_toolset_auth_ts2")
			if ts2SignIn == nil || tsaRequestFor(t, turn2, "_adk_toolset_auth_ts1") != nil {
				t.Fatalf("turn 2 did not ask for ts2 sign-in alone")
			}

			turn3 := r.mustRun(tsaUserParts(tsaCredentialPart(ts2SignIn, tsaBearer("tok-ts2"))))

			if diff := cmp.Diff(tt.wantRequests, tsaCalls(t, turn3)); diff != "" {
				t.Errorf("turn 3 credential requests mismatch (-want +got):\n%s", diff)
			}
			var declared [][]string
			for _, req := range llm.Requests {
				got := tsaDeclared(req)
				slices.Sort(got)
				declared = append(declared, got)
			}
			if diff := cmp.Diff(tt.wantDeclared, declared); diff != "" {
				t.Errorf("tools each model call declared mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToolsetAuth_ToolsetToolRunsOnLaterAnswerWithCredentialService(t *testing.T) {
	// With a credential service, strict_calendar's sign-in outlives its turn,
	// so a tool in strict_calendar that needs a confirmation, or its own
	// credential, runs on the user's answer in a later turn.
	gated, err := functiontool.New(functiontool.Config{
		Name:                "gated_op",
		Description:         "Needs confirmation.",
		RequireConfirmation: true,
	}, func(agent.Context, struct{}) (map[string]any, error) {
		return map[string]any{"status": "ran"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New(gated_op): %v", err)
	}
	euc, _ := tsaCredentialTool(t, "euc_op", tsaToolCredential)
	tests := []struct {
		name   string
		tool   tool.Tool
		answer func(t *testing.T, turn2 []*session.Event) *genai.Content
	}{
		{
			name: "confirmation",
			tool: gated,
			answer: func(t *testing.T, turn2 []*session.Event) *genai.Content {
				confirmations := tsaNamedCalls(turn2, toolconfirmation.FunctionCallName)
				if len(confirmations) != 1 {
					t.Fatalf("turn 2 confirmation requests = %d, want 1", len(confirmations))
				}
				return tsaUserParts(tsaApprovalPart(confirmations[0].ID))
			},
		},
		{
			name:   "tool credential",
			tool:   euc,
			answer: tsaAPIKeyAnswer,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			strictTS := &tsaStrictAuthToolsetWithTools{name: "strict_calendar", key: "strict-key", cfg: tsaBearerConfig("strict-key"), tools: []tool.Tool{tt.tool}}
			llm := &testutil.MockModel{Responses: []*genai.Content{
				genai.NewContentFromFunctionCall(tt.tool.Name(), map[string]any{}, genai.RoleModel),
				genai.NewContentFromText("done", genai.RoleModel),
			}}
			r := newTsaRunner(t, tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Toolsets: []tool.Toolset{strictTS}}), credentialservice.InMemoryService())

			turn1 := r.mustRun(genai.NewContentFromText("go", genai.RoleUser))
			turn2 := r.mustRun(tsaBearerAnswer(t, turn1))
			turn3 := r.mustRun(tt.answer(t, turn2))

			want := []string{`assistant: response ` + tt.tool.Name() + ` {"status":"ran"}`, `assistant: text done`}
			if diff := cmp.Diff(want, tsaTranscript(t, turn3)); diff != "" {
				t.Errorf("turn 3 transcript mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestToolsetAuth_ResumedToolsetToolMissingStillRunsReadyCalls(t *testing.T) {
	// Without a credential service, strict_calendar's sign-in lasts only for
	// its own turn. The user answers plain_auth's and cal_auth's credential
	// requests together a turn later. plain_auth runs, cal_auth, whose
	// toolset has no credential, gets the tool-not-found response, and
	// strict_calendar asks for sign-in again.
	plain, plainRuns := tsaCredentialTool(t, "plain_auth", tsaToolCredential)
	cal, calRuns := tsaCredentialTool(t, "cal_auth", tsaToolCredential2)
	strictTS := &tsaStrictAuthToolsetWithTools{name: "strict_calendar", key: "strict-key", cfg: tsaBearerConfig("strict-key"), tools: []tool.Tool{cal}}
	llm := &testutil.MockModel{Responses: []*genai.Content{
		{Role: genai.RoleModel, Parts: []*genai.Part{
			{FunctionCall: &genai.FunctionCall{ID: "call-plain", Name: "plain_auth", Args: map[string]any{}}},
			{FunctionCall: &genai.FunctionCall{ID: "call-cal", Name: "cal_auth", Args: map[string]any{}}},
		}},
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	r := newTsaRunner(t, tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Tools: []tool.Tool{plain}, Toolsets: []tool.Toolset{strictTS}}), nil)

	turn1 := r.mustRun(genai.NewContentFromText("go", genai.RoleUser))
	turn2 := r.mustRun(tsaBearerAnswer(t, turn1))
	plainRequest := tsaRequestFor(t, turn2, "call-plain")
	calRequest := tsaRequestFor(t, turn2, "call-cal")
	if plainRequest == nil || calRequest == nil {
		t.Fatalf("turn 2: plain_auth credential request found = %t, cal_auth credential request found = %t, want both", plainRequest != nil, calRequest != nil)
	}

	turn3 := r.mustRun(tsaUserParts(
		tsaCredentialPart(plainRequest, tsaAPIKeyCredential("plain-key")),
		tsaCredentialPart(calRequest, tsaAPIKeyCredential("cal-key")),
	))

	if got := plainRuns.Load(); got != 1 {
		t.Errorf("plain_auth runs = %d, want 1", got)
	}
	if got := calRuns.Load(); got != 0 {
		t.Errorf("cal_auth runs = %d, want 0", got)
	}
	calResponses := tsaNamedResponses(turn3, "cal_auth")
	if len(calResponses) != 1 {
		t.Fatalf("turn 3 cal_auth responses = %d, want 1", len(calResponses))
	}
	if errText, _ := calResponses[0].Response["error"].(string); !strings.Contains(errText, "Invoking `cal_auth()` failed as no tool with that name is available") {
		t.Errorf("turn 3 cal_auth response = %v, want the tool-not-found error", calResponses[0].Response)
	}
	if diff := cmp.Diff([]tsaCall{{"_adk_toolset_auth_strict_calendar", "strict-key", ""}}, tsaCalls(t, turn3)); diff != "" {
		t.Errorf("turn 3 credential requests mismatch (-want +got):\n%s", diff)
	}
}

// tsaConfirmedTool returns a tool named name that needs a confirmation and
// returns {"status": "ran"}, and the counter of its runs.
func tsaConfirmedTool(t *testing.T, name string) (tool.Tool, *atomic.Int32) {
	t.Helper()
	runs := &atomic.Int32{}
	tl, err := functiontool.New(functiontool.Config{
		Name:                name,
		Description:         "Needs confirmation.",
		RequireConfirmation: true,
	}, func(agent.Context, struct{}) (map[string]any, error) {
		runs.Add(1)
		return map[string]any{"status": "ran"}, nil
	})
	if err != nil {
		t.Fatalf("functiontool.New(%s): %v", name, err)
	}
	return tl, runs
}

func TestToolsetAuth_ConfirmedBatchFailsWhenAToolsetToolIsMissing(t *testing.T) {
	// The user approves plain_gated, a tool of the agent, and cal_gated, a
	// tool of strict_calendar, in one message while strict_calendar has no
	// credential. The confirmation fails as a whole, so plain_gated does not
	// run either, although it comes first and is present.
	plain, plainRuns := tsaConfirmedTool(t, "plain_gated")
	cal, calRuns := tsaConfirmedTool(t, "cal_gated")
	strictTS := &tsaStrictAuthToolsetWithTools{name: "strict_calendar", key: "strict-key", cfg: tsaBearerConfig("strict-key"), tools: []tool.Tool{cal}}
	llm := &testutil.MockModel{Responses: []*genai.Content{
		{Role: genai.RoleModel, Parts: []*genai.Part{
			{FunctionCall: &genai.FunctionCall{ID: "call-plain", Name: "plain_gated", Args: map[string]any{}}},
			{FunctionCall: &genai.FunctionCall{ID: "call-cal", Name: "cal_gated", Args: map[string]any{}}},
		}},
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	r := newTsaRunner(t, tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Tools: []tool.Tool{plain}, Toolsets: []tool.Toolset{strictTS}}), nil)

	turn1 := r.mustRun(genai.NewContentFromText("go", genai.RoleUser))
	turn2 := r.mustRun(tsaBearerAnswer(t, turn1))
	confirmations := tsaNamedCalls(turn2, toolconfirmation.FunctionCallName)
	if len(confirmations) != 2 {
		t.Fatalf("turn 2 confirmation requests = %d, want 2", len(confirmations))
	}

	_, err := r.run(tsaUserParts(tsaApprovalPart(confirmations[0].ID), tsaApprovalPart(confirmations[1].ID)))

	if err == nil || !strings.Contains(err.Error(), `tool "cal_gated" is not registered`) || !strings.Contains(err.Error(), "strict_calendar") {
		t.Errorf("turn 3 error = %v, want an error naming cal_gated and strict_calendar", err)
	}
	if got := plainRuns.Load(); got != 0 {
		t.Errorf("plain_gated runs = %d, want 0", got)
	}
	if got := calRuns.Load(); got != 0 {
		t.Errorf("cal_gated runs = %d, want 0", got)
	}
}

func TestToolsetAuth_ConfirmedCallWhoseToolIsGoneGetsToolNotFound(t *testing.T) {
	// gated_op's toolset needs no credential, but it stops listing gated_op
	// after the model calls it. Approving the call answers it with the
	// tool-not-found response rather than failing the run.
	gated, gatedRuns := tsaConfirmedTool(t, "gated_op")
	var listGated atomic.Bool
	listGated.Store(true)
	dynamic := &tsaToolset{name: "dynamic", tools: func(agent.ReadonlyContext) []tool.Tool {
		if listGated.Load() {
			return []tool.Tool{gated}
		}
		return nil
	}}
	llm := &testutil.MockModel{Responses: []*genai.Content{
		genai.NewContentFromFunctionCall("gated_op", map[string]any{}, genai.RoleModel),
		genai.NewContentFromText("done", genai.RoleModel),
	}}
	r := newTsaRunner(t, tsaAgent(t, llmagent.Config{Name: "assistant", Model: llm, Toolsets: []tool.Toolset{dynamic}}), nil)

	turn1 := r.mustRun(genai.NewContentFromText("go", genai.RoleUser))
	confirmations := tsaNamedCalls(turn1, toolconfirmation.FunctionCallName)
	if len(confirmations) != 1 {
		t.Fatalf("turn 1 confirmation requests = %d, want 1", len(confirmations))
	}
	listGated.Store(false)

	turn2 := r.mustRun(tsaUserParts(tsaApprovalPart(confirmations[0].ID)))

	if got := gatedRuns.Load(); got != 0 {
		t.Errorf("gated_op runs = %d, want 0", got)
	}
	responses := tsaNamedResponses(turn2, "gated_op")
	if len(responses) != 1 {
		t.Fatalf("turn 2 gated_op responses = %d, want 1", len(responses))
	}
	if errText, _ := responses[0].Response["error"].(string); !strings.Contains(errText, "Invoking `gated_op()` failed as no tool with that name is available") {
		t.Errorf("turn 2 gated_op response = %v, want the tool-not-found error", responses[0].Response)
	}
}

func TestToolsetAuth_LongRunningConfirmedToolRunsOnce(t *testing.T) {
	// gated_lr returns no result, so no response records that it ran. The
	// user approves it once, in a turn that then pauses on another prompt,
	// and signs in to strict_calendar in a later turn. gated_lr runs once,
	// in the approval's turn.
	t.Run("approval turn pauses on the sign-in request", func(t *testing.T) {
		gated, gatedRuns := tsaLongRunningGated(t)
		r := newTsaLongRunningRunner(t, []tool.Tool{gated}, "gated_lr")

		turn1 := r.mustRun(genai.NewContentFromText("go", genai.RoleUser))
		turn2 := r.mustRun(tsaBearerAnswer(t, turn1))
		confirmations := tsaNamedCalls(turn2, toolconfirmation.FunctionCallName)
		if len(confirmations) != 1 {
			t.Fatalf("turn 2 confirmation requests = %d, want 1", len(confirmations))
		}
		turn3 := r.mustRun(tsaUserParts(tsaApprovalPart(confirmations[0].ID)))
		signIn := tsaRequestFor(t, turn3, "_adk_toolset_auth_strict_calendar")
		if signIn == nil {
			t.Fatalf("turn 3 asked for no strict_calendar sign-in")
		}
		r.mustRun(tsaUserParts(tsaCredentialPart(signIn, tsaBearer("tok-2"))))

		if got := gatedRuns.Load(); got != 1 {
			t.Errorf("gated_lr runs = %d, want 1", got)
		}
	})

	t.Run("approval turn pauses on a credential request", func(t *testing.T) {
		gated, gatedRuns := tsaLongRunningGated(t)
		r := newTsaLongRunningRunner(t, []tool.Tool{tsaTwoCredentialTool(t), gated}, "plain_auth", "gated_lr")

		turn1 := r.mustRun(genai.NewContentFromText("go", genai.RoleUser))
		turn2 := r.mustRun(tsaBearerAnswer(t, turn1))
		first := tsaRequestFor(t, turn2, "call-plain_auth")
		confirmations := tsaNamedCalls(turn2, toolconfirmation.FunctionCallName)
		if first == nil || len(confirmations) != 1 {
			t.Fatalf("turn 2: plain_auth credential request found = %t, confirmation requests = %d, want true and 1", first != nil, len(confirmations))
		}
		turn3 := r.mustRun(tsaUserParts(
			tsaCredentialPart(first, tsaAPIKeyCredential("user-key")),
			tsaApprovalPart(confirmations[0].ID),
		))
		second := tsaRequestFor(t, turn3, "call-plain_auth")
		if second == nil {
			t.Fatalf("turn 3 asked for no second plain_auth credential")
		}
		turn4 := r.mustRun(tsaUserParts(tsaCredentialPart(second, tsaAPIKeyCredential("user-key-2"))))
		signIn := tsaRequestFor(t, turn4, "_adk_toolset_auth_strict_calendar")
		if signIn == nil {
			t.Fatalf("turn 4 asked for no strict_calendar sign-in")
		}
		r.mustRun(tsaUserParts(tsaCredentialPart(signIn, tsaBearer("tok-2"))))

		if got := gatedRuns.Load(); got != 1 {
			t.Errorf("gated_lr runs = %d, want 1", got)
		}
	})
}

func TestToolsetAuth_LongRunningCredentialToolRunsOnce(t *testing.T) {
	// long_auth returns no result once it has its credential, so no response
	// records that it ran. The user answers its credential request once, in
	// a turn that then pauses on another prompt, and signs in to
	// strict_calendar in a later turn. long_auth runs once, in the answer's
	// turn.
	t.Run("answer turn pauses on the sign-in request", func(t *testing.T) {
		long, longRuns := tsaLongRunningAuth(t)
		r := newTsaLongRunningRunner(t, []tool.Tool{long}, "long_auth")

		turn1 := r.mustRun(genai.NewContentFromText("go", genai.RoleUser))
		turn2 := r.mustRun(tsaBearerAnswer(t, turn1))
		longCredential := tsaRequestFor(t, turn2, "call-long_auth")
		if longCredential == nil {
			t.Fatalf("turn 2 asked for no long_auth credential")
		}
		turn3 := r.mustRun(tsaUserParts(tsaCredentialPart(longCredential, tsaAPIKeyCredential("long-secret"))))
		signIn := tsaRequestFor(t, turn3, "_adk_toolset_auth_strict_calendar")
		if signIn == nil {
			t.Fatalf("turn 3 asked for no strict_calendar sign-in")
		}
		r.mustRun(tsaUserParts(tsaCredentialPart(signIn, tsaBearer("tok-2"))))

		if got := longRuns.Load(); got != 1 {
			t.Errorf("long_auth runs = %d, want 1", got)
		}
	})

	t.Run("answer turn pauses on a credential request", func(t *testing.T) {
		long, longRuns := tsaLongRunningAuth(t)
		r := newTsaLongRunningRunner(t, []tool.Tool{long, tsaTwoCredentialTool(t)}, "long_auth", "plain_auth")

		turn1 := r.mustRun(genai.NewContentFromText("go", genai.RoleUser))
		turn2 := r.mustRun(tsaBearerAnswer(t, turn1))
		longCredential := tsaRequestFor(t, turn2, "call-long_auth")
		first := tsaRequestFor(t, turn2, "call-plain_auth")
		if longCredential == nil || first == nil {
			t.Fatalf("turn 2: long_auth credential request found = %t, plain_auth credential request found = %t, want both", longCredential != nil, first != nil)
		}
		turn3 := r.mustRun(tsaUserParts(
			tsaCredentialPart(longCredential, tsaAPIKeyCredential("long-secret")),
			tsaCredentialPart(first, tsaAPIKeyCredential("user-key")),
		))
		second := tsaRequestFor(t, turn3, "call-plain_auth")
		if second == nil {
			t.Fatalf("turn 3 asked for no second plain_auth credential")
		}
		turn4 := r.mustRun(tsaUserParts(tsaCredentialPart(second, tsaAPIKeyCredential("user-key-2"))))
		signIn := tsaRequestFor(t, turn4, "_adk_toolset_auth_strict_calendar")
		if signIn == nil {
			t.Fatalf("turn 4 asked for no strict_calendar sign-in")
		}
		r.mustRun(tsaUserParts(tsaCredentialPart(signIn, tsaBearer("tok-2"))))

		if got := longRuns.Load(); got != 1 {
			t.Errorf("long_auth runs = %d, want 1", got)
		}
	})
}
