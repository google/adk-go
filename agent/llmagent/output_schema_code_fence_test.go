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
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"strings"
	"sync"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agent/workflowagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

type singleTurnRecordingLLM struct {
	mu       sync.Mutex
	requests []*model.LLMRequest
	reply    string
	genFn    func(context.Context, *model.LLMRequest) (*model.LLMResponse, error)
}

func (*singleTurnRecordingLLM) Name() string                     { return "recording-llm" }
func (*singleTurnRecordingLLM) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *singleTurnRecordingLLM) GenerateContent(ctx context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	m.mu.Lock()
	m.requests = append(m.requests, req)
	genFn := m.genFn
	reply := m.reply
	m.mu.Unlock()
	if reply == "" {
		reply = "ok"
	}
	return func(yield func(*model.LLMResponse, error) bool) {
		if genFn != nil {
			resp, err := genFn(ctx, req)
			yield(resp, err)
			return
		}
		yield(&model.LLMResponse{
			Content: genai.NewContentFromText(reply, genai.RoleModel),
		}, nil)
	}
}

func TestProcessLLMAgentOutput_OutputSchemaFencedVariants(t *testing.T) {
	t.Parallel()

	baseSchema := func() *genai.Schema {
		return &genai.Schema{
			Type: genai.TypeObject,
			Properties: map[string]*genai.Schema{
				"name":  {Type: genai.TypeString},
				"count": {Type: genai.TypeInteger},
			},
			Required: []string{"name"},
		}
	}

	tests := []struct {
		name      string
		schema    *genai.Schema
		outputKey string
		reply     string
		want      map[string]any
	}{
		{
			name:      "uppercase_language_tag",
			schema:    baseSchema(),
			outputKey: "out",
			reply:     "```JSON\n{\"name\":\"alice\",\"count\":2}\n```",
			want:      map[string]any{"name": "alice", "count": float64(2)},
		},
		{
			name:      "alphanumeric_underscore_tag",
			schema:    baseSchema(),
			outputKey: "out",
			reply:     "```txt_1\n{\"name\":\"bob\",\"count\":1}\n```",
			want:      map[string]any{"name": "bob", "count": float64(1)},
		},
		{
			name:      "bare_fence",
			schema:    baseSchema(),
			outputKey: "out",
			reply:     "```\n{\"name\":\"cara\",\"count\":3}\n```",
			want:      map[string]any{"name": "cara", "count": float64(3)},
		},
		{
			name:      "single_line_tag_and_body",
			schema:    baseSchema(),
			outputKey: "out",
			reply:     "```json  {\"name\":\"dan\",\"count\":4}```",
			want:      map[string]any{"name": "dan", "count": float64(4)},
		},
		{
			name:      "surrounding_whitespace_and_crlf",
			schema:    baseSchema(),
			outputKey: "out",
			reply:     "  \r\n```json\r\n{\"name\":\"eva\",\"count\":5}\r\n```\r\n ",
			want:      map[string]any{"name": "eva", "count": float64(5)},
		},
		{
			name:      "inner_triple_backticks_preserved",
			schema:    baseSchema(),
			outputKey: "out",
			reply:     "```json\n{\"name\":\"a```b\",\"count\":6}\n```",
			want:      map[string]any{"name": "a```b", "count": float64(6)},
		},
		{
			name: "fenced_empty_object_without_output_key",
			schema: &genai.Schema{
				Type: genai.TypeObject,
				Properties: map[string]*genai.Schema{
					"name":  {Type: genai.TypeString},
					"count": {Type: genai.TypeInteger},
				},
			},
			outputKey: "",
			reply:     "```json\n{}\n```",
			want:      map[string]any{},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			opts := []func(*llmagent.Config){withOutputSchema(tc.schema)}
			if tc.outputKey != "" {
				opts = append(opts, withOutputKey(tc.outputKey))
			}
			a := makeLLMAgent(t, "agent", opts...)

			ev := &session.Event{
				NodeInfo: &session.NodeInfo{Path: "wf/node"},
				LLMResponse: model.LLMResponse{
					Content: &genai.Content{
						Role:  "model",
						Parts: []*genai.Part{{Text: tc.reply}},
					},
				},
			}

			if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
				t.Fatalf("ProcessLLMAgentOutput() error = %v, want nil", err)
			}
			if diff := cmp.Diff(tc.want, ev.Output); diff != "" {
				t.Errorf("ev.Output mismatch (-want +got):\n%s", diff)
			}
			if tc.outputKey != "" {
				if diff := cmp.Diff(tc.want, ev.Actions.StateDelta[tc.outputKey]); diff != "" {
					t.Errorf("ev.Actions.StateDelta[%q] mismatch (-want +got):\n%s", tc.outputKey, diff)
				}
			} else if len(ev.Actions.StateDelta) != 0 {
				t.Errorf("len(ev.Actions.StateDelta) = %d, want 0", len(ev.Actions.StateDelta))
			}
			if ev.NodeInfo == nil {
				t.Fatalf("ev.NodeInfo = nil, want non-nil")
			}
			if ev.NodeInfo.MessageAsOutput {
				t.Errorf("ev.NodeInfo.MessageAsOutput = true, want false")
			}
			if ev.NodeInfo.Path != "wf/node" {
				t.Errorf("ev.NodeInfo.Path = %q, want %q", ev.NodeInfo.Path, "wf/node")
			}
		})
	}
}

func TestProcessLLMAgentOutput_OutputSchemaFencedMultiPartExcludesThoughts(t *testing.T) {
	t.Parallel()

	schema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"name": {Type: genai.TypeString},
		},
		Required: []string{"name"},
	}
	a := makeLLMAgent(t, "agent", withOutputSchema(schema), withOutputKey("out"))

	ev := &session.Event{
		LLMResponse: model.LLMResponse{
			Content: &genai.Content{
				Role: "model",
				Parts: []*genai.Part{
					{Text: "draft ```broken", Thought: true},
					nil,
					{Text: "```json\n"},
					{Text: `{"name":"split"}`},
					{Text: "\n```"},
				},
			},
		},
	}

	if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
		t.Fatalf("ProcessLLMAgentOutput() error = %v, want nil", err)
	}
	want := map[string]any{"name": "split"}
	if diff := cmp.Diff(want, ev.Output); diff != "" {
		t.Errorf("ev.Output mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(want, ev.Actions.StateDelta["out"]); diff != "" {
		t.Errorf("ev.Actions.StateDelta[out] mismatch (-want +got):\n%s", diff)
	}
	if ev.NodeInfo != nil {
		t.Errorf("ev.NodeInfo = %+v, want nil", ev.NodeInfo)
	}
}

func TestProcessLLMAgentOutput_OutputSchemaInvalidFencesRejectedWithoutMutation(t *testing.T) {
	t.Parallel()

	schema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"name":  {Type: genai.TypeString},
			"count": {Type: genai.TypeInteger},
		},
		Required: []string{"name"},
	}
	a := makeLLMAgent(t, "agent", withOutputSchema(schema), withOutputKey("out"))

	const secretMarker = "SECRET_PAYLOAD"
	const wantPrefix = `LlmAgent "agent" output validation failed: `

	tests := []struct {
		name          string
		reply         string
		wantSyntaxErr bool
		wantTypeErr   bool
		wantSubstr    string
		checkNoSecret bool
	}{
		{
			name:          "empty_bare_fence",
			reply:         "``````",
			wantSyntaxErr: true,
			wantSubstr:    "unexpected end of JSON input",
		},
		{
			name:          "empty_tagged_fence",
			reply:         "```json\n```",
			wantSyntaxErr: true,
			wantSubstr:    "unexpected end of JSON input",
		},
		{
			name:          "whitespace_inside_fence",
			reply:         "```json\n   \n```",
			wantSyntaxErr: true,
			wantSubstr:    "unexpected end of JSON input",
		},
		{
			name:          "prose_before_fence",
			reply:         secretMarker + "\n```json\n{\"name\":\"a\"}\n```",
			wantSyntaxErr: true,
			checkNoSecret: true,
		},
		{
			name:          "prose_after_fence",
			reply:         "```json\n{\"name\":\"a\"}\n```\n" + secretMarker,
			wantSyntaxErr: true,
			checkNoSecret: true,
		},
		{
			name:          "unclosed_fence",
			reply:         "```json\n{\"name\":\"" + secretMarker + "\"}",
			wantSyntaxErr: true,
			checkNoSecret: true,
		},
		{
			name:          "short_fence_marker",
			reply:         "```",
			wantSyntaxErr: true,
		},
		{
			name:        "fenced_non_object_array",
			reply:       "```json\n[1, 2]\n```",
			wantTypeErr: true,
		},
		{
			name:       "fenced_missing_required",
			reply:      "```json\n{\"count\":1}\n```",
			wantSubstr: "does not contain required key",
		},
		{
			name:       "fenced_wrong_field_type",
			reply:      "```json\n{\"name\":123}\n```",
			wantSubstr: "type mismatch",
		},
		{
			name:       "fenced_unknown_key",
			reply:      "```json\n{\"name\":\"a\",\"extra\":true}\n```",
			wantSubstr: "does not exist in schema properties",
		},
		{
			name:       "fenced_null_with_required_key",
			reply:      "```json\nnull\n```",
			wantSubstr: "does not contain required key",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			ev := &session.Event{
				NodeInfo: &session.NodeInfo{Path: "keep"},
				LLMResponse: model.LLMResponse{
					Content: &genai.Content{
						Role:  "model",
						Parts: []*genai.Part{{Text: tc.reply}},
					},
				},
			}

			err := llmagent.ProcessLLMAgentOutput(a, ev)
			if err == nil {
				t.Fatalf("ProcessLLMAgentOutput() error = nil, want non-nil")
			}
			if !strings.HasPrefix(err.Error(), wantPrefix) {
				t.Errorf("error prefix mismatch: got %q, want prefix %q", err.Error(), wantPrefix)
			}
			if tc.wantSyntaxErr {
				if _, ok := errors.AsType[*json.SyntaxError](err); !ok {
					t.Errorf("errors.AsType[*json.SyntaxError](err) = false, want true (err: %v)", err)
				}
			}
			if tc.wantTypeErr {
				if _, ok := errors.AsType[*json.UnmarshalTypeError](err); !ok {
					t.Errorf("errors.AsType[*json.UnmarshalTypeError](err) = false, want true (err: %v)", err)
				}
			}
			if tc.wantSubstr != "" && !strings.Contains(err.Error(), tc.wantSubstr) {
				t.Errorf("error = %q, want substring %q", err.Error(), tc.wantSubstr)
			}
			if tc.checkNoSecret && strings.Contains(err.Error(), secretMarker) {
				t.Errorf("error leaked model reply text")
			}
			if ev.Output != nil {
				t.Errorf("ev.Output mutated on error: got type %T, want nil", ev.Output)
			}
			if ev.Actions.StateDelta != nil {
				t.Errorf("ev.Actions.StateDelta mutated on error: len = %d, want nil", len(ev.Actions.StateDelta))
			}
			if ev.NodeInfo == nil || ev.NodeInfo.Path != "keep" {
				t.Errorf("ev.NodeInfo.Path mutated on error: got %+v, want Path=%q", ev.NodeInfo, "keep")
			}
			if ev.NodeInfo != nil && ev.NodeInfo.MessageAsOutput {
				t.Errorf("ev.NodeInfo.MessageAsOutput = true on error, want false")
			}
		})
	}
}

func TestProcessLLMAgentOutput_OutputSchemaFencedNullReplyNoRequiredKeys(t *testing.T) {
	t.Parallel()

	schema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"title": {Type: genai.TypeString},
		},
	}
	a := makeLLMAgent(t, "agent", withOutputSchema(schema), withOutputKey("out"))

	ev := &session.Event{
		LLMResponse: model.LLMResponse{
			Content: &genai.Content{
				Role:  "model",
				Parts: []*genai.Part{{Text: "```json\nnull\n```"}},
			},
		},
	}

	if err := llmagent.ProcessLLMAgentOutput(a, ev); err != nil {
		t.Fatalf("ProcessLLMAgentOutput() error = %v, want nil", err)
	}
	outMap, ok := ev.Output.(map[string]any)
	if !ok || outMap != nil {
		t.Errorf("ev.Output = %#v (type %T), want typed nil map[string]any(nil)", ev.Output, ev.Output)
	}
	deltaVal, exists := ev.Actions.StateDelta["out"]
	if !exists {
		t.Fatalf("ev.Actions.StateDelta[out] missing, want present key holding map[string]any(nil)")
	}
	deltaMap, ok := deltaVal.(map[string]any)
	if !ok || deltaMap != nil {
		t.Errorf("ev.Actions.StateDelta[out] = %#v (type %T), want typed nil map[string]any(nil)", deltaVal, deltaVal)
	}
	if ev.NodeInfo == nil || !ev.NodeInfo.MessageAsOutput {
		t.Errorf("ev.NodeInfo.MessageAsOutput is unset, want true")
	}
}

func TestProcessLLMAgentOutput_OutputSchemaNonEligibleFencedEventsSkipped(t *testing.T) {
	t.Parallel()

	schema := &genai.Schema{
		Type: genai.TypeObject,
		Properties: map[string]*genai.Schema{
			"name": {Type: genai.TypeString},
		},
		Required: []string{"name"},
	}
	a := makeLLMAgent(t, "agent", withOutputSchema(schema), withOutputKey("out"))

	const brokenFence = "```json\n{\"broken\""

	tests := []struct {
		name string
		ev   *session.Event
	}{
		{
			name: "partial_event",
			ev: &session.Event{
				LLMResponse: model.LLMResponse{
					Partial: true,
					Content: &genai.Content{
						Role:  "model",
						Parts: []*genai.Part{{Text: brokenFence}},
					},
				},
			},
		},
		{
			name: "function_call_event",
			ev: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: &genai.Content{
						Role: "model",
						Parts: []*genai.Part{
							{FunctionCall: &genai.FunctionCall{ID: "fc-1", Name: "f"}},
							{Text: brokenFence},
						},
					},
				},
			},
		},
		{
			name: "non_model_role",
			ev: &session.Event{
				LLMResponse: model.LLMResponse{
					Content: &genai.Content{
						Role:  genai.RoleUser,
						Parts: []*genai.Part{{Text: brokenFence}},
					},
				},
			},
		},
		{
			name: "nil_content",
			ev:   &session.Event{},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			if err := llmagent.ProcessLLMAgentOutput(a, tc.ev); err != nil {
				t.Fatalf("ProcessLLMAgentOutput() error = %v, want nil", err)
			}
			if tc.ev.Output != nil {
				t.Errorf("ev.Output = %#v, want nil", tc.ev.Output)
			}
			if tc.ev.Actions.StateDelta != nil {
				t.Errorf("ev.Actions.StateDelta = %#v, want nil", tc.ev.Actions.StateDelta)
			}
			if tc.ev.NodeInfo != nil {
				t.Errorf("ev.NodeInfo = %+v, want nil", tc.ev.NodeInfo)
			}
		})
	}
}

func TestRunLLMAgentAsNode_SingleTurnOutputSchemaFenced(t *testing.T) {
	t.Parallel()

	answerSchema := func() *genai.Schema {
		return &genai.Schema{
			Type: genai.TypeObject,
			Properties: map[string]*genai.Schema{
				"answer": {Type: genai.TypeString},
			},
			Required: []string{"answer"},
		}
	}

	t.Run("valid_fenced_reply_reaches_downstream_node", func(t *testing.T) {
		t.Parallel()

		llm := &singleTurnRecordingLLM{reply: "```json\n{\"answer\":\"ok\"}\n```"}
		stAgent := makeLLMAgent(t, "st_fenced",
			withMode(llmagent.ModeSingleTurn),
			withOutputSchema(answerSchema()),
			withOutputKey("out"),
			func(c *llmagent.Config) { c.Model = llm },
		)
		stNode, err := workflow.NewAgentNode(stAgent, workflow.NodeConfig{})
		if err != nil {
			t.Fatalf("workflow.NewAgentNode: %v", err)
		}

		var (
			downstreamCalls int
			downstreamIn    any
		)
		downstream := workflow.NewFunctionNode("capture", func(_ agent.Context, in any) (any, error) {
			downstreamCalls++
			downstreamIn = in
			return in, nil
		}, workflow.NodeConfig{})

		wf, err := workflowagent.New(workflowagent.Config{
			Name:  "wf_fenced",
			Edges: workflow.Chain(workflow.Start, stNode, downstream),
		})
		if err != nil {
			t.Fatalf("workflowagent.New: %v", err)
		}

		svc := session.InMemoryService()
		r, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             wf,
			SessionService:    svc,
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New: %v", err)
		}

		var agentEv *session.Event
		msg := genai.NewContentFromText("go", genai.RoleUser)
		for ev, err := range r.Run(t.Context(), "u", "s-ok", msg, agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("runner.Run error = %v, want nil", err)
			}
			if ev != nil && ev.Author == "st_fenced" {
				agentEv = ev
			}
		}

		want := map[string]any{"answer": "ok"}
		if downstreamCalls != 1 {
			t.Fatalf("downstream calls = %d, want 1", downstreamCalls)
		}
		if diff := cmp.Diff(want, downstreamIn); diff != "" {
			t.Errorf("downstream input mismatch (-want +got):\n%s", diff)
		}
		if agentEv == nil {
			t.Fatalf("missing event authored by st_fenced")
		}
		if diff := cmp.Diff(want, agentEv.Output); diff != "" {
			t.Errorf("agent event Output mismatch (-want +got):\n%s", diff)
		}
		if agentEv.NodeInfo != nil && agentEv.NodeInfo.MessageAsOutput {
			t.Errorf("agent event NodeInfo.MessageAsOutput = true, want false")
		}

		gotSess, err := svc.Get(t.Context(), &session.GetRequest{
			AppName:   "app",
			UserID:    "u",
			SessionID: "s-ok",
		})
		if err != nil {
			t.Fatalf("session.Get: %v", err)
		}
		gotState, err := gotSess.Session.State().Get("out")
		if err != nil {
			t.Fatalf("state.Get(out): %v", err)
		}
		if diff := cmp.Diff(want, gotState); diff != "" {
			t.Errorf("session state[out] mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("empty_fence_fails_without_invoking_downstream", func(t *testing.T) {
		t.Parallel()

		llm := &singleTurnRecordingLLM{reply: "```json\n```"}
		stAgent := makeLLMAgent(t, "st_empty_fence",
			withMode(llmagent.ModeSingleTurn),
			withOutputSchema(answerSchema()),
			withOutputKey("out"),
			func(c *llmagent.Config) { c.Model = llm },
		)
		stNode, err := workflow.NewAgentNode(stAgent, workflow.NodeConfig{})
		if err != nil {
			t.Fatalf("workflow.NewAgentNode: %v", err)
		}

		var downstreamCalls int
		downstream := workflow.NewFunctionNode("capture", func(_ agent.Context, in any) (any, error) {
			downstreamCalls++
			return in, nil
		}, workflow.NodeConfig{})

		wf, err := workflowagent.New(workflowagent.Config{
			Name:  "wf_empty_fence",
			Edges: workflow.Chain(workflow.Start, stNode, downstream),
		})
		if err != nil {
			t.Fatalf("workflowagent.New: %v", err)
		}

		r, err := runner.New(runner.Config{
			AppName:           "app",
			Agent:             wf,
			SessionService:    session.InMemoryService(),
			AutoCreateSession: true,
		})
		if err != nil {
			t.Fatalf("runner.New: %v", err)
		}

		var (
			gotErr         error
			stAgentEvCount int
		)
		msg := genai.NewContentFromText("go", genai.RoleUser)
		for ev, err := range r.Run(t.Context(), "u", "s-empty", msg, agent.RunConfig{}) {
			if err != nil {
				gotErr = err
				continue
			}
			if ev != nil && ev.Author == "st_empty_fence" {
				stAgentEvCount++
			}
		}

		const wantSubstr = `LlmAgent "st_empty_fence" output validation failed: `
		if gotErr == nil {
			t.Fatalf("runner.Run error = nil, want non-nil")
		}
		if !strings.Contains(gotErr.Error(), wantSubstr) {
			t.Errorf("runner.Run error = %q, want substring %q", gotErr.Error(), wantSubstr)
		}
		if !strings.Contains(gotErr.Error(), "unexpected end of JSON input") {
			t.Errorf("runner.Run error = %q, want substring %q", gotErr.Error(), "unexpected end of JSON input")
		}
		if _, ok := errors.AsType[*json.SyntaxError](gotErr); !ok {
			t.Errorf("errors.AsType[*json.SyntaxError](err) = false, want true (err: %v)", gotErr)
		}
		if stAgentEvCount != 0 {
			t.Errorf("events from st_empty_fence = %d, want 0", stAgentEvCount)
		}
		if downstreamCalls != 0 {
			t.Errorf("downstream calls = %d, want 0", downstreamCalls)
		}
	})
}

func TestProcessLLMAgentOutput_OutputSchemaFencedConcurrentSafe(t *testing.T) {
	t.Parallel()

	newSchema := func() *genai.Schema {
		return &genai.Schema{
			Type: genai.TypeObject,
			Properties: map[string]*genai.Schema{
				"id": {Type: genai.TypeString},
			},
			Required: []string{"id"},
		}
	}

	schema := newSchema()
	wantSchema := newSchema()
	a := makeLLMAgent(t, "agent", withOutputSchema(schema), withOutputKey("out"))

	const workers = 16
	errs := make([]error, workers)
	var wg sync.WaitGroup
	wg.Add(workers)
	for i := range workers {
		go func(idx int) {
			defer wg.Done()

			var reply string
			if idx%2 == 0 {
				reply = fmt.Sprintf("```json\n{\"id\":\"w-%d\"}\n```", idx)
			} else {
				reply = "```json\n```"
			}
			ev := &session.Event{
				LLMResponse: model.LLMResponse{
					Content: &genai.Content{
						Role:  "model",
						Parts: []*genai.Part{{Text: reply}},
					},
				},
			}

			err := llmagent.ProcessLLMAgentOutput(a, ev)
			if idx%2 == 0 {
				if err != nil {
					errs[idx] = fmt.Errorf("worker %d: unexpected error: %w", idx, err)
					return
				}
				want := map[string]any{"id": fmt.Sprintf("w-%d", idx)}
				if diff := cmp.Diff(want, ev.Output); diff != "" {
					errs[idx] = fmt.Errorf("worker %d: ev.Output mismatch (-want +got):\n%s", idx, diff)
					return
				}
				if diff := cmp.Diff(want, ev.Actions.StateDelta["out"]); diff != "" {
					errs[idx] = fmt.Errorf("worker %d: StateDelta[out] mismatch (-want +got):\n%s", idx, diff)
					return
				}
				if ev.NodeInfo != nil && ev.NodeInfo.MessageAsOutput {
					errs[idx] = fmt.Errorf("worker %d: MessageAsOutput = true, want false", idx)
					return
				}
				return
			}

			if err == nil || !strings.Contains(err.Error(), "output validation failed") {
				errs[idx] = fmt.Errorf("worker %d: error = %v, want output validation failed", idx, err)
				return
			}
			if ev.Output != nil {
				errs[idx] = fmt.Errorf("worker %d: ev.Output = %T, want nil", idx, ev.Output)
			}
		}(i)
	}
	wg.Wait()

	for _, err := range errs {
		if err != nil {
			t.Error(err)
		}
	}
	if diff := cmp.Diff(wantSchema, schema); diff != "" {
		t.Errorf("shared schema mutated (-want +got):\n%s", diff)
	}
}
