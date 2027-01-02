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

package contextfilter_test

import (
	"errors"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/exp/contextfilter"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

func user(text string) *genai.Content {
	return genai.NewContentFromText(text, genai.RoleUser)
}

func modelText(text string) *genai.Content {
	return genai.NewContentFromText(text, genai.RoleModel)
}

func call(name, id string) *genai.Content {
	return &genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
		{FunctionCall: &genai.FunctionCall{Name: name, ID: id, Args: map[string]any{}}},
	}}
}

func response(name, id string) *genai.Content {
	return &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{
		{FunctionResponse: &genai.FunctionResponse{Name: name, ID: id, Response: map[string]any{"result": "ok"}}},
	}}
}

// run applies the plugin built from cfg to contents and returns what the
// model would be sent.
func run(t *testing.T, cfg contextfilter.Config, contents []*genai.Content) []*genai.Content {
	t.Helper()
	p, err := contextfilter.New(cfg)
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	req := &model.LLMRequest{Contents: contents}
	resp, err := p.BeforeModelCallback()(nil, req)
	if resp != nil || err != nil {
		t.Fatalf("BeforeModelCallback() = (%v, %v), want (nil, nil)", resp, err)
	}
	return req.Contents
}

func TestNewRejectsRemoveAmountBelowOne(t *testing.T) {
	for _, n := range []int{0, -1} {
		_, err := contextfilter.New(contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: n})
		if err == nil || err.Error() != "remove_amount must be at least 1" {
			t.Errorf("New(RemoveAmount: %d) error = %v, want %q", n, err, "remove_amount must be at least 1")
		}
	}
}

func TestName(t *testing.T) {
	p, err := contextfilter.New(contextfilter.Config{RemoveAmount: 1})
	if err != nil {
		t.Fatal(err)
	}
	if got := p.Name(); got != contextfilter.DefaultName {
		t.Errorf("Name() = %q, want %q", got, contextfilter.DefaultName)
	}
	p, err = contextfilter.New(contextfilter.Config{RemoveAmount: 1, Name: "custom"})
	if err != nil {
		t.Fatal(err)
	}
	if got := p.Name(); got != "custom" {
		t.Errorf("Name() = %q, want %q", got, "custom")
	}
}

func TestFilter(t *testing.T) {
	dropModel := func(cs []*genai.Content) ([]*genai.Content, error) {
		var out []*genai.Content
		for _, c := range cs {
			if c.Role != genai.RoleModel {
				out = append(out, c)
			}
		}
		return out, nil
	}
	tests := []struct {
		name     string
		cfg      contextfilter.Config
		contents []*genai.Content
		want     []*genai.Content
	}{
		{
			name:     "no options keeps everything",
			cfg:      contextfilter.Config{RemoveAmount: 1},
			contents: []*genai.Content{user("u1"), modelText("m1")},
			want:     []*genai.Content{user("u1"), modelText("m1")},
		},
		{
			name:     "keeps last invocation",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2"), modelText("m2")},
			want:     []*genai.Content{user("u2"), modelText("m2")},
		},
		{
			name:     "consecutive user contents are one invocation",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2a"), user("u2b"), modelText("m2")},
			want:     []*genai.Content{user("u2a"), user("u2b"), modelText("m2")},
		},
		{
			name:     "non-positive keep does not truncate",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 0, RemoveAmount: 1},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2")},
			want:     []*genai.Content{user("u1"), modelText("m1"), user("u2")},
		},
		{
			name:     "fewer invocations than kept",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 3, RemoveAmount: 1},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2")},
			want:     []*genai.Content{user("u1"), modelText("m1"), user("u2")},
		},
		{
			name:     "below remove threshold is not truncated",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 2, RemoveAmount: 2},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2"), modelText("m2"), user("u3")},
			want:     []*genai.Content{user("u1"), modelText("m1"), user("u2"), modelText("m2"), user("u3")},
		},
		{
			name: "at remove threshold is truncated",
			cfg:  contextfilter.Config{NumInvocationsToKeep: 2, RemoveAmount: 2},
			contents: []*genai.Content{
				user("u1"), modelText("m1"), user("u2"), modelText("m2"), user("u3"), modelText("m3"), user("u4"),
			},
			want: []*genai.Content{user("u3"), modelText("m3"), user("u4")},
		},
		{
			name:     "function response is not an invocation start",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2"), call("t", "c1"), response("t", "c1"), modelText("m2")},
			want:     []*genai.Content{user("u2"), call("t", "c1"), response("t", "c1"), modelText("m2")},
		},
		{
			name: "split moves back to keep a call with its response",
			cfg:  contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			// The response in the kept invocation answers a call made in
			// the dropped one.
			contents: []*genai.Content{user("u1"), call("t", "c1"), user("u2"), response("t", "c1"), modelText("m2")},
			want:     []*genai.Content{call("t", "c1"), user("u2"), response("t", "c1"), modelText("m2")},
		},
		{
			name:     "unmatched response keeps everything",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2"), response("t", "unmatched")},
			want:     []*genai.Content{user("u1"), modelText("m1"), user("u2"), response("t", "unmatched")},
		},
		{
			name:     "calls and responses without IDs are not paired",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			contents: []*genai.Content{user("u1"), call("t", ""), user("u2"), response("t", ""), modelText("m2")},
			want:     []*genai.Content{user("u2"), response("t", ""), modelText("m2")},
		},
		{
			name:     "content with nil parts is tolerated",
			cfg:      contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1},
			contents: []*genai.Content{{Role: genai.RoleUser}, user("u1"), modelText("m1"), user("u2"), modelText("m2")},
			want:     []*genai.Content{user("u2"), modelText("m2")},
		},
		{
			name:     "custom filter",
			cfg:      contextfilter.Config{RemoveAmount: 1, CustomFilter: dropModel},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2")},
			want:     []*genai.Content{user("u1"), user("u2")},
		},
		{
			name: "custom filter runs after truncation",
			cfg: contextfilter.Config{NumInvocationsToKeep: 1, RemoveAmount: 1, CustomFilter: func(cs []*genai.Content) ([]*genai.Content, error) {
				return cs[1:], nil
			}},
			contents: []*genai.Content{user("u1"), modelText("m1"), user("u2"), modelText("m2")},
			want:     []*genai.Content{modelText("m2")},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := run(t, tt.cfg, tt.contents)
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("contents mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestCustomFilterErrorFailsModelCall(t *testing.T) {
	errFilter := errors.New("filter error")
	p, err := contextfilter.New(contextfilter.Config{
		NumInvocationsToKeep: 1,
		RemoveAmount:         1,
		CustomFilter: func(cs []*genai.Content) ([]*genai.Content, error) {
			// Mutate the input in place to check the request is unaffected.
			cs[0] = nil
			return nil, errFilter
		},
	})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	contents := []*genai.Content{user("u1"), modelText("m1"), user("u2"), modelText("m2")}
	req := &model.LLMRequest{Contents: contents}
	resp, err := p.BeforeModelCallback()(nil, req)
	if resp != nil {
		t.Errorf("BeforeModelCallback() response = %v, want nil", resp)
	}
	if !errors.Is(err, errFilter) {
		t.Errorf("BeforeModelCallback() error = %v, want %v", err, errFilter)
	}
	want := []*genai.Content{user("u1"), modelText("m1"), user("u2"), modelText("m2")}
	if diff := cmp.Diff(want, req.Contents); diff != "" {
		t.Errorf("contents mismatch (-want +got):\n%s", diff)
	}
}

func TestCustomFilterIsolation(t *testing.T) {
	errFilter := errors.New("filter error")
	for _, fail := range []bool{true, false} {
		t.Run(map[bool]string{true: "error", false: "success"}[fail], func(t *testing.T) {
			original := []*genai.Content{user("original"), response("tool", "id")}
			original[1].Parts[0].FunctionResponse.Response["result"] = map[string]any{"nested": []any{"original"}}
			p, err := contextfilter.New(contextfilter.Config{CustomFilter: func(cs []*genai.Content) ([]*genai.Content, error) {
				cs[0].Parts[0].Text = "changed"
				cs[1].Parts[0].FunctionResponse.Response["result"].(map[string]any)["nested"].([]any)[0] = "changed"
				if fail {
					return nil, errFilter
				}
				return cs, nil
			}})
			if err != nil {
				t.Fatal(err)
			}
			req := &model.LLMRequest{Contents: original}
			_, err = p.BeforeModelCallback()(nil, req)
			if fail && !errors.Is(err, errFilter) || !fail && err != nil {
				t.Fatalf("callback error = %v", err)
			}
			if original[0].Parts[0].Text != "original" {
				t.Error("filter mutated original text")
			}
			if original[1].Parts[0].FunctionResponse.Response["result"].(map[string]any)["nested"].([]any)[0] != "original" {
				t.Error("filter mutated original nested response")
			}
			if !fail && (req.Contents[0].Parts[0].Text != "changed" || req.Contents[1].Parts[0].FunctionResponse.Response["result"].(map[string]any)["nested"].([]any)[0] != "changed") {
				t.Error("filter edits not applied to request")
			}
		})
	}
}

func TestCustomFilterRunnerHistoryIsolation(t *testing.T) {
	for _, fail := range []bool{true, false} {
		t.Run(map[bool]string{true: "error", false: "success"}[fail], func(t *testing.T) {
			errFilter := errors.New("filter error")
			svc := session.InMemoryService()
			created, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "user", SessionID: "session"})
			if err != nil {
				t.Fatal(err)
			}
			contents := []*genai.Content{user("original"), call("tool", "id"), response("tool", "id")}
			contents[2].Parts[0].FunctionResponse.Response["result"] = map[string]any{"nested": []any{"original"}}
			for i, c := range contents {
				ev := session.NewEvent(t.Context(), "previous")
				ev.Author = "user"
				if i == 1 {
					ev.Author = "agent"
				}
				ev.Content = c
				if err := svc.AppendEvent(t.Context(), created.Session, ev); err != nil {
					t.Fatal(err)
				}
			}
			p, err := contextfilter.New(contextfilter.Config{CustomFilter: func(cs []*genai.Content) ([]*genai.Content, error) {
				cs[0].Parts[0].Text = "changed"
				for _, c := range cs {
					for _, part := range c.Parts {
						if part.FunctionResponse != nil {
							part.FunctionResponse.Response["result"].(map[string]any)["nested"].([]any)[0] = "changed"
						}
					}
				}
				if fail {
					return nil, errFilter
				}
				return cs, nil
			}})
			if err != nil {
				t.Fatal(err)
			}
			mock := &testutil.MockModel{Responses: []*genai.Content{modelText("done")}}
			a, err := llmagent.New(llmagent.Config{Name: "agent", Model: mock})
			if err != nil {
				t.Fatal(err)
			}
			r, err := runner.New(runner.Config{AppName: "app", Agent: a, SessionService: svc, PluginConfig: runner.PluginConfig{Plugins: []*plugin.Plugin{p}}})
			if err != nil {
				t.Fatal(err)
			}
			var runErr error
			for _, e := range r.Run(t.Context(), "user", "session", user("next"), agent.RunConfig{}) {
				if e != nil {
					runErr = e
				}
			}
			if fail && !errors.Is(runErr, errFilter) || !fail && runErr != nil {
				t.Fatalf("Run error = %v", runErr)
			}
			got, err := svc.Get(t.Context(), &session.GetRequest{AppName: "app", UserID: "user", SessionID: "session"})
			if err != nil {
				t.Fatal(err)
			}
			events := got.Session.Events()
			if events.At(0).Content.Parts[0].Text != "original" || events.At(2).Content.Parts[0].FunctionResponse.Response["result"].(map[string]any)["nested"].([]any)[0] != "original" {
				t.Error("filter mutated persisted history")
			}
			if !fail {
				if len(mock.Requests) != 1 {
					t.Fatalf("model requests = %d, want 1", len(mock.Requests))
				}
				request := mock.Requests[0]
				if request.Contents[0].Parts[0].Text != "changed" || request.Contents[2].Parts[0].FunctionResponse.Response["result"].(map[string]any)["nested"].([]any)[0] != "changed" {
					t.Error("filter edits did not reach model request")
				}
			}
		})
	}
}

type (
	privatePayload struct{ value *int }
	privateScalar  struct{ value int }
	namedPointer   *int
	mapA           map[string]int
	mapB           map[string]int
)

func TestCustomFilterCopyValues(t *testing.T) {
	number := 7
	values := make([]int, 1, 2)
	values[:2][1] = 9
	cycle := map[string]any{}
	cycle["self"] = cycle
	payload := map[string]any{"pointer": namedPointer(&number), "slice": values, "cycle": cycle, "nil": nil, "empty private ref": privatePayload{}, "private scalar": privateScalar{value: 4}}
	input := response("tool", "id")
	input.Parts[0].FunctionResponse.Response = payload
	p, err := contextfilter.New(contextfilter.Config{CustomFilter: func(cs []*genai.Content) ([]*genai.Content, error) {
		got := cs[0].Parts[0].FunctionResponse.Response
		*got["pointer"].(namedPointer) = 8
		got["slice"].([]int)[:2][1] = 10
		got["cycle"].(map[string]any)["self"].(map[string]any)["added"] = true
		return cs, nil
	}})
	if err != nil {
		t.Fatal(err)
	}
	req := &model.LLMRequest{Contents: []*genai.Content{input}}
	if _, err := p.BeforeModelCallback()(nil, req); err != nil {
		t.Fatal(err)
	}
	if number != 7 || values[:2][1] != 9 || cycle["added"] != nil {
		t.Error("filter mutated original payload")
	}
	got := req.Contents[0].Parts[0].FunctionResponse.Response
	if *got["pointer"].(namedPointer) != 8 || got["slice"].([]int)[:2][1] != 10 || got["cycle"].(map[string]any)["added"] != true {
		t.Error("copied payload lost filter changes or cycle")
	}
}

func TestCustomFilterRejectsUncopyableValues(t *testing.T) {
	n := 1
	for _, tc := range []struct {
		name  string
		value any
	}{
		{"channel", make(chan int)},
		{"channel in array", [1]any{make(chan int)}},
		{"private reference", privatePayload{value: &n}},
		{"reference map key", map[*int]string{&n: "value"}},
		{"array map key with reference", map[[1]*int]string{{&n}: "value"}},
		{"struct map key with reference", map[struct{ p *int }]string{{p: &n}: "value"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			input := response("tool", "id")
			input.Parts[0].FunctionResponse.Response["result"] = tc.value
			called := false
			p, err := contextfilter.New(contextfilter.Config{CustomFilter: func(cs []*genai.Content) ([]*genai.Content, error) { called = true; return cs, nil }})
			if err != nil {
				t.Fatal(err)
			}
			req := &model.LLMRequest{Contents: []*genai.Content{input}}
			if _, err := p.BeforeModelCallback()(nil, req); err == nil {
				t.Error("expected copy error")
			}
			if called || req.Contents[0] != input {
				t.Error("filter ran or request changed after copy failure")
			}
		})
	}
}

func TestCustomFilterRejectsOverlappingValues(t *testing.T) {
	values := []int{1, 2}
	shared := mapA{"x": 1}
	for _, payload := range []map[string]any{
		{"a": values[:1], "b": values[:2]},
		{"a": values, "b": &values[0]},
		{"a": shared, "b": mapB(shared)},
	} {
		input := response("tool", "id")
		input.Parts[0].FunctionResponse.Response = payload
		called := false
		p, err := contextfilter.New(contextfilter.Config{CustomFilter: func(cs []*genai.Content) ([]*genai.Content, error) { called = true; return cs, nil }})
		if err != nil {
			t.Fatal(err)
		}
		req := &model.LLMRequest{Contents: []*genai.Content{input}}
		if _, err := p.BeforeModelCallback()(nil, req); err == nil {
			t.Error("expected error for overlapping values")
		}
		if called || req.Contents[0] != input {
			t.Error("filter ran or request changed after copy failure")
		}
	}
}
