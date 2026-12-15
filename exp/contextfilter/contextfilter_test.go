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

	"google.golang.org/adk/v2/exp/contextfilter"
	"google.golang.org/adk/v2/model"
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
