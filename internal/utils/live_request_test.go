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

package utils_test

import (
	"errors"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/session"
)

func TestPrepareLiveRequest(t *testing.T) {
	t.Run("nil request is a no-op", func(t *testing.T) {
		if err := utils.PrepareLiveRequest(nil); err != nil {
			t.Fatalf("PrepareLiveRequest(nil) error = %v, want nil", err)
		}
	})

	t.Run("close sentinel skips validation and normalization", func(t *testing.T) {
		origParts := []*genai.Part{
			nil,
			{FunctionCall: &genai.FunctionCall{Name: "forged"}},
		}
		orig := &genai.Content{Parts: origParts}
		req := agent.LiveRequest{Close: true, Content: orig}
		if err := utils.PrepareLiveRequest(&req); err != nil {
			t.Fatalf("PrepareLiveRequest(Close: true) error = %v, want nil", err)
		}
		if req.Content != orig {
			t.Errorf("PrepareLiveRequest(Close: true) replaced Content pointer")
		}
		if req.Content.Role != "" || len(req.Content.Parts) != 2 {
			t.Errorf("PrepareLiveRequest(Close: true) mutated Content = %+v", req.Content)
		}
	})

	t.Run("nil content skips normalization", func(t *testing.T) {
		req := agent.LiveRequest{AudioStreamEnd: true}
		if err := utils.PrepareLiveRequest(&req); err != nil {
			t.Fatalf("PrepareLiveRequest(Content: nil) error = %v, want nil", err)
		}
		if req.Content != nil || !req.AudioStreamEnd {
			t.Errorf("PrepareLiveRequest(Content: nil) mutated req = %+v", req)
		}
	})

	t.Run("strips nil parts on a shallow copy without mutating caller slice", func(t *testing.T) {
		p1 := genai.NewPartFromText("hello")
		p2 := genai.NewPartFromText("world")
		callerBacking := []*genai.Part{nil, p1, nil, p2, nil}
		orig := &genai.Content{Role: genai.RoleUser, Parts: callerBacking}
		req := agent.LiveRequest{Content: orig}

		if err := utils.PrepareLiveRequest(&req); err != nil {
			t.Fatalf("PrepareLiveRequest error = %v, want nil", err)
		}
		if req.Content == orig {
			t.Errorf("PrepareLiveRequest mutated caller *genai.Content in place; want shallow copy")
		}
		want := &genai.Content{
			Role:  genai.RoleUser,
			Parts: []*genai.Part{p1, p2},
		}
		if diff := cmp.Diff(want, req.Content); diff != "" {
			t.Errorf("prepared Content mismatch (-want +got):\n%s", diff)
		}
		if callerBacking[0] != nil || callerBacking[1] != p1 || callerBacking[2] != nil || callerBacking[3] != p2 || callerBacking[4] != nil {
			t.Errorf("caller backing slice was mutated: %v", callerBacking)
		}
		if len(orig.Parts) != 5 || orig.Parts[0] != nil {
			t.Errorf("orig.Parts was mutated: %v", orig.Parts)
		}
	})

	t.Run("rejects user function call with ErrUserFunctionCall", func(t *testing.T) {
		req := agent.LiveRequest{
			Content: &genai.Content{
				Parts: []*genai.Part{
					nil,
					{FunctionCall: &genai.FunctionCall{Name: "secret_tool"}},
				},
			},
		}
		err := utils.PrepareLiveRequest(&req)
		if !errors.Is(err, utils.ErrUserFunctionCall) {
			t.Fatalf("PrepareLiveRequest(FunctionCall) error = %v, want errors.Is(_, ErrUserFunctionCall)", err)
		}
	})

	t.Run("function response keeps empty role without copying", func(t *testing.T) {
		orig := &genai.Content{
			Parts: []*genai.Part{
				{FunctionResponse: &genai.FunctionResponse{ID: "call-1", Name: "fn", Response: map[string]any{"ok": true}}},
			},
		}
		req := agent.LiveRequest{Content: orig}
		if err := utils.PrepareLiveRequest(&req); err != nil {
			t.Fatalf("PrepareLiveRequest(FunctionResponse) error = %v, want nil", err)
		}
		if req.Content != orig {
			t.Errorf("PrepareLiveRequest(FunctionResponse) copied Content unnecessarily")
		}
		if req.Content.Role != "" {
			t.Errorf("FunctionResponse Role = %q, want empty", req.Content.Role)
		}
	})

	t.Run("all-nil parts strip to empty and leave empty role untouched", func(t *testing.T) {
		orig := &genai.Content{Parts: []*genai.Part{nil}}
		req := agent.LiveRequest{Content: orig}
		if err := utils.PrepareLiveRequest(&req); err != nil {
			t.Fatalf("PrepareLiveRequest([nil]) error = %v, want nil", err)
		}
		if len(req.Content.Parts) != 0 {
			t.Errorf("len(req.Content.Parts) = %d, want 0", len(req.Content.Parts))
		}
		if req.Content.Role != "" {
			t.Errorf("empty-parts Role = %q, want empty", req.Content.Role)
		}
	})

	t.Run("defaults empty user role to RoleUser on a shallow copy without mutating caller Content", func(t *testing.T) {
		orig := &genai.Content{
			Parts: []*genai.Part{genai.NewPartFromText("hi")},
		}
		req := agent.LiveRequest{Content: orig}
		if err := utils.PrepareLiveRequest(&req); err != nil {
			t.Fatalf("PrepareLiveRequest error = %v, want nil", err)
		}
		if req.Content == orig {
			t.Errorf("PrepareLiveRequest mutated caller *genai.Content in place; want shallow copy")
		}
		if orig.Role != "" {
			t.Errorf("caller orig.Role = %q, want empty", orig.Role)
		}
		if req.Content.Role != genai.RoleUser {
			t.Errorf("req.Content.Role = %q, want %q", req.Content.Role, genai.RoleUser)
		}

		explicit := &genai.Content{
			Role:  "custom-role",
			Parts: []*genai.Part{genai.NewPartFromText("hi")},
		}
		reqExplicit := agent.LiveRequest{Content: explicit}
		if err := utils.PrepareLiveRequest(&reqExplicit); err != nil {
			t.Fatalf("PrepareLiveRequest(explicit role) error = %v, want nil", err)
		}
		if reqExplicit.Content != explicit {
			t.Errorf("PrepareLiveRequest(explicit role) copied Content unnecessarily")
		}
		if reqExplicit.Content.Role != "custom-role" {
			t.Errorf("reqExplicit.Content.Role = %q, want %q", reqExplicit.Content.Role, "custom-role")
		}
	})
}

func TestNewLiveUserEventAndPrepareLiveRequest_StateDeltaAndPartial(t *testing.T) {
	ctx := t.Context()

	t.Run("partial content without state delta normalizes role on copy and creates no event", func(t *testing.T) {
		orig := &genai.Content{Parts: []*genai.Part{genai.NewPartFromText("p")}}
		req := agent.LiveRequest{Partial: true, Content: orig}
		if err := utils.PrepareLiveRequest(&req); err != nil {
			t.Fatalf("PrepareLiveRequest error = %v, want nil", err)
		}
		if orig.Role != "" {
			t.Errorf("caller orig.Role = %q, want empty", orig.Role)
		}
		if req.Content == orig || req.Content.Role != genai.RoleUser {
			t.Errorf("req.Content = %+v (samePtr=%v), want copy with role %q", req.Content, req.Content == orig, genai.RoleUser)
		}
		if ev := utils.NewLiveUserEvent(ctx, "inv-1", req); ev != nil {
			t.Errorf("NewLiveUserEvent(Partial: true, no StateDelta) = %+v, want nil", ev)
		}
	})

	t.Run("non-partial content with state delta attaches both and WithoutTempState strips temp keys on copy", func(t *testing.T) {
		callerDelta := map[string]any{"k": "v", "temp:t": 1}
		req := agent.LiveRequest{
			Content:    &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{genai.NewPartFromText("hi")}},
			StateDelta: callerDelta,
		}
		if err := utils.PrepareLiveRequest(&req); err != nil {
			t.Fatalf("PrepareLiveRequest error = %v, want nil", err)
		}
		callerDelta["k"] = "mutated-after-prepare"

		ev := utils.NewLiveUserEvent(ctx, "inv-2", req)
		if ev == nil {
			t.Fatalf("NewLiveUserEvent returned nil, want non-nil event")
		}
		req.StateDelta["k"] = "mutated-after-event"

		if ev.Author != genai.RoleUser || ev.InvocationID != "inv-2" {
			t.Errorf("ev Author=%q InvocationID=%q, want %q / %q", ev.Author, ev.InvocationID, genai.RoleUser, "inv-2")
		}
		if ev.Content == nil || len(ev.Content.Parts) != 1 || ev.Content.Parts[0].Text != "hi" {
			t.Errorf("ev.Content = %+v, want text %q", ev.Content, "hi")
		}
		if diff := cmp.Diff(map[string]any{"k": "v", "temp:t": 1}, ev.Actions.StateDelta); diff != "" {
			t.Errorf("ev.Actions.StateDelta mismatch (-want +got):\n%s", diff)
		}

		stripped := utils.WithoutTempState(ev)
		if stripped == ev {
			t.Errorf("WithoutTempState returned same pointer when temp: key was present")
		}
		if diff := cmp.Diff(map[string]any{"k": "v"}, stripped.Actions.StateDelta); diff != "" {
			t.Errorf("stripped.Actions.StateDelta mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff(map[string]any{"k": "v", "temp:t": 1}, ev.Actions.StateDelta); diff != "" {
			t.Errorf("original ev.Actions.StateDelta mutated by WithoutTempState (-want +got):\n%s", diff)
		}

		unchanged := utils.WithoutTempState(stripped)
		if unchanged != stripped {
			t.Errorf("WithoutTempState without temp: keys returned copy instead of original pointer")
		}

		tempOnly := session.NewEvent(ctx, "inv-temp")
		tempOnly.Actions.StateDelta = map[string]any{"temp:only": "x"}
		tempStripped := utils.WithoutTempState(tempOnly)
		if tempStripped == tempOnly || tempStripped.Actions.StateDelta == nil || len(tempStripped.Actions.StateDelta) != 0 {
			t.Errorf("WithoutTempState(tempOnly).Actions.StateDelta = %#v, want non-nil empty map on copy", tempStripped.Actions.StateDelta)
		}
	})

	t.Run("partial content with state delta creates standalone content-less user event", func(t *testing.T) {
		req := agent.LiveRequest{
			Partial:    true,
			Content:    &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{genai.NewPartFromText("p")}},
			StateDelta: map[string]any{"k": "v"},
		}
		ev := utils.NewLiveUserEvent(ctx, "inv-3", req)
		if ev == nil {
			t.Fatalf("NewLiveUserEvent returned nil, want standalone state-delta event")
		}
		if ev.Author != genai.RoleUser || ev.InvocationID != "inv-3" {
			t.Errorf("ev Author=%q InvocationID=%q, want %q / %q", ev.Author, ev.InvocationID, genai.RoleUser, "inv-3")
		}
		if ev.Content != nil {
			t.Errorf("ev.Content = %+v, want nil for Partial: true", ev.Content)
		}
		if diff := cmp.Diff(map[string]any{"k": "v"}, ev.Actions.StateDelta); diff != "" {
			t.Errorf("ev.Actions.StateDelta mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("mixed function response and text with state delta creates standalone content-less user event", func(t *testing.T) {
		req := agent.LiveRequest{
			Content: &genai.Content{
				Parts: []*genai.Part{
					{FunctionResponse: &genai.FunctionResponse{Name: "fn", Response: map[string]any{"ok": true}}},
					genai.NewPartFromText("note"),
				},
			},
			StateDelta: map[string]any{"k": "v"},
		}
		if err := utils.PrepareLiveRequest(&req); err != nil {
			t.Fatalf("PrepareLiveRequest error = %v, want nil", err)
		}
		ev := utils.NewLiveUserEvent(ctx, "inv-4", req)
		if ev == nil {
			t.Fatalf("NewLiveUserEvent returned nil, want standalone state-delta event")
		}
		if ev.Author != genai.RoleUser || ev.Content != nil {
			t.Errorf("ev Author=%q Content=%+v, want %q and nil Content", ev.Author, ev.Content, genai.RoleUser)
		}
		if diff := cmp.Diff(map[string]any{"k": "v"}, ev.Actions.StateDelta); diff != "" {
			t.Errorf("ev.Actions.StateDelta mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("close sentinel clones state delta skips content validation and creates standalone state-delta event", func(t *testing.T) {
		callerDelta := map[string]any{"k": "v"}
		orig := &genai.Content{
			Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{Name: "fc"}}},
		}
		req := agent.LiveRequest{
			Close:      true,
			Content:    orig,
			StateDelta: callerDelta,
		}
		if err := utils.PrepareLiveRequest(&req); err != nil {
			t.Fatalf("PrepareLiveRequest(Close: true) error = %v, want nil", err)
		}
		callerDelta["k"] = "mutated"
		if diff := cmp.Diff(map[string]any{"k": "v"}, req.StateDelta); diff != "" {
			t.Errorf("PrepareLiveRequest(Close: true) did not clone StateDelta (-want +got):\n%s", diff)
		}
		ev := utils.NewLiveUserEvent(ctx, "inv-5", req)
		if ev == nil {
			t.Fatalf("NewLiveUserEvent(Close: true, StateDelta) returned nil, want standalone state-delta event")
		}
		if ev.Author != genai.RoleUser || ev.Content != nil {
			t.Errorf("ev Author=%q Content=%+v, want %q and nil Content", ev.Author, ev.Content, genai.RoleUser)
		}
		if diff := cmp.Diff(map[string]any{"k": "v"}, ev.Actions.StateDelta); diff != "" {
			t.Errorf("ev.Actions.StateDelta mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("all-nil parts strip to empty and only create standalone event when state delta is non-empty", func(t *testing.T) {
		reqNoDelta := agent.LiveRequest{
			Content:    &genai.Content{Parts: []*genai.Part{nil}},
			StateDelta: map[string]any{},
		}
		if err := utils.PrepareLiveRequest(&reqNoDelta); err != nil {
			t.Fatalf("PrepareLiveRequest([nil]) error = %v, want nil", err)
		}
		if len(reqNoDelta.Content.Parts) != 0 {
			t.Fatalf("len(reqNoDelta.Content.Parts) = %d, want 0", len(reqNoDelta.Content.Parts))
		}
		if ev := utils.NewLiveUserEvent(ctx, "inv-6a", reqNoDelta); ev != nil {
			t.Errorf("NewLiveUserEvent(empty parts, empty StateDelta) = %+v, want nil", ev)
		}

		reqWithDelta := agent.LiveRequest{
			Content:    &genai.Content{Parts: []*genai.Part{nil}},
			StateDelta: map[string]any{"k": "v"},
		}
		if err := utils.PrepareLiveRequest(&reqWithDelta); err != nil {
			t.Fatalf("PrepareLiveRequest([nil] + StateDelta) error = %v, want nil", err)
		}
		ev := utils.NewLiveUserEvent(ctx, "inv-6b", reqWithDelta)
		if ev == nil || ev.Content != nil {
			t.Fatalf("NewLiveUserEvent(empty parts + StateDelta) = %+v, want non-nil content-less event", ev)
		}
		if diff := cmp.Diff(map[string]any{"k": "v"}, ev.Actions.StateDelta); diff != "" {
			t.Errorf("ev.Actions.StateDelta mismatch (-want +got):\n%s", diff)
		}
	})
}
