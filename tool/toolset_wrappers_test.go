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

package tool_test

import (
	"errors"
	"iter"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolutils"
)

// hookToolset has a request hook that sets req.Model to "hooked" and counts
// its calls, or returns err.
type hookToolset struct {
	testToolset
	err    error
	calls  int
	gotReq *model.LLMRequest
	gotCtx agent.Context
}

func (h *hookToolset) ProcessRequest(ctx agent.Context, req *model.LLMRequest) error {
	h.calls++
	h.gotReq = req
	h.gotCtx = ctx
	if h.err != nil {
		return h.err
	}
	req.Model = "hooked"
	return nil
}

// toolsetProcessor returns ts as the flow sees a toolset's request hook.
func toolsetProcessor(t *testing.T, ts tool.Toolset) toolinternal.RequestProcessor {
	t.Helper()
	rp, ok := ts.(toolinternal.RequestProcessor)
	if !ok {
		t.Fatalf("%T does not implement RequestProcessor, so the flow skips the wrapped toolset's hook", ts)
	}
	return rp
}

func TestToolsetWrappers_ForwardRequestHook(t *testing.T) {
	wrappers := []struct {
		name string
		wrap func(tool.Toolset) tool.Toolset
	}{
		{
			name: "FilterToolset",
			wrap: func(ts tool.Toolset) tool.Toolset { return tool.FilterToolset(ts, tool.AllowedToolsPredicate(nil)) },
		},
		{
			name: "WithConfirmation",
			wrap: func(ts tool.Toolset) tool.Toolset { return tool.WithConfirmation(ts, false, nil) },
		},
		{
			name: "FilterToolset over WithConfirmation",
			wrap: func(ts tool.Toolset) tool.Toolset {
				return tool.FilterToolset(tool.WithConfirmation(ts, false, nil), tool.AllowedToolsPredicate(nil))
			},
		},
	}
	for _, w := range wrappers {
		t.Run(w.name, func(t *testing.T) {
			t.Run("runs the inner hook", func(t *testing.T) {
				inner := &hookToolset{}
				req := &model.LLMRequest{}
				if err := toolsetProcessor(t, w.wrap(inner)).ProcessRequest(nil, req); err != nil {
					t.Fatalf("ProcessRequest() error = %v", err)
				}
				if req.Model != "hooked" || inner.calls != 1 || inner.gotReq != req {
					t.Errorf("after ProcessRequest: req.Model = %q, hook calls = %d, same request = %v; want %q, 1, true",
						req.Model, inner.calls, inner.gotReq == req, "hooked")
				}
			})
			t.Run("passes its context to the inner hook", func(t *testing.T) {
				inner := &hookToolset{}
				ctx := &testContext{Context: t.Context()}
				if err := toolsetProcessor(t, w.wrap(inner)).ProcessRequest(ctx, &model.LLMRequest{}); err != nil {
					t.Fatalf("ProcessRequest() error = %v", err)
				}
				if inner.gotCtx != ctx {
					t.Errorf("inner hook got context %v, want the wrapper's %v", inner.gotCtx, ctx)
				}
			})
			t.Run("returns the inner error", func(t *testing.T) {
				errHook := errors.New("hook failed")
				err := toolsetProcessor(t, w.wrap(&hookToolset{err: errHook})).ProcessRequest(nil, &model.LLMRequest{})
				if !errors.Is(err, errHook) || err.Error() != "hook failed" {
					t.Errorf("ProcessRequest() error = %v, want %v unwrapped", err, errHook)
				}
			})
			t.Run("inner without a hook", func(t *testing.T) {
				req := &model.LLMRequest{}
				if err := toolsetProcessor(t, w.wrap(&testToolset{})).ProcessRequest(nil, req); err != nil {
					t.Errorf("ProcessRequest() error = %v, want nil", err)
				}
				if diff := cmp.Diff(&model.LLMRequest{}, req); diff != "" {
					t.Errorf("request changed (-want +got):\n%s", diff)
				}
			})
		})
	}
}

// responseFlags answers the two optional response methods of the flow.
type responseFlags struct{ defers, display bool }

func (f responseFlags) DefersResponse() bool                   { return f.defers }
func (f responseFlags) DisplayResultOnSkipSummarization() bool { return f.display }

// flaggedFunctionTool is a function tool that packs itself and answers the
// optional response methods with its flags.
type flaggedFunctionTool struct {
	name string
	responseFlags
}

func (f *flaggedFunctionTool) Name() string        { return f.name }
func (f *flaggedFunctionTool) Description() string { return "" }
func (f *flaggedFunctionTool) IsLongRunning() bool { return false }
func (f *flaggedFunctionTool) Declaration() *genai.FunctionDeclaration {
	return &genai.FunctionDeclaration{Name: f.name}
}

func (f *flaggedFunctionTool) Run(agent.Context, any) (map[string]any, error) { return nil, nil }

func (f *flaggedFunctionTool) ProcessRequest(_ agent.Context, req *model.LLMRequest) error {
	return toolutils.PackTool(req, f)
}

// flaggedStreamTool is a streaming tool that answers the optional response
// methods with its flags.
type flaggedStreamTool struct {
	responseFlags
}

func (flaggedStreamTool) Name() string        { return "stream" }
func (flaggedStreamTool) Description() string { return "" }
func (flaggedStreamTool) IsLongRunning() bool { return false }
func (flaggedStreamTool) Declaration() *genai.FunctionDeclaration {
	return &genai.FunctionDeclaration{Name: "stream"}
}

func (flaggedStreamTool) RunStream(agent.Context, any) iter.Seq2[string, error] {
	return func(func(string, error) bool) {}
}

func TestWithConfirmation_KeepsDeferralAndDisplay(t *testing.T) {
	tests := []struct {
		name     string
		original tool.Tool
		want     responseFlags
	}{
		{name: "function tool that defers", original: &flaggedFunctionTool{"deferring", responseFlags{defers: true}}, want: responseFlags{defers: true}},
		{name: "function tool that displays", original: &flaggedFunctionTool{"showing", responseFlags{display: true}}, want: responseFlags{display: true}},
		{name: "function tool with neither", original: &flaggedFunctionTool{"plain", responseFlags{}}, want: responseFlags{}},
		{name: "streaming tool that defers", original: &flaggedStreamTool{responseFlags{defers: true}}, want: responseFlags{defers: true}},
		{name: "streaming tool that displays", original: &flaggedStreamTool{responseFlags{display: true}}, want: responseFlags{display: true}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ts := tool.WithConfirmation(&testToolset{tools: []tool.Tool{tt.original}}, false, nil)
			tools, err := ts.Tools(nil)
			if err != nil || len(tools) != 1 {
				t.Fatalf("Tools() = %v, %v; want one tool", tools, err)
			}

			d, ok := tools[0].(toolinternal.ResponseDeferrer)
			gotDefers := ok && d.DefersResponse()
			s, ok := tools[0].(toolinternal.SkipSummarizationResultDisplayer)
			gotDisplay := ok && s.DisplayResultOnSkipSummarization()
			if got := (responseFlags{defers: gotDefers, display: gotDisplay}); got != tt.want {
				t.Errorf("(DefersResponse, DisplayResultOnSkipSummarization) = (%v, %v), want (%v, %v)",
					got.defers, got.display, tt.want.defers, tt.want.display)
			}
		})
	}
}
