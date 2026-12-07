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

package main

import (
	"fmt"
	"regexp"
	"strings"
	"sync"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
)

// redactor replaces every match of pattern with a placeholder before an event
// is stored, and puts the original back into model requests made by the same
// invocation. Originals live only in memory, keyed by invocation ID, and are
// dropped when the invocation ends.
type redactor struct {
	pattern *regexp.Regexp

	mu        sync.Mutex
	originals map[string]map[string]string // invocation ID -> placeholder -> original
}

func newRedactionPlugin(pattern *regexp.Regexp) (*plugin.Plugin, error) {
	return newRedactor(pattern).plugin()
}

func newRedactor(pattern *regexp.Regexp) *redactor {
	return &redactor{pattern: pattern, originals: map[string]map[string]string{}}
}

func (r *redactor) plugin() (*plugin.Plugin, error) {
	return plugin.New(plugin.Config{
		Name: "redaction",
		// The user message is stored before the agent runs and never passes
		// through OnEventCallback, so it needs its own hook.
		OnUserMessageCallback: func(ic agent.InvocationContext, msg *genai.Content) (*genai.Content, error) {
			out, changed := r.redact(ic.InvocationID(), msg)
			if !changed {
				return nil, nil
			}
			return out, nil
		},
		OnEventCallback: func(ic agent.InvocationContext, ev *session.Event) (*session.Event, error) {
			out, changed := r.redact(ic.InvocationID(), ev.Content)
			if !changed {
				return nil, nil
			}
			// A copy, not an in-place edit: the flow runs the function calls
			// from ev's content, so editing it would hand tools the placeholder.
			redacted := *ev
			redacted.Content = out
			return &redacted, nil
		},
		BeforeModelCallback: func(ctx agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
			r.restore(ctx.InvocationID(), req)
			return nil, nil
		},
		AfterRunCallback: func(ic agent.InvocationContext) {
			r.mu.Lock()
			delete(r.originals, ic.InvocationID())
			r.mu.Unlock()
		},
	})
}

// redact returns a copy of c with every match replaced, and reports whether
// anything matched.
func (r *redactor) redact(invocationID string, c *genai.Content) (*genai.Content, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	changed := false
	out := rewriteContent(c, func(s string) string {
		return r.pattern.ReplaceAllStringFunc(s, func(match string) string {
			changed = true
			originals := r.originals[invocationID]
			if originals == nil {
				originals = map[string]string{}
				r.originals[invocationID] = originals
			}
			// The invocation ID keeps a placeholder from an earlier turn from
			// being mistaken for one of this turn's.
			placeholder := fmt.Sprintf("[redacted:%s#%d]", invocationID, len(originals)+1)
			originals[placeholder] = match
			return placeholder
		})
	})
	return out, changed
}

// restore puts this invocation's originals back into req. Placeholders from
// earlier invocations stay, because their originals are gone.
func (r *redactor) restore(invocationID string, req *model.LLMRequest) {
	r.mu.Lock()
	originals := r.originals[invocationID]
	pairs := make([]string, 0, 2*len(originals))
	for placeholder, original := range originals {
		pairs = append(pairs, placeholder, original)
	}
	r.mu.Unlock()
	if len(pairs) == 0 {
		return
	}
	replacer := strings.NewReplacer(pairs...)
	for i, c := range req.Contents {
		req.Contents[i] = rewriteContent(c, replacer.Replace)
	}
}

// rewriteContent returns a copy of c with f applied to every text part and to
// every string inside function call arguments and function responses.
func rewriteContent(c *genai.Content, f func(string) string) *genai.Content {
	if c == nil {
		return nil
	}
	out := *c
	out.Parts = make([]*genai.Part, len(c.Parts))
	for i, p := range c.Parts {
		if p == nil {
			continue
		}
		np := *p
		np.Text = f(p.Text)
		if p.FunctionCall != nil {
			fc := *p.FunctionCall
			fc.Args = rewriteValue(fc.Args, f).(map[string]any)
			np.FunctionCall = &fc
		}
		if p.FunctionResponse != nil {
			fr := *p.FunctionResponse
			fr.Response = rewriteValue(fr.Response, f).(map[string]any)
			np.FunctionResponse = &fr
		}
		out.Parts[i] = &np
	}
	return &out
}

func rewriteValue(v any, f func(string) string) any {
	switch v := v.(type) {
	case string:
		return f(v)
	case map[string]any:
		if v == nil {
			return v
		}
		out := make(map[string]any, len(v))
		for k, e := range v {
			out[k] = rewriteValue(e, f)
		}
		return out
	case []any:
		out := make([]any, len(v))
		for i, e := range v {
			out[i] = rewriteValue(e, f)
		}
		return out
	default:
		return v
	}
}
