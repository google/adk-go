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
	"crypto/rand"
	"encoding/json"
	"fmt"
	"reflect"
	"regexp"
	"strings"
	"sync"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
)

// invocationKey scopes stored originals to one invocation within one session,
// so another session cannot restore or delete them even if it shares an
// invocation ID.
type invocationKey struct {
	appName, userID, sessionID, invocationID string
}

func keyFromInvocation(ic agent.InvocationContext) invocationKey {
	k := invocationKey{invocationID: ic.InvocationID()}
	if s := ic.Session(); s != nil {
		k.appName = s.AppName()
		k.userID = s.UserID()
		k.sessionID = s.ID()
	}
	return k
}

func keyFromContext(ctx agent.Context) invocationKey {
	return invocationKey{
		appName:      ctx.AppName(),
		userID:       ctx.UserID(),
		sessionID:    ctx.SessionID(),
		invocationID: ctx.InvocationID(),
	}
}

// redactor replaces every match of pattern with a placeholder before an event
// is stored, and puts the original back into model requests made by the same
// invocation. Originals live only in memory, scoped to one session and
// invocation, and are dropped in AfterRunCallback when the run completes.
type redactor struct {
	pattern *regexp.Regexp

	mu        sync.Mutex
	originals map[invocationKey]map[string]string // session+invocation -> placeholder -> original
}

func newRedactionPlugin(pattern *regexp.Regexp) (*plugin.Plugin, error) {
	return newRedactor(pattern).plugin()
}

func newRedactor(pattern *regexp.Regexp) *redactor {
	return &redactor{pattern: pattern, originals: map[invocationKey]map[string]string{}}
}

func (r *redactor) plugin() (*plugin.Plugin, error) {
	return plugin.New(plugin.Config{
		Name: "redaction",
		// The user message is stored before the agent runs and never passes
		// through OnEventCallback, so it needs its own hook.
		OnUserMessageCallback: func(ic agent.InvocationContext, msg *genai.Content) (*genai.Content, error) {
			out, changed := r.redact(keyFromInvocation(ic), msg)
			if !changed {
				return nil, nil
			}
			return out, nil
		},
		OnEventCallback: func(ic agent.InvocationContext, ev *session.Event) (*session.Event, error) {
			if ev.Partial {
				// A match can straddle streamed chunks, and redacting both a
				// partial chunk and the final aggregated event would mint two
				// placeholders for the same value. Strip partial content and
				// state so the client sees only the redacted final event.
				if ev.Content == nil && len(ev.Actions.StateDelta) == 0 {
					return nil, nil
				}
				redacted := *ev
				redacted.Content = nil
				redacted.Actions.StateDelta = nil
				return &redacted, nil
			}
			key := keyFromInvocation(ic)
			content, contentChanged := r.redact(key, ev.Content)
			stateDelta, stateChanged := r.redactMap(key, ev.Actions.StateDelta)
			if !contentChanged && !stateChanged {
				return nil, nil
			}
			// A copy, not an in-place edit: the flow runs the function calls
			// from ev's content, so editing it would hand tools the placeholder.
			redacted := *ev
			if contentChanged {
				redacted.Content = content
			}
			if stateChanged {
				redacted.Actions.StateDelta = stateDelta
			}
			return &redacted, nil
		},
		BeforeModelCallback: func(ctx agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
			r.restore(keyFromContext(ctx), req)
			return nil, nil
		},
		AfterRunCallback: func(ic agent.InvocationContext) {
			r.mu.Lock()
			delete(r.originals, keyFromInvocation(ic))
			r.mu.Unlock()
		},
	})
}

// redact returns a copy of c with every match replaced, and reports whether
// anything matched.
func (r *redactor) redact(key invocationKey, c *genai.Content) (*genai.Content, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	changed := false
	out := rewriteContent(c, r.replaceLocked(key, &changed))
	return out, changed
}

func (r *redactor) redactMap(key invocationKey, m map[string]any) (map[string]any, bool) {
	if len(m) == 0 {
		return m, false
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	changed := false
	out := rewriteValue(m, r.replaceLocked(key, &changed)).(map[string]any)
	return out, changed
}

func (r *redactor) replaceLocked(key invocationKey, changed *bool) func(string) string {
	return func(s string) string {
		return r.pattern.ReplaceAllStringFunc(s, func(match string) string {
			*changed = true
			originals := r.originals[key]
			if originals == nil {
				originals = map[string]string{}
				r.originals[key] = originals
			}
			// A random placeholder never repeats, so one stored by an earlier
			// turn, or by a paused run before a restart, cannot be restored
			// with a later value.
			placeholder := fmt.Sprintf("[redacted:%s]", rand.Text())
			originals[placeholder] = match
			return placeholder
		})
	}
}

// restore puts this invocation's originals back into req. Placeholders from
// earlier invocations stay, because their originals are gone.
func (r *redactor) restore(key invocationKey, req *model.LLMRequest) {
	r.mu.Lock()
	originals := r.originals[key]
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
	// State templating can copy a placeholder into the system instruction.
	if req.Config != nil {
		req.Config.SystemInstruction = rewriteContent(req.Config.SystemInstruction, replacer.Replace)
	}
}

// rewriteContent returns a copy of c with f applied to text parts and to
// strings inside function call arguments and function responses, including
// typed values nested in them.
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
			out[f(k)] = rewriteValue(e, f)
		}
		return out
	case []any:
		if v == nil {
			return v
		}
		out := make([]any, len(v))
		for i, e := range v {
			out[i] = rewriteValue(e, f)
		}
		return out
	case []string:
		if v == nil {
			return v
		}
		out := make([]string, len(v))
		for i, e := range v {
			out[i] = f(e)
		}
		return out
	case *genai.FunctionCall:
		if v == nil {
			return v
		}
		fc := *v
		fc.Args = rewriteValue(v.Args, f).(map[string]any)
		return &fc
	case nil, bool, float64:
		return v
	default:
		// Other typed values, such as a tool's []map[string]string result, are
		// rewritten through their JSON form. A value with nothing to redact is
		// returned as it was, so an int next to a redacted value stays an int.
		b, err := json.Marshal(v)
		if err != nil {
			return v
		}
		var j any
		if err := json.Unmarshal(b, &j); err != nil {
			return v
		}
		if out := rewriteValue(j, f); !reflect.DeepEqual(out, j) {
			return out
		}
		return v
	}
}
