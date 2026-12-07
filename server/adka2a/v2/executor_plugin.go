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

package adka2a

import (
	"context"
	"slices"
	"sync"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/fileuriinternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/server/fileuri"
	"google.golang.org/adk/v2/session"
)

type executorPlugin struct {
	plugin *plugin.Plugin

	invocationSession session.Session

	// history holds the file URIs from the caller's messages and the policy's
	// decision for each, for one turn. The executor creates a plugin per turn.
	history *historyFileURIs
}

// historyFileURIs is the set of file URIs in the caller's stored messages,
// with the policy's decision for each, computed once and reused on every model
// request of the turn. Model requests of parallel sub-agents read it
// concurrently.
type historyFileURIs struct {
	policy *fileuri.Policy

	mu      sync.Mutex
	uris    map[string]bool
	allowed map[fileuriinternal.Request]bool
}

// holds reports whether uri came from one of the caller's messages.
func (h *historyFileURIs) holds(uri string) bool {
	return h.uris[uri]
}

// admits reports whether the policy admits the caller's file. It asks the
// policy once per request (URI, MIME type and name, which a predicate may
// read), so a predicate runs once per turn, not once per model request.
func (h *historyFileURIs) admits(ctx context.Context, req fileuriinternal.Request) bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	if ok, seen := h.allowed[req]; seen {
		return ok
	}
	ok := fileuriinternal.Admit(ctx, h.policy, req)
	h.allowed[req] = ok
	return ok
}

// newExecutorPlugin creates the executor's plugin. When checkHistory is set,
// it applies policy to the file URIs that earlier caller messages left in the
// session, each time a model request is built from it, asking the policy once
// per file per turn.
func newExecutorPlugin(policy *fileuri.Policy, checkHistory bool) (*executorPlugin, error) {
	execPlugin := &executorPlugin{}
	cfg := plugin.Config{
		Name: "a2a-executor",
		BeforeRunCallback: func(ic agent.InvocationContext) (*genai.Content, error) {
			execPlugin.invocationSession = ic.Session()
			if checkHistory {
				// The caller's message for this turn is already stored, and no
				// other caller message arrives until the next turn.
				execPlugin.history = &historyFileURIs{
					policy:  policy,
					uris:    callerFileURIs(ic.Session()),
					allowed: map[fileuriinternal.Request]bool{},
				}
			}
			return nil, nil
		},
	}
	if checkHistory {
		// The request is rebuilt from the whole session on every model call, so
		// a URI a caller sent before the policy existed, or before it was
		// narrowed, would reach the model again without this check.
		cfg.BeforeModelCallback = func(ctx agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
			if h := execPlugin.history; h != nil {
				checkHistoryFileURIs(ctx, req, h)
			}
			return nil, nil
		}
	}
	plugin, err := plugin.New(cfg)
	if err != nil {
		return nil, err
	}
	execPlugin.plugin = plugin
	return execPlugin, nil
}

// checkHistoryFileURIs replaces each part of req that holds a file URI from
// the caller's messages and h denies. Parts are matched by URI, not by the
// event they came from, so a tool or model output that repeats a caller's URI
// is checked too. A request processor may add contents it shares with other
// owners, such as a loaded artifact, so a changed content is replaced by a
// copy, never edited.
func checkHistoryFileURIs(ctx context.Context, req *model.LLMRequest, h *historyFileURIs) {
	if len(h.uris) == 0 {
		return
	}
	for i, c := range req.Contents {
		if c == nil || !slices.ContainsFunc(c.Parts, func(p *genai.Part) bool { return holdsFileURI(p, h.uris) }) {
			continue
		}
		parts := make([]*genai.Part, len(c.Parts))
		for j, p := range c.Parts {
			parts[j] = p
			if holdsFileURI(p, h.uris) {
				parts[j] = checkCallerFiles(ctx, h, p)
			}
		}
		req.Contents[i] = &genai.Content{Role: c.Role, Parts: parts}
	}
}

// checkCallerFiles returns p with each of its files that came from the
// caller and h denies replaced: file data becomes the placeholder, and a file
// in a function response is dropped from a copy of it. Files from other
// sources in the same function response are kept. Denials are not logged: the
// caller's message was checked, and logged, when it arrived.
func checkCallerFiles(ctx context.Context, h *historyFileURIs, p *genai.Part) *genai.Part {
	if fd := p.FileData; fd != nil && h.holds(fd.FileURI) &&
		!h.admits(ctx, fileuriinternal.Request{URI: fd.FileURI, MIMEType: fd.MIMEType, Name: fd.DisplayName}) {
		return fileuriinternal.Placeholder(fd.DisplayName, fd.MIMEType)
	}
	if p.FunctionResponse == nil || len(p.FunctionResponse.Parts) == 0 {
		return p
	}
	kept := make([]*genai.FunctionResponsePart, 0, len(p.FunctionResponse.Parts))
	for _, frp := range p.FunctionResponse.Parts {
		if frp != nil && frp.FileData != nil && h.holds(frp.FileData.FileURI) {
			fd := frp.FileData
			if !h.admits(ctx, fileuriinternal.Request{URI: fd.FileURI, MIMEType: fd.MIMEType, Name: fd.DisplayName}) {
				continue
			}
		}
		kept = append(kept, frp)
	}
	if len(kept) == len(p.FunctionResponse.Parts) {
		return p
	}
	fr := *p.FunctionResponse
	fr.Parts = kept
	out := *p
	out.FunctionResponse = &fr
	return &out
}

// callerFileURIs returns the file URIs held by the caller's messages in sess,
// which the executor stores as author "user". Replies from remote agents are
// left to the remote agent's own FileURIPolicy.
func callerFileURIs(sess session.Session) map[string]bool {
	if sess == nil {
		return nil
	}
	var uris map[string]bool
	add := func(uri string) {
		if uris == nil {
			uris = map[string]bool{}
		}
		uris[uri] = true
	}
	for ev := range sess.Events().All() {
		if ev == nil || ev.Content == nil {
			continue
		}
		if ev.Author != "user" {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p == nil {
				continue
			}
			if p.FileData != nil {
				add(p.FileData.FileURI)
			}
			if p.FunctionResponse != nil {
				for _, frp := range p.FunctionResponse.Parts {
					if frp != nil && frp.FileData != nil {
						add(frp.FileData.FileURI)
					}
				}
			}
		}
	}
	return uris
}

// holdsFileURI reports whether p has file data, directly or in a function
// response, whose URI is in uris.
func holdsFileURI(p *genai.Part, uris map[string]bool) bool {
	if p == nil {
		return false
	}
	if p.FileData != nil && uris[p.FileData.FileURI] {
		return true
	}
	if p.FunctionResponse != nil {
		for _, frp := range p.FunctionResponse.Parts {
			if frp != nil && frp.FileData != nil && uris[frp.FileData.FileURI] {
				return true
			}
		}
	}
	return false
}
