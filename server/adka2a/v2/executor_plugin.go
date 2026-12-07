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

	// callerFiles holds the files in the caller's stored messages, for one
	// turn. The executor creates a plugin per turn.
	callerFiles *callerFiles
}

// callerFiles is the set of files in the caller's stored messages, read once
// per turn, with the policy that decides them.
type callerFiles struct {
	policy *fileuri.Policy
	// byURI holds each file request the caller sent, by URI: the name and
	// MIME type come from the stored event, because a request processor may
	// clear them in the model request.
	byURI map[string][]fileuriinternal.Request
}

// holds reports whether uri came from one of the caller's messages.
func (c *callerFiles) holds(uri string) bool {
	_, ok := c.byURI[uri]
	return ok
}

// denied returns the first file request the caller sent with uri that the
// policy denies, asking it in ctx. A URI sent twice with different names is
// denied if either request is. A URI the caller did not send is not denied.
func (c *callerFiles) denied(ctx context.Context, uri string) (fileuriinternal.Request, bool) {
	for _, req := range c.byURI[uri] {
		if !fileuriinternal.Admit(ctx, c.policy, req) {
			return req, true
		}
	}
	return fileuriinternal.Request{}, false
}

// newExecutorPlugin creates the executor's plugin. When checkHistory is set,
// it applies policy (nil for the default) to the files that the caller's
// messages left in the session, each time a model request is built from it.
func newExecutorPlugin(policy *fileuri.Policy, checkHistory bool) (*executorPlugin, error) {
	execPlugin := &executorPlugin{}
	cfg := plugin.Config{
		Name: "a2a-executor",
		BeforeRunCallback: func(ic agent.InvocationContext) (*genai.Content, error) {
			execPlugin.invocationSession = ic.Session()
			if checkHistory {
				// The caller's message for this turn is already stored, and no
				// other caller message arrives until the next turn.
				execPlugin.callerFiles = &callerFiles{policy: policy, byURI: callerFileRequests(ic.Session())}
			}
			return nil, nil
		},
	}
	if checkHistory {
		// The request is rebuilt from the whole session on every model call, so
		// a URI a caller sent before the policy existed, or before it was
		// narrowed, would reach the model again without this check.
		cfg.BeforeModelCallback = func(ctx agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
			if c := execPlugin.callerFiles; c != nil {
				checkHistoryFileURIs(ctx, req, c)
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
// the caller's messages that c denies. Parts are matched by URI, not by the
// event they came from, so a tool or model output that repeats a caller's URI
// is checked too. A request processor may add contents it shares with other
// owners, such as a loaded artifact, so a changed content is replaced by a
// copy, never edited.
func checkHistoryFileURIs(ctx context.Context, req *model.LLMRequest, c *callerFiles) {
	if len(c.byURI) == 0 {
		return
	}
	for i, content := range req.Contents {
		if content == nil || !slices.ContainsFunc(content.Parts, c.holdsFileIn) {
			continue
		}
		parts := make([]*genai.Part, len(content.Parts))
		for j, p := range content.Parts {
			parts[j] = p
			if c.holdsFileIn(p) {
				parts[j] = checkCallerFiles(ctx, c, p)
			}
		}
		req.Contents[i] = &genai.Content{Role: content.Role, Parts: parts}
	}
}

// checkCallerFiles returns p with each of its files that came from the
// caller and c denies replaced: file data becomes the placeholder, and a file
// in a function response is dropped from a copy of it. Files from other
// sources in the same function response are kept. Denials are not logged: the
// caller's message was checked, and logged, when it arrived.
func checkCallerFiles(ctx context.Context, c *callerFiles, p *genai.Part) *genai.Part {
	if fd := p.FileData; fd != nil {
		if req, ok := c.denied(ctx, fd.FileURI); ok {
			// A request processor may have cleared the name in the model
			// request, so name the file as the caller sent it.
			return fileuriinternal.Placeholder(req.Name, req.MIMEType)
		}
	}
	return fileuriinternal.Filter(p, func(req fileuriinternal.Request) bool {
		_, denied := c.denied(ctx, req.URI)
		return !denied
	}, nil)
}

// callerFileRequests returns the file requests held by the caller's messages
// in sess, which the executor stores as author "user", by URI. Replies from
// remote agents are left to the remote agent's own FileURIPolicy.
func callerFileRequests(sess session.Session) map[string][]fileuriinternal.Request {
	if sess == nil {
		return nil
	}
	var byURI map[string][]fileuriinternal.Request
	add := func(req fileuriinternal.Request) {
		if byURI == nil {
			byURI = map[string][]fileuriinternal.Request{}
		}
		if !slices.Contains(byURI[req.URI], req) {
			byURI[req.URI] = append(byURI[req.URI], req)
		}
	}
	for ev := range sess.Events().All() {
		if ev == nil || ev.Content == nil || ev.Author != "user" {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p == nil {
				continue
			}
			if fd := p.FileData; fd != nil {
				add(fileuriinternal.Request{URI: fd.FileURI, MIMEType: fd.MIMEType, Name: fd.DisplayName})
			}
			if p.FunctionResponse != nil {
				for _, frp := range p.FunctionResponse.Parts {
					if frp != nil && frp.FileData != nil {
						fd := frp.FileData
						add(fileuriinternal.Request{URI: fd.FileURI, MIMEType: fd.MIMEType, Name: fd.DisplayName})
					}
				}
			}
		}
	}
	return byURI
}

// holdsFileIn reports whether p has file data, directly or in a function
// response, whose URI came from the caller.
func (c *callerFiles) holdsFileIn(p *genai.Part) bool {
	if p == nil {
		return false
	}
	if p.FileData != nil && c.holds(p.FileData.FileURI) {
		return true
	}
	if p.FunctionResponse != nil {
		for _, frp := range p.FunctionResponse.Parts {
			if frp != nil && frp.FileData != nil && c.holds(frp.FileData.FileURI) {
				return true
			}
		}
	}
	return false
}
