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
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
)

type executorPlugin struct {
	plugin *plugin.Plugin

	invocationSession session.Session
}

// newExecutorPlugin creates the executor's plugin. When checkHistory is set,
// it applies policy to the file URIs that earlier caller messages left in the
// session, each time a model request is built from it.
func newExecutorPlugin(policy *FileURIPolicy, checkHistory bool) (*executorPlugin, error) {
	execPlugin := &executorPlugin{}
	cfg := plugin.Config{
		Name: "a2a-executor",
		BeforeRunCallback: func(ic agent.InvocationContext) (*genai.Content, error) {
			execPlugin.invocationSession = ic.Session()
			return nil, nil
		},
	}
	if checkHistory {
		// The request is rebuilt from the whole session on every model call, so
		// a URI a caller sent before the policy existed, or before it was
		// narrowed, would reach the model again without this check.
		cfg.BeforeModelCallback = func(ctx agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
			checkHistoryFileURIs(ctx, req, policy, callerFileURIs(execPlugin.invocationSession))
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

// checkHistoryFileURIs replaces each part of req that holds one of uris with
// the part policy returns for it. Parts are matched by URI, not by the event
// they came from, so a tool or model output that repeats a caller's URI is
// checked too. A request processor may add contents it shares with other
// owners, such as a loaded artifact, so a changed content is replaced by a
// copy, never edited.
func checkHistoryFileURIs(ctx context.Context, req *model.LLMRequest, policy *FileURIPolicy, uris map[string]bool) {
	if len(uris) == 0 {
		return
	}
	for i, c := range req.Contents {
		if c == nil || !slices.ContainsFunc(c.Parts, func(p *genai.Part) bool { return holdsFileURI(p, uris) }) {
			continue
		}
		parts := make([]*genai.Part, len(c.Parts))
		for j, p := range c.Parts {
			parts[j] = p
			if holdsFileURI(p, uris) {
				parts[j] = checkCallerFiles(ctx, policy, p, uris)
			}
		}
		req.Contents[i] = &genai.Content{Role: c.Role, Parts: parts}
	}
}

// checkCallerFiles returns p with policy applied to its files whose URI is in
// uris. A function response can hold files from other sources beside a
// caller's, so only the caller's are checked there. Denials are not logged:
// the caller's message was checked, and logged, when it arrived, and this runs
// again on every model request.
func checkCallerFiles(ctx context.Context, policy *FileURIPolicy, p *genai.Part, uris map[string]bool) *genai.Part {
	if p.FileData != nil && uris[p.FileData.FileURI] {
		if checked := policy.checkPart(ctx, &genai.Part{FileData: p.FileData}, nil); checked.FileData == nil {
			return checked
		}
	}
	if p.FunctionResponse == nil || len(p.FunctionResponse.Parts) == 0 {
		return p
	}
	kept := make([]*genai.FunctionResponsePart, 0, len(p.FunctionResponse.Parts))
	for _, frp := range p.FunctionResponse.Parts {
		if frp != nil && frp.FileData != nil && uris[frp.FileData.FileURI] {
			fd := frp.FileData
			checked := policy.checkPart(ctx, &genai.Part{FileData: &genai.FileData{FileURI: fd.FileURI, MIMEType: fd.MIMEType, DisplayName: fd.DisplayName}}, nil)
			if checked.FileData == nil {
				continue
			}
		}
		kept = append(kept, frp)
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
