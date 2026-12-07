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
	"sync"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/log"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/fileuriinternal"
	"google.golang.org/adk/v2/server/fileuri"
)

func init() {
	fileuriinternal.Warn = func(ctx context.Context, scheme string) {
		log.Warn(ctx, "A2A file URI denied by policy", "uri_scheme", scheme)
	}
}

// ToGenAIPartWithPolicy converts part like [ToGenAIPart], with policy (nil for
// the default) deciding which file URIs reach the model, as
// [fileuri.Policy.CheckPart] does. A custom [A2APartConverter] can call it for
// the parts it does not convert itself. Called with the context the executor
// passes to the converter and the executor's FileURIPolicy, it uses the
// turn's decisions, so the policy is still asked at most once per file.
func ToGenAIPartWithPolicy(ctx context.Context, part *a2a.Part, policy *fileuri.Policy) (*genai.Part, error) {
	parts, err := toGenAIPartsUnchecked([]*a2a.Part{part})
	if err != nil {
		return nil, err
	}
	if d, ok := ctx.Value(fileDecisionsKey{}).(*fileDecisions); ok && d.policy == policy {
		return d.checkPart(ctx, parts[0]), nil
	}
	return policy.CheckPart(ctx, parts[0]), nil
}

// fileDecisionsKey is the context key under which the executor passes the
// turn's decisions to an A2APartConverter.
type fileDecisionsKey struct{}

// fileDecisions holds a policy's decision for each caller file in one turn,
// so the policy is asked about each at most once per turn, whichever check
// asks first. The arrival check and the model requests of parallel sub-agents
// read it concurrently.
type fileDecisions struct {
	// ctx is the turn's context, as BeforeExecuteCallback returns it. The
	// policy is asked in it whichever check comes first, so a model request
	// made in a sub-agent's context, which a parallel agent may cancel while
	// the turn goes on, does not decide the file for the rest of the turn.
	ctx    context.Context
	policy *fileuri.Policy

	mu      sync.Mutex
	decided map[fileuriinternal.Request]*fileDecision
}

// fileDecision is one request's decision, made once. A slow predicate holds up
// only the checks of the same request, not those of other files.
type fileDecision struct {
	once sync.Once
	ok   bool
}

func newFileDecisions(ctx context.Context, policy *fileuri.Policy) *fileDecisions {
	return &fileDecisions{ctx: ctx, policy: policy, decided: map[fileuriinternal.Request]*fileDecision{}}
}

// admits reports whether the policy admits req, asking it the first time req
// is seen this turn. The key holds the URI, MIME type and name, which a
// predicate may read.
func (d *fileDecisions) admits(req fileuriinternal.Request) bool {
	d.mu.Lock()
	dec, ok := d.decided[req]
	if !ok {
		dec = &fileDecision{}
		d.decided[req] = dec
	}
	d.mu.Unlock()
	dec.once.Do(func() { dec.ok = fileuriinternal.Admit(d.ctx, d.policy, req) })
	return dec.ok
}

// checkPart applies the turn's decisions to a part converted from the
// caller's message, reporting each denial in ctx.
func (d *fileDecisions) checkPart(ctx context.Context, part *genai.Part) *genai.Part {
	return fileuriinternal.Filter(part, d.admits,
		func(uri string) { fileuriinternal.ReportDenied(ctx, uri) })
}
