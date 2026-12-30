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

package llminternal

import (
	"fmt"
	"slices"
	"sync"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolconfirmation"
)

// Live confirmations belong to the live loop even when the server gives
// the connection no LiveSessionID.
const liveConfirmationKey = "adk.live.tool_confirmation"

// Only the live loop runs tools. Send can deliver an answer while the loop
// is blocked yielding an event to that same caller, so store at most one
// answer per outstanding request and wake the loop without waiting for it.
type liveConfirmations struct {
	mu        sync.Mutex
	pending   []liveConfirmation
	paused    bool                     // the old connection is draining
	early     []*genai.Content         // replies offered while a tool is running
	deferred  map[string]*liveDeferred // external replies, nil once retired
	released  chan struct{}            // wake the writer when early replies can be sent
	ready     chan struct{}            // wake the event loop on an answer
	requested chan struct{}            // wake a backpressured reader on a new prompt
}

// A batch belongs to one model message. The server may reuse its call IDs
// in the next message, or omit them entirely.
type liveToolBatch struct {
	wireIDs map[string]string // tool and history ID to server ID, possibly empty
	active  map[string]bool   // outstanding server IDs, guarded by liveConfirmations.mu
}

type liveConfirmation struct {
	batch      *liveToolBatch
	id         string
	call       genai.FunctionCall
	answer     *liveAnswer
	delivering bool
}

type liveAnswer struct {
	response genai.FunctionResponse
	decision toolconfirmation.ToolConfirmation
}

func (q *liveConfirmations) register(request *session.Event, batch *liveToolBatch) bool {
	q.mu.Lock()
	defer q.mu.Unlock()
	parts := request.Content.Parts[:0]
	request.LongRunningToolIDs = request.LongRunningToolIDs[:0]
	for _, part := range request.Content.Parts {
		// The request was just built by generateRequestConfirmationEvent.
		// Keep a private copy before a consumer can change its arguments.
		fc := part.FunctionCall
		original := fc.Args["originalFunctionCall"].(*genai.FunctionCall)
		call := *original
		if !batch.active[batch.wireIDs[call.ID]] {
			continue
		}
		parts = append(parts, part)
		request.LongRunningToolIDs = append(request.LongRunningToolIDs, fc.ID)
		call.Args = cloneArgs(call.Args)
		q.pending = append(q.pending, liveConfirmation{
			batch: batch, id: fc.ID, call: call,
		})
	}
	request.Content.Parts = parts
	if len(parts) == 0 {
		return false
	}
	select {
	case q.requested <- struct{}{}:
	default:
	}
	return true
}

func (q *liveConfirmations) cancel(ids []string, batches map[*liveToolBatch]bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	// A batch may still be queued or running its tools. Invalidate only
	// calls already read so later frames can reuse the same server ID.
	for batch := range batches {
		for _, id := range ids {
			delete(batch.active, id)
		}
	}
	q.pending = slices.DeleteFunc(q.pending, func(p liveConfirmation) bool {
		return slices.Contains(ids, p.batch.wireIDs[p.call.ID])
	})
	for id, d := range q.deferred {
		if d != nil && slices.Contains(ids, d.wire) {
			q.deferred[id] = nil
		}
	}
	// A mixed reply may now be ready for the remaining calls.
	q.notifyReleased()
}

func (q *liveConfirmations) clear() {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.pending = nil
	q.early = nil
	for id := range q.deferred {
		q.deferred[id] = nil
	}
}

// A failed connection may still have queued frames. Keep decisions pending
// while draining them. Only a resumed session keeps those calls across dials.
func (q *liveConfirmations) setConnected(connected bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	q.paused = !connected
	if connected && len(q.pending) > 0 {
		q.notify()
	}
}

func isConfirmationAnswer(p *genai.Part) bool {
	return p != nil && p.FunctionResponse != nil && p.FunctionResponse.Name == toolconfirmation.FunctionCallName
}

// Split out local decisions without committing them. A mixed request
// can still fail before the connection accepts its other input.
func splitLiveConfirmations(content *genai.Content) (*genai.Content, map[string]*liveAnswer, error) {
	if !slices.ContainsFunc(content.Parts, isConfirmationAnswer) {
		return content, nil, nil
	}
	rest := &genai.Content{Role: content.Role}
	answers := make(map[string]*liveAnswer)
	for _, p := range content.Parts {
		if p == nil {
			continue
		}
		if !isConfirmationAnswer(p) {
			rest.Parts = append(rest.Parts, p)
			continue
		}
		fr := *p.FunctionResponse
		if answers[fr.ID] != nil {
			continue
		}
		decision, err := parseToolConfirmation(fr.Response, "")
		if err != nil {
			// Live answers have no event ID yet. Keep decoder details, which
			// can contain parts of the submitted response, out of Send's error.
			return nil, nil, fmt.Errorf("invalid live tool confirmation response")
		}
		fr.Response = cloneBody(fr.Response)
		answers[fr.ID] = &liveAnswer{response: fr, decision: decision}
	}
	if len(rest.Parts) == 0 {
		rest = nil
	}
	return rest, answers, nil
}

// The client supplies an answer, never the call to execute.
func (q *liveConfirmations) accept(answers map[string]*liveAnswer) {
	if len(answers) == 0 {
		return
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	var matched bool
	for i := range q.pending {
		p := &q.pending[i]
		if answer := answers[p.id]; answer != nil && p.answer == nil {
			p.answer = answer
			if d := q.deferred[p.call.ID]; d != nil {
				if answer.decision.Confirmed {
					// A client can submit a result immediately after Send
					// accepts the approval, before the handler starts.
					d.checking, d.waiting = true, false
				} else {
					q.deferred[p.call.ID] = nil
				}
			}
			matched = true
		}
	}
	if matched {
		q.notify()
	}
}

func (q *liveConfirmations) notify() {
	select {
	case q.ready <- struct{}{}:
	default:
	}
}

// Return decisions for one model message in call order. The server may
// reuse a call ID in another message, so those calls must run separately.
func (q *liveConfirmations) decisions() []*genai.Part {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.paused {
		return nil
	}
	// If the old connection stopped while delivering a decision, that
	// answer is already in history. Resume it before recording another.
	if slices.ContainsFunc(q.pending, func(p liveConfirmation) bool { return p.delivering }) {
		return nil
	}
	var batch *liveToolBatch
	var parts []*genai.Part
	for i := range q.pending {
		p := &q.pending[i]
		if p.answer == nil {
			continue
		}
		if batch != nil && p.batch != batch {
			continue
		}
		batch = p.batch
		p.delivering = true
		parts = append(parts, &genai.Part{FunctionResponse: &p.answer.response})
	}
	return parts
}

// Keep the calls cancelable while the loop is blocked yielding the user's
// decision. Answers received during delivery belong to the next event.
func (q *liveConfirmations) take(batches map[*liveToolBatch]bool) []liveConfirmation {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.paused {
		return nil
	}
	var answered []liveConfirmation
	q.pending = slices.DeleteFunc(q.pending, func(p liveConfirmation) bool {
		if p.delivering {
			// A resumed tool can request another confirmation. Keep it
			// visible to cancellations until the new request is registered.
			batches[p.batch] = true
			answered = append(answered, p)
		} else if p.answer != nil {
			q.notify()
		}
		return p.delivering
	})
	return answered
}

func (c *liveConnLoop) resumeConfirmedTools(ctx agent.InvocationContext) (*genai.Content, bool, error) {
	r := c.run
	q := &r.sess.confirmations
	if parts := q.decisions(); len(parts) > 0 {
		// Runner.Send skips function responses. Record the user's decision
		// between the request and result, just as in an ordinary run.
		user := session.NewEvent(ctx, ctx.InvocationID())
		user.Author = "user"
		user.Branch = ctx.Branch()
		user.Content = &genai.Content{Role: genai.RoleUser, Parts: parts}
		if !r.sess.pushEvent(ctx, user) {
			return nil, true, nil
		}
	}
	answered := q.take(c.batches)
	if len(answered) == 0 {
		return nil, false, nil
	}
	defer c.finishBatch(answered[0].batch)
	if tornDown(ctx, r.sess) {
		return nil, true, nil
	}
	calls := &model.LLMResponse{LiveSessionID: c.liveSessionID, Content: &genai.Content{Role: genai.RoleModel}}
	decisions := make(map[string]*toolconfirmation.ToolConfirmation)
	for _, p := range answered {
		calls.Content.Parts = append(calls.Content.Parts, &genai.Part{FunctionCall: &p.call})
		decisions[p.call.ID] = &p.answer.decision
	}
	result, err := r.flow.executeFunctionCalls(ctx, r.tools, calls, decisions, r.streams)
	if err != nil {
		return nil, true, err
	}
	return c.finishToolCalls(ctx, calls, result, answered[0].batch)
}

// A client may reply as soon as it sees LongRunningToolIDs, before the
// tool has decided whether to request approval. Keep those replies off the
// wire until the tool returns, without blocking unrelated realtime input.
type liveDeferred struct {
	wire     string
	checking bool
	waiting  bool
	queued   int // parts still waiting in earlier messages
}

func (q *liveConfirmations) recordDeferred(batch *liveToolBatch, id string, t tool.Tool) {
	if !canDeferToolResponse(t) {
		return
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.deferred == nil {
		q.deferred = make(map[string]*liveDeferred)
	}
	wire := batch.wireIDs[id]
	if batch.active[wire] {
		q.deferred[id] = &liveDeferred{wire: wire, checking: true}
	} else {
		q.deferred[id] = nil
	}
}

func (q *liveConfirmations) finishDeferred(id string, needsConfirmation bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	if d := q.deferred[id]; d != nil {
		d.checking = false
		d.waiting = needsConfirmation
		if needsConfirmation {
			d.queued = 0
			// An early result predates the prompt. Even if the caller approves
			// before the writer runs, only a post-approval result is valid.
			for _, msg := range q.early {
				msg.Parts = slices.DeleteFunc(msg.Parts, func(p *genai.Part) bool {
					return p.FunctionResponse != nil && p.FunctionResponse.ID == id
				})
			}
		}
	}
	q.notifyReleased()
}

// Called with q.mu held.
func (q *liveConfirmations) notifyReleased() {
	if len(q.early) > 0 {
		select {
		case q.released <- struct{}{}:
		default:
		}
	}
}

// The writer keeps each Send intact, even when some replies in the same
// message are ready sooner than others. Recheck IDs and cancellations at
// write time, just as for any other external reply.
func (q *liveConfirmations) releasedReplies() []*genai.Content {
	q.mu.Lock()
	defer q.mu.Unlock()
	var replies []*genai.Content
	blocked := make(map[string]bool)
	q.early = slices.DeleteFunc(q.early, func(msg *genai.Content) bool {
		for _, p := range msg.Parts {
			if fr := p.FunctionResponse; fr != nil {
				d := q.deferred[fr.ID]
				if d != nil && (d.checking || blocked[fr.ID]) {
					// Later fragments for any call in this message must
					// also wait. Unrelated replies can still go ahead.
					for _, part := range msg.Parts {
						if reply := part.FunctionResponse; reply != nil {
							blocked[reply.ID] = true
						}
					}
					return false
				}
			}
		}
		msg.Parts = slices.DeleteFunc(msg.Parts, func(p *genai.Part) bool {
			if fr := p.FunctionResponse; fr != nil {
				if d, known := q.deferred[fr.ID]; known {
					if d == nil {
						return true
					}
					d.queued--
				}
			}
			return false
		})
		if len(msg.Parts) > 0 {
			replies = append(replies, msg)
		}
		return true
	})
	return replies
}

// Only rewrite the outbound copy. Unknown responses still pass through.
// A nil entry identifies a known, completed or canceled call.
func (q *liveConfirmations) externalReply(content *genai.Content, released bool) (*genai.Content, map[string]bool) {
	if content == nil {
		return nil, nil
	}
	q.mu.Lock()
	defer q.mu.Unlock()
	var completed map[string]bool
	var hold bool
	out := content
	for i, p := range content.Parts {
		if p == nil || p.FunctionResponse == nil {
			continue
		}
		fr := p.FunctionResponse
		d, known := q.deferred[fr.ID]
		if !known {
			continue
		}
		if out == content {
			out = copyContent(content)
		}
		if d == nil || completed[fr.ID] || d.waiting {
			out.Parts[i] = nil
			continue
		}
		// A released prefix must pass its own successors. New replies
		// still wait for every earlier part involving the same call.
		if d.checking || (!released && d.queued > 0) {
			hold = true
		}
		if fr.WillContinue == nil || !*fr.WillContinue {
			if completed == nil {
				completed = make(map[string]bool)
			}
			completed[fr.ID] = true
		}
	}
	if out != content {
		out.Parts = slices.DeleteFunc(out.Parts, func(p *genai.Part) bool { return p == nil })
		if len(out.Parts) == 0 {
			return nil, nil
		}
		for _, p := range out.Parts {
			if fr := p.FunctionResponse; fr != nil {
				// copyContent only owns the outer map. Keep nested maps
				// and slices stable after Send returns.
				if !released {
					fr.Response = cloneBody(fr.Response)
				}
				if d := q.deferred[fr.ID]; d != nil {
					if hold {
						d.queued++
					} else {
						fr.ID = d.wire
					}
				}
			}
		}
		if hold {
			q.early = append(q.early, out)
			return nil, nil
		}
	}
	return out, completed
}

// Only the single connection writer resolves and retires replies. A failed
// write leaves the mapping available for an explicit retry after resumption.
func (q *liveConfirmations) sent(completed map[string]bool) {
	q.mu.Lock()
	defer q.mu.Unlock()
	for id := range completed {
		q.deferred[id] = nil
	}
}
