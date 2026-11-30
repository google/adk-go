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
	"context"
	"fmt"
	"iter"
	"log"
	"slices"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/agent/compactionctx"
	"google.golang.org/adk/v2/internal/compactioninternal"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
	"google.golang.org/adk/v2/tool/toolutils"
)

// CompactionRequestProcessor runs token-threshold tail-retention compaction
// before the conversation history is assembled for a model call.
//
// It must sit before [ContentsRequestProcessor] in the chain: the summary it
// appends only shrinks this request if contents are built afterwards. It must
// also sit after the instructions and tools processors, whose output it reads
// for its estimate.
//
// Unlike the runner's post-invocation sliding-window pass, this runs mid-turn,
// so it can react to a single long-running invocation that inflates the prompt
// rather than waiting for the turn to finish. It reads the system instruction
// on the request and the tools on the flow for its estimate, but leaves the
// request itself untouched and emits no events.
func CompactionRequestProcessor(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		rt := compactionctx.FromContext(ctx)
		if !rt.Enabled() {
			return
		}
		if ctx.Session() == nil {
			return
		}

		// Compact against the session underneath any wrapper an agent installed
		// over it. A wrapper carries a synthetic first-turn seed that no store
		// holds, and every session service type-asserts on its own concrete
		// type, so appending a summary to one fails outright.
		//
		// Unwrapping rather than re-reading keeps object identity with the
		// session the wrapper reads through, so the summary appended below
		// reaches the prompt this processor runs ahead of. A freshly read
		// session would be a different object and the summary would miss it.
		sess := compactioninternal.UnwrapSession(ctx.Session())

		// Which events exist before the model call, captured now rather than
		// read back later. sess is the live handle and every backend mutates
		// it in place, so passing it as the "before" state to the race check
		// below compares the session against itself: anything a sibling
		// appended during the call is already in it, the check finds no
		// difference, and the record is stored claiming to cover an event no
		// summary describes. Sub-agents make that ordinary rather than
		// theoretical, because parallel and workflow nodes hand this very
		// session down to each child.
		before := compactioninternal.KnownEventIDs(sess)

		// Compaction is an optimisation, so a canceled or expired turn should
		// not spend a model call on it.
		if ctx.Err() != nil {
			return
		}
		summary, finish, err := compactioninternal.TailRetention(ctx, rt.Config(), sess, compactioninternal.TurnScope{
			InvocationID:   ctx.InvocationID(),
			Branch:         ctx.Branch(),
			IsolationScope: ctx.IsolationScope(),
		}, promptTokenEstimator(ctx), promptPreambleEstimator(req, f), rt.GateFor(ctx.Agent().Name(), ctx.Branch(), ctx.IsolationScope()))
		if err != nil {
			degrade(ctx, "token-threshold", err)
			return
		}
		if summary == nil {
			return
		}

		// Summarizing takes a model call, which is long enough for another
		// invocation on this session to append inside the range just chosen.
		// Read the stored session and abandon the summary if anything landed
		// inside it. Skipping costs one wasted call, where recording it would
		// silently drop those turns from every later prompt.
		//
		// The read is only a comparison. The append below still goes to sess,
		// for the identity reason above.
		if ctx.Err() != nil {
			finish(nil, "the turn ended before the summary could be stored")
			return
		}
		latest, err := compactioninternal.ReloadSession(ctx, rt.SessionService(), sess)
		if err != nil {
			// Same reasoning as a failed summarization: this is bookkeeping in
			// the middle of a turn whose tools may already have run. Failing to
			// re-read means we cannot prove the summary is safe to keep, so it
			// is dropped, but the turn continues.
			finish(err, "")
			degrade(ctx, "token-threshold", err)
			return
		}
		if compactioninternal.RangeRacedSince(latest, before, summary) {
			finish(nil, "another compaction covering the same events landed while summarizing")
			log.Printf("adk: discarding a tail-retention summary because the session changed inside its range while summarizing") //nolint:forbidigo // pre-slog call site
			return
		}

		// Re-checked before it is stored, the way the sliding-window path
		// re-checks a summary a plugin has touched. Nothing rewrites this one
		// today, so this is a guard rather than a fix, and it is here because
		// the two paths should not disagree about what may reach a prompt.
		//
		// The plugin pipeline itself is still not run here. A redaction plugin
		// therefore sees every sliding-window summary and none of these, which
		// is a real gap and a behavior change to close rather than a bug to
		// patch quietly. ADK Kotlin, which this design was adapted from, runs
		// no plugin hook on either of its compaction paths, so the gap is
		// consistent with the reference; that is a statement about consistency
		// rather than a defense of the behavior. It is documented on the
		// exported surface at compaction.Config.TokenThreshold.
		if !compactioninternal.SanitizeSummary(summary) {
			finish(nil, "the summary held nothing usable")
			log.Printf("adk: discarding a tail-retention summary because it held no usable content") //nolint:forbidigo // pre-slog call site
			return
		}

		if err := rt.SessionService().AppendEvent(ctx, sess, summary); err != nil {
			finish(err, "")
			degrade(ctx, "failed to append the summary event", err)
			return
		}
		finish(nil, "")

		// The append itself cannot be guarded, so what lands during it is
		// repaired afterwards, the same way the post-invocation path does.
		//
		// This path needs it more, not less. It runs inside the invocation
		// rather than after it, so sub-agents and tools are still producing
		// events while the summary is being stored, and tail retention is the
		// strategy an application relies on for a bound. An event stored
		// between the race check and the append sits inside the recorded range
		// named by nothing, and prompt assembly drops it from every later
		// prompt with no summary standing in for it.
		//
		// A failure here leaves the summary stored and correct for everything
		// except a straggler, which is where this path was before the repair
		// existed, so it is logged rather than surfaced: the turn is mid-flight
		// and its tools may already have run.
		//
		// Detached from the caller's cancellation: the summary is already
		// stored and claims a range wider than it summarized until this lands.
		repairCtx, cancelRepair := compactioninternal.RepairContext(ctx)
		defer cancelRepair()
		if latest, err := compactioninternal.ReloadSession(repairCtx, rt.SessionService(), sess); err != nil {
			log.Printf("adk: could not re-read the session to check a stored compaction for stragglers: %v", err) //nolint:forbidigo // pre-slog call site
		} else if repair := compactioninternal.RepairAfterAppend(summary, before, latest); repair != nil {
			if err := rt.SessionService().AppendEvent(repairCtx, sess, repair); err != nil {
				log.Printf("adk: could not store a corrected compaction record: %v", err) //nolint:forbidigo // pre-slog call site
			} else {
				log.Printf("adk: corrected a tail-retention record that would have covered %d event(s) it did not summarize", //nolint:forbidigo // pre-slog call site
					len(repair.Actions.Compaction.ExcludedEvents)-len(summary.Actions.Compaction.ExcludedEvents))
			}
		}

		// The post-invocation sliding window checks this and stands down, so a
		// turn that was compacted mid-flight is not summarized twice.
		rt.MarkCompacted()
	}
}

// degrade reports a failed mid-turn compaction and lets the turn continue.
//
// This runs before a model call, in the middle of an invocation whose tools may
// already have run and committed their side effects. Failing the turn for a
// failed optimisation is never the right trade there: the user loses an answer,
// the side effects stand, and any summary already written is orphaned. Letting
// it through costs a larger prompt, and the model call either succeeds anyway,
// because the threshold sits well below the real context limit, or fails with
// the provider's own error, which says more about the actual problem than a
// compaction error would.
//
// The failure is not lost. It is logged, and the compaction span records it
// with an error status, so a summarizer failing every call is visible in traces
// rather than only in an aborted turn. The post-invocation pass still surfaces
// its own failures to the caller, since nothing is mid-flight there.
func degrade(ctx context.Context, stage string, err error) {
	log.Printf("adk: %v; continuing with an uncompacted prompt", compactionFailure(stage, err)) //nolint:forbidigo // pre-slog call site
}

// compactionFailure marks err as a compaction failure at the named stage.
//
// The cause is rendered with %v rather than wrapped with %w, deliberately. This
// error is yielded into the flow's error channel, which reaches the workflow
// scheduler, and the scheduler tests for a context.Canceled chain before
// anything else and drops the error when it finds one. A summarizer that failed
// because its own context was canceled would therefore end the turn with no
// answer, no events and no error at all: the most confusing outcome available.
//
// Cutting the chain keeps the cause in the message and keeps the error matchable
// as [compaction.ErrCompaction], at the cost of errors.Is against the cause. For
// a bookkeeping failure that is the right way round.
func compactionFailure(stage string, err error) error {
	return fmt.Errorf("%w: %s: %v", compaction.ErrCompaction, stage, err)
}

// promptPreambleEstimator returns a [compactioninternal.PreambleCounter] that
// approximates the system instruction on req and the declarations of the
// function tools on f.
//
// It reads the tools from f because the declarations reach req only after every
// request processor has run. What tools and toolsets add to req at that point,
// such as a skills catalog appended to the instruction, is not counted, and
// neither are the declarations that later processors add (agent transfer,
// output schema).
//
// adk-python estimates the contents alone (src/google/adk/apps/compaction.py,
// _estimate_prompt_token_count). This diverges because a prompt with many tools
// or a long instruction can then outgrow the threshold before any model
// response reports a count.
func promptPreambleEstimator(req *model.LLMRequest, f *Flow) compactioninternal.PreambleCounter {
	return func() int {
		var instruction *genai.Content
		if req != nil && req.Config != nil {
			instruction = req.Config.SystemInstruction
		}
		var decls []*genai.FunctionDeclaration
		if f != nil {
			for _, t := range f.Tools {
				// The interface PackTool takes, so streaming tools count too.
				if ft, ok := t.(toolutils.Tool); ok {
					decls = append(decls, ft.Declaration())
				}
			}
		}
		return compactioninternal.EstimateTokensFromPreamble(instruction, decls)
	}
}

// promptTokenEstimator returns a [compactioninternal.TokenCounter] that approximates
// the prompt size for ctx's agent.
//
// It is only consulted before any model response has reported a real token
// count. Building the contents the same way the request will is what makes the
// estimate meaningful: it sees branch and isolation-scope filtering, and any
// compaction already applied.
func promptTokenEstimator(ctx agent.InvocationContext) compactioninternal.TokenCounter {
	return func(events []*session.Event) int {
		llmAgent := asLLMAgent(ctx.Agent())
		if llmAgent == nil {
			return 0
		}
		state := llmAgent.internal()
		// Resolve the mode the way the contents processor resolves it for the
		// NUDGE. Reading the declaration instead would estimate a prompt
		// without the single-turn nudge for an agent whose placement resolved
		// single_turn, and the estimate decides when to compact.
		//
		// It does not mirror that processor's other half: the estimate always
		// builds with buildContentsDefault below, so for a placement that hides
		// history it counts turns the real prompt will not carry. That
		// divergence predates this change — an explicit IncludeContents="none"
		// reached it the same way — and a placement is now a second route in.
		// A suffix may omit a response's call without making that response stale.
		allEvents := events
		if ctx.Session() != nil {
			allEvents = slices.Collect(ctx.Session().Events().All())
		}
		contents, err := buildContentsDefaultWithCallSource(
			ctx.Agent().Name(),
			ctx.Branch(),
			ctx.IsolationScope(),
			events,
			allEvents,
			ModeFor(ctx, ctx.Agent().Name(), state) == ModeSingleTurn,
			ctx.UserContent(),
		)
		if err != nil {
			// An unbuildable history is the contents processor's problem to
			// report a moment from now; here it just means "no estimate".
			return 0
		}

		return compactioninternal.EstimateTokensFromContents(contents)
	}
}
