// Copyright 2025 Google LLC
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

// Package runner provides a runtime for ADK agents.
package runner

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"log"
	"maps"
	"slices"
	"time"

	"go.opentelemetry.io/otel/trace"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	agentinternal "google.golang.org/adk/v2/internal/agent"
	"google.golang.org/adk/v2/internal/agent/compactionctx"
	"google.golang.org/adk/v2/internal/agent/parentmap"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	artifactinternal "google.golang.org/adk/v2/internal/artifact"
	"google.golang.org/adk/v2/internal/compactioninternal"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal"
	imemory "google.golang.org/adk/v2/internal/memory"
	"google.golang.org/adk/v2/internal/plugininternal"
	"google.golang.org/adk/v2/internal/telemetry"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/internal/workflowinternal"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/session/compaction"
)

// Config is used to create a [Runner].
type Config struct {
	AppName string
	// Root agent which starts the execution.
	Agent          agent.Agent
	SessionService session.Service

	// optional
	ArtifactService artifact.Service
	// optional
	MemoryService memory.Service
	// optional
	PluginConfig PluginConfig
	// optional. When true, Run and RunLive create the session if it does not
	// exist. The session is created when the session ID is empty, so the
	// service generates one, or when the session service's Get reports
	// [session.ErrNotFound]. Any other Get error is returned as is, so a
	// transient storage failure never replaces an existing session.
	AutoCreateSession bool

	// Compaction enables context compaction for the sessions this
	// runner drives, replacing older events with summaries. Nil, the default,
	// disables compaction.
	//
	// The sliding window reduces prompt size by a constant factor rather than
	// bounding it. Only tail retention bounds growth, and it only fires when
	// more events accumulate between sliding-window compactions than
	// EventRetentionSize holds back, so a short interval with a large retention
	// size leaves it idle. See [compaction.Config].
	//
	// When the config names no Summarizer, the runner installs a
	// [compaction.LLMSummarizer] over the root agent's model, which then has to
	// be an LLM agent.
	//
	// optional
	Compaction *compaction.Config

	// ContextCache enables explicit context caching for the model requests of
	// every LLM agent this runner drives, so the system instruction, tools and
	// stable conversation prefix are not resent in full on every turn. Nil, the
	// default, disables it. It does not apply to [Runner.RunLive].
	//
	// When an invocation ends, the runner deletes the caches its model calls
	// created or stopped using, except those the latest stored record of an
	// agent still names. It reads the stored session to tell, so an invocation
	// that only reused a cache reads nothing extra.
	//
	// See [model.ContextCacheConfig] for when a cache is created and reused,
	// and which models and session services support it.
	//
	// optional
	ContextCache *model.ContextCacheConfig
}

// PluginConfig configures the plugins a [Runner] applies and how long it waits
// for them to close.
type PluginConfig struct {
	Plugins      []*plugin.Plugin
	CloseTimeout time.Duration
}

// RunOption customizes a single run invocation.
type RunOption func(*runOptions)

type runOptions struct {
	stateDelta       map[string]any
	yieldUserMessage bool
}

// WithStateDelta sets a state delta for the run invocation.
func WithStateDelta(delta map[string]any) RunOption {
	return func(o *runOptions) {
		o.stateDelta = delta
	}
}

// WithYieldUserMessage makes Run yield the user message event (after it is
// appended to the session) before any agent/node events. Mirrors
// adk-python's yield_user_message. Currently honored by the node path.
func WithYieldUserMessage() RunOption {
	return func(o *runOptions) {
		o.yieldUserMessage = true
	}
}

// New creates a new [Runner].
func New(cfg Config) (*Runner, error) {
	if cfg.Agent == nil {
		return nil, fmt.Errorf("root agent is required")
	}

	if cfg.SessionService == nil {
		return nil, fmt.Errorf("session service is required")
	}

	parents, err := parentmap.New(cfg.Agent)
	if err != nil {
		return nil, fmt.Errorf("failed to create agent tree: %w", err)
	}

	pluginManager, err := plugininternal.NewPluginManager(plugininternal.PluginConfig{
		Plugins:      cfg.PluginConfig.Plugins,
		CloseTimeout: cfg.PluginConfig.CloseTimeout,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create plugin manager: %w", err)
	}

	compactionConfig, err := resolveCompactionConfig(cfg.Compaction, cfg.Agent)
	if err != nil {
		return nil, err
	}

	if err := cfg.ContextCache.Validate(); err != nil {
		return nil, fmt.Errorf("invalid ContextCache: %w", err)
	}
	// A copy of the caller's config, its HTTP options included, so that a
	// later change to the caller's headers, timeout or the maps in its extra
	// body neither reaches running invocations nor races with them.
	contextCache := llminternal.CloneContextCacheConfig(cfg.ContextCache)

	return &Runner{
		appName:           cfg.AppName,
		rootAgent:         cfg.Agent,
		sessionService:    cfg.SessionService,
		artifactService:   cfg.ArtifactService,
		memoryService:     cfg.MemoryService,
		parents:           parents,
		pluginManager:     pluginManager,
		autoCreateSession: cfg.AutoCreateSession,
		compactionConfig:  compactionConfig,
		contextCache:      contextCache,
	}, nil
}

// defaultSummarizerTimeout bounds the summarization call the runner installs
// when an application enables compaction without naming a Summarizer. A var so
// a test can shorten it rather than waiting a minute to prove the bound exists.
var defaultSummarizerTimeout = 60 * time.Second

// resolveCompactionConfig validates cfg and fills in the default summarizer.
//
// Resolving at construction time means a misconfigured runner fails fast at
// New, rather than silently skipping compaction turns later, or blowing up
// mid-conversation the first time a compaction triggers.
func resolveCompactionConfig(cfg *compaction.Config, rootAgent agent.Agent) (*compaction.Config, error) {
	if cfg == nil {
		return nil, nil
	}
	if err := cfg.Validate(); err != nil {
		return nil, fmt.Errorf("invalid Compaction: %w", err)
	}
	// Copy so the caller's config is not mutated by the summarizer default.
	resolved := *cfg
	if resolved.Summarizer != nil {
		return &resolved, nil
	}

	llmAgent, ok := rootAgent.(llminternal.Agent)
	if !ok {
		return nil, fmt.Errorf("the Compaction config needs a Summarizer: root agent %q is not an LLM agent, so no default model is available", rootAgent.Name())
	}
	m := llminternal.Reveal(llmAgent).Model
	if m == nil {
		return nil, fmt.Errorf("the Compaction config needs a Summarizer: root agent %q has no model", rootAgent.Name())
	}
	summarizer, err := compaction.NewLLMSummarizer(compaction.LLMSummarizerConfig{
		Model: m,
		// The settings the summarizer keeps, such as safety settings, govern the
		// summarization call too, rather than it silently falling back to
		// provider defaults for the one call that sees the whole transcript.
		// The summarizer ignores the rest of the config, output limits included.
		GenerateContentConfig: llminternal.Reveal(llmAgent).GenerateContentConfig,
		// A bound on the one call the application did not ask for. Compaction
		// runs inside the run loop, and the post-invocation pass runs from a
		// defer, so a provider that never answers holds the turn open with
		// nothing to show for it. Compaction is an optimisation, so giving up
		// on it is the cheap outcome. An application that wants a different
		// bound supplies its own Summarizer.
		Timeout: defaultSummarizerTimeout,
	})
	if err != nil {
		return nil, fmt.Errorf("failed to create the default compaction summarizer: %w", err)
	}
	resolved.Summarizer = summarizer
	return &resolved, nil
}

// NewInMemory creates a [Runner] backed entirely by in-memory session,
// artifact, and memory services, with session auto-creation enabled. It mirrors
// adk-python's InMemoryRunner and is intended for local development and tests,
// not production. Use [New] when you need to supply your own services or
// plugins.
func NewInMemory(appName string, a agent.Agent) (*Runner, error) {
	return New(Config{
		AppName:           appName,
		Agent:             a,
		SessionService:    session.InMemoryService(),
		ArtifactService:   artifact.InMemoryService(),
		MemoryService:     memory.InMemoryService(),
		AutoCreateSession: true,
	})
}

// Runner manages the execution of the agent within a session, handling message
// processing, event generation, and interaction with various services like
// artifact storage, session management, and memory.
type Runner struct {
	appName         string
	rootAgent       agent.Agent
	sessionService  session.Service
	artifactService artifact.Service
	memoryService   memory.Service

	parents           parentmap.Map
	pluginManager     *plugininternal.PluginManager
	autoCreateSession bool

	// compactionConfig is nil when compaction is disabled. Otherwise it is a
	// validated copy of Config.Compaction with the summarizer
	// resolved.
	compactionConfig *compaction.Config

	// contextCache is nil when context caching is disabled. Otherwise it is
	// a validated copy of Config.ContextCache.
	contextCache *model.ContextCacheConfig
}

// invocationIDOf returns the invocation an InvocationContext names, or "".
func invocationIDOf(ictx agent.InvocationContext) string {
	if ictx == nil {
		return ""
	}
	return ictx.InvocationID()
}

// compactAfterInvocation runs post-invocation sliding-window compaction and
// persists the summary, if one was produced.
//
// It runs once an invocation has finished and every event it produced has been
// appended, so the compactor sees a complete turn.
//
// A failure is returned rather than swallowed. The turn's own events are
// already committed, so the caller keeps everything the agent produced, and the
// error reports only that history did not shrink. Hiding that would let a
// session grow unbounded, and the first visible symptom would be prompts
// failing against the model's context limit, far from the cause.
//
// The summary itself is deliberately not yielded to the caller. It is
// bookkeeping for the next prompt, not part of the conversation.
func (r *Runner) compactAfterInvocation(ctx context.Context, storedSession session.Session, ictx agent.InvocationContext) (err error) {
	if !compactioninternal.HasSlidingWindow(r.compactionConfig) {
		return nil
	}
	// A Summarizer is third-party code and may panic. summarizeTraced marks the
	// span and lets the panic continue so it stays visible, but every caller of
	// this reaches it from a defer, after the invocation is over and its answer
	// has shipped, so unwinding would take the process down on behalf of an
	// optimisation that had already failed. Tail retention never had the
	// problem, because the workflow scheduler turns a node panic into an error.
	//
	// Here rather than in the callers because there are two of them, one per
	// entry point, and they are copies of each other.
	defer func() {
		if rec := recover(); rec != nil {
			err = fmt.Errorf("%w: post-invocation: compaction panicked: %v", compaction.ErrCompaction, rec)
		}
	}()
	// Tail retention may already have compacted this turn from inside the
	// invocation. Summarizing again the moment it ends would pay for a second
	// model call to re-summarize what was just summarized, and would leave two
	// ranges over the same span. The reference implementation reaches the same
	// outcome by evaluating both strategies in one place and returning early.
	if compactionctx.FromContext(ctx).AlreadyCompacted() {
		return nil
	}
	// Compaction is an optimisation, so a canceled or expired run should not
	// spend a model call on it, nor write a summary the caller never waited
	// for.
	if ctx.Err() != nil {
		return nil
	}

	// Re-read rather than reusing the session handle the invocation began with.
	// That handle is a snapshot taken before the turn ran, so a concurrent
	// invocation on the same session may have appended events it cannot see.
	// Summarizing against it would record a range covering those events without
	// having summarized them, and prompt assembly would then drop them: a lost
	// update rather than a data race, so -race stays clean while conversation
	// goes missing.
	current, err := r.reloadSession(ctx, storedSession)
	if err != nil {
		return fmt.Errorf("%w: post-invocation: %w", compaction.ErrCompaction, err)
	}

	summary, finish, err := compactioninternal.SlidingWindow(ctx, r.compactionConfig, current, invocationIDOf(ictx))
	if err != nil {
		return fmt.Errorf("%w: post-invocation: %w", compaction.ErrCompaction, err)
	}
	if summary == nil {
		return nil
	}

	// Summarizing takes a model call, which is long enough for another
	// invocation to append inside the range just chosen. Re-read once more and
	// abandon the summary if anything landed inside it. Skipping costs one
	// wasted call, where recording it would silently drop those turns from
	// every later prompt.
	if ctx.Err() != nil {
		finish(nil, "the run ended before the summary could be stored")
		return nil
	}
	// raced re-reads the session and reports whether anything landed inside the
	// range since the summary was chosen. It runs twice: here, so a doomed
	// summary does not cost a plugin pass, and again immediately before the
	// append.
	//
	// Once is not enough because a plugin runs in between and that is arbitrary
	// code. Anything appended while it runs falls inside the recorded range and
	// is named by nothing, so prompt assembly drops it. This does not need a
	// hostile plugin or even a concurrent invocation to reach: an event carries
	// the timestamp it was created at rather than the one it was stored at, so
	// parallel tool responses and sub-agent events funneled through a channel
	// are routinely created before the range ends and appended after it.
	// The identities present when the window was chosen, captured once. The
	// race guard compares against the snapshot session; the repair after the
	// append needs the same information once that session has moved on.
	known := compactioninternal.KnownEventIDs(current)
	raced := func() (bool, error) {
		latest, err := r.reloadSession(ctx, storedSession)
		if err != nil {
			return false, err
		}
		return compactioninternal.RangeRaced(latest, current, summary), nil
	}
	discardRaced := func() {
		finish(nil, "another compaction covering the same events landed while summarizing")
		log.Printf("adk: discarding a context compaction summary because the session changed inside its range while summarizing") //nolint:forbidigo // pre-slog call site
	}

	lost, err := raced()
	if err != nil {
		finish(err, "")
		return fmt.Errorf("%w: post-invocation: %w", compaction.ErrCompaction, err)
	}
	if lost {
		discardRaced()
		return nil
	}

	// Plugins see the summary before it is stored, like every other event the
	// runner persists.
	//
	// Appending straight from the compactor skips the one hook that lets a
	// plugin see, rewrite or reject what goes into a session, and a summary is
	// exactly the kind of derived content a redaction plugin would care about.
	//
	// This is deliberately more than the reference does. adk-python appends its
	// compaction summaries from the compactor, straight to the session service,
	// so they never reach run_on_event_callback on either of its paths. An
	// earlier note here claimed the reference yields the event to its runner;
	// it does not. Running the hook is a divergence, in the direction where
	// being wrong is visible: a plugin sees content it might not have, rather
	// than missing content it exists to redact.
	//
	// It applies to this path only. Tail retention appends from inside the
	// invocation and does not run plugins, which is documented on
	// compaction.Config.TokenThreshold because nothing reports it at runtime.
	if ictx != nil && r.pluginManager != nil {
		modified, err := r.pluginManager.RunOnEventCallback(ictx, summary)
		if err != nil {
			finish(err, "")
			return fmt.Errorf("%w: plugin rejected the summary event: %w", compaction.ErrCompaction, err)
		}
		if modified != nil {
			// Re-checked, because a replacement did not go through the builder
			// that filters a summarizer's output. A plugin is trusted to see
			// and rewrite a summary, not to put a function call into the next
			// prompt.
			if !compactioninternal.SanitizeSummary(modified) {
				finish(nil, "a plugin left the summary with nothing usable in it")
				log.Printf("adk: discarding a context compaction summary because a plugin left no usable content in it") //nolint:forbidigo // pre-slog call site
				return nil
			}
			summary = modified
		}
	}

	// The plugin pass above is the widest part of the window, so the check is
	// repeated now that it has run. What remains between here and the append is
	// not closed: shutting that too needs the append itself to be conditional
	// on a session version, which the session.Service interface has no way to
	// express.
	lost, err = raced()
	if err != nil {
		finish(err, "")
		return fmt.Errorf("%w: post-invocation: %w", compaction.ErrCompaction, err)
	}
	if lost {
		discardRaced()
		return nil
	}

	if err := r.sessionService.AppendEvent(ctx, current, summary); err != nil {
		finish(err, "")
		return fmt.Errorf("%w: failed to append the summary event: %w", compaction.ErrCompaction, err)
	}
	finish(nil, "")

	// The append itself cannot be guarded, so what lands during it is repaired
	// after the fact. An event stored between the check above and this line
	// sits inside the recorded range named by nothing, and prompt assembly
	// drops it from every later prompt with no summary standing in for it.
	//
	// A failure here leaves the summary stored and correct for everything
	// except a straggler, which is the state we were in before this existed, so
	// it is logged rather than returned: the turn is long over and its answer
	// was delivered.
	//
	// Detached from the caller's cancellation: the summary is already stored
	// and claims a range wider than it summarized until this lands.
	repairCtx, cancelRepair := compactioninternal.RepairContext(ctx)
	defer cancelRepair()
	if latest, err := r.reloadSession(repairCtx, storedSession); err != nil {
		log.Printf("adk: could not re-read the session to check a stored compaction for stragglers: %v", err) //nolint:forbidigo // pre-slog call site
	} else if repair := compactioninternal.RepairAfterAppend(summary, known, latest); repair != nil {
		if err := r.sessionService.AppendEvent(repairCtx, current, repair); err != nil {
			log.Printf("adk: could not store a corrected compaction record: %v", err) //nolint:forbidigo // pre-slog call site
		} else {
			log.Printf("adk: corrected a compaction record that would have covered %d event(s) it did not summarize", //nolint:forbidigo // pre-slog call site
				len(repair.Actions.Compaction.ExcludedEvents)-len(summary.Actions.Compaction.ExcludedEvents))
		}
	}
	return nil
}

// fromPlugin returns the event a plugin gave back, with the compaction record
// the framework put on the original rather than any the plugin supplied.
//
// A compaction record is not content. It says which stored events every later
// prompt drops and what stands in for them, so planting one erases history and
// substitutes text of the planter's choosing, and the substituted text is not
// filtered the way a summary is. session.EventActions.Compaction says the
// framework writes this field, and for tools and callbacks that is enforced:
// agent.eventActionsFrom, the tool path in base_flow, and workflow.ToolNode all
// clear it. Plugins were the one hook where a returned event was persisted as
// given.
//
// The record is restored rather than cleared, because an ordinary event should
// carry none and a summary carries the real one. Both cases are then the same
// rule: whatever the framework decided, not whatever came back.
//
// A replacement also keeps the identity of the event it replaces: its ID,
// invocation ID and timestamp, and its author when the replacement names none,
// as adk-python's Runner._get_output_event does. adk-python keeps every other
// field the replacement did not set too; a Go struct cannot tell an unset field
// from a zero one, so here the replacement's other fields win as given.
//
// The replacement itself is not written to: the result is a copy, so a plugin
// that returns one shared event for several originals leaves it as it built it.
//
// The post-invocation summary path does not use this. A plugin is invited to
// rewrite a summary there, and SanitizeSummary re-checks the result.
func fromPlugin(original, modified *session.Event, record *session.EventCompaction) *session.Event {
	// The record is restored on whatever comes back, including the original,
	// before any early return.
	//
	// Returning early first meant the strip only ran when the plugin handed
	// back a different pointer. A plugin that mutates the event in place and
	// returns nil, or returns the same pointer, is the ordinary way to write
	// this hook and was the pre-change idiom, and either kept a record the
	// plugin had planted. The framework decides what a compaction record says,
	// not a plugin.
	if modified == nil || modified == original {
		original.Actions.Compaction = record
		return original
	}
	out := *modified
	out.Actions.Compaction = record
	out.ID = original.ID
	out.InvocationID = original.InvocationID
	out.Timestamp = original.Timestamp
	if out.Author == "" {
		out.Author = original.Author
	}
	return &out
}

// stampTimestamp gives an event without a timestamp the time the runner
// received it, as adk-python's Event does on construction. That is an event an
// agent yielded without one, or one a plugin rewrote in place and left without
// one. A replacement a plugin returns has already inherited the original's
// timestamp through fromPlugin.
//
// An event built as a struct literal never passes through session.NewEvent.
// Stored with a zero timestamp it moves the session's last update time back to
// year 1, and a backend that orders events by time, such as session/database,
// reads it back ahead of every message before it.
func stampTimestamp(ctx context.Context, event *session.Event) {
	if event.Timestamp.IsZero() {
		event.Timestamp = platform.Now(ctx)
	}
}

// compactionRuntime returns the runtime that the request processors read off
// the context, both to gate prompt assembly on compaction being configured and
// to run intra-invocation compaction. It is nil when compaction is disabled for
// this runner.
func (r *Runner) compactionRuntime() *compactionctx.Runtime {
	return compactionctx.New(r.compactionConfig, r.sessionService)
}

// withContextCache returns ctx carrying this runner's context cache config and
// a ledger of its own for the invocation. Both are set even when caching is
// off, so an invocation never sees the config or ledger of a run it is nested
// in, such as an agent tool's caller.
func (r *Runner) withContextCache(ctx context.Context) context.Context {
	ctx = llminternal.WithContextCacheConfig(ctx, r.contextCache)
	var ledger *llminternal.ContextCacheLedger
	if r.contextCache != nil {
		ledger = llminternal.NewContextCacheLedger()
	}
	return llminternal.WithContextCacheLedger(ctx, ledger)
}

// contextCacheSettleTimeout bounds reading the stored session once an
// invocation has ended, which a hung store would otherwise hold open. A var so
// a test can shorten it rather than waiting for the bound to pass.
var contextCacheSettleTimeout = 30 * time.Second

// settleContextCaches deletes the context caches the invocation's model calls
// created or stopped using, except those the latest stored record of an agent
// names. It runs once the invocation has ended, however it ended. A canceled
// invocation still settles, or its caches would stay on the provider until
// their TTL runs out.
//
// It judges against the session as the session service holds it, not against
// the invocation's own handle. A service may add an event to the handle before
// it writes the event, and leave it there when the write fails, as the
// database service does, so the handle can name a cache the store never
// recorded. Compaction re-reads the session for the same reason. The read
// happens only when a cache was created or stopped being used, so most
// invocations make none.
func (r *Runner) settleContextCaches(ctx context.Context, sess session.Session) {
	ledger := llminternal.ContextCacheLedgerFromContext(ctx)
	if ledger == nil || sess == nil {
		return
	}
	ledger.Settle(context.WithoutCancel(ctx), func(ctx context.Context) (session.Events, error) {
		ctx, cancel := context.WithTimeout(ctx, contextCacheSettleTimeout)
		defer cancel()
		stored, err := r.reloadSession(ctx, sess)
		if err != nil {
			return nil, err
		}
		return stored.Events(), nil
	})
}

// reloadSession re-fetches a session so that compaction and context cache
// cleanup work against current state rather than the snapshot the invocation
// began with.
func (r *Runner) reloadSession(ctx context.Context, s session.Session) (session.Session, error) {
	resp, err := r.sessionService.Get(ctx, &session.GetRequest{
		AppName:   s.AppName(),
		UserID:    s.UserID(),
		SessionID: s.ID(),
	})
	if err != nil {
		return nil, fmt.Errorf("failed to re-read the session: %w", err)
	}
	if resp == nil || resp.Session == nil {
		return nil, fmt.Errorf("session %q disappeared before it could be re-read", s.ID())
	}
	return resp.Session, nil
}

func (r *Runner) getOrCreateSession(ctx context.Context, userID, sessionID string) (session.Session, error) {
	getResp, err := r.sessionService.Get(ctx, &session.GetRequest{
		AppName:   r.appName,
		UserID:    userID,
		SessionID: sessionID,
	})
	if err == nil {
		return getResp.Session, nil
	}
	// Services reject an empty ID in Get with a validation error, not
	// ErrNotFound. Create generates an ID for it.
	if !r.autoCreateSession || (sessionID != "" && !errors.Is(err, session.ErrNotFound)) {
		return nil, err
	}
	createResp, err := r.sessionService.Create(ctx, &session.CreateRequest{
		AppName:   r.appName,
		UserID:    userID,
		SessionID: sessionID,
	})
	if err != nil {
		return nil, err
	}
	return createResp.Session, nil
}

// Run runs the agent for the given user input, yielding events from agents.
// For each user message it finds the proper agent within an agent tree to
// continue the conversation within the session.
func (r *Runner) Run(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig, opts ...RunOption) iter.Seq2[*session.Event, error] {
	return telemetry.InstrumentInvocation(ctx, r.rootAgent, sessionID, func(ctx context.Context) iter.Seq2[*session.Event, error] {
		return r.run(ctx, userID, sessionID, msg, cfg, opts...)
	})
}

func (r *Runner) run(ctx context.Context, userID, sessionID string, msg *genai.Content, cfg agent.RunConfig, opts ...RunOption) iter.Seq2[*session.Event, error] {
	// TODO(hakim): we need to validate whether cfg is compatible with the Agent.
	//   see adk-python/src/google/adk/runners.py Runner._new_invocation_context.
	// TODO: setup tracer.
	return func(yield func(*session.Event, error) bool) {
		// An invocation that ended in an error is not a finished turn and must
		// not be summarized: the window would hold a question with no answer,
		// and that summary is stored permanently and degrades every later
		// prompt. Observing it here, rather than at each error site, means no
		// path can forget to.
		invocationFailed := false
		runErrorNotified := false
		// runErr holds the first error that ended the run. on_run_error is
		// notified with it once, at end-of-run (see the after_run defer below),
		// rather than here at the first streamed error: a plugin's
		// OnRunErrorCallback must observe the fully drained invocation (the
		// agentanalytics finalizer, for one, runs only after the root agent's
		// Run has returned), and adk-python likewise notifies at run conclusion
		// (its except block), not mid-stream.
		var runErr error
		// Assigned once the invocation context exists, below. The on_run_error
		// and compaction hooks run from closures and defers, so they read
		// whatever this holds by the time they run.
		var invocationCtx agent.InvocationContext
		emit := yield
		yield = func(ev *session.Event, err error) bool {
			if err != nil {
				invocationFailed = true
				if runErr == nil {
					runErr = err
				}
			}
			return emit(ev, err)
		}

		options := runOptions{}
		for _, opt := range opts {
			opt(&options)
		}

		// The inbound message is always a user turn, whatever Role the caller
		// set. Normalize it once here so that findAgentToRun, the invocation
		// context and the stored event all see the same message.
		msg = asUserContent(msg)

		storedSession, err := r.getOrCreateSession(ctx, userID, sessionID)
		if err != nil {
			yield(nil, err)
			return
		}
		telemetry.SetInvocationSessionID(ctx, storedSession.ID())

		// Node path: an LlmAgent runs through the ADK 2.0 node runtime
		// (the Go equivalent of adk-python's _run_node_async, reached for
		// an LlmAgent root).

		if isLlmAgent(r.rootAgent) {
			llmInternalAgent, ok := r.rootAgent.(llminternal.Agent)
			if !ok {
				yield(nil, fmt.Errorf("agent %s is not an LlmAgent", r.rootAgent.Name()))
				return
			}

			llmInternalState := llminternal.Reveal(llmInternalAgent)

			// LlmAgent as root agent must have chat mode.
			rootMode := llminternal.ResolveMode(llmInternalState.Mode, llminternal.ModeChat)
			if rootMode != llminternal.ModeChat {
				yield(nil, fmt.Errorf("root agent %s must be a chat LlmAgent, but has mode %s", r.rootAgent.Name(), rootMode))
				return
			}
			// Record the root's placement, as every other placement does.
			// This changes no behavior today: the check above has already
			// rejected anything but chat, and chat is also what an unbound
			// agent falls back to, so no reader can tell a chat binding from
			// an absent one. It is here so the runner is not the one
			// placement that resolves a mode and then keeps it to itself,
			// which is how a later reader would come to be right about graph
			// nodes and wrong about roots.
			//
			// Kept in a local rather than assigned back to ctx, this closure's
			// captured parameter, so ranging the returned iterator twice cannot
			// accumulate wrappers. The non-LlmAgent path below does assign back,
			// but this branch returns before reaching it, so on this path the
			// iterator really is clean for a re-range.
			rootCtx := llminternal.WithBoundMode(ctx, r.rootAgent.Name(), llmInternalState, rootMode)

			hasTaskSubAgent := func() bool {
				for _, subAgent := range r.rootAgent.SubAgents() {
					if !isLlmAgent(subAgent) {
						continue
					}
					llmInternalSubAgent := llminternal.Reveal(subAgent.(llminternal.Agent))
					if llmInternalSubAgent.Mode == llminternal.ModeTask {
						return true
					}
				}
				return false
			}

			var agentToRun agent.Agent

			// when the chat coordinator has task-mode sub-agents,
			// the wrapper handles delegation via ctx.run_node. Don't let
			// the legacy sub-agent picker bypass the coordinator on resume.
			if hasTaskSubAgent() {
				agentToRun = r.rootAgent
			} else {
				agentToRun, err = r.findAgentToRun(storedSession, msg)
				if err != nil {
					yield(nil, err)
					return
				}
			}

			r.runNode(rootCtx, storedSession, agentToRun, msg, cfg, options, yield)
			return
		}

		ctx = parentmap.ToContext(ctx, r.parents)
		ctx = runconfig.ToContext(ctx, &runconfig.RunConfig{
			StreamingMode: runconfig.StreamingMode(cfg.StreamingMode),
			MaxLLMCalls:   runconfig.ResolveMaxLLMCalls(cfg.MaxLLMCalls),
			HTTPOptions:   cfg.HTTPOptions,
			Labels:        cfg.Labels,
		})
		ctx = r.withPluginManager(ctx)
		ctx = compactionctx.ToContext(ctx, r.compactionRuntime())
		ctx = r.withContextCache(ctx)
		defer r.settleContextCaches(ctx, storedSession)

		// Compaction has to happen however iteration ends. Breaking out of the
		// range loop on the terminal event is the ordinary streaming idiom, and
		// what the A2A executor does, so a hook placed only after the loop
		// would never run for those callers and compaction would silently never
		// happen. Deferring makes it unconditional.
		//
		// On an early exit the error cannot be yielded, because yield must not
		// be called once it has returned false, so it is logged instead.
		// invocationCtx is declared above, next to the run-error hook that also
		// reads it.

		compacted := false
		compactOnce := func() error {
			if compacted || invocationFailed {
				return nil
			}
			compacted = true
			return r.compactAfterInvocation(ctx, storedSession, invocationCtx)
		}
		defer func() {
			if err := compactOnce(); err != nil {
				log.Printf("adk: %v", err) //nolint:forbidigo // pre-slog call site
			}
		}()

		var artifacts agent.Artifacts
		if r.artifactService != nil {
			artifacts = &artifactinternal.Artifacts{
				Service:   r.artifactService,
				SessionID: storedSession.ID(),
				AppName:   storedSession.AppName(),
				UserID:    storedSession.UserID(),
			}
		}

		var memoryImpl agent.Memory
		if r.memoryService != nil {
			memoryImpl = &imemory.Memory{
				Service:   r.memoryService,
				SessionID: storedSession.ID(),
				UserID:    storedSession.UserID(),
				AppName:   storedSession.AppName(),
			}
		}

		// A function response goes back to the agent that made the call, on
		// the branch it ran on (adk-python find_agent_to_run and
		// restore_branch_from_history). Re-running the root would run agents
		// that never saw the call, and they fail on the unmatched response.
		// A call made inside a graph workflow is the exception: the root runs,
		// and sequential, parallel and loop agents on the way narrow to the
		// sub-agents holding the callers (utils.GraphResumeIndexes), provided
		// the workflow's node agents are listed in its SubAgents. Sub-agents
		// after it in a sequence still run, and an LLM agent among them sees
		// the user's answer as context, unless the node's call is on a branch
		// it cannot see, as when the workflow fans out inside a parallel agent
		// (#2204). The workflow resumes the interrupted node only for an
		// adk_request_input response; any other response restarts the graph.
		// The first response in the message decides the route.
		agentToRun, branch := r.rootAgent, ""
		routedToCaller := false
		if ev := utils.FunctionCallEvent(storedSession.Events(), msg); ev != nil {
			if sub := r.rootAgent.FindAgent(ev.Author); sub != nil && !r.isInGraphWorkflow(sub) {
				agentToRun, branch = sub, ev.Branch
				routedToCaller = true
			}
		}
		// Answers to calls from several invocations start a new invocation
		// when they go back to the calling agent, as adk-python does for a
		// BaseAgent root of an app that is not resumable. A graph workflow
		// resumes a paused run from its invocation's events, so it keeps the
		// first call's invocation; adk-python raises for a Workflow root. So
		// does an answer whose caller is not in the agent tree, since that
		// caller can be a workflow node agent missing from the workflow's
		// sub-agents; adk-python starts a new invocation there.
		invocationID, spansInvocations := resolveInvocationID(storedSession, msg)
		if spansInvocations && routedToCaller {
			invocationID = ""
		}

		ic := icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{
			Artifacts:    artifacts,
			Memory:       memoryImpl,
			Session:      storedSession,
			Branch:       branch,
			Agent:        agentToRun,
			UserContent:  msg,
			RunConfig:    &cfg,
			InvocationID: invocationID,
		})
		invocationCtx = ic
		// Notify on_run_error once, at end-of-run on the runner goroutine,
		// whatever ends the run now that the invocation context exists —
		// including the user-message append below, which returns before the
		// after_run defer is registered.
		defer func() {
			r.notifyRunError(invocationCtx, runErr, &runErrorNotified)
		}()
		ctx := agent.NewContext(ic)
		ctx, _, err = r.appendMessageToSession(ctx, storedSession, msg, cfg.SaveInputBlobsAsArtifacts, r.pluginManager, options.stateDelta)
		if err != nil {
			yield(nil, err)
			return
		}
		// Carry a user message rewritten by on_user_message to on_run_error,
		// as after_run sees it.
		invocationCtx = ctx

		pluginManager := r.pluginManager
		// after_run runs however iteration ends. On the drained path it is run
		// explicitly below, before compaction; the defer covers an early
		// caller exit.
		afterRunDone := false
		runAfterRunOnce := func() error {
			// On a failed run, plugins that register on_run_error skip after_run
			// and are notified through on_run_error instead.
			if pluginManager == nil || afterRunDone {
				return nil
			}
			afterRunDone = true
			return pluginManager.RunAfterRunCallback(ctx, invocationFailed && !isCallerCancellation(ctx, runErr))
		}
		if pluginManager != nil {
			defer func() {
				// Reached with after_run still pending only when the run failed or
				// the caller stopped reading, so its error cannot be yielded. It is
				// recorded on the span and, if nothing failed before it, reported
				// to on_run_error by the end-of-run defer, which runs after this
				// one.
				if aerr := runAfterRunOnce(); aerr != nil {
					invocationFailed = true // a failed run is not compacted
					if runErr == nil {
						runErr = aerr
					}
					recordCallbackError(ctx, aerr)
				}
			}()

			if event, err := r.runBeforeRunCallback(ctx); event != nil || err != nil {
				yield(event, err)
				return
			}
		}

		for event, err := range agentToRun.Run(ctx) {
			if err != nil {
				// The model-call budget is spent for the whole invocation, so
				// nothing that runs after this can reach a model. Ending here
				// stops a root agent that carries on after a sub-agent error
				// from turning the rest of the run into a stream of limit
				// errors, as adk-python does.
				if !yield(event, err) || errors.Is(err, agent.ErrLLMCallsLimitExceeded) {
					return
				}
				continue
			}

			if event == nil {
				err := fmt.Errorf("adk: agent %q yielded a nil event", agentToRun.Name())
				log.Printf("%v", err) //nolint:forbidigo // pre-slog call site
				yield(nil, err)
				return
			}
			stampTimestamp(ctx, event)

			if !event.LLMResponse.Partial {
				if event.NodeInfo != nil && event.NodeInfo.MessageAsOutput && event.LLMResponse.Content != nil {
					clone := *event
					clone.Output = nil
					event = &clone
				}
			}

			if pluginManager != nil {
				// Captured before the plugin runs. A plugin that mutates the
				// event in place has already overwritten this field by the time
				// the callback returns, so reading it afterwards reads the
				// plugin's value rather than the framework's.
				record := event.Actions.Compaction
				modifiedEvent, err := pluginManager.RunOnEventCallback(ctx, event)
				if err != nil {
					if !yield(nil, err) {
						return
					}
					continue
				}
				event = fromPlugin(event, modifiedEvent, record)
				stampTimestamp(ctx, event) // a plugin may have rewritten the event in place
			}

			// only commit non-partial event to a session service
			if !event.LLMResponse.Partial {
				if err := r.sessionService.AppendEvent(ctx, storedSession, event); err != nil {
					yield(nil, fmt.Errorf("failed to add event to session: %w", err))
					return
				}
			}

			if !yield(event, nil) {
				return
			}
		}

		// Run after_run on the drained path before compaction, matching
		// adk-python's order (after_run in the finally, then compaction). A
		// failure is a run error: it is yielded, which also skips compaction and
		// reports it to on_run_error.
		if aerr := runAfterRunOnce(); aerr != nil {
			yield(nil, aerr)
			return
		}

		// Compact once the invocation is done and every event it produced has
		// been persisted. Never mid-invocation: that is tail retention's job.
		//
		// compactOnce is idempotent because the deferred call above also runs
		// it. Reaching it here means the consumer drained the stream, so a
		// failure can still be reported.
		if err := compactOnce(); err != nil {
			yield(nil, err)
			return
		}
	}
}

// notifyRunError notifies every plugin's on_run_error callback that an
// unhandled error ended the run, matching adk-python's _notify_run_error. It
// fires at most once per run (guarded by notified) and only once the invocation
// context exists, since the callback receives it; errors raised before then
// (such as session creation) predate the plugin-wrapped execution and are not
// reported, as in adk-python. It is notification-only: the caller still
// receives the error unchanged.
func (r *Runner) notifyRunError(ictx agent.InvocationContext, err error, notified *bool) {
	if err == nil || *notified || ictx == nil || r.pluginManager == nil || isCallerCancellation(ictx, err) {
		return
	}
	*notified = true
	recordCallbackError(ictx, r.pluginManager.RunOnRunErrorCallback(ictx, err))
}

// recordCallbackError records an error returned by plugin callbacks that
// cannot reach the caller: an error-notification callback must not replace
// the error it was told about, and an after-run error after the event stream
// ended has no yield to go through. It goes to the invocation span.
func recordCallbackError(ctx context.Context, err error) {
	if err == nil {
		return
	}
	trace.SpanFromContext(ctx).RecordError(err)
}

// endFailedLiveRun finishes the plugin lifecycle of a live run that failed
// before its event iterator was returned: after_run for plugins that do not
// register on_run_error, then on_run_error, as the non-live path does for a
// failure at the same point.
func (r *Runner) endFailedLiveRun(ictx agent.InvocationContext, err error) {
	if r.pluginManager == nil {
		return
	}
	runFailed := !isCallerCancellation(ictx, err)
	// The run has already failed with err, which the caller receives.
	recordCallbackError(ictx, r.pluginManager.RunAfterRunCallback(ictx, runFailed))
	if runFailed {
		recordCallbackError(ictx, r.pluginManager.RunOnRunErrorCallback(ictx, err))
	}
}

// isCallerCancellation reports whether err is the caller ending the run by
// canceling ctx or letting its deadline pass, rather than a failure. Such a
// run is not reported to on_run_error and still runs after_run, matching
// adk-python, where asyncio.CancelledError is not a run error. The predicate is
// the one OnAgentErrorCallback uses, so the two callbacks agree on what counts
// as a failure.
func isCallerCancellation(ctx context.Context, err error) bool {
	return ctx.Err() != nil && (errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Cause(ctx)))
}

// runBeforeRunCallback processes and persists a plugin's replacement reply.
// A nil event and nil error mean agent execution should continue.
func (r *Runner) runBeforeRunCallback(ctx agent.InvocationContext) (*session.Event, error) {
	content, err := r.pluginManager.RunBeforeRunCallback(ctx)
	if err != nil || content == nil {
		return nil, err
	}

	event := session.NewEvent(ctx, ctx.InvocationID())
	// Match RunLive's attribution so later turns can resolve the agent from history.
	event.Author = ctx.Agent().Name()
	event.Content = content

	record := event.Actions.Compaction
	modifiedEvent, err := r.pluginManager.RunOnEventCallback(ctx, event)
	if err != nil {
		return nil, err
	}
	// Stamp after OnEvent so a replacement keeps its BeforeRun origin, without
	// changing plugin-owned metadata.
	event = fromPlugin(event, modifiedEvent, record)
	reply := *event
	reply.CustomMetadata = make(map[string]any, len(event.CustomMetadata)+1)
	maps.Copy(reply.CustomMetadata, event.CustomMetadata)
	reply.CustomMetadata[plugininternal.BeforeRunReplyKey] = true
	event = &reply
	stampTimestamp(ctx, event) // a plugin may have rewritten the event in place
	if !event.Partial {
		if err := r.sessionService.AppendEvent(ctx, ctx.Session(), event); err != nil {
			return nil, fmt.Errorf("failed to add event to session: %w", err)
		}
	}
	return event, nil
}

// errUserFunctionCall rejects a user message that carries a function call.
// Only a model makes function calls, so storing one would put a call no model
// produced into the history.
var errUserFunctionCall = errors.New("user message cannot contain function calls")

type liveAgent interface {
	RunLive(ctx agent.InvocationContext) (agent.LiveSession, iter.Seq2[*session.Event, error], error)
}

// RunLive runs a live session for the agent, supporting bidirectional streaming.
type runnerLiveSession struct {
	sess          agent.LiveSession
	r             *Runner
	iCtx          agent.InvocationContext
	storedSession session.Session
}

func (s *runnerLiveSession) Send(req agent.LiveRequest) error {
	if req.Content != nil && slices.Contains(req.Content.Parts, nil) {
		// A nil part carries no content, so it is dropped; adk-python rejects
		// the request instead.
		content := *req.Content
		content.Parts = slices.DeleteFunc(slices.Clone(content.Parts), func(p *genai.Part) bool {
			return p == nil
		})
		req.Content = &content
	}
	if len(utils.FunctionCalls(req.Content)) > 0 {
		return errUserFunctionCall
	}
	err := s.sess.Send(req)
	if err != nil {
		return err
	}

	// Save user text content to session history
	if req.Content != nil && len(req.Content.Parts) > 0 {
		// Skip function responses - they are handled separately
		isFunctionResponse := false
		for _, part := range req.Content.Parts {
			if part.FunctionResponse != nil {
				isFunctionResponse = true
				break
			}
		}

		if !isFunctionResponse {
			event := session.NewEvent(s.iCtx, s.iCtx.InvocationID())
			event.Author = "user"
			event.LLMResponse = model.LLMResponse{
				Content: req.Content,
			}
			if err := s.r.sessionService.AppendEvent(s.iCtx, s.storedSession, event); err != nil {
				return fmt.Errorf("failed to add user event to session: %w", err)
			}
		}
	}

	return nil
}

func (s *runnerLiveSession) Close() error {
	return s.sess.Close()
}

type closedLiveSession struct{}

func (s *closedLiveSession) Send(req agent.LiveRequest) error {
	return fmt.Errorf("session is closed")
}

func (s *closedLiveSession) Close() error {
	return nil
}

// RunLive starts a live, bidirectional agent session, returning the session
// and a stream of events from the agents.
// Consume the event stream to finish the invocation and its plugin callbacks,
// including after closing the live session.
// Closing the session alone does not end or export the invocation span.
func (r *Runner) RunLive(ctx context.Context, userID, sessionID string, cfg agent.LiveRunConfig, opts ...RunOption) (_ agent.LiveSession, _ iter.Seq2[*session.Event, error], err error) {
	// Unlike Python's live generator, Go starts callbacks before returning
	// the session and iterator, so the span must start here too.
	ctx, span := telemetry.StartInvocationSpan(ctx, r.rootAgent, sessionID)
	ownedByIterator := false
	defer func() {
		if !ownedByIterator {
			telemetry.RecordError(span, err)
			span.End()
		}
	}()

	options := runOptions{}
	for _, opt := range opts {
		opt(&options)
	}

	storedSession, err := r.getOrCreateSession(ctx, userID, sessionID)
	if err != nil {
		return nil, nil, err
	}
	telemetry.SetInvocationSessionID(ctx, storedSession.ID())

	// msg is nil for Live run as it's streaming
	agentToRun, err := r.findAgentToRun(storedSession, nil)
	if err != nil {
		return nil, nil, err
	}

	lAgent, ok := agentToRun.(liveAgent)
	if !ok {
		return nil, nil, fmt.Errorf("agent %s does not support Live Run", agentToRun.Name())
	}

	ctx = parentmap.ToContext(ctx, r.parents)
	ctx = runconfig.ToContext(ctx, &runconfig.RunConfig{
		StreamingMode: runconfig.StreamingModeBidi, // Live is always bidirectional streaming
		// Clone here too so lazy iterators (e.g., SequentialAgent.RunLive) and custom live agents stay isolated from caller mutations.
		Live: llminternal.CloneLiveRunConfig(&cfg),
	})
	ctx = r.withPluginManager(ctx)
	// Deliberately no compactionctx here: context compaction does not apply to
	// live runs. A live session streams over a persistent connection instead of
	// re-sending assembled history each turn, so replacing older events with a
	// summary would not shrink anything.

	var artifacts agent.Artifacts
	if r.artifactService != nil {
		artifacts = &artifactinternal.Artifacts{
			Service:   r.artifactService,
			SessionID: storedSession.ID(),
			AppName:   storedSession.AppName(),
			UserID:    storedSession.UserID(),
		}
	}

	var memoryImpl agent.Memory
	if r.memoryService != nil {
		memoryImpl = &imemory.Memory{
			Service:   r.memoryService,
			SessionID: storedSession.ID(),
			UserID:    storedSession.UserID(),
			AppName:   storedSession.AppName(),
		}
	}

	iCtx := icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{
		Artifacts:   artifacts,
		Memory:      memoryImpl,
		Session:     storedSession,
		Agent:       agentToRun,
		UserContent: nil,
	})

	if r.pluginManager != nil {
		// The reply goes through OnEvent and the run through AfterRun, as on
		// Run. adk-python runs a live agent through the same
		// Runner._exec_with_plugin as run_async (runners.py).
		earlyExitEvent, err := r.runBeforeRunCallback(iCtx)
		if err != nil {
			r.endFailedLiveRun(iCtx, err)
			return nil, nil, err
		}
		if earlyExitEvent != nil {
			earlyExitIter := func(yield func(*session.Event, error) bool) {
				defer span.End()
				defer func() {
					// The reply has been yielded, so a failing after_run is
					// recorded on the span and reported to on_run_error.
					if aerr := r.pluginManager.RunAfterRunCallback(iCtx, false); aerr != nil {
						telemetry.RecordError(span, aerr)
						recordCallbackError(iCtx, r.pluginManager.RunOnRunErrorCallback(iCtx, aerr))
					}
				}()
				yield(earlyExitEvent, nil)
			}
			ownedByIterator = true
			return &closedLiveSession{}, earlyExitIter, nil
		}
	}

	agentSess, innerIter, err := lAgent.RunLive(iCtx)
	if err != nil {
		if r.pluginManager != nil && !isCallerCancellation(iCtx, err) {
			recordCallbackError(iCtx, r.pluginManager.RunOnAgentErrorCallback(agent.NewCallbackContext(iCtx, nil), agentToRun, err))
		}
		r.endFailedLiveRun(iCtx, err)
		return nil, nil, err
	}

	wrappedIter := func(yield func(*session.Event, error) bool) {
		// Close can precede iteration; keep the span open through the
		// remaining events and AfterRunCallback.
		var firstErr error
		defer func() {
			telemetry.RecordError(span, firstErr)
			span.End()
		}()
		agentErrorNotified := false
		runErrorNotified := false
		emit := yield
		yield = func(ev *session.Event, err error) bool {
			if err != nil && firstErr == nil {
				firstErr = err
			}
			return emit(ev, err)
		}
		// Live runs bypass the agent run loop that fires on_agent_error on the
		// non-live path, so the runner notifies (once) for an error the live
		// agent itself yields, matching adk-python, whose run_live shares the
		// agent error lifecycle. Errors raised by the runner (OnEventCallback,
		// session appends) are not the agent's and only reach on_run_error,
		// which is notified once at end-of-run (the after_run defer below).
		notifyAgentError := func(err error) {
			if agentErrorNotified || r.pluginManager == nil || isCallerCancellation(iCtx, err) {
				return
			}
			agentErrorNotified = true
			recordCallbackError(iCtx, r.pluginManager.RunOnAgentErrorCallback(agent.NewCallbackContext(iCtx, nil), agentToRun, err))
		}

		if r.pluginManager != nil {
			// after_run runs however iteration ends, as on the non-live path,
			// skipping it on failure only for plugins that register
			// on_run_error. on_run_error is then notified once, after after_run,
			// so a plugin finalizer observes the drained invocation first.
			defer func() {
				runFailed := firstErr != nil && !isCallerCancellation(iCtx, firstErr)
				// The event stream has ended, so a failing after_run cannot be
				// yielded. If nothing failed before it, it becomes the run's
				// error: recorded on the span and reported to on_run_error.
				if aerr := r.pluginManager.RunAfterRunCallback(iCtx, runFailed); aerr != nil {
					if firstErr == nil {
						firstErr = aerr
						runFailed = true
					}
				}
				if runFailed && !runErrorNotified {
					runErrorNotified = true
					recordCallbackError(iCtx, r.pluginManager.RunOnRunErrorCallback(iCtx, firstErr))
				}
			}()
		}

		var bufferedEvents []*session.Event
		isTranscribing := false

		for event, err := range innerIter {
			if err != nil {
				notifyAgentError(err)
				if !yield(nil, err) {
					return
				}
				continue
			}

			if event == nil {
				err := fmt.Errorf("adk: agent %q yielded a nil event", agentToRun.Name())
				if len(bufferedEvents) > 0 {
					ids := make([]string, 0, len(bufferedEvents))
					for _, bufferedEvent := range bufferedEvents {
						ids = append(ids, bufferedEvent.ID)
					}
					err = fmt.Errorf("%w; discarded buffered event IDs: %q", err, ids)
				}
				log.Printf("%v", err) //nolint:forbidigo // pre-slog call site
				yield(nil, err)
				return
			}
			stampTimestamp(iCtx, event)

			if !event.LLMResponse.Partial {
				if event.NodeInfo != nil && event.NodeInfo.MessageAsOutput && event.LLMResponse.Content != nil {
					clone := *event
					clone.Output = nil
					event = &clone
				}
			}

			if r.pluginManager != nil {
				// Captured before the plugin runs: one that mutates the event in
				// place has already overwritten this field by the time the callback
				// returns.
				record := event.Actions.Compaction
				modifiedEvent, pluginErr := r.pluginManager.RunOnEventCallback(iCtx, event)
				if pluginErr != nil {
					if !yield(nil, pluginErr) {
						return
					}
					continue
				}
				event = fromPlugin(event, modifiedEvent, record)
				stampTimestamp(iCtx, event) // a plugin may have rewritten the event in place
			}

			// Chronological event buffering logic for Live streaming.
			// Holds back tool calls/responses if they arrive before the transcription finishes.
			if event.LLMResponse.Partial && (event.LLMResponse.InputTranscription != nil || event.LLMResponse.OutputTranscription != nil) {
				isTranscribing = true
			}

			isToolCallOrResp := false
			if event.LLMResponse.Content != nil {
				for _, part := range event.LLMResponse.Content.Parts {
					if part != nil && (part.FunctionCall != nil || part.FunctionResponse != nil) {
						isToolCallOrResp = true
						break
					}
				}
			}

			if isTranscribing && isToolCallOrResp {
				bufferedEvents = append(bufferedEvents, event)
				continue
			}

			if !event.LLMResponse.Partial {
				if event.LLMResponse.InputTranscription != nil || event.LLMResponse.OutputTranscription != nil {
					isTranscribing = false

					if err := r.sessionService.AppendEvent(iCtx, storedSession, event); err != nil {
						if !yield(nil, fmt.Errorf("failed to add event to session: %w", err)) {
							return
						}
						continue
					}
					if !yield(event, nil) {
						return
					}

					for _, bufferedEvent := range bufferedEvents {
						if err := r.sessionService.AppendEvent(iCtx, storedSession, bufferedEvent); err != nil {
							if !yield(nil, fmt.Errorf("failed to add event to session: %w", err)) {
								return
							}
							continue
						}
						if !yield(bufferedEvent, nil) {
							return
						}
					}
					bufferedEvents = nil
					continue
				}
			}

			if !event.LLMResponse.Partial && !hasInlineData(event) {
				if err := r.sessionService.AppendEvent(iCtx, storedSession, event); err != nil {
					if !yield(nil, fmt.Errorf("failed to add event to session: %w", err)) {
						return
					}
					continue
				}
			}

			if !yield(event, nil) {
				return
			}
		}

		// innerIter has returned; every downstream stop above returns from wrappedIter.
		// Live agents reach here when their session closes, including on cancellation.
		// Python persists live events as they arrive; Go buffers them during transcription.
		// Detach cancellation so session teardown can still persist that buffer.
		// Match the mid-stream flush's persistence policy for buffered tool events,
		// including those carrying inline data.
		flushCtx := context.WithoutCancel(iCtx)
		for _, bufferedEvent := range bufferedEvents {
			if err := r.sessionService.AppendEvent(flushCtx, storedSession, bufferedEvent); err != nil {
				if !yield(nil, fmt.Errorf("failed to add event to session: %w", err)) {
					return
				}
				continue
			}
			if !yield(bufferedEvent, nil) {
				return
			}
		}
	}

	ownedByIterator = true
	return &runnerLiveSession{
		sess:          agentSess,
		r:             r,
		iCtx:          iCtx,
		storedSession: storedSession,
	}, wrappedIter, nil
}

func (r *Runner) appendMessageToSession(ctx agent.Context, storedSession session.Session, msg *genai.Content, saveInputBlobsAsArtifacts bool, pluginManager *plugininternal.PluginManager, stateDelta map[string]any) (agent.Context, *session.Event, error) {
	if msg == nil {
		return ctx, nil, nil
	}
	if pluginManager != nil {
		modifiedMsg, err := pluginManager.RunOnUserMessageCallback(ctx, msg)
		if err != nil {
			return ctx, nil, fmt.Errorf("error running on run user message callback : %w", err)
		}
		if modifiedMsg != nil {
			// A plugin can return a message with any Role. Normalize it before
			// it becomes the invocation context's UserContent: WithDelta copies
			// the value it points to, so a later reassignment would not reach it.
			msg = asUserContent(modifiedMsg)

			ctx = ctx.WithDelta(&agent.CommonContextDelta{
				InvocationContextDelta: &agent.InvocationContextDelta{
					UserContent: &msg,
				},
			})
		}
	}

	if len(utils.FunctionCalls(msg)) > 0 {
		return ctx, nil, errUserFunctionCall
	}

	artifactsService := ctx.Artifacts()
	if artifactsService != nil && saveInputBlobsAsArtifacts {
		for i, part := range msg.Parts {
			// A nil part carries no content, so it is skipped; adk-python rejects
			// the request instead.
			if part == nil || part.InlineData == nil {
				continue
			}
			fileName := fmt.Sprintf("artifact_%s_%d", ctx.InvocationID(), i)
			if _, err := artifactsService.Save(ctx, fileName, part); err != nil {
				return ctx, nil, fmt.Errorf("failed to save artifact %s: %w", fileName, err)
			}
			// Replace the part with a text placeholder
			msg.Parts[i] = &genai.Part{
				Text: fmt.Sprintf("Uploaded file: %s. It has been saved to the artifacts", fileName),
			}
		}
	}

	event := session.NewEvent(ctx, ctx.InvocationID())

	event.Author = "user"
	event.LLMResponse = model.LLMResponse{
		Content: msg,
	}
	if stateDelta != nil {
		event.Actions.StateDelta = stateDelta
	}
	if event.IsolationScope == "" {
		if iso := findActiveTaskIsolationScope(storedSession); iso != "" {
			event.IsolationScope = iso
		}
	}

	if err := r.sessionService.AppendEvent(ctx, storedSession, event); err != nil {
		return ctx, nil, fmt.Errorf("failed to append event to sessionService: %w", err)
	}
	return ctx, event, nil
}

// asUserContent returns a copy of msg with Role set to [genai.RoleUser] and its
// own Parts slice, so the caller's struct is never modified. The inbound
// message of a run is a user turn: an empty Role would be skipped when the
// model request is built, and a "model" Role would present the caller's text
// as the model's own earlier turn. A nil msg is returned as is.
func asUserContent(msg *genai.Content) *genai.Content {
	if msg == nil {
		return nil
	}
	out := *msg
	out.Role = genai.RoleUser
	out.Parts = slices.Clone(msg.Parts)
	return &out
}

// findActiveTaskIsolationScope returns the most recent isolation_scope that has
// not yet been closed by a successful finish_task FunctionResponse.
func findActiveTaskIsolationScope(sess session.Session) string {
	if sess == nil {
		return ""
	}
	events := sess.Events()
	finished := map[string]struct{}{}
	for i := events.Len() - 1; i >= 0; i-- {
		ev := events.At(i)
		if ev == nil || ev.IsolationScope == "" {
			continue
		}
		scope := ev.IsolationScope
		for _, fr := range utils.FunctionResponses(ev.Content) {
			if fr == nil || fr.Name != workflowinternal.FinishTaskToolName {
				continue
			}
			if result, ok := fr.Response["result"]; ok {
				if s, ok := result.(string); ok && s == workflowinternal.FinishTaskSuccessResult {
					finished[scope] = struct{}{}
				}
			}
			break
		}
		if _, done := finished[scope]; done {
			continue
		}
		return scope
	}
	return ""
}

// findAgentToRun returns the agent that should handle the next request based on
// session history.
func (r *Runner) findAgentToRun(session session.Session, msg *genai.Content) (agent.Agent, error) {
	if event := utils.FunctionCallEvent(session.Events(), msg); event != nil {
		subAgent := r.rootAgent.FindAgent(event.Author)
		if subAgent != nil {
			return subAgent, nil
		}
		log.Printf("Function call from an unknown agent: %s, event id: %s", event.Author, event.ID) //nolint:forbidigo // pre-slog call site
	}

	events := session.Events()
	for i := events.Len() - 1; i >= 0; i-- {
		event := events.At(i)

		if event.Author == "user" {
			continue
		}

		subAgent := r.rootAgent.FindAgent(event.Author)
		// Agent not found, continue looking for the other event.
		if subAgent == nil {
			log.Printf("Event from an unknown agent: %s, event id: %s", event.Author, event.ID) //nolint:forbidigo // pre-slog call site
			continue
		}

		if r.isTransferableAcrossAgentTree(subAgent) {
			return subAgent, nil
		}
	}

	// Falls back to root agent if no suitable agents are found in the session.
	return r.rootAgent, nil
}

// isInGraphWorkflow reports whether a or one of its ancestors is a graph
// workflow agent built by workflowagent.New.
func (r *Runner) isInGraphWorkflow(a agent.Agent) bool {
	for cur := a; cur != nil; cur = r.parents[cur.Name()] {
		if ia, ok := cur.(agentinternal.Agent); ok && agentinternal.Reveal(ia).AgentType == agentinternal.TypeWorkflowAgent {
			return true
		}
	}
	return false
}

// checks if the agent and its parent chain allow transfer up the tree.
func (r *Runner) isTransferableAcrossAgentTree(agentToRun agent.Agent) bool {
	for curAgent := agentToRun; curAgent != nil; curAgent = r.parents[curAgent.Name()] {
		llmAgent, ok := curAgent.(llminternal.Agent)
		if !ok {
			return false
		}

		if llminternal.Reveal(llmAgent).DisallowTransferToParent {
			return false
		}
	}

	return true
}

func hasInlineData(event *session.Event) bool {
	if event.LLMResponse.Content == nil {
		return false
	}
	for _, part := range event.LLMResponse.Content.Parts {
		if part != nil && part.InlineData != nil {
			return true
		}
	}
	return false
}

// withPluginManager puts this runner's plugin manager in ctx, which is where
// tools and callbacks look it up. The one exception is a runner without plugins
// that agenttool starts for a sub-agent: it keeps the plugin manager of the run
// that called the tool, so that run's plugins also see the sub-agent. Any other
// runner uses only its own plugins. Run-level callbacks always stay with
// r.pluginManager.
func (r *Runner) withPluginManager(ctx context.Context) context.Context {
	ctx, inherited := plugininternal.TakeInheritedPlugins(ctx)
	if !r.pluginManager.HasPlugins() && inherited.HasPlugins() {
		return plugininternal.ToContext(ctx, inherited)
	}
	return plugininternal.ToContext(ctx, r.pluginManager)
}
