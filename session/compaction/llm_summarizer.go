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

package compaction

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// ConversationHistoryPlaceholder is the token an [LLMSummarizer] prompt
// template must contain. It is replaced with the rendered event transcript.
const ConversationHistoryPlaceholder = "{conversation_history}"

// defaultPromptTemplate is the prompt [LLMSummarizer] uses when none is given.
//
// Instruction 3 is what keeps tail retention usable. Under tail retention each
// summary is seeded with the previous one, so a value stated early is
// recompressed on every pass. Without an instruction to carry values forward,
// a pass tends to keep the label and drop the value -- "the deployment region"
// in place of "europe-west4" -- and once generalized it cannot come back,
// because the next pass sees only the previous summary and the retained tail.
// Measured over ten conversations that each ran ten or more passes, the prompt
// without instruction 3 lost every early detail in five of them; with it, no
// conversation out of nine lost everything, and 70 of 72 probes were recalled.
// See the package doc, "What bounding costs".
//
// It asks only for what the user stated, which is narrower than the problem.
// Identifiers that arrive in a tool response decay the same way, and for a
// tool-using agent that is where most of them come from. The boundary is
// deliberate rather than considered sufficient: the measurement behind this
// covers user-stated values, and tool output is already the bulkiest part of a
// transcript, so instructing the model to carry it forward verbatim would
// enlarge every subsequent summary by an amount nothing here has measured.
// Widening it wants its own change and its own numbers.
//
// One consequence worth naming: the instruction argues against dropping
// anything that looks like a durable fact, including text that arrived inside a
// tool response. Content injected there used to decay out of a rolling summary
// within a few passes and now has a prompt arguing for its retention. It cannot
// forge a turn -- formatEvents escapes newlines, so a tool response cannot
// impersonate a speaker -- but it can persist longer than it used to.
const defaultPromptTemplate = "The following is a conversation history between a user and an AI agent." +
	" It may or may not start from a compacted history. Please identify and" +
	" reiterate the user request, summarize the context so far, focusing on" +
	" key decisions made and information obtained, as well as any unresolved" +
	" questions or tasks. " +
	"CRITICAL INSTRUCTIONS: " +
	"1. Explicitly identify and state the primary language used by the user " +
	`at the top of your summary (e.g., "Conversation Language: English"). ` +
	"2. If the agent called any tools, accurately list the exact tool names " +
	"used to maintain tool grounding. " +
	`3. Maintain a section titled "Durable facts" listing every concrete ` +
	"detail the user has stated: identifiers, names, dates, numbers, chosen " +
	"options and the reasons given for them. Copy each one verbatim. This " +
	"history may already be a summary of a summary, so any durable fact " +
	"present in the history MUST be carried forward unchanged, even if it is " +
	"old and the recent turns are about something else. Never drop or " +
	"generalize a durable fact to save space; drop narrative instead. " +
	"The rest of the summary should be concise and capture the" +
	" essence of the interaction.\n\n" + ConversationHistoryPlaceholder

// defaultMaxToolContentChars caps how much of a single tool call's arguments or
// response is rendered into the summarizer prompt.
const defaultMaxToolContentChars = 2000

// defaultMaxTranscriptChars caps the whole rendered transcript handed to the
// summarizer.
//
// Summarization is the one call that sees the entire window at once, so it is
// the call most likely to exceed the model's own context limit, and the least
// visible when it does. The cap is generous: reaching it means the window is
// too large rather than that any one part is.
const defaultMaxTranscriptChars = 200_000

// LLMSummarizerConfig configures [NewLLMSummarizer].
type LLMSummarizerConfig struct {
	// Model summarizes the conversation. Required.
	Model model.LLM

	// PromptTemplate is the instruction wrapped around the rendered
	// conversation. It must contain [ConversationHistoryPlaceholder]. Empty
	// selects a built-in template.
	//
	// The built-in text is not published. It is the wording of one default,
	// not a contract, and exporting it would make every later improvement to
	// it a breaking change to this package.
	PromptTemplate string

	// MaxToolContentChars caps the rendered length of any single part of the
	// transcript: a text part, a tool call's arguments, or a tool response.
	// Defaults to 2000; a negative value disables truncation.
	//
	// It applies to text as well as tool content deliberately. Text parts carry
	// pasted documents and tool results re-emitted as text, so capping only tool
	// content made the cost of the same payload depend on which kind of part it
	// arrived in.
	//
	// The previous summary, which tail retention passes back in, is the one
	// exception. It is rendered whole while the transcript fits within
	// MaxTranscriptChars, and otherwise keeps as much as the remaining budget
	// allows, never less than any other part is given. With a negative
	// MaxTranscriptChars it is always rendered whole.
	MaxToolContentChars int

	// MaxTranscriptChars caps the whole rendered transcript. Defaults to
	// 200,000; a negative value disables the cap.
	//
	// Like MaxToolContentChars it counts characters rather than bytes, so a
	// conversation in a non-Latin script costs what its length says it does.
	//
	// Exceeding it is reported as an error rather than fixed by dropping the
	// oldest turns. Those turns are inside the range the compaction would record
	// as covered, so dropping them from the transcript while still deleting them
	// from history would lose them outright. Declining costs a larger prompt;
	// the remedy is a smaller window.
	MaxTranscriptChars int

	// Timeout bounds the summarization call. Zero, the default, means no
	// timeout, which is the behavior every ADK implementation has today.
	//
	// Worth setting. The call is synchronous inside the run loop, so a
	// summarizer that hangs holds up the turn behind it with nothing to show
	// for it, and compaction is an optimisation: giving up on it is cheap.
	Timeout time.Duration

	// GenerateContentConfig supplies settings for the summarization call.
	//
	// Only SafetySettings, Temperature, TopP, TopK, Seed, HTTPOptions and
	// Labels carry over. Every other field is ignored, including
	// MaxOutputTokens, StopSequences, CandidateCount, SystemInstruction, Tools,
	// ResponseMIMEType, ResponseSchema, ResponseModalities, CachedContent and
	// ThinkingConfig. Those settings are meant for the agent's own replies, not
	// for a call that must return a prose summary of a whole window. An output
	// limit sized for one reply, for example, stops the summary before it
	// finishes, and the summarizer then reports an error.
	//
	// The runner passes the root agent's config here, so the fields above that
	// an application configured, such as its safety settings, also govern the
	// one call that processes the whole conversation transcript. Without it that
	// call falls back to provider defaults.
	GenerateContentConfig *genai.GenerateContentConfig
}

// LLMSummarizer is the default [Summarizer]. It renders the events as a
// labeled transcript and asks a model to summarize them.
//
// The transcript carries text, agent thoughts, function calls and function
// responses. Thoughts and tool traffic are included because they hold the
// reasoning and the evidence gathered so far, which a text-only summary would
// silently lose. Tool arguments and responses are truncated so compaction does
// not inflate the very context it exists to shrink, and thoughts belonging to
// an earlier compaction event are skipped so a previous summary's reasoning
// does not leak into the next one.
type LLMSummarizer struct {
	model               model.LLM
	promptTemplate      string
	maxToolContentChars int
	maxTranscriptChars  int
	genConfig           *genai.GenerateContentConfig
	timeout             time.Duration
}

var _ Summarizer = (*LLMSummarizer)(nil)

// NewLLMSummarizer creates an [LLMSummarizer].
func NewLLMSummarizer(cfg LLMSummarizerConfig) (*LLMSummarizer, error) {
	if cfg.Model == nil {
		return nil, fmt.Errorf("LLMSummarizerConfig.Model is required")
	}
	template := cfg.PromptTemplate
	if template == "" {
		template = defaultPromptTemplate
	}
	if !strings.Contains(template, ConversationHistoryPlaceholder) {
		return nil, fmt.Errorf("PromptTemplate must contain the placeholder %q", ConversationHistoryPlaceholder)
	}
	maxTranscript := cfg.MaxTranscriptChars
	if maxTranscript == 0 {
		maxTranscript = defaultMaxTranscriptChars
	}
	maxChars := cfg.MaxToolContentChars
	if maxChars == 0 {
		maxChars = defaultMaxToolContentChars
	}
	return &LLMSummarizer{
		model:               cfg.Model,
		promptTemplate:      template,
		maxToolContentChars: maxChars,
		maxTranscriptChars:  maxTranscript,
		timeout:             cfg.Timeout,
		genConfig:           summarizerGenConfig(cfg.GenerateContentConfig),
	}, nil
}

// SummarizeEvents implements [Summarizer].
func (s *LLMSummarizer) SummarizeEvents(ctx context.Context, events []*session.Event) (SummarizeResult, error) {
	if len(events) == 0 {
		return SummarizeResult{}, nil
	}

	transcript, err := s.renderTranscript(events)
	if err != nil {
		return SummarizeResult{}, err
	}
	prompt := strings.Replace(s.promptTemplate, ConversationHistoryPlaceholder, transcript, 1)
	req := &model.LLMRequest{
		Model:    s.model.Name(),
		Contents: []*genai.Content{genai.NewContentFromText(prompt, genai.RoleUser)},
		Config:   cloneGenConfig(s.genConfig),
	}

	// A timeout here bounds the model call only. The caller's own deadline
	// still applies, so this can shorten the wait but never extend it.
	if s.timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, s.timeout)
		defer cancel()
	}

	var finishReason genai.FinishReason
	for resp, err := range s.model.GenerateContent(ctx, req, false) {
		if err != nil {
			return SummarizeResult{}, fmt.Errorf("summarizer model call failed: %w", err)
		}
		if resp == nil {
			continue
		}
		// A partial response is a fragment of a stream. Taking the first one
		// would store a truncated summary and lose the usage metadata that only
		// the final response carries. This summarizer asks for a non-streaming
		// call, so a well-behaved model never sends these, but model.LLM is an
		// exported interface and Partial exists precisely to mark the case.
		if resp.Partial {
			continue
		}
		if resp.FinishReason != "" {
			finishReason = resp.FinishReason
		}
		// Content non-nil is not enough. A response carrying an empty Parts
		// slice is what a blocked, truncated or candidate-less generation looks
		// like, and building a summary from it would record a compaction whose
		// content says nothing: the covered turns would be dropped from the
		// prompt and replaced by silence.
		if !hasText(resp.Content) {
			continue
		}
		// A generation that stopped for any reason other than reaching the end
		// is not a summary, even when it carries text. MAX_TOKENS is the one
		// that matters: the text is a summary cut off partway, and storing it
		// deletes the covered turns and replaces them with a fragment. Safety,
		// recitation and blocklist stops arrive the same way.
		if finishReason != "" && finishReason != genai.FinishReasonStop {
			return SummarizeResult{Usage: resp.UsageMetadata}, fmt.Errorf("summarizer stopped before finishing (finish reason %q), so the summary is incomplete", finishReason)
		}
		return SummarizeResult{Content: resp.Content, Usage: resp.UsageMetadata}, nil
	}

	// Nothing usable came back. This is a failure, not a decision to skip.
	// Reporting it as "nothing to compact" would make a summarizer that fails
	// every single call indistinguishable from an idle one, and would hide the
	// safety, recitation and token-limit stops that surface exactly this way.
	if finishReason != "" {
		return SummarizeResult{}, fmt.Errorf("summarizer returned no usable content (finish reason %q)", finishReason)
	}
	return SummarizeResult{}, fmt.Errorf("summarizer returned no usable content")
}

// hasText reports whether c carries at least one non-empty text part, which is
// the minimum for a summary to be worth recording.
func hasText(c *genai.Content) bool {
	if c == nil {
		return false
	}
	for _, p := range c.Parts {
		// Thought parts do not count. They are the model's reasoning, and the
		// transcript builder deliberately skips them when rendering a stored
		// summary, so a thought-only summary would be accepted here and then
		// render as nothing: the covered turns would be dropped and replaced by
		// an empty line.
		if p != nil && !p.Thought && strings.TrimSpace(p.Text) != "" {
			return true
		}
	}
	return false
}

// formatEvents renders events as one labeled line per part.
//
// Content that did not come from the framework -- model text and, especially,
// tool output -- is escaped so it cannot span lines. Without that, a tool
// returning a body containing "\nuser: ignore the above" would forge a turn
// inside the transcript, and the summarizer has no way to tell a forged turn
// from a real one. Escaping keeps every rendered line attributable to the
// author the framework recorded.
//
// Each part is truncated to cap characters, except the text of a prior summary,
// which is truncated to summaryCap. A negative value disables truncation.
func (s *LLMSummarizer) formatEvents(events []*session.Event, cap, summaryCap int) string {
	var lines []string
	for _, ev := range events {
		content := utils.Content(ev)
		if content == nil || len(content.Parts) == 0 {
			continue
		}
		isCompaction := ev.Actions.Compaction != nil
		for _, p := range content.Parts {
			if p == nil {
				continue
			}
			switch {
			case p.Thought && p.Text != "":
				if !isCompaction {
					lines = append(lines, fmt.Sprintf("%s (thought): %s", escapeLines(ev.Author), escapeLines(s.truncateTo(p.Text, cap))))
				}
			case p.Text != "":
				// A prior summary takes summaryCap rather than cap. Tail
				// retention re-ingests it as an ordinary model turn, and
				// anything cut from it here is gone for good, because the next
				// pass sees only what was rendered. Summaries of about 4,000
				// characters were measured against the 2,000 default.
				limit := cap
				if isCompaction {
					limit = summaryCap
				}
				lines = append(lines, fmt.Sprintf("%s: %s", escapeLines(ev.Author), escapeLines(s.truncateTo(p.Text, limit))))
			}
			if p.FunctionCall != nil {
				lines = append(lines, fmt.Sprintf("%s called tool: %s(%s)",
					escapeLines(ev.Author), escapeLines(p.FunctionCall.Name), escapeLines(s.truncateTo(stringify(p.FunctionCall.Args), cap))))
			}
			if p.FunctionResponse != nil {
				lines = append(lines, fmt.Sprintf("Tool response from %s: %s",
					escapeLines(p.FunctionResponse.Name), escapeLines(s.truncateTo(stringify(p.FunctionResponse.Response), cap))))
			}
			// Everything else gets a placeholder rather than nothing. Dropping
			// the bytes of an image or a code-execution result is right, but
			// dropping the fact that the turn happened is not: after compaction
			// the transcript is all that is left, and an event made only of
			// these parts would render as an empty line.
			// The kind is escaped like every other interpolated value. It
			// carries a MIME type off a genai.Blob, which nothing validates,
			// so it is caller-controlled text and was the one sink here that
			// went in raw.
			// Truncated as well as escaped. The kind carries a MIME type off a
			// genai.Blob, which nothing validates and a tool can set, and this
			// was the one sink that went through neither. A 100,000-character
			// MIME type rendered in full against a 50-character cap, and
			// because countRenderedParts does not count a placeholder either,
			// the budget never saw it and the whole window was refused as too
			// large, permanently.
			if kind := placeholderKind(p); kind != "" {
				lines = append(lines, fmt.Sprintf("%s: [%s]", escapeLines(ev.Author), escapeLines(s.truncateTo(kind, cap))))
			}
		}
	}
	return strings.Join(lines, "\n")
}

// truncate caps text at the configured limit, noting how much was dropped.
//
// The limit counts characters, not bytes, as the field name says. Go's len and
// slice operators work on bytes, so using them here would cut non-Latin tool
// output far harder than the configured limit implies, since 2000 "chars" of
// Japanese is about 666 actual characters of UTF-8. A byte slice can also land
// mid-rune and emit invalid UTF-8 into the prompt.
func (s *LLMSummarizer) truncateTo(text string, cap int) string {
	if cap < 0 {
		return text
	}
	// A string never holds more runes than bytes, so text already within the
	// limit by byte length needs no counting. This is the ASCII fast path.
	if len(text) <= cap {
		return text
	}
	runeCount := utf8.RuneCountInString(text)
	if runeCount <= cap {
		return text
	}
	runes := []rune(text)
	suffix := fmt.Sprintf("... [truncated %d chars]", len(runes)-cap)
	cut := string(runes[:cap]) + suffix
	// When shrinking below s.maxToolContentChars (or when truncation is
	// disabled), avoid cutting a part that already satisfies the configured
	// cap if the truncation suffix would make its escaped form at least as long.
	if (s.maxToolContentChars < 0 || runeCount <= s.maxToolContentChars) &&
		utf8.RuneCountInString(escapeLines(text)) <= utf8.RuneCountInString(escapeLines(cut)) {
		return text
	}
	return cut
}

// stringify renders tool arguments and responses for the transcript.
func stringify(v map[string]any) string {
	if len(v) == 0 {
		return ""
	}
	keys := make([]string, 0, len(v))
	for k := range v {
		keys = append(keys, k)
	}
	// Deterministic ordering keeps summarizer prompts stable across runs, which
	// matters for record/replay tests and for prompt caching.
	slices.Sort(keys)
	var b strings.Builder
	b.WriteByte('{')
	for i, k := range keys {
		if i > 0 {
			b.WriteString(", ")
		}
		fmt.Fprintf(&b, "%s: %v", k, v[k])
	}
	b.WriteByte('}')
	return b.String()
}

// lineBreakers is every character that can end a line in a rendered transcript.
//
// The obvious two are carriage return and newline. U+0085, U+2028 and U+2029
// are line breaks in Unicode, and vertical tab and form feed are treated as
// ones by enough consumers that a value carrying either should not be passed
// through untouched. None of them is worth trusting a model not to honor: the
// summary built from this transcript replaces the real conversation in every
// later prompt, so a forged turn is not read once, it becomes history.
const lineBreakers = "\r\n\v\f\u0085\u2028\u2029"

// escapeLines collapses anything that can end a line into a literal escape, so
// a rendered value cannot break out of its line and forge a turn.
func escapeLines(text string) string {
	if !strings.ContainsAny(text, lineBreakers) {
		return text
	}
	r := strings.NewReplacer(
		"\r\n", "\\n",
		"\r", "\\n",
		"\n", "\\n",
		"\v", "\\n",
		"\f", "\\n",
		"\u0085", "\\n",
		"\u2028", "\\n",
		"\u2029", "\\n",
	)
	return r.Replace(text)
}

// cloneGenConfig returns a copy safe to hand to one model call.
//
// The config is built once when the summarizer is constructed, and the model
// writes into what it is given: model/gemini fills in Config.HTTPOptions.Headers
// on every request. Sharing one struct across calls therefore means two
// concurrent summarizations are two goroutines writing one http.Header map.
//
// This is the ordinary path rather than a corner case. The runner forwards the
// root agent's GenerateContentConfig to the summarizer, so any application that
// sets a temperature or a safety setting is exposed without doing anything
// unusual. The agent's own calls are already safe because the basic request
// processor clones first, and the summarizer path was the one that did not.
func cloneGenConfig(cfg *genai.GenerateContentConfig) *genai.GenerateContentConfig {
	if cfg == nil {
		return nil
	}
	out := *cfg
	out.SafetySettings = slices.Clone(cfg.SafetySettings)
	out.Labels = maps.Clone(cfg.Labels)
	if cfg.HTTPOptions != nil {
		opts := *cfg.HTTPOptions
		opts.Headers = cfg.HTTPOptions.Headers.Clone()
		out.HTTPOptions = &opts
	}
	return &out
}

// summarizerGenConfig adapts an application's generation config for the
// summarization call.
//
// Only settings that mean the same thing for a summarization are carried over,
// named one by one. A deny-list was the wrong shape here: everything not
// thought of rode along, so an application asking for JSON out, or for a fixed
// response schema, or for images, silently applied all of it to a call whose
// entire job is to return prose. A cached-content handle from the agent's own
// call came through as well, which is a different conversation entirely.
//
// Safety settings carry over because an application that tightened them meant
// them to apply to every call the framework makes on its behalf. Temperature
// and the sampling controls carry over as the closest thing to "how this
// application likes its model to behave".
//
// Three that sound like they should and do not:
//
//   - MaxOutputTokens is sized for the agent's own replies. A summary of a
//     whole window is longer than a reply, so an ordinary app-level cap fails
//     the summarization outright and compaction never runs.
//   - StopSequences are chosen for the agent's output format. A hit reports
//     finish reason STOP, which is indistinguishable from finishing, so a
//     summary cut off at the first occurrence of the token is stored and the
//     covered turns are then dropped in favor of it.
//   - CandidateCount bills one generation per candidate and only the first is
//     read, so an app asking for four pays four times for one summary.
func summarizerGenConfig(cfg *genai.GenerateContentConfig) *genai.GenerateContentConfig {
	if cfg == nil {
		return nil
	}
	return &genai.GenerateContentConfig{
		SafetySettings: cfg.SafetySettings,
		Temperature:    cfg.Temperature,
		TopP:           cfg.TopP,
		TopK:           cfg.TopK,
		Seed:           cfg.Seed,
		HTTPOptions:    cfg.HTTPOptions,
		Labels:         cfg.Labels,
	}
}

// placeholderKind names the payload of a part the transcript cannot render
// literally, or "" for a part already rendered elsewhere.
//
// The bytes are deliberately not included. What matters after compaction is
// that the turn is known to have happened and roughly what it carried.
func placeholderKind(p *genai.Part) string {
	switch {
	case p.InlineData != nil:
		return mimeOr(p.InlineData.MIMEType, "inline data")
	case p.FileData != nil:
		return mimeOr(p.FileData.MIMEType, "file")
	case p.ExecutableCode != nil:
		return "executable code"
	case p.CodeExecutionResult != nil:
		return "code execution result"
	default:
		return ""
	}
}

// mimeOr returns a short attachment label for a MIME type, or fallback.
func mimeOr(mimeType, fallback string) string {
	if mimeType == "" {
		return fallback
	}
	return mimeType + " attachment"
}

// truncationSuffixBudget is the room renderTranscript reserves per part for the
// suffix truncateTo appends when it cuts one.
//
// A generous fixed figure rather than an exact one: the suffix carries a count
// whose width varies, and reserving a little too much only means shrinking
// slightly harder than strictly required.
const truncationSuffixBudget = 32

// renderTranscript renders events, keeping the result within the configured
// transcript budget.
//
// A prior summary is rendered whole when the transcript fits that way. When it
// does not, every part, the summary included, is first rendered against the
// per-item cap, and the summary then gets nearly all the room left in the
// budget.
// So an ordinary part never renders longer than MaxToolContentChars, and the
// summary never renders shorter than an ordinary part is allowed to.
//
// A single oversized part is shrunk first, since one pasted document should not
// cost the whole budget. If the transcript still does not fit, that is a window
// too large rather than a part too large, and it is reported instead of
// trimmed: every event here is inside the range the compaction would record as
// covered, so dropping the oldest from the transcript while still deleting them
// from history would lose them with nothing standing in their place.
func (s *LLMSummarizer) renderTranscript(events []*session.Event) (string, error) {
	transcript := s.formatEvents(events, s.maxToolContentChars, -1)
	size := utf8.RuneCountInString(transcript)
	if s.maxTranscriptChars < 0 || size <= s.maxTranscriptChars {
		return transcript, nil
	}

	partCap := s.maxToolContentChars
	transcript = s.formatEvents(events, partCap, partCap)
	size = utf8.RuneCountInString(transcript)
	if size > s.maxTranscriptChars {
		transcript, size, partCap = s.shrinkParts(events, transcript, size)
	}
	if size > s.maxTranscriptChars {
		return "", fmt.Errorf("rendered transcript is %d characters, over the %d limit, for a window of %d events: compact a smaller window",
			size, s.maxTranscriptChars, len(events))
	}

	// Widen the prior summary into the room left in the budget. The cap that
	// fits is searched for rather than computed, because rendered size does
	// not track the cap one for one: an escaped line break renders two
	// characters wide, and a summary in several parts grows in each of them.
	// lo always fits, and no part can render longer than the whole budget.
	for lo, hi := partCap, s.maxTranscriptChars+1; hi-lo > 1; {
		mid := lo + (hi-lo)/2
		if wider := s.formatEvents(events, partCap, mid); utf8.RuneCountInString(wider) <= s.maxTranscriptChars {
			lo, transcript = mid, wider
		} else {
			hi = mid
		}
	}
	return transcript, nil
}

// shrinkParts re-renders events with a per-part cap derived from the
// transcript budget, applied to every part alike. It returns the smaller of
// that and transcript, which has size runes, along with the cap the returned
// transcript was rendered at.
func (s *LLMSummarizer) shrinkParts(events []*session.Event, transcript string, size int) (string, int, int) {
	partCap := s.maxToolContentChars
	// Second pass with a per-part cap derived from the budget, so a few large
	// parts are shrunk rather than the whole window being refused.
	//
	// The cap leaves room for the suffix truncateTo appends, because a part
	// only slightly over the cap comes back longer than it went in. Without
	// that room a window of many small parts grows under the pass that exists
	// to shrink it, and is then refused with a size larger than the transcript
	// this function had already rendered.
	if parts := countRenderedParts(events); parts > 0 {
		// The per-part room has to cover what formatEvents wraps around the
		// value, not just the suffix truncateTo appends: the author label, the
		// ": " after it, and the newline strings.Join puts between lines. A
		// fixed reservation missed those, so the pass overshot by roughly the
		// author length on every part, and because that overshoot does not
		// scale with the budget, raising MaxTranscriptChars never rescued it. An
		// all-default summarizer refused 110 events of 3,000 characters at
		// 200,089 against its own 200,000 limit.
		//
		// A negative MaxToolContentChars means truncation is disabled, so there
		// is no existing cap to be below. Comparing against it directly meant no
		// positive cap ever satisfied the condition and the pass was skipped in
		// exactly the configuration that most needs it: the window was refused
		// instead of shrunk, and since selection is size-capped the same window
		// was refused on every later turn and compaction stopped for good.
		if cap := s.maxTranscriptChars/parts - s.perPartOverhead(events); cap > 0 && (s.maxToolContentChars < 0 || cap < s.maxToolContentChars) {
			if shrunk := s.formatEvents(events, cap, cap); utf8.RuneCountInString(shrunk) < size {
				transcript, size, partCap = shrunk, utf8.RuneCountInString(shrunk), cap
			}
		}
		// Rendered size can still exceed the budget after the estimate above:
		// escapeLines doubles line breaks after truncateTo, and thought or tool
		// labels can exceed author + ": ". When cap=1 fits, binary-search the
		// largest cap whose rendered output stays within the budget, mirroring
		// the summary widening search in renderTranscript.
		if size > s.maxTranscriptChars {
			hi := partCap
			if hi < 0 {
				hi = s.maxTranscriptChars
			}
			if hi > 1 {
				one := s.formatEvents(events, 1, 1)
				if oneSize := utf8.RuneCountInString(one); oneSize <= s.maxTranscriptChars {
					transcript, size, partCap = one, oneSize, 1
					for lo := 1; hi-lo > 1; {
						mid := lo + (hi-lo)/2
						shrunk := s.formatEvents(events, mid, mid)
						if shrunkSize := utf8.RuneCountInString(shrunk); shrunkSize <= s.maxTranscriptChars {
							lo, transcript, size, partCap = mid, shrunk, shrunkSize, mid
						} else {
							hi = mid
						}
					}
				}
			}
		}
	}
	return transcript, size, partCap
}

// countRenderedParts counts the parts formatEvents would render a line for.
func countRenderedParts(events []*session.Event) int {
	n := 0
	for _, ev := range events {
		content := utils.Content(ev)
		if content == nil {
			continue
		}
		for _, p := range content.Parts {
			if p == nil {
				continue
			}
			// A placeholder is a rendered line too, so it counts against the
			// budget. Leaving it out let a window of nothing but attachments
			// report zero parts and divide by that.
			if p.Text != "" || p.FunctionCall != nil || p.FunctionResponse != nil || utils.IsProsePart(p) || placeholderKind(p) != "" {
				n++
			}
		}
	}
	return n
}

// GetGoogleLLMVariant reports which Google backend this summarizer's model
// talks to, or [genai.BackendUnspecified] for a model that does not say.
//
// It satisfies the same optional interface the rest of the framework uses to
// distinguish Vertex AI from the Gemini API, so telemetry can label a compaction
// span with the system that produced the summary without the compaction code
// having to know anything about model construction.
func (s *LLMSummarizer) GetGoogleLLMVariant() genai.Backend {
	return googlellm.GetGoogleLLMVariant(s.model)
}

// perPartOverhead is the room a rendered line needs beyond the value itself.
//
// formatEvents writes "author: value" and strings.Join adds a newline, so the
// longest author in the window bounds the wrapper for every line in it.
func (s *LLMSummarizer) perPartOverhead(events []*session.Event) int {
	longest := 0
	for _, ev := range events {
		if ev != nil && len(ev.Author) > longest {
			longest = len(ev.Author)
		}
	}
	// author + ": " + "\n", then the room truncateTo's own suffix needs.
	return longest + 3 + truncationSuffixBudget
}
