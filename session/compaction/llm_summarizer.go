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
	"strconv"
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

	// MaxToolContentChars caps source runes per transcript part, before
	// escaping and adding labels or a truncation marker. Those are counted
	// against MaxTranscriptChars.
	// Defaults to 2000; a negative value disables the per-part cap.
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

// A transcript value caches sparse prefix checkpoints only for values with
// line breaks. Cap probes never stringify values or allocate rune slices.
type transcriptValue struct {
	text           string
	runes, escaped int
	checkpoints    []transcriptCheckpoint
}

type transcriptCheckpoint struct {
	offset, escaped int
}

const transcriptStride = 128

// keep is the biggest capped prefix that can fit in the configured budget.
// Count the whole value for the marker, but do not keep its serialized tail.
func newTranscriptValue(text string, keep int) transcriptValue {
	v := transcriptValue{text: text}
	if !strings.ContainsAny(text, lineBreakers) {
		v.runes = utf8.RuneCountInString(text)
		v.escaped = v.runes
		if keep >= 0 && keep < v.runes {
			v.text = strings.Clone(text[:runePrefix(text, v.runes, keep)])
		}
		return v
	}
	end := len(text)
	for i, r := range text {
		if v.runes == keep {
			end = i
		}
		if (keep < 0 || v.runes <= keep) && v.runes%transcriptStride == 0 {
			v.checkpoints = append(v.checkpoints, transcriptCheckpoint{i, v.escaped})
		}
		v.runes++
		v.escaped += escapedRuneWidth(text, i, r)
	}
	if end < len(text) {
		v.text = strings.Clone(text[:end])
	}
	return v
}

func runePrefix(text string, total, cap int) int {
	if len(text) == total {
		return cap
	}
	for i := range text {
		if cap == 0 {
			return i
		}
		cap--
	}
	return len(text)
}

func escapedRuneWidth(text string, offset int, r rune) int {
	if r == '\n' && offset > 0 && text[offset-1] == '\r' {
		return 0 // CRLF renders as one escape, even across a checkpoint.
	}
	switch r {
	case '\r', '\n', '\v', '\f', '\u0085', '\u2028', '\u2029':
		return 2
	default:
		return 1
	}
}

// prefix returns the byte boundary and escaped rune count for cap source runes.
func (v transcriptValue) prefix(cap int) (int, int) {
	if cap < 0 || cap >= v.runes {
		return len(v.text), v.escaped
	}
	if len(v.checkpoints) == 0 {
		return runePrefix(v.text, v.runes, cap), cap
	}
	c := v.checkpoints[cap/transcriptStride]
	for n := cap % transcriptStride; n > 0; n-- {
		r, width := utf8.DecodeRuneInString(v.text[c.offset:])
		c.escaped += escapedRuneWidth(v.text, c.offset, r)
		c.offset += width
	}
	return c.offset, c.escaped
}

const (
	truncationPrefix = "... [truncated "
	truncationEnd    = " chars]"
)

func (v transcriptValue) size(cap int) int {
	if cap < 0 || cap >= v.runes {
		return v.escaped
	}
	n := cap
	if len(v.checkpoints) != 0 {
		_, n = v.prefix(cap)
	}
	digits := 1
	for dropped := v.runes - cap; dropped >= 10; dropped /= 10 {
		digits++
	}
	return n + len(truncationPrefix) + digits + len(truncationEnd)
}

func (v transcriptValue) truncate(cap int) string {
	if cap < 0 || cap >= v.runes {
		return v.text
	}
	end, _ := v.prefix(cap)
	prefix := v.text[:end]
	// The previous rune-based truncator replaced malformed UTF-8 in a cut prefix.
	if !utf8.ValidString(prefix) {
		prefix = string([]rune(prefix))
	}
	return prefix + truncationPrefix + strconv.Itoa(v.runes-cap) + truncationEnd
}

type transcriptLine struct {
	prefix, suffix string
	value          transcriptValue
	fixed          int
	summary        bool
}

// collectTranscript prepares each labeled line once. Values that did not come
// from the framework are escaped during rendering so they cannot forge turns.
func collectTranscript(events []*session.Event, cap, summaryCap int) ([]transcriptLine, int) {
	var lines []transcriptLine
	longestAuthor := 0
	add := func(prefix, value, suffix string, summary bool) {
		keep := cap
		if summary {
			keep = summaryCap
		}
		lines = append(lines, transcriptLine{
			prefix: prefix, suffix: suffix, value: newTranscriptValue(value, keep),
			fixed:   utf8.RuneCountInString(prefix) + utf8.RuneCountInString(suffix),
			summary: summary,
		})
	}
	for _, ev := range events {
		if ev == nil {
			continue
		}
		longestAuthor = max(longestAuthor, len(ev.Author))
		content := utils.Content(ev)
		if content == nil {
			continue
		}
		author := escapeLines(ev.Author)
		isSummary := ev.Actions.Compaction != nil
		for _, p := range content.Parts {
			if p == nil {
				continue
			}
			switch {
			case p.Thought && p.Text != "":
				if !isSummary {
					add(author+" (thought): ", p.Text, "", false)
				}
			case p.Text != "":
				add(author+": ", p.Text, "", isSummary)
			}
			if p.FunctionCall != nil {
				add(author+" called tool: "+escapeLines(p.FunctionCall.Name)+"(", stringify(p.FunctionCall.Args), ")", false)
			}
			if p.FunctionResponse != nil {
				add("Tool response from "+escapeLines(p.FunctionResponse.Name)+": ", stringify(p.FunctionResponse.Response), "", false)
			}
			// Preserve the fact that attachments and code results occurred without
			// copying their payloads. The caller-controlled MIME label is capped too.
			if kind := placeholderKind(p); kind != "" {
				add(author+": [", kind, "]", false)
			}
		}
	}
	return lines, longestAuthor
}

func transcriptSize(lines []transcriptLine, cap, summaryCap int) int {
	size := max(0, len(lines)-1)
	for _, line := range lines {
		limit := cap
		if line.summary {
			limit = summaryCap
		}
		size += line.fixed + line.value.size(limit)
	}
	return size
}

func renderTranscriptLines(lines []transcriptLine, cap, summaryCap int) string {
	var b strings.Builder
	for i, line := range lines {
		if i != 0 {
			b.WriteByte('\n')
		}
		limit := cap
		if line.summary {
			limit = summaryCap
		}
		b.WriteString(line.prefix)
		b.WriteString(escapeLines(line.value.truncate(limit)))
		b.WriteString(line.suffix)
	}
	return b.String()
}

func (s *LLMSummarizer) formatEvents(events []*session.Event, cap, summaryCap int) string {
	lines, _ := collectTranscript(events, cap, summaryCap)
	return renderTranscriptLines(lines, cap, summaryCap)
}

func (s *LLMSummarizer) truncateTo(text string, cap int) string {
	return newTranscriptValue(text, cap).truncate(cap)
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
		b.WriteString(k)
		b.WriteString(": ")
		if text, ok := v[k].(string); ok {
			b.WriteString(text)
		} else {
			fmt.Fprint(&b, v[k])
		}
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
// Ordinary parts never retain more source runes than MaxToolContentChars.
// Labels, escapes, and truncation markers still count toward the transcript.
//
// A single oversized part is shrunk first, since one pasted document should not
// cost the whole budget. If the transcript still does not fit, that is a window
// too large rather than a part too large, and it is reported instead of
// trimmed: every event here is inside the range the compaction would record as
// covered, so dropping the oldest from the transcript while still deleting them
// from history would lose them with nothing standing in their place.
func (s *LLMSummarizer) renderTranscript(events []*session.Event) (string, error) {
	budget := s.maxTranscriptChars
	partCap := s.maxToolContentChars
	if budget >= 0 && partCap > budget {
		partCap = budget
	}
	keep := partCap
	if keep < 0 {
		keep = budget
	}
	lines, longestAuthor := collectTranscript(events, keep, budget)
	size := transcriptSize(lines, partCap, -1)
	if budget < 0 || size <= budget {
		return renderTranscriptLines(lines, partCap, -1), nil
	}
	maxPartCap := partCap
	if maxPartCap < 0 {
		maxPartCap = budget
	}
	partCap = maxPartCap
	measure := func(n int) int {
		return min(transcriptSize(lines, n, n), transcriptSize(lines, n, -1))
	}
	if size = measure(partCap); size > budget && len(lines) > 0 {
		// Start with the existing heuristic, then measure exact lengths if escaping,
		// labels or markers still make the window too large.
		upper := min(maxPartCap, max(1, budget/len(lines)-longestAuthor-3-truncationSuffixBudget))
		if candidate := measure(upper); candidate <= budget {
			partCap, size = upper, candidate
		} else if cap, ok := largestFittingCap(lines, false, 1, min(maxPartCap, budget), budget, measure); ok {
			partCap, size = cap, measure(cap)
		}
	}
	if size > budget {
		return "", fmt.Errorf("rendered transcript is %d characters, over the %d limit, for a window of %d events: compact a smaller window",
			size, budget, len(events))
	}
	// Widen only prior-summary text. Ordinary parts stay at the chosen cap.
	summaryCap := -1
	if transcriptSize(lines, partCap, -1) > budget {
		measureSummary := func(n int) int { return transcriptSize(lines, partCap, n) }
		summaryCap = partCap
		if cap, ok := largestFittingCap(lines, true, partCap, budget, budget, measureSummary); ok {
			summaryCap = cap
		}
	}
	transcript := renderTranscriptLines(lines, partCap, summaryCap)
	if size := utf8.RuneCountInString(transcript); size > budget {
		return "", fmt.Errorf("rendered transcript is %d characters, over the %d limit, for a window of %d events: compact a smaller window",
			size, budget, len(events))
	}
	return transcript, nil
}

// largestFittingCap searches intervals where size is nondecreasing. A
// disappearing marker (or a digit drop while CRLF adds no escaped width)
// can make an otherwise oversized window fit again at a larger cap.
func largestFittingCap(lines []transcriptLine, summaryOnly bool, lower, upper, budget int, measure func(int) int) (int, bool) {
	if lower > upper {
		return 0, false
	}
	if measure(upper) <= budget {
		return upper, true
	}
	starts := map[int]struct{}{lower: {}}
	for _, line := range lines {
		if summaryOnly && !line.summary {
			continue
		}
		n := line.value.runes
		if n >= lower && n <= upper {
			starts[n] = struct{}{}
		}
		if strings.Contains(line.value.text, "\r\n") {
			for power := 10; power <= n; {
				if cap := n - power + 1; cap >= lower && cap <= upper {
					starts[cap] = struct{}{}
				}
				if power > n/10 {
					break
				}
				power *= 10
			}
		}
	}
	for _, start := range slices.Backward(slices.Sorted(maps.Keys(starts))) {
		if measure(start) <= budget {
			lo, hi := start, upper+1
			for hi-lo > 1 {
				mid := lo + (hi-lo)/2
				if measure(mid) <= budget {
					lo = mid
				} else {
					hi = mid
				}
			}
			return lo, true
		}
		upper = start - 1
	}
	return 0, false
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
