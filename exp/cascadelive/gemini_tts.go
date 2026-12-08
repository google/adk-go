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

package cascadelive

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"log/slog"
	"net/http/httptrace"
	"regexp"
	"slices"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"google.golang.org/genai"
)

const (
	defaultTTSModel            = "gemini-3.8-flash-lite-tts"
	defaultTTSVoice            = "Kore"
	defaultTTSSampleRate       = 24000
	defaultTTSMinSegmentChars  = 50
	defaultTTSMaxSegmentChars  = 240
	defaultTTSPrefetchSegments = 1
	defaultTTSMaxWarmUpWait    = 2 * time.Second
	defaultTTSWarmUpTimeout    = 30 * time.Second
)

const ttsWhitespaceClass = `[\t\n\v\f\r\x{001c}-\x{001f}\x{0085}\p{Z}]`

var (
	defaultTTSRetryDelays = []time.Duration{
		100 * time.Millisecond,
		300 * time.Millisecond,
	}

	// A sentence ends at Latin or Devanagari terminal punctuation followed by
	// whitespace, at CJK full-width terminal punctuation, or at a line break.
	// Closing quotes and brackets stay with the sentence they close.
	ttsSentenceEndPattern = regexp.MustCompile(
		`[.!?\x{2026}\x{0964}]["'\x{201d}\x{2019})\]]*` + ttsWhitespaceClass + `+` +
			`|[\x{3002}\x{ff01}\x{ff1f}]["'\x{201d}\x{2019})\x{5d}\x{300d}\x{300f}\x{ff09}]*` + ttsWhitespaceClass + `*` +
			`|\n+`,
	)

	// Where an over-long segment without ASCII spaces may be cut.
	ttsCJKClauseEndPattern = regexp.MustCompile(`[\x{ff0c}\x{3001}\x{ff1b}\x{ff1a}]`)
)

// GeminiTTSConfig configures a [GeminiTTS] text-to-speech egress transform.
//
// Leave Model empty to use the default TTS model ("gemini-3.8-flash-lite-tts").
// Supply at most one of Client or ClientConfig, and at most one of VoiceName or
// SpeechConfig. Callers must not mutate pointed-to structs or slices
// concurrently with [NewGeminiTTS].
//
// EXPERIMENTAL: GeminiTTSConfig is experimental; its API and behavior may change or be removed in a later version.
type GeminiTTSConfig struct {
	// Model is the Gemini text-to-speech model name.
	// Defaults to "gemini-3.8-flash-lite-tts" when empty.
	Model string

	// Client is an optional pre-constructed genai.Client used for synthesis and
	// connection warm-up. Mutually exclusive with ClientConfig.
	Client *genai.Client

	// ClientConfig optionally configures a genai.Client created lazily on first
	// use. Cloned by NewGeminiTTS so subsequent caller mutations have no effect.
	// When HTTPOptions.APIVersion is empty, an API version suffix on a
	// *.googleapis.com/<version> BaseURL is extracted (normalizing BaseURL to
	// "/"); otherwise GOOGLE_GENAI_API_VERSION (ignoring empty, whitespace-only,
	// or case-insensitive "beta" values) is applied before the genai SDK's
	// backend default. Mutually exclusive with Client.
	ClientConfig *genai.ClientConfig

	// VoiceName selects a prebuilt voice (for example, "Kore" or "Puck").
	// Mutually exclusive with SpeechConfig. When both VoiceName and SpeechConfig
	// are unset, defaults to prebuilt voice "Kore".
	VoiceName string

	// SpeechConfig supplies a full genai.SpeechConfig (for example to set
	// LanguageCode or multi-speaker voice settings). Cloned by NewGeminiTTS.
	// Mutually exclusive with VoiceName.
	SpeechConfig *genai.SpeechConfig

	// MinSegmentChars is the minimum length in Unicode code points (runes) a
	// segment after the first must reach before ending at a sentence boundary.
	// When nil, defaults to 50. Explicit 0 ends every segment at its first
	// sentence boundary; negative values are rejected with [ErrInvalidConfig].
	MinSegmentChars *int

	// MaxSegmentChars is the maximum length in runes at which text without a
	// sentence boundary is cut anyway. When nil, defaults to 240. Values less
	// than 1 are rejected with [ErrInvalidConfig].
	MaxSegmentChars *int

	// PrefetchSegments is how many segments after the one currently being
	// delivered may be synthesized concurrently. When nil, defaults to 1.
	// Explicit 0 synthesizes strictly one segment at a time; negative values are
	// rejected with [ErrInvalidConfig].
	PrefetchSegments *int
}

// GeminiTTS is a [LiveEgress] implementation backed by Gemini streaming
// text-to-speech models.
//
// It splits streamed text deltas into rune-counted sentence segments, warms up
// the client connection once on first use, prefetches upcoming segments up to
// the configured bound while delivering audio strictly in reply order, relabels
// linear PCM chunks to "audio/pcm;rate=N", skips silent segments, retries
// transient errors before any audio is produced, and cancels in-flight requests
// immediately on context cancellation.
//
// A zero-value GeminiTTS is invalid; construct instances with [NewGeminiTTS].
// Safe for concurrent use across separate connections and turns.
//
// EXPERIMENTAL: GeminiTTS is experimental; its API and behavior may change or be removed in a later version.
type GeminiTTS struct {
	initialized      bool
	modelName        string
	client           *lazyGenAIClient
	genConfig        *genai.GenerateContentConfig
	minSegmentChars  int
	maxSegmentChars  int
	prefetchSegments int
	logger           *slog.Logger

	warmUpOnce    sync.Once
	warmUpDone    chan struct{}
	maxWarmUpWait time.Duration
	warmUpTimeout time.Duration
	retryDelays   []time.Duration
}

var _ LiveEgress = (*GeminiTTS)(nil)

// NewGeminiTTS validates cfg and returns a configured [GeminiTTS].
//
// At most one of cfg.Client or cfg.ClientConfig may be non-nil, and at most one
// of cfg.VoiceName or cfg.SpeechConfig may be set. When provided,
// cfg.PrefetchSegments and cfg.MinSegmentChars must be non-negative, and
// cfg.MaxSegmentChars must be at least 1. The returned instance holds defensive
// copies of all configuration structs and defers client initialization and
// warm-up until first use when cfg.Client is nil. Returns an error wrapping
// [ErrInvalidConfig] when validation fails.
//
// EXPERIMENTAL: NewGeminiTTS is experimental; its API and behavior may change or be removed in a later version.
func NewGeminiTTS(cfg GeminiTTSConfig) (*GeminiTTS, error) {
	if cfg.Client != nil && cfg.ClientConfig != nil {
		return nil, fmt.Errorf("%w: Client and ClientConfig are mutually exclusive", ErrInvalidConfig)
	}
	if cfg.VoiceName != "" && cfg.SpeechConfig != nil {
		return nil, fmt.Errorf("%w: VoiceName and SpeechConfig are mutually exclusive", ErrInvalidConfig)
	}

	prefetchSegments := defaultTTSPrefetchSegments
	if cfg.PrefetchSegments != nil {
		if *cfg.PrefetchSegments < 0 {
			return nil, fmt.Errorf("%w: prefetch_segments must not be negative", ErrInvalidConfig)
		}
		prefetchSegments = *cfg.PrefetchSegments
	}

	maxSegmentChars := defaultTTSMaxSegmentChars
	if cfg.MaxSegmentChars != nil {
		if *cfg.MaxSegmentChars < 1 {
			return nil, fmt.Errorf("%w: max_segment_chars must be positive", ErrInvalidConfig)
		}
		maxSegmentChars = *cfg.MaxSegmentChars
	}

	minSegmentChars := defaultTTSMinSegmentChars
	if cfg.MinSegmentChars != nil {
		if *cfg.MinSegmentChars < 0 {
			return nil, fmt.Errorf("%w: min_segment_chars must not be negative", ErrInvalidConfig)
		}
		minSegmentChars = *cfg.MinSegmentChars
	}

	modelName := cfg.Model
	if modelName == "" {
		modelName = defaultTTSModel
	}

	var speechCfg *genai.SpeechConfig
	if cfg.SpeechConfig != nil {
		speechCfg = cloneSpeechConfig(cfg.SpeechConfig)
	} else {
		voice := cfg.VoiceName
		if voice == "" {
			voice = defaultTTSVoice
		}
		speechCfg = &genai.SpeechConfig{
			VoiceConfig: &genai.VoiceConfig{
				PrebuiltVoiceConfig: &genai.PrebuiltVoiceConfig{
					VoiceName: voice,
				},
			},
		}
	}

	genConfig := &genai.GenerateContentConfig{
		ResponseModalities: []string{string(genai.ModalityAudio)},
		SpeechConfig:       speechCfg,
	}

	return &GeminiTTS{
		initialized:      true,
		modelName:        modelName,
		client:           newLazyGenAIClient(modelName, cfg.Client, cfg.ClientConfig),
		genConfig:        genConfig,
		minSegmentChars:  minSegmentChars,
		maxSegmentChars:  maxSegmentChars,
		prefetchSegments: prefetchSegments,
		logger:           slog.New(slog.DiscardHandler),
		warmUpDone:       make(chan struct{}),
		maxWarmUpWait:    defaultTTSMaxWarmUpWait,
		warmUpTimeout:    defaultTTSWarmUpTimeout,
		retryDelays:      slices.Clone(defaultTTSRetryDelays),
	}, nil
}

// Synthesize splits streamed text into segments, synthesizes each segment in
// reply order, and yields [AudioChunk] followed by [AgentSpokenOutput] for each
// segment that produced audio.
//
// Stops promptly when ctx is canceled or the caller breaks out of iteration,
// canceling all in-flight synthesis requests and omitting AgentSpokenOutput for
// any interrupted segment. Calling Synthesize on a nil or zero-value GeminiTTS
// yields an error wrapping [ErrInvalidConfig].
//
// EXPERIMENTAL: GeminiTTS.Synthesize is experimental; its API and behavior may change or be removed in a later version.
func (t *GeminiTTS) Synthesize(ctx context.Context, text iter.Seq2[string, error]) iter.Seq2[EgressEvent, error] {
	return func(yield func(EgressEvent, error) bool) {
		if t == nil || !t.initialized {
			yield(nil, fmt.Errorf("%w: GeminiTTS must be constructed with NewGeminiTTS", ErrInvalidConfig))
			return
		}
		if ctx == nil {
			ctx = context.Background()
		}
		if ctx.Err() != nil {
			return
		}

		client, err := t.client.get(ctx)
		if err != nil {
			if ctx.Err() != nil {
				return
			}
			yield(nil, err)
			return
		}

		t.startWarmUp(client)

		turnCtx, turnCancel := context.WithCancel(ctx)
		segments := newTTSSegmentQueue()
		slots := make(chan struct{}, t.prefetchSegments+1)

		var (
			startMu        sync.Mutex
			stopping       bool
			lastDispatched chan struct{}
			synthWG        sync.WaitGroup
			gotSegmentsEnd bool
		)

		startSegment := func(piece string) bool {
			select {
			case slots <- struct{}{}:
			case <-turnCtx.Done():
				return false
			}
			startMu.Lock()
			if stopping || turnCtx.Err() != nil {
				startMu.Unlock()
				<-slots
				return false
			}
			seg := newTTSSegment(piece)
			prevDispatched := lastDispatched
			curDispatched := make(chan struct{})
			lastDispatched = curDispatched
			synthWG.Add(1)
			startMu.Unlock()

			go func() {
				defer synthWG.Done()
				defer func() {
					if r := recover(); r != nil {
						seg.audio.pushError(fmt.Errorf("cascadelive: tts synthesis panic: %v", r))
					}
				}()
				t.synthesizeSegment(turnCtx, client, seg, prevDispatched, curDispatched)
			}()
			segments.pushSegment(seg)
			return true
		}

		splitterDone := make(chan struct{})
		go func() {
			defer close(splitterDone)
			defer func() {
				if r := recover(); r != nil {
					segments.pushError(fmt.Errorf("cascadelive: tts text stream panic: %v", r))
				}
			}()
			if text == nil {
				segments.pushEnd()
				return
			}
			var (
				buffer     string
				whitespace string
				minChars   int
			)
			for delta, iterErr := range text {
				if turnCtx.Err() != nil {
					return
				}
				if iterErr != nil {
					segments.pushError(iterErr)
					return
				}
				buffer += delta
				for {
					piece, rest, ok := splitTTSSegment(buffer, t.maxSegmentChars, minChars)
					if !ok {
						break
					}
					buffer = rest
					if strings.TrimSpace(piece) == "" {
						whitespace += piece
						continue
					}
					minChars = t.minSegmentChars
					if !startSegment(whitespace + piece) {
						return
					}
					whitespace = ""
				}
			}
			if turnCtx.Err() != nil {
				return
			}
			if strings.TrimSpace(buffer) != "" {
				if !startSegment(whitespace + buffer) {
					return
				}
			}
			segments.pushEnd()
		}()

		defer func() {
			startMu.Lock()
			stopping = true
			turnCancel()
			startMu.Unlock()
			synthWG.Wait()
			// Await the splitter goroutine only when the caller's context is
			// canceled or the text stream already finished; avoid blocking on
			// an upstream iterator that has not yet yielded when ctx is active.
			if gotSegmentsEnd || ctx.Err() != nil {
				<-splitterDone
			} else {
				select {
				case <-splitterDone:
				default:
				}
			}
		}()

		for {
			seg, ok, segErr := segments.pop(turnCtx)
			if turnCtx.Err() != nil {
				return
			}
			if segErr != nil {
				gotSegmentsEnd = true
				yield(nil, segErr)
				return
			}
			if !ok {
				gotSegmentsEnd = true
				return
			}

			producedAudio := false
			for {
				blob, more, audioErr := seg.audio.pop(turnCtx)
				if turnCtx.Err() != nil {
					return
				}
				if audioErr != nil {
					yield(nil, audioErr)
					return
				}
				if !more {
					break
				}
				producedAudio = true
				if !yield(AudioChunk{Blob: blob}, nil) {
					return
				}
			}
			<-slots

			if !producedAudio {
				t.logger.WarnContext(
					turnCtx,
					"Gemini TTS returned no audio for a segment; it is not recorded as spoken.",
				)
				continue
			}
			if turnCtx.Err() != nil {
				return
			}
			if !yield(AgentSpokenOutput{Text: seg.text}, nil) {
				return
			}
		}
	}
}

func (t *GeminiTTS) startWarmUp(client *genai.Client) {
	t.warmUpOnce.Do(func() {
		go func() {
			defer close(t.warmUpDone)
			defer func() {
				if r := recover(); r != nil {
					t.logger.Debug("Gemini TTS warm-up panicked.", slog.Any("panic", r))
				}
			}()
			warmCtx, cancel := context.WithTimeout(context.Background(), t.warmUpTimeout)
			defer cancel()
			if _, err := client.Models.Get(warmCtx, t.modelName, nil); err != nil {
				t.logger.DebugContext(warmCtx, "Gemini TTS warm-up request failed.", slog.String("error", err.Error()))
			}
		}()
	})
}

func (t *GeminiTTS) waitWarmUp(ctx context.Context) bool {
	select {
	case <-t.warmUpDone:
		return true
	case <-ctx.Done():
		return false
	default:
	}
	timer := time.NewTimer(t.maxWarmUpWait)
	defer timer.Stop()
	select {
	case <-t.warmUpDone:
		return true
	case <-ctx.Done():
		return false
	case <-timer.C:
		return true
	}
}

func (t *GeminiTTS) synthesizeSegment(
	turnCtx context.Context,
	client *genai.Client,
	seg *ttsSegment,
	prevDispatched <-chan struct{},
	curDispatched chan struct{},
) {
	var dispatchOnce sync.Once
	signalDispatched := func() {
		dispatchOnce.Do(func() {
			close(curDispatched)
		})
	}
	defer signalDispatched()

	if !t.waitWarmUp(turnCtx) {
		return
	}
	if prevDispatched != nil {
		select {
		case <-prevDispatched:
		case <-turnCtx.Done():
			return
		}
	}

	retries := 0
	for {
		attemptCtx := turnCtx
		var onFirstChunk func()
		if retries == 0 {
			attemptCtx = httptrace.WithClientTrace(turnCtx, &httptrace.ClientTrace{
				GotFirstResponseByte: signalDispatched,
			})
			onFirstChunk = signalDispatched
		}
		err := t.streamAudio(attemptCtx, client, seg, onFirstChunk)
		if retries == 0 {
			signalDispatched()
		}
		if err == nil {
			seg.audio.pushEnd()
			return
		}
		if turnCtx.Err() != nil {
			return
		}
		if seg.hasAudio || retries >= len(t.retryDelays) || !isTransientTTSError(err) {
			seg.audio.pushError(err)
			return
		}
		t.logger.WarnContext(turnCtx, "Gemini TTS request failed; retrying.", slog.String("error", err.Error()))
		timer := time.NewTimer(t.retryDelays[retries])
		select {
		case <-timer.C:
		case <-turnCtx.Done():
			timer.Stop()
			return
		}
		retries++
	}
}

func (t *GeminiTTS) streamAudio(
	ctx context.Context,
	client *genai.Client,
	seg *ttsSegment,
	onFirstChunk func(),
) error {
	contents := genai.Text(strings.TrimSpace(seg.text))
	for resp, err := range client.Models.GenerateContentStream(ctx, t.modelName, contents, t.genConfig) {
		if onFirstChunk != nil {
			onFirstChunk()
			onFirstChunk = nil
		}
		if err != nil {
			return err
		}
		if resp == nil || len(resp.Candidates) == 0 || resp.Candidates[0] == nil || resp.Candidates[0].Content == nil {
			continue
		}
		for _, part := range resp.Candidates[0].Content.Parts {
			if part != nil && part.InlineData != nil && len(part.InlineData.Data) > 0 {
				seg.hasAudio = true
				seg.audio.pushBlob(asPCM(part.InlineData))
			}
		}
	}
	return nil
}

// splitTTSSegment splits the leading segment off buffer using Unicode rune
// counts. The returned segment retains any trailing whitespace that terminated
// it so concatenating all segments reproduces the original text.
func splitTTSSegment(buffer string, maxChars, minChars int) (string, string, bool) {
	for _, loc := range ttsSentenceEndPattern.FindAllStringIndex(buffer, -1) {
		endByte := loc[1]
		if utf8.RuneCountInString(buffer[:endByte]) >= minChars {
			return buffer[:endByte], buffer[endByte:], true
		}
	}

	if utf8.RuneCountInString(buffer) < maxChars {
		return "", buffer, false
	}

	headEnd := byteOffsetOfRune(buffer, maxChars)
	head := buffer[:headEnd]
	if cut := strings.LastIndexByte(head, ' '); cut > 0 {
		return buffer[:cut+1], buffer[cut+1:], true
	}
	if matches := ttsCJKClauseEndPattern.FindAllStringIndex(head, -1); len(matches) > 0 {
		cut := matches[len(matches)-1][1]
		return buffer[:cut], buffer[cut:], true
	}
	return head, buffer[headEnd:], true
}

func byteOffsetOfRune(s string, n int) int {
	if n <= 0 {
		return 0
	}
	count := 0
	for i := range s {
		if count == n {
			return i
		}
		count++
	}
	return len(s)
}

// asPCM relabels raw linear PCM audio ("audio/l16" or "audio/pcm") to
// "audio/pcm;rate=N" (defaulting to 24000 Hz when rate is absent or
// non-positive). Non-PCM blobs are returned unchanged.
func asPCM(blob *genai.Blob) *genai.Blob {
	if blob == nil {
		return nil
	}
	parts := strings.Split(strings.ToLower(blob.MIMEType), ";")
	mediaType := strings.TrimSpace(parts[0])
	if mediaType != "audio/l16" && mediaType != "audio/pcm" {
		return blob
	}
	rate := defaultTTSSampleRate
	for _, param := range parts[1:] {
		name, value, ok := strings.Cut(param, "=")
		if !ok {
			continue
		}
		if strings.TrimSpace(name) == "rate" {
			if parsed, valid := parsePositiveDigits(strings.TrimSpace(value)); valid {
				rate = parsed
			}
		}
	}
	return &genai.Blob{
		Data:     blob.Data,
		MIMEType: fmt.Sprintf("audio/pcm;rate=%d", rate),
	}
}

func isTransientTTSError(err error) bool {
	if err == nil || errors.Is(err, context.Canceled) {
		return false
	}
	if apiErr, ok := errors.AsType[genai.APIError](err); ok {
		return isTransientHTTPStatus(apiErr.Code)
	}
	if apiErrPtr, ok := errors.AsType[*genai.APIError](err); ok && apiErrPtr != nil {
		return isTransientHTTPStatus(apiErrPtr.Code)
	}
	return isTransientNetworkError(err)
}

type ttsSegment struct {
	text     string
	audio    *ttsAudioQueue
	hasAudio bool
}

func newTTSSegment(text string) *ttsSegment {
	return &ttsSegment{
		text:  text,
		audio: newTTSAudioQueue(),
	}
}

type ttsAudioQueue struct {
	mu     sync.Mutex
	items  []*genai.Blob
	done   bool
	err    error
	notify chan struct{}
}

func newTTSAudioQueue() *ttsAudioQueue {
	return &ttsAudioQueue{notify: make(chan struct{}, 1)}
}

func (q *ttsAudioQueue) pushBlob(blob *genai.Blob) {
	q.mu.Lock()
	q.items = append(q.items, blob)
	q.mu.Unlock()
	q.signal()
}

func (q *ttsAudioQueue) pushEnd() {
	q.mu.Lock()
	q.done = true
	q.mu.Unlock()
	q.signal()
}

func (q *ttsAudioQueue) pushError(err error) {
	q.mu.Lock()
	q.done = true
	q.err = err
	q.mu.Unlock()
	q.signal()
}

func (q *ttsAudioQueue) signal() {
	select {
	case q.notify <- struct{}{}:
	default:
	}
}

func (q *ttsAudioQueue) pop(ctx context.Context) (*genai.Blob, bool, error) {
	for {
		q.mu.Lock()
		if len(q.items) > 0 {
			blob := q.items[0]
			q.items[0] = nil
			q.items = q.items[1:]
			q.mu.Unlock()
			return blob, true, nil
		}
		if q.done {
			err := q.err
			q.mu.Unlock()
			return nil, false, err
		}
		q.mu.Unlock()

		select {
		case <-q.notify:
		case <-ctx.Done():
			return nil, false, ctx.Err()
		}
	}
}

type ttsSegmentQueue struct {
	mu     sync.Mutex
	items  []*ttsSegment
	done   bool
	err    error
	notify chan struct{}
}

func newTTSSegmentQueue() *ttsSegmentQueue {
	return &ttsSegmentQueue{notify: make(chan struct{}, 1)}
}

func (q *ttsSegmentQueue) pushSegment(seg *ttsSegment) {
	q.mu.Lock()
	q.items = append(q.items, seg)
	q.mu.Unlock()
	q.signal()
}

func (q *ttsSegmentQueue) pushEnd() {
	q.mu.Lock()
	q.done = true
	q.mu.Unlock()
	q.signal()
}

func (q *ttsSegmentQueue) pushError(err error) {
	q.mu.Lock()
	q.done = true
	q.err = err
	q.mu.Unlock()
	q.signal()
}

func (q *ttsSegmentQueue) signal() {
	select {
	case q.notify <- struct{}{}:
	default:
	}
}

func (q *ttsSegmentQueue) pop(ctx context.Context) (*ttsSegment, bool, error) {
	for {
		q.mu.Lock()
		if len(q.items) > 0 {
			seg := q.items[0]
			q.items[0] = nil
			q.items = q.items[1:]
			q.mu.Unlock()
			return seg, true, nil
		}
		if q.done {
			err := q.err
			q.mu.Unlock()
			return nil, false, err
		}
		q.mu.Unlock()

		select {
		case <-q.notify:
		case <-ctx.Done():
			return nil, false, ctx.Err()
		}
	}
}

func cloneSpeechConfig(src *genai.SpeechConfig) *genai.SpeechConfig {
	if src == nil {
		return nil
	}
	cp := *src
	if src.VoiceConfig != nil {
		cp.VoiceConfig = cloneVoiceConfig(src.VoiceConfig)
	}
	if src.MultiSpeakerVoiceConfig != nil {
		ms := &genai.MultiSpeakerVoiceConfig{}
		if src.MultiSpeakerVoiceConfig.SpeakerVoiceConfigs != nil {
			ms.SpeakerVoiceConfigs = make([]*genai.SpeakerVoiceConfig, len(src.MultiSpeakerVoiceConfig.SpeakerVoiceConfigs))
			for i, svc := range src.MultiSpeakerVoiceConfig.SpeakerVoiceConfigs {
				if svc == nil {
					continue
				}
				sc := *svc
				sc.VoiceConfig = cloneVoiceConfig(svc.VoiceConfig)
				ms.SpeakerVoiceConfigs[i] = &sc
			}
		}
		cp.MultiSpeakerVoiceConfig = ms
	}
	return &cp
}

func cloneVoiceConfig(src *genai.VoiceConfig) *genai.VoiceConfig {
	if src == nil {
		return nil
	}
	cp := *src
	if src.PrebuiltVoiceConfig != nil {
		p := *src.PrebuiltVoiceConfig
		cp.PrebuiltVoiceConfig = &p
	}
	if src.ReplicatedVoiceConfig != nil {
		r := *src.ReplicatedVoiceConfig
		r.VoiceSampleAudio = slices.Clone(src.ReplicatedVoiceConfig.VoiceSampleAudio)
		r.ConsentAudio = slices.Clone(src.ReplicatedVoiceConfig.ConsentAudio)
		if src.ReplicatedVoiceConfig.VoiceConsentSignature != nil {
			sig := *src.ReplicatedVoiceConfig.VoiceConsentSignature
			r.VoiceConsentSignature = &sig
		}
		cp.ReplicatedVoiceConfig = &r
	}
	return &cp
}
