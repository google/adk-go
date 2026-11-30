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

package llminternal

import (
	"context"
	"iter"
	"maps"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"unicode/utf16"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/llminternal/converters"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
)

type bufferedStringArg struct {
	segments []pathSegment
	builder  strings.Builder
}

type activeFunctionCall struct {
	name             string
	id               string
	args             map[string]any
	argChunks        map[string]*bufferedStringArg
	argOrder         []string
	thoughtSignature []byte
	sequenceIndex    int
}

// streamingResponseAggregator aggregates partial streaming responses.
// It aggregates content from partial responses, and generates LLMResponses for
// individual (partial) model responses, as well as for aggregated content.
type streamingResponseAggregator struct {
	usageMetadata     *genai.GenerateContentResponseUsageMetadata
	groundingMetadata *genai.GroundingMetadata
	citationMetadata  *genai.CitationMetadata
	response          *model.LLMResponse
	finishReason      genai.FinishReason
	modelVersion      string
	errorCode         string
	errorMessage      string

	currentThoughtSignature []byte
	sequence                []*genai.Part
	currentTextBuffer       strings.Builder
	currentTextIsThought    bool
	// currentTextSignature is the first thought signature streamed on a chunk
	// of currentTextBuffer, for the part the buffer is flushed into. Unlike
	// adk-python, the same signature is also still carried forward to the next
	// function call that has none (currentThoughtSignature), which the turn
	// history needs on Vertex AI.
	currentTextSignature []byte
	activeCall           *activeFunctionCall
}

// NewStreamingResponseAggregator creates a new, unstarted streamingResponseAggregator.
// Callers must construct instances via NewStreamingResponseAggregator rather than
// using a zero struct outside package llminternal. One instance serves a single
// sequential stream and is not safe for concurrent use.
func NewStreamingResponseAggregator() *streamingResponseAggregator {
	return &streamingResponseAggregator{}
}

// ProcessResponse converts one raw genResp chunk into one Partial: true
// *model.LLMResponse, updating internal aggregation state. A nil genResp
// yields nothing and leaves the aggregator unchanged.
//
// genResp, its nested candidate/content/part/function-call structs, and its
// FunctionCall.Args maps are never mutated in place, and yielded partial
// responses never share FunctionCall Part pointers or Args maps with Close()'s
// accumulated sequence. Not safe for concurrent use.
func (s *streamingResponseAggregator) ProcessResponse(ctx context.Context, genResp *genai.GenerateContentResponse) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		if genResp == nil {
			return
		}
		resp := converters.Genai2LLMResponse(genResp)
		resp.Content = cloneFunctionCallParts(resp.Content)
		if len(genResp.Candidates) > 0 && genResp.Candidates[0] != nil {
			candidate := genResp.Candidates[0]
			resp.TurnComplete = candidate.FinishReason != ""
		}
		s.recordChunkMetadata(resp)
		s.aggregate(ctx, resp)
		yield(resp, nil)
	}
}

func cloneFunctionCallParts(content *genai.Content) *genai.Content {
	if content == nil {
		return nil
	}
	hasFunctionCall := false
	for _, p := range content.Parts {
		if p != nil && p.FunctionCall != nil {
			hasFunctionCall = true
			break
		}
	}
	if !hasFunctionCall {
		return content
	}
	out := clonePointer(content)
	parts := slices.Clone(content.Parts)
	for i, p := range parts {
		if p != nil && p.FunctionCall != nil {
			cp := clonePointer(p)
			fc := clonePointer(p.FunctionCall)
			fc.Args = maps.Clone(p.FunctionCall.Args)
			cp.FunctionCall = fc
			parts[i] = cp
		}
	}
	out.Parts = parts
	return out
}

func (s *streamingResponseAggregator) recordChunkMetadata(llmResponse *model.LLMResponse) {
	s.response = llmResponse
	if llmResponse.UsageMetadata != nil {
		s.usageMetadata = llmResponse.UsageMetadata
	}
	if llmResponse.GroundingMetadata != nil {
		s.groundingMetadata = llmResponse.GroundingMetadata
	}
	if llmResponse.CitationMetadata != nil {
		s.citationMetadata = llmResponse.CitationMetadata
	}
	if llmResponse.FinishReason != "" {
		s.finishReason = llmResponse.FinishReason
	}
	if llmResponse.ModelVersion != "" {
		s.modelVersion = llmResponse.ModelVersion
	}
	if llmResponse.ErrorCode != "" {
		s.errorCode = llmResponse.ErrorCode
		s.errorMessage = llmResponse.ErrorMessage
	}
}

func (s *streamingResponseAggregator) aggregate(ctx context.Context, llmResponse *model.LLMResponse) {
	llmResponse.Partial = true
	if llmResponse.Content == nil {
		return
	}

	for _, part := range llmResponse.Content.Parts {
		// Gemini 3 in streaming returns a last response with an empty part. We will filter it out.
		// A nil part would panic the reflect check below, so skip it the same way.
		if part == nil || reflect.ValueOf(*part).IsZero() {
			continue
		}
		if len(part.ThoughtSignature) > 0 {
			s.currentThoughtSignature = part.ThoughtSignature
		}
		if part.Text != "" {
			if s.currentTextBuffer.Len() > 0 && part.Thought != s.currentTextIsThought {
				s.flushTextBufferToSequence()
			}
			if s.currentTextBuffer.Len() == 0 {
				s.currentTextIsThought = part.Thought
			}
			s.currentTextBuffer.WriteString(part.Text)
			if len(part.ThoughtSignature) > 0 && s.currentTextSignature == nil {
				s.currentTextSignature = part.ThoughtSignature
			}
		} else if part.FunctionCall != nil {
			s.processFunctionCallPart(ctx, part)
		} else {
			// Other non-text parts (bytes, etc.)
			// Flush any buffered text first, then add the non-text part.
			s.flushTextBufferToSequence()
			s.sequence = append(s.sequence, part)
		}
	}
}

func (s *streamingResponseAggregator) processFunctionCallPart(ctx context.Context, part *genai.Part) {
	fc := part.FunctionCall
	if fc == nil {
		return
	}
	isStreaming := len(fc.PartialArgs) > 0 || fc.WillContinue != nil || (s.activeCall != nil && len(fc.Args) == 0)
	if isStreaming {
		if s.activeCall != nil && s.activeCall.name != "" &&
			((fc.Name != "" && !(fc.ID != "" && fc.ID == s.activeCall.id)) ||
				(fc.ID != "" && s.activeCall.id != "" && fc.ID != s.activeCall.id)) {
			s.flushTextBufferToSequence()
			s.flushFunctionCallToSequence()
		}
		if s.activeCall == nil {
			s.flushTextBufferToSequence()
			idx := len(s.sequence)
			s.sequence = append(s.sequence, nil)
			if fc.ID == "" {
				fc.ID = utils.GenerateFunctionCallID(ctx)
			}
			s.activeCall = &activeFunctionCall{
				id:            fc.ID,
				args:          make(map[string]any),
				argChunks:     make(map[string]*bufferedStringArg),
				sequenceIndex: idx,
			}
		}
		state := s.activeCall
		if fc.Name != "" {
			state.name = fc.Name
		}
		if fc.ID == "" && state.id != "" {
			fc.ID = state.id
		}
		if len(part.ThoughtSignature) > 0 && len(state.thoughtSignature) == 0 {
			state.thoughtSignature = part.ThoughtSignature
		}
		if fc.Name != "" || len(part.ThoughtSignature) > 0 {
			s.currentThoughtSignature = nil
		}
		s.processStreamingFunctionCall(fc)
		return
	}

	s.flushTextBufferToSequence()
	s.flushFunctionCallToSequence()
	if fc.Name != "" {
		if fc.ID == "" {
			fc.ID = utils.GenerateFunctionCallID(ctx)
		}
		if part.ThoughtSignature == nil && s.currentThoughtSignature != nil {
			part.ThoughtSignature = s.currentThoughtSignature
		}
		s.currentThoughtSignature = nil
		seqPart := clonePointer(part)
		seqFC := clonePointer(fc)
		seqFC.Args = maps.Clone(fc.Args)
		seqPart.FunctionCall = seqFC
		s.sequence = append(s.sequence, seqPart)
	}
}

func (s *streamingResponseAggregator) processStreamingFunctionCall(fc *genai.FunctionCall) {
	if s.activeCall == nil {
		return
	}
	for _, arg := range fc.PartialArgs {
		if arg == nil || arg.JsonPath == "" {
			continue
		}
		segments, ok := parseJSONPath(arg.JsonPath)
		if !ok {
			continue
		}
		if arg.StringValue != "" {
			s.bufferStringChunk(segments, arg.StringValue)
			continue
		}
		if val, ok := getNonStringValue(arg); ok {
			if s.setValueByPath(segments, val) {
				s.pruneBufferedStrings(segments)
			}
		}
	}
	if fc.WillContinue == nil || !*fc.WillContinue {
		s.flushTextBufferToSequence()
		s.flushFunctionCallToSequence()
	}
}

func (s *streamingResponseAggregator) bufferStringChunk(segments []pathSegment, chunk string) {
	state := s.activeCall
	if state == nil {
		return
	}
	key := canonicalPathKey(segments)
	entry, exists := state.argChunks[key]
	if !exists {
		existing, found := valueByPath(state.args, segments)
		if !s.setValueByPath(segments, "") {
			return
		}
		entry = &bufferedStringArg{segments: segments}
		if found {
			if existingStr, ok := existing.(string); ok {
				entry.builder.WriteString(existingStr)
			}
		}
		state.argChunks[key] = entry
		state.argOrder = append(state.argOrder, key)
	}
	entry.builder.WriteString(chunk)
}

func (s *streamingResponseAggregator) pruneBufferedStrings(prefix []pathSegment) {
	state := s.activeCall
	if state == nil || len(state.argChunks) == 0 {
		return
	}
	pruned := false
	for k, entry := range state.argChunks {
		if len(entry.segments) < len(prefix) {
			continue
		}
		if slices.Equal(entry.segments[:len(prefix)], prefix) {
			delete(state.argChunks, k)
			pruned = true
		}
	}
	if pruned {
		state.argOrder = slices.DeleteFunc(state.argOrder, func(k string) bool {
			_, ok := state.argChunks[k]
			return !ok
		})
	}
}

func getNonStringValue(partialArg *genai.PartialArg) (any, bool) {
	if partialArg.NumberValue != nil {
		return *partialArg.NumberValue, true
	}
	if partialArg.BoolValue != nil {
		return *partialArg.BoolValue, true
	}
	if partialArg.NULLValue != "" {
		return nil, true
	}
	return nil, false
}

// pathSegment is one step of a JSON Path: an object member name, or an array
// index when isIndex is set.
type pathSegment struct {
	name    string
	index   int
	isIndex bool
}

// maxPathIndex is the largest array index a path may address.
// parseBracketSegment checks it after every digit, and that check is what keeps
// the index from overflowing int: without it "$.a[9999999999999999999]" wraps
// to a negative index and setInto, which trusts the index it is given, panics.
// It also bounds the slice a single index can grow; no function call argument
// list comes close to it.
const maxPathIndex = 10_000

func canonicalPathKey(segments []pathSegment) string {
	var b strings.Builder
	for _, seg := range segments {
		if seg.isIndex {
			b.WriteByte('[')
			b.WriteString(strconv.Itoa(seg.index))
			b.WriteByte(']')
		} else {
			b.WriteByte('.')
			b.WriteString(strconv.Itoa(len(seg.name)))
			b.WriteByte(':')
			b.WriteString(seg.name)
		}
	}
	return b.String()
}

// parseJSONPath splits the RFC 9535 JSON Path that addresses a streamed
// argument (https://datatracker.ietf.org/doc/html/rfc9535) into its segments.
// Only normalized member and index selectors ("$.name", "$name", "name",
// "$['name']" with single-character and \uXXXX escapes, and "$[0]") are
// accepted; anything else, including wildcards and array slices, reports false
// so that the chunk is dropped rather than written to an invented key.
func parseJSONPath(jsonPath string) ([]pathSegment, bool) {
	rest := strings.TrimPrefix(jsonPath, "$")
	var segments []pathSegment
	for rest != "" {
		if rest[0] == '[' {
			segment, remainder, ok := parseBracketSegment(rest)
			if !ok {
				return nil, false
			}
			segments, rest = append(segments, segment), remainder
			continue
		}
		if rest[0] == '.' {
			rest = rest[1:]
		} else if len(segments) > 0 {
			return nil, false
		}
		name, remainder := splitMemberName(rest)
		if name == "" {
			return nil, false
		}
		segments, rest = append(segments, pathSegment{name: name}), remainder
	}
	if len(segments) == 0 {
		return nil, false
	}
	return segments, true
}

// splitMemberName takes the shorthand member name at the front of a path.
func splitMemberName(path string) (name, rest string) {
	if i := strings.IndexAny(path, ".["); i >= 0 {
		return path[:i], path[i:]
	}
	return path, ""
}

// parseBracketSegment takes the bracketed selector at the front of a path,
// which is either an array index or a quoted member name.
func parseBracketSegment(path string) (pathSegment, string, bool) {
	body := path[1:]
	if body != "" && (body[0] == '\'' || body[0] == '"') {
		name, rest, ok := parseQuotedName(body)
		if !ok || rest == "" || rest[0] != ']' {
			return pathSegment{}, "", false
		}
		return pathSegment{name: name}, rest[1:], true
	}
	end := strings.IndexByte(body, ']')
	if end <= 0 {
		return pathSegment{}, "", false
	}
	index := 0
	for i := range end {
		digit := body[i]
		if digit < '0' || digit > '9' {
			return pathSegment{}, "", false
		}
		index = index*10 + int(digit-'0')
		if index > maxPathIndex {
			return pathSegment{}, "", false
		}
	}
	return pathSegment{index: index, isIndex: true}, body[end+1:], true
}

// parseQuotedName reads a quoted member name, decoding single-character escapes
// and \uXXXX UTF-16 escapes (including surrogate pairs) defined by RFC 9535.
func parseQuotedName(path string) (name, rest string, ok bool) {
	quote := path[0]
	var parsed strings.Builder
	for i := 1; i < len(path); i++ {
		switch char := path[i]; char {
		case quote:
			return parsed.String(), path[i+1:], true
		case '\\':
			i++
			if i >= len(path) {
				return "", "", false
			}
			if path[i] == 'u' {
				if i+4 >= len(path) {
					return "", "", false
				}
				u1, valid := parseHex4(path[i+1 : i+5])
				if !valid {
					return "", "", false
				}
				i += 4
				if u1 >= 0xDC00 && u1 <= 0xDFFF {
					return "", "", false
				}
				if u1 >= 0xD800 && u1 <= 0xDBFF {
					if i+6 >= len(path) || path[i+1] != '\\' || path[i+2] != 'u' {
						return "", "", false
					}
					u2, validLow := parseHex4(path[i+3 : i+7])
					if !validLow || u2 < 0xDC00 || u2 > 0xDFFF {
						return "", "", false
					}
					i += 6
					parsed.WriteRune(utf16.DecodeRune(rune(u1), rune(u2)))
					continue
				}
				parsed.WriteRune(rune(u1))
				continue
			}
			escaped, valid := unescape(path[i])
			if !valid {
				return "", "", false
			}
			parsed.WriteByte(escaped)
		default:
			parsed.WriteByte(char)
		}
	}
	return "", "", false
}

func parseHex4(s string) (uint16, bool) {
	if len(s) != 4 {
		return 0, false
	}
	var val uint16
	for i := range 4 {
		c := s[i]
		var d uint16
		switch {
		case c >= '0' && c <= '9':
			d = uint16(c - '0')
		case c >= 'a' && c <= 'f':
			d = uint16(c-'a') + 10
		case c >= 'A' && c <= 'F':
			d = uint16(c-'A') + 10
		default:
			return 0, false
		}
		val = (val << 4) | d
	}
	return val, true
}

func unescape(char byte) (byte, bool) {
	switch char {
	case '\'', '"', '\\', '/':
		return char, true
	case 'b':
		return '\b', true
	case 'f':
		return '\f', true
	case 'n':
		return '\n', true
	case 'r':
		return '\r', true
	case 't':
		return '\t', true
	}
	return 0, false
}

// setValueByPath writes value at the location the segments address, creating
// maps and slices along the path when absent and returning false without
// mutation on any container type mismatch.
func (s *streamingResponseAggregator) setValueByPath(segments []pathSegment, value any) bool {
	if s.activeCall == nil || len(segments) == 0 || segments[0].isIndex {
		return false
	}
	if s.activeCall.args == nil {
		s.activeCall.args = make(map[string]any)
	}
	updated, ok := setInto(s.activeCall.args, segments, value)
	if !ok {
		return false
	}
	args, ok := updated.(map[string]any)
	if !ok {
		return false
	}
	s.activeCall.args = args
	return true
}

// setInto writes value at the location segments address within container,
// returning false without mutating existing values when a segment encounters a
// mismatched container or an explicit nil map value.
func setInto(container any, segments []pathSegment, value any) (any, bool) {
	segment := segments[0]
	if segment.isIndex {
		var elements []any
		if container != nil {
			var ok bool
			elements, ok = container.([]any)
			if !ok {
				return container, false
			}
		}
		if len(segments) == 1 {
			for len(elements) <= segment.index {
				elements = append(elements, nil)
			}
			elements[segment.index] = value
			return elements, true
		}
		var child any
		if segment.index < len(elements) {
			child = elements[segment.index]
		}
		if child == nil {
			if segments[1].isIndex {
				child = []any(nil)
			} else {
				child = make(map[string]any)
			}
		}
		updatedChild, ok := setInto(child, segments[1:], value)
		if !ok {
			return container, false
		}
		for len(elements) <= segment.index {
			elements = append(elements, nil)
		}
		elements[segment.index] = updatedChild
		return elements, true
	}

	var members map[string]any
	if container == nil {
		members = make(map[string]any)
	} else {
		var ok bool
		members, ok = container.(map[string]any)
		if !ok {
			return container, false
		}
	}
	if len(segments) == 1 {
		members[segment.name] = value
		return members, true
	}
	existing, exists := members[segment.name]
	if exists && existing == nil {
		return members, false
	}
	child := existing
	if !exists {
		if segments[1].isIndex {
			child = []any(nil)
		} else {
			child = make(map[string]any)
		}
	}
	updatedChild, ok := setInto(child, segments[1:], value)
	if !ok {
		return members, false
	}
	members[segment.name] = updatedChild
	return members, true
}

// valueByPath reads the value the segments address, reporting whether the
// whole path exists.
func valueByPath(args map[string]any, segments []pathSegment) (any, bool) {
	var current any = args
	for _, segment := range segments {
		if segment.isIndex {
			elements, ok := current.([]any)
			if !ok || segment.index >= len(elements) {
				return nil, false
			}
			current = elements[segment.index]
			continue
		}
		members, ok := current.(map[string]any)
		if !ok {
			return nil, false
		}
		if current, ok = members[segment.name]; !ok {
			return nil, false
		}
	}
	return current, true
}

func (s *streamingResponseAggregator) flushTextBufferToSequence() {
	if s.currentTextBuffer.Len() > 0 {
		s.sequence = append(s.sequence, &genai.Part{
			Text:             s.currentTextBuffer.String(),
			Thought:          s.currentTextIsThought,
			ThoughtSignature: s.currentTextSignature,
		})
		s.currentTextBuffer.Reset()
		s.currentTextIsThought = false
		s.currentTextSignature = nil
	}
}

func (s *streamingResponseAggregator) flushFunctionCallToSequence() {
	if s.activeCall == nil {
		return
	}
	state := s.activeCall
	s.activeCall = nil
	if state.name == "" {
		return
	}

	for _, key := range state.argOrder {
		entry, ok := state.argChunks[key]
		if !ok {
			continue
		}
		delete(state.argChunks, key)
		if updated, ok := setInto(state.args, entry.segments, entry.builder.String()); ok {
			if args, ok := updated.(map[string]any); ok {
				state.args = args
			}
		}
	}

	fc := &genai.FunctionCall{
		Name: state.name,
		Args: maps.Clone(state.args),
		ID:   state.id,
	}
	fcPart := &genai.Part{
		FunctionCall: fc,
	}
	if len(state.thoughtSignature) > 0 {
		fcPart.ThoughtSignature = state.thoughtSignature
	}

	if state.sequenceIndex >= 0 && state.sequenceIndex < len(s.sequence) && s.sequence[state.sequenceIndex] == nil {
		s.sequence[state.sequenceIndex] = fcPart
	} else {
		s.sequence = append(s.sequence, fcPart)
	}
}

func deduplicateFunctionCalls(parts []*genai.Part) []*genai.Part {
	var seen map[string]struct{}
	deduped := make([]*genai.Part, 0, len(parts))
	for _, part := range parts {
		if part == nil {
			continue
		}
		if fc := part.FunctionCall; fc != nil && fc.ID != "" && !strings.HasPrefix(fc.ID, "adk-") {
			if seen == nil {
				seen = make(map[string]struct{})
			}
			if _, ok := seen[fc.ID]; ok {
				continue
			}
			seen[fc.ID] = struct{}{}
		}
		deduped = append(deduped, part)
	}
	return deduped
}

// Close flushes any remaining buffered text or open streaming function call
// and returns the aggregated final *model.LLMResponse, or nil if ProcessResponse
// processed zero non-nil chunks.
//
// When non-nil, the returned response has Partial: false; Content is nil when
// zero parts remain (or &genai.Content{Role: genai.RoleModel, Parts: ...}
// otherwise); UsageMetadata, GroundingMetadata, CitationMetadata,
// FinishReason, and ModelVersion reflect the latest non-empty values seen across
// chunks; and (ErrorCode, ErrorMessage) reflects the latest chunk with
// ErrorCode != "" as an atomic pair, cleared when FinishReason is
// FinishReasonStop. Not safe for concurrent use.
func (s *streamingResponseAggregator) Close() *model.LLMResponse {
	if s.response == nil {
		return nil
	}

	errorCode := ""
	errorMessage := ""
	if s.finishReason != genai.FinishReasonStop {
		errorCode = s.errorCode
		errorMessage = s.errorMessage
	}

	s.flushTextBufferToSequence()
	s.flushFunctionCallToSequence()
	validParts := make([]*genai.Part, 0, len(s.sequence))
	for _, p := range s.sequence {
		if p != nil {
			validParts = append(validParts, p)
		}
	}
	dedupedParts := deduplicateFunctionCalls(validParts)

	var content *genai.Content
	if len(dedupedParts) > 0 {
		content = &genai.Content{
			Parts: dedupedParts,
			Role:  genai.RoleModel,
		}
	}

	return &model.LLMResponse{
		Content:           content,
		UsageMetadata:     s.usageMetadata,
		GroundingMetadata: s.groundingMetadata,
		CitationMetadata:  s.citationMetadata,
		ErrorCode:         errorCode,
		ErrorMessage:      errorMessage,
		FinishReason:      s.finishReason,
		Partial:           false,
		ModelVersion:      s.modelVersion,
	}
}
