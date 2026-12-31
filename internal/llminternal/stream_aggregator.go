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
	"reflect"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/llminternal/converters"
	"google.golang.org/adk/v2/model"
)

// streamingResponseAggregator aggregates partial streaming responses.
// It aggregates content from partial responses, and generates LlmResponses for
// individual (partial) model responses, as well as for aggregated content.
type streamingResponseAggregator struct {
	usageMetadata     *genai.GenerateContentResponseUsageMetadata
	groundingMetadata *genai.GroundingMetadata
	citationMetadata  *genai.CitationMetadata
	response          *model.LLMResponse

	// currentThoughtSignature is the thought signature carried from a content
	// part to the next function call. A call consumes it when it has none of
	// its own, and consumes it either way so that it does not reach a later
	// call.
	currentThoughtSignature []byte

	sequence             []*genai.Part
	currentTextBuffer    strings.Builder
	currentTextIsThought bool
	// currentTextSignature is the first thought signature streamed on a chunk
	// of currentTextBuffer, for the part the buffer is flushed into. Unlike
	// adk-python, the same signature is also still carried forward to the next
	// function call that has none (currentThoughtSignature), which the turn
	// history needs on Vertex AI.
	currentTextSignature []byte
	finishReason         genai.FinishReason

	currentFunctionName             string
	currentFunctionID               string
	currentFunctionArgs             map[string]any
	currentFunctionThoughtSignature []byte
}

// NewStreamingResponseAggregator creates a new, initialized streamingResponseAggregator.
func NewStreamingResponseAggregator() *streamingResponseAggregator {
	return &streamingResponseAggregator{}
}

// ProcessResponse transforms the GenerateContentResponse into an model.Response and yields that result,
// also yielding an aggregated response if the GenerateContentResponse has zero parts or is audio data
func (s *streamingResponseAggregator) ProcessResponse(ctx context.Context, genResp *genai.GenerateContentResponse) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		resp := converters.Genai2LLMResponse(genResp)
		if len(genResp.Candidates) > 0 && genResp.Candidates[0] != nil {
			candidate := genResp.Candidates[0]
			resp.TurnComplete = candidate.FinishReason != ""
		}
		// Aggregate the response and check if an intermediate event to yield was created
		if aggrResp := s.aggregateResponse(resp); aggrResp != nil {
			if !yield(aggrResp, nil) {
				return // Consumer stopped
			}
		}
		// Yield the processed response
		if !yield(resp, nil) {
			return // Consumer stopped
		}
	}
}

func (s *streamingResponseAggregator) aggregateResponse(llmResponse *model.LLMResponse) *model.LLMResponse {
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
	llmResponse.Partial = true

	if llmResponse.Content == nil {
		return nil
	}

	for _, part := range llmResponse.Content.Parts {
		// gemini 3 in streaming returns a last response with an empty part. We will filter it out.
		// A nil part would panic the reflect check below, so skip it the same way.
		if part == nil || reflect.ValueOf(*part).IsZero() {
			continue
		}
		// A function call part carries its own signature. It must not seed the
		// marker carried to the next call, or that call would inherit a copy.
		if len(part.ThoughtSignature) > 0 && part.FunctionCall == nil {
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
			// Process function call (handles both streaming Args and non-streaming Args
			s.processFunctionCallPart(part)
		} else {
			// Other non-text parts (bytes, etc.)
			// Flush any buffered text first, then add the non-text part
			s.flushTextBufferToSequence()
			s.sequence = append(s.sequence, part)
		}
	}
	return nil
}

func (s *streamingResponseAggregator) processFunctionCallPart(part *genai.Part) {
	if part.FunctionCall == nil {
		return
	}
	fc := part.FunctionCall
	// A chunk is part of a streamed call when it carries partial arguments or
	// WillContinue set to true, or when a call is open and the chunk has no
	// arguments of its own (nil or empty). The chunk closing a call sets
	// WillContinue to false, or omits it, and must close the call right away:
	// left open, the next streamed call would take it over. A complete call
	// sent with WillContinue false and no call open is not streamed, so it
	// keeps its Args.
	streamOpen := s.currentFunctionName != ""
	if fc.PartialArgs != nil || (fc.WillContinue != nil && *fc.WillContinue) || (streamOpen && len(fc.Args) == 0) {
		// A new named call while another is open closes the open one first,
		// whether it names another tool or the same tool with another ID. Only
		// a named chunk starts a call, so a nameless chunk always continues the
		// open call, whatever ID it carries.
		if streamOpen && fc.Name != "" && (fc.Name != s.currentFunctionName ||
			(fc.ID != "" && s.currentFunctionID != "" && fc.ID != s.currentFunctionID)) {
			s.flushTextBufferToSequence()
			s.flushFunctionCallToSequence()
		}
		if len(part.ThoughtSignature) > 0 && s.currentFunctionThoughtSignature == nil {
			s.currentFunctionThoughtSignature = part.ThoughtSignature
		}
		s.processStreamingFunctionCallPart(part)
	} else {
		if part.FunctionCall.Name != "" {
			s.flushTextBufferToSequence()
			s.flushFunctionCallToSequence()
			if part.ThoughtSignature == nil && s.currentThoughtSignature != nil {
				part.ThoughtSignature = s.currentThoughtSignature
			}
			s.currentThoughtSignature = nil
			s.sequence = append(s.sequence, part)
		} else if part.FunctionCall.ID == "" {
			// A nameless chunk continues the call being streamed, for example by
			// only setting WillContinue to false, so it carries that call's id.
			part.FunctionCall.ID = s.currentFunctionID
		}
	}
}

// Process a streaming function call with partialArgs.
func (s *streamingResponseAggregator) processStreamingFunctionCallPart(part *genai.Part) {
	if part.FunctionCall.Name != "" {
		s.currentFunctionName = part.FunctionCall.Name
	}
	if part.FunctionCall.ID != "" {
		s.currentFunctionID = part.FunctionCall.ID
	} else {
		part.FunctionCall.ID = s.currentFunctionID
	}
	for _, arg := range part.FunctionCall.PartialArgs {
		if arg == nil {
			continue
		}
		if path, container := closedContainer(arg); container != nil {
			s.setEmptyContainer(path, container)
			continue
		}
		segments, ok := parseJSONPath(arg.JsonPath)
		if !ok {
			continue
		}
		value, ok := s.getValueFromPartialArg(arg, segments)
		if !ok {
			continue
		}
		s.setValueByPath(segments, value)
	}
	if part.FunctionCall.WillContinue != nil && *part.FunctionCall.WillContinue {
		return
	}
	s.flushTextBufferToSequence()
	s.flushFunctionCallToSequence()
}

// closedContainer reports the path and empty value of the array or object that
// arg closes. Gemini ends a container with a valueless argument whose path has
// a "[]" or "{}" suffix. The container is nil for any other argument.
func closedContainer(arg *genai.PartialArg) (path string, container any) {
	if arg.StringValue != "" || arg.NumberValue != nil || arg.BoolValue != nil || arg.NULLValue != "" {
		return "", nil
	}
	if path, ok := strings.CutSuffix(arg.JsonPath, "[]"); ok {
		return path, []any{}
	}
	if path, ok := strings.CutSuffix(arg.JsonPath, "{}"); ok {
		return path, map[string]any{}
	}
	return "", nil
}

// setEmptyContainer writes container at path unless the call already has a
// value there, which means elements were streamed before the closing argument.
func (s *streamingResponseAggregator) setEmptyContainer(path string, container any) {
	segments, ok := parseJSONPath(path)
	if !ok {
		return
	}
	existing, found := valueByPath(s.currentFunctionArgs, segments)
	// A nil array element is the gap setInto leaves before a later index.
	isGap := existing == nil && segments[len(segments)-1].isIndex
	if !found || isGap {
		s.setValueByPath(segments, container)
	}
}

func (s *streamingResponseAggregator) getValueFromPartialArg(partialArg *genai.PartialArg, segments []pathSegment) (any, bool) {
	var value any
	var hasValue bool

	if partialArg.StringValue != "" {
		stringChunk := partialArg.StringValue
		hasValue = true

		// A string is streamed in chunks that all carry the same path, so
		// append this one to whatever of it has already been assembled.
		existingValue, _ := valueByPath(s.currentFunctionArgs, segments)

		// Append to the existing builder, or start a new one. Concatenating a
		// string per chunk recopies the whole argument each time and makes a
		// long streamed argument quadratic in the number of chunks.
		b, ok := existingValue.(*strings.Builder)
		if !ok {
			b = &strings.Builder{}
			if str, ok := existingValue.(string); ok {
				b.WriteString(str)
			}
		}
		b.WriteString(stringChunk)
		value = b
	} else if partialArg.NumberValue != nil {
		value = *partialArg.NumberValue
		hasValue = true
	} else if partialArg.BoolValue != nil {
		value = *partialArg.BoolValue
		hasValue = true
	} else if partialArg.NULLValue != "" {
		value = nil
		hasValue = true
	}

	return value, hasValue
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
const maxPathIndex = 1 << 16

// parseJSONPath splits the RFC 9535 JSON Path that addresses a streamed
// argument (https://datatracker.ietf.org/doc/html/rfc9535) into its segments.
// Only the selectors a normalized path is built from are accepted — "$.name",
// "$['name']" and "$[0]" — because that is all the model produces; anything
// else, including wildcards, slices and \u escapes in a quoted name, reports
// false so that the chunk is dropped rather than written to an invented key.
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

// parseQuotedName reads a quoted member name, undoing the single-character
// escapes RFC 9535 defines for one.
func parseQuotedName(path string) (name, rest string, ok bool) {
	quote := path[0]
	var parsed strings.Builder
	for i := 1; i < len(path); i++ {
		switch char := path[i]; char {
		case quote:
			return parsed.String(), path[i+1:], true
		case '\\':
			i++
			if i == len(path) {
				return "", "", false
			}
			escaped, ok := unescape(path[i])
			if !ok {
				return "", "", false
			}
			parsed.WriteByte(escaped)
		default:
			parsed.WriteByte(char)
		}
	}
	return "", "", false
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
// the maps and slices on the way to it.
func (s *streamingResponseAggregator) setValueByPath(segments []pathSegment, value any) {
	// Initialize the map if it hasn't been already
	if s.currentFunctionArgs == nil {
		s.currentFunctionArgs = make(map[string]any)
	}
	// Function call arguments are a JSON object, so a path that starts at an
	// array index addresses nothing and setInto would return a slice.
	if args, ok := setInto(s.currentFunctionArgs, segments, value).(map[string]any); ok {
		s.currentFunctionArgs = args
	}
}

// setInto returns container with value written at the location segments
// address within it, which is a new container when the one that is there
// cannot hold that segment. A slice grows to fit an index, so an argument
// whose elements arrive out of order keeps the positions the model chose.
func setInto(container any, segments []pathSegment, value any) any {
	segment := segments[0]
	if segment.isIndex {
		elements, _ := container.([]any)
		for len(elements) <= segment.index {
			elements = append(elements, nil)
		}
		elements[segment.index] = descend(elements[segment.index], segments, value)
		return elements
	}
	members, ok := container.(map[string]any)
	if !ok {
		members = make(map[string]any)
	}
	members[segment.name] = descend(members[segment.name], segments, value)
	return members
}

func descend(existing any, segments []pathSegment, value any) any {
	if len(segments) == 1 {
		return value
	}
	return setInto(existing, segments[1:], value)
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
	// Check if buffer has content (strings.Builder.Len() is efficient)
	if s.currentTextBuffer.Len() > 0 {
		s.sequence = append(s.sequence, &genai.Part{
			Text:             s.currentTextBuffer.String(),
			Thought:          s.currentTextIsThought,
			ThoughtSignature: s.currentTextSignature,
		})
		// Reset the buffer and the state
		s.currentTextBuffer.Reset()
		s.currentTextIsThought = false
		s.currentTextSignature = nil
	}
}

// materializeFunctionArgs replaces the *strings.Builder placeholders in a
// function call's assembled arguments with their completed strings.
func materializeFunctionArgs(args any) any {
	switch v := args.(type) {
	case *strings.Builder:
		return v.String()
	case map[string]any:
		for key, value := range v {
			v[key] = materializeFunctionArgs(value)
		}
	case []any:
		for i, value := range v {
			v[i] = materializeFunctionArgs(value)
		}
	}
	return args
}

func (s *streamingResponseAggregator) flushFunctionCallToSequence() {
	if s.currentFunctionName != "" {
		var args map[string]any
		if s.currentFunctionArgs != nil {
			args, _ = materializeFunctionArgs(s.currentFunctionArgs).(map[string]any)
		}
		fc := &genai.FunctionCall{
			Name: s.currentFunctionName,
			Args: args,
			ID:   s.currentFunctionID,
		}

		fcPart := &genai.Part{
			FunctionCall: fc,
		}
		if s.currentFunctionThoughtSignature != nil {
			fcPart.ThoughtSignature = s.currentFunctionThoughtSignature
		} else if s.currentThoughtSignature != nil {
			// A streamed call takes the carried signature when it has none of
			// its own, as a complete call does.
			fcPart.ThoughtSignature = s.currentThoughtSignature
		}
		// Emitting a call consumes the carried signature even when the call
		// brought one of its own, so that it cannot move on to a later call.
		s.currentThoughtSignature = nil

		s.sequence = append(s.sequence, fcPart)
	}
	// Reset the call state even when no call was open, so that an ID or
	// signature set by a stray end chunk does not leak into the next call.
	s.currentFunctionName = ""
	s.currentFunctionID = ""
	s.currentFunctionThoughtSignature = nil
	s.currentFunctionArgs = make(map[string]any)
}

// Close generates an aggregated response at the end, if needed,
// this should be called after all the model responses are processed.
func (s *streamingResponseAggregator) Close() *model.LLMResponse {
	if s.response != nil {
		s.flushTextBufferToSequence()
		s.flushFunctionCallToSequence()
		errorCode := ""
		errorMessage := ""
		if s.finishReason != genai.FinishReasonStop {
			errorCode = s.response.ErrorCode
			errorMessage = s.response.ErrorMessage
		}

		return &model.LLMResponse{
			Content: &genai.Content{
				Parts: s.sequence,
				Role:  genai.RoleModel,
			},
			UsageMetadata:     s.usageMetadata,
			GroundingMetadata: s.groundingMetadata,
			CitationMetadata:  s.citationMetadata,
			ErrorCode:         errorCode,
			ErrorMessage:      errorMessage,
			FinishReason:      s.finishReason,
			ModelVersion:      s.response.ModelVersion,
		}
	}
	return nil
}
