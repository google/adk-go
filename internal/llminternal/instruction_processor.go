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
	"errors"
	"fmt"
	"io/fs"
	"iter"
	"path"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/agent/parentmap"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// TODO: Remove this once state keywords are implemented and replace with those consts
const (
	appPrefix  = "app:"
	userPrefix = "user:"
	tempPrefix = "temp:"
)

// instructionsRequestProcessor configures req's instructions and global instructions for LLM flow.
func instructionsRequestProcessor(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		llmAgent := asLLMAgent(ctx.Agent())
		if llmAgent == nil {
			return // do nothing.
		}

		parents := parentmap.FromContext(ctx)

		rootAgent := asLLMAgent(parents.RootAgent(ctx.Agent()))
		if rootAgent == nil {
			rootAgent = llmAgent
		}

		// Append global instructions.
		if err := appendGlobalInstructions(ctx, req, rootAgent.internal()); err != nil {
			yield(nil, fmt.Errorf("failed to append global instructions: %w", err))
			return
		}

		// Append agent's instruction
		if err := appendInstructions(ctx, req, llmAgent.internal()); err != nil {
			yield(nil, fmt.Errorf("failed to append instructions: %w", err))
			return
		}
	}
}

// isLiteralPlaceholderPrefix reports whether a placeholder directly after b is
// literal text, e.g. "${expression}" or "\{expression}". adk-python expresses
// this as the negative lookbehind (?<![\$\{\\]). The { from that lookbehind is
// not needed here: findNextPlaceholder always starts a match at the first brace
// of a run, so a match is never preceded by {.
func isLiteralPlaceholderPrefix(b byte) bool {
	return b == '$' || b == '\\'
}

func appendInstructions(ctx agent.InvocationContext, req *model.LLMRequest, agentState *State) error {
	if agentState.InstructionProvider != nil {
		instruction, err := agentState.InstructionProvider(icontext.NewReadonlyContext(ctx))
		if err != nil {
			return fmt.Errorf("failed to evaluate instruction provider: %w", err)
		}

		utils.AppendInstructions(req, instruction)
		return nil
	}

	if agentState.Instruction == "" {
		return nil
	}

	inst, err := InjectSessionState(ctx, agentState.Instruction)
	if err != nil {
		return fmt.Errorf("failed to inject session state into instruction: %w", err)
	}

	utils.AppendInstructions(req, inst)
	return nil
}

func appendGlobalInstructions(ctx agent.InvocationContext, req *model.LLMRequest, agentState *State) error {
	if agentState.GlobalInstructionProvider != nil {
		instruction, err := agentState.GlobalInstructionProvider(icontext.NewReadonlyContext(ctx))
		if err != nil {
			return fmt.Errorf("failed to evaluate global instruction provider: %w", err)
		}

		utils.AppendInstructions(req, instruction)
		return nil
	}

	if agentState.GlobalInstruction == "" {
		return nil
	}

	inst, err := InjectSessionState(ctx, agentState.GlobalInstruction)
	if err != nil {
		return fmt.Errorf("failed to inject session state into global instruction: %w", err)
	}

	utils.AppendInstructions(req, inst)
	return nil
}

// templateSource is what instruction placeholders resolve against: {key}
// against ReadonlyState and {artifact.name} against Artifacts. Each is read
// only when a placeholder needs it.
type templateSource interface {
	ReadonlyState() session.ReadonlyState
	Artifacts() agent.Artifacts
}

// invocationSource resolves placeholders against the session and artifacts
// of an invocation.
type invocationSource struct {
	agent.InvocationContext
}

func (s invocationSource) ReadonlyState() session.ReadonlyState {
	return s.Session().State()
}

// templateLookup lazily caches the state and artifacts handles for one
// injectState pass while keeping templateSource concrete via S to avoid
// per-call interface boxing.
type templateLookup[S templateSource] struct {
	src             S
	state           session.ReadonlyState
	stateLoaded     bool
	artifacts       agent.Artifacts
	artifactsLoaded bool
}

func (l *templateLookup[S]) readonlyState() session.ReadonlyState {
	if !l.stateLoaded {
		l.state = l.src.ReadonlyState()
		l.stateLoaded = true
	}
	return l.state
}

func (l *templateLookup[S]) loadArtifacts() agent.Artifacts {
	if !l.artifactsLoaded {
		l.artifacts = l.src.Artifacts()
		l.artifactsLoaded = true
	}
	return l.artifacts
}

// replaceMatch is the Go equivalent of the _replace_match async function in the Python code.
func replaceMatch(ctx context.Context, src templateSource, match string) (string, error) {
	lookup := templateLookup[templateSource]{src: src}
	return lookup.replaceMatch(ctx, match)
}

func (l *templateLookup[S]) replaceMatch(ctx context.Context, match string) (string, error) {
	// Trim curly braces: "{var_name}" -> "var_name"
	varName := strings.TrimSpace(trimBraces(match))
	optional := false
	if after, ok := strings.CutSuffix(varName, "?"); ok {
		optional = true
		varName = after
	}

	if after, ok := strings.CutPrefix(varName, "artifact."); ok {
		fileName := after
		artifacts := l.loadArtifacts()
		if artifacts == nil {
			return "", fmt.Errorf("artifact service is not initialized")
		}
		resp, err := artifacts.Load(ctx, fileName)
		if err != nil {
			if optional && errors.Is(err, fs.ErrNotExist) {
				return "", nil
			}
			return "", fmt.Errorf("failed to load artifact %s: %w", fileName, err)
		}
		return artifactText(fileName, resp.Part), nil
	}

	if !isValidStateName(varName) {
		return match, nil // Return the original string if not a valid name
	}

	// A fake agent.Context, such as one built on agent.ContextMock, can have
	// no state.
	state := l.readonlyState()
	if state == nil {
		return "", fmt.Errorf("session state is not available")
	}
	value, err := state.Get(varName)
	if err != nil {
		if optional && errors.Is(err, session.ErrStateKeyNotExist) {
			return "", nil
		}
		return "", err
	}

	return formatStateValue(value), nil
}

func formatStateValue(value any) string {
	switch v := value.(type) {
	case nil:
		return ""
	case string:
		return v
	case int:
		return strconv.Itoa(v)
	case bool:
		return strconv.FormatBool(v)
	default:
		return fmt.Sprintf("%v", v)
	}
}

func trimBraces(s string) string {
	start := 0
	for start < len(s) && (s[start] == '{' || s[start] == '}') {
		start++
	}
	end := len(s)
	for end > start && (s[end-1] == '{' || s[end-1] == '}') {
		end--
	}
	return s[start:end]
}

// artifactText renders a loaded artifact for an instruction. A text artifact
// can come back as inline data rather than as Text: gcsartifact stores a text
// Part as a text/plain object and loads it back as bytes. Inline data goes
// through the checks of adk-python's as_safe_part_for_llm
// (load_artifacts_tool.py), which its _artifact_to_text calls, in the same
// order:
//
//  1. Inline data whose MIME type Gemini accepts inline (image/*, audio/*,
//     video/*, application/pdf, apart from the SVG and XML image types) is
//     never decoded, whatever the artifact's name.
//  2. Otherwise it is decoded when its MIME type is text/* or one of
//     adk-python's _TEXT_LIKE_MIME_TYPES, or its name has a .csv, .txt, .json
//     or .xml extension.
//
// Where this differs from adk-python:
//   - Inline data of the first kind renders as an empty string, as before.
//     adk-python's _artifact_to_text falls back to str(part) there, which
//     writes the Part's field dump, raw bytes included, into the instruction.
//   - Other binary data renders as an empty string too, where adk-python
//     renders a placeholder that describes it, and DOCX text is not
//     extracted. Neither is ported here.
//   - Invalid UTF-8 becomes one U+FFFD per run of invalid bytes, as
//     strings.ToValidUTF8 does, where Python's errors='replace' can give one
//     per byte.
func artifactText(name string, part *genai.Part) string {
	if part.InlineData == nil {
		return part.Text
	}
	mimeType := normalizeMIMEType(part.InlineData.MIMEType)
	if isGeminiInlineMIMEType(mimeType) {
		return part.Text
	}
	if isTextLikeMIMEType(mimeType) || hasTextFileExtension(name) {
		return strings.ToValidUTF8(string(part.InlineData.Data), "\uFFFD")
	}
	return part.Text
}

// normalizeMIMEType returns the lowercase media type without parameters such
// as charset.
func normalizeMIMEType(mimeType string) string {
	mediaType, _, _ := strings.Cut(mimeType, ";")
	return strings.ToLower(strings.TrimSpace(mediaType))
}

// isGeminiInlineMIMEType reports whether Gemini accepts the normalized MIME
// type as inline data, as adk-python's _is_inline_mime_type_supported does.
func isGeminiInlineMIMEType(mimeType string) bool {
	switch mimeType {
	case "image/svg", "image/svg+xml", "image/xml":
		return false
	case "application/pdf":
		return true
	}
	return strings.HasPrefix(mimeType, "image/") || strings.HasPrefix(mimeType, "audio/") || strings.HasPrefix(mimeType, "video/")
}

// isTextLikeMIMEType reports whether the normalized MIME type is one
// adk-python decodes as text.
func isTextLikeMIMEType(mimeType string) bool {
	if strings.HasPrefix(mimeType, "text/") {
		return true
	}
	switch mimeType {
	case "application/csv", "application/json", "application/svg+xml", "application/xml",
		"image/svg", "image/svg+xml", "image/xml":
		return true
	}
	return false
}

func hasTextFileExtension(name string) bool {
	switch strings.ToLower(path.Ext(name)) {
	case ".csv", ".txt", ".json", ".xml":
		return true
	}
	return false
}

// isIdentifier reports whether s is an identifier under the Unicode ID_Start
// and ID_Continue properties (UAX #31): an underscore or an ID_Start
// character, followed by ID_Continue characters. ID_Continue adds combining
// marks, so names written in scripts such as Devanagari or Thai qualify.
//
// The one difference from ID_* is that U+309B and U+309C are rejected. They
// are ID_Start only through Other_ID_Start and are not XID_Start or
// XID_Continue, so str.isidentifier, which adk-python's _is_valid_state_name
// calls and which uses the XID_* properties, rejects them as well. A few
// other compatibility characters that are not stable under NFKC, such as
// U+037A, are ID_* but not XID_* and are still accepted here.
func isASCIIIDStart(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b == '_'
}

func isASCIIIDContinue(b byte) bool {
	return isASCIIIDStart(b) || (b >= '0' && b <= '9')
}

func isIdentifier(s string) bool {
	if s == "" {
		return false
	}
	var i int
	if c := s[0]; c < utf8.RuneSelf {
		if !isASCIIIDStart(c) {
			return false
		}
		i = 1
	} else {
		r, size := utf8.DecodeRuneInString(s)
		if !isIDStart(r) {
			return false
		}
		i = size
	}
	for i < len(s) {
		if c := s[i]; c < utf8.RuneSelf {
			if !isASCIIIDContinue(c) {
				return false
			}
			i++
			continue
		}
		r, size := utf8.DecodeRuneInString(s[i:])
		if !isIDContinue(r) {
			return false
		}
		i += size
	}
	return true
}

func isIDStart(r rune) bool {
	if r == '\u309b' || r == '\u309c' {
		return false
	}
	return unicode.In(r, unicode.L, unicode.Nl, unicode.Other_ID_Start) &&
		!unicode.Is(unicode.Pattern_Syntax, r)
}

func isIDContinue(r rune) bool {
	return isIDStart(r) ||
		unicode.In(r, unicode.Mn, unicode.Mc, unicode.Nd, unicode.Pc, unicode.Other_ID_Continue)
}

// isValidStateName checks if the variable name is a valid state name.
func isValidStateName(varName string) bool {
	colon := strings.IndexByte(varName, ':')
	if colon < 0 {
		return isIdentifier(varName)
	}
	switch varName[:colon+1] {
	case appPrefix, userPrefix, tempPrefix:
		// ':' is not an identifier character, so any additional colon in the
		// suffix is rejected by isIdentifier.
		return isIdentifier(varName[colon+1:])
	default:
		return false
	}
}

// findNextPlaceholder returns the byte span [start, end) of the next
// `{+[^{}]*}+` match in s starting at or after from.
func findNextPlaceholder(s string, from int) (start, end int, ok bool) {
	open := strings.IndexByte(s[from:], '{')
	if open < 0 {
		return 0, 0, false
	}
	start = from + open
	j := start + 1
	for j < len(s) && s[j] == '{' {
		j++
	}
	for j < len(s) {
		switch s[j] {
		case '}':
			end = j + 1
			for end < len(s) && s[end] == '}' {
				end++
			}
			return start, end, true
		case '{':
			start = j
			j++
			for j < len(s) && s[j] == '{' {
				j++
			}
		default:
			j++
		}
	}
	return 0, 0, false
}

// InjectSessionState populates values in an instruction template from the
// session and artifacts of an invocation.
func InjectSessionState(ctx agent.InvocationContext, template string) (string, error) {
	return injectState(ctx, invocationSource{ctx}, template)
}

// InjectContextState populates values in an instruction template from the
// state and artifacts of a callback or tool context.
func InjectContextState(ctx agent.Context, template string) (string, error) {
	return injectState(ctx, ctx, template)
}

func injectState[S templateSource](ctx context.Context, src S, template string) (string, error) {
	lookup := templateLookup[S]{src: src}
	var result strings.Builder
	built := false
	lastIndex := 0
	pos := 0

	for pos < len(template) {
		startIndex, endIndex, ok := findNextPlaceholder(template, pos)
		if !ok {
			break
		}
		pos = endIndex

		// Leave literal placeholders in place; they are copied with the
		// surrounding text.
		if startIndex > 0 && isLiteralPlaceholderPrefix(template[startIndex-1]) {
			continue
		}

		matchStr := template[startIndex:endIndex]
		replacement, err := lookup.replaceMatch(ctx, matchStr)
		if err != nil {
			return "", err // Propagate the error
		}
		if !built {
			if replacement == matchStr {
				continue
			}
			built = true
			if grow := len(template) - len(matchStr) + len(replacement); grow > 0 {
				result.Grow(grow)
			}
		}

		result.WriteString(template[lastIndex:startIndex])
		result.WriteString(replacement)
		lastIndex = endIndex
	}

	if !built {
		return template, nil
	}
	result.WriteString(template[lastIndex:])
	return result.String(), nil
}
