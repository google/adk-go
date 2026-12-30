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
	"errors"
	"fmt"
	"iter"
	"mime"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/codeexecution"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// supportedDataFileMIMETypes matches the inline data MIME types that
// OptimizeDataFile extracts into session artifacts for code execution.
var supportedDataFileMIMETypes = map[string]string{
	"text/csv":                  ".csv",
	"text/plain":                ".txt",
	"text/tab-separated-values": ".tsv",
	"application/json":          ".json",
	"application/xml":           ".xml",
	"text/xml":                  ".xml",
}

const dataFileExplorationInstruction = "You have access to the following input data files in the working directory. Write Python code to inspect and analyze them as needed."

func codeExecutionRequestProcessor(ctx agent.InvocationContext, req *model.LLMRequest, _ *Flow) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		llmAgent := asLLMAgent(ctx.Agent())
		if llmAgent == nil {
			return
		}
		executor := llmAgent.internal().CodeExecutor
		if executor == nil {
			return
		}

		// Built-in executors (such as BuiltInCodeExecutor) configure the
		// outgoing request directly and skip prompt-side part conversion.
		if rp, ok := executor.(codeexecution.RequestProcessor); ok {
			if err := rp.ProcessCodeExecutionRequest(ctx, req); err != nil {
				yield(nil, err)
			}
			return
		}

		cfg := executor.Config()
		if cfg.OptimizeDataFile {
			codeExecCtx := codeexecution.NewCodeExecutionContext(sessionStateOf(ctx))
			ev, err := extractDataFilesForCodeExecution(ctx, req, codeExecCtx)
			if err != nil {
				yield(nil, err)
				return
			}
			if ev != nil {
				if !yield(ev, nil) {
					return
				}
			}
		}

		codeDelims := normalizedCodeBlockDelimiters(cfg)
		resultDelim := normalizedResultDelimiter(cfg)
		convertCodeExecutionParts(req, codeDelims[0], resultDelim)
	}
}

func codeExecutionResponseProcessor(ctx agent.InvocationContext, _ *model.LLMRequest, resp *model.LLMResponse) iter.Seq2[*session.Event, error] {
	return func(yield func(*session.Event, error) bool) {
		if resp == nil || resp.Content == nil || len(resp.Content.Parts) == 0 || resp.Partial {
			return
		}
		llmAgent := asLLMAgent(ctx.Agent())
		if llmAgent == nil {
			return
		}
		executor := llmAgent.internal().CodeExecutor
		if executor == nil {
			return
		}

		// Built-in executors run code model-side; save any inline output files
		// (such as generated plots) as session artifacts and return.
		if _, isBuiltIn := executor.(codeexecution.RequestProcessor); isBuiltIn {
			ev, err := saveBuiltInInlineArtifacts(ctx, resp)
			if err != nil {
				yield(nil, err)
				return
			}
			if ev != nil {
				if !yield(ev, nil) {
					return
				}
			}
			return
		}

		cfg := executor.Config()
		maxRetries := max(cfg.ErrorRetryAttempts, 0)
		codeExecCtx := codeexecution.NewCodeExecutionContext(sessionStateOf(ctx))
		if codeExecCtx.ErrorCount(ctx.InvocationID()) >= maxRetries {
			return
		}

		thoughts, nonThoughts := splitThoughtParts(resp.Content.Parts)
		delimiters := normalizedCodeBlockDelimiters(cfg)
		code, truncatedParts, found := extractCodeAndTruncateParts(nonThoughts, delimiters)
		if !found {
			return
		}

		// Step 1: Yield the model's code event (with thoughts restored in front
		// and any leading text before the code block preserved).
		codeParts := make([]*genai.Part, 0, len(thoughts)+len(truncatedParts))
		codeParts = append(codeParts, thoughts...)
		codeParts = append(codeParts, truncatedParts...)

		codeEvent := session.NewEvent(ctx, ctx.InvocationID())
		codeEvent.Author = ctx.Agent().Name()
		codeEvent.Branch = ctx.Branch()
		codeEvent.IsolationScope = ctx.IsolationScope()
		codeEvent.LLMResponse = model.LLMResponse{
			Content: &genai.Content{
				Role:  genai.RoleModel,
				Parts: codeParts,
			},
		}
		if !yield(codeEvent, nil) {
			return
		}

		// Step 2: Execute the extracted code.
		input := &codeexecution.CodeExecutionInput{
			Code: code,
		}
		if cfg.Stateful {
			input.ExecutionID = codeExecCtx.ExecutionID()
		}
		if cfg.OptimizeDataFile {
			inputFiles, err := loadInputFileArtifacts(ctx, codeExecCtx.ProcessedFileNames())
			if err != nil {
				yield(nil, err)
				return
			}
			input.InputFiles = inputFiles
		}

		result, err := executor.ExecuteCode(ctx, input)
		if err != nil {
			yield(nil, err)
			return
		}
		if result == nil {
			result = &codeexecution.CodeExecutionResult{}
		}

		// Step 3: Persist output files as session artifacts if any were produced.
		artifactDelta := make(map[string]int64)
		savedNames := make([]string, 0, len(result.OutputFiles))
		if len(result.OutputFiles) > 0 {
			if ctx.Artifacts() == nil {
				yield(nil, errors.New("codeexecution: artifact service is not initialized"))
				return
			}
			for i, f := range result.OutputFiles {
				if f == nil {
					continue
				}
				name := f.Name
				if name == "" {
					name = fmt.Sprintf("code_execution_output_%d%s", i, extensionForMIME(f.MIMEType))
				}
				saveResp, err := ctx.Artifacts().Save(ctx, name, genai.NewPartFromBytes(f.Content, f.MIMEType))
				if err != nil {
					yield(nil, fmt.Errorf("codeexecution: failed to save output artifact: %w", err))
					return
				}
				artifactDelta[name] = saveResp.Version
				savedNames = append(savedNames, name)
			}
		}

		// Step 4: Update execution context error counts and history.
		if result.Stderr != "" {
			codeExecCtx.IncrementErrorCount(ctx.InvocationID())
		} else {
			codeExecCtx.ResetErrorCount(ctx.InvocationID())
		}
		codeExecCtx.UpdateCodeExecutionResult(ctx.InvocationID(), code, result.Stdout, result.Stderr)

		// Step 5: Yield the code execution result event and clear resp.Content
		// so the flow drops the original raw response and loops to call the
		// model again with the execution result.
		outcome, output := buildCodeExecutionResultPart(result, savedNames)
		resultEvent := session.NewEvent(ctx, ctx.InvocationID())
		resultEvent.Author = ctx.Agent().Name()
		resultEvent.Branch = ctx.Branch()
		resultEvent.IsolationScope = ctx.IsolationScope()
		resultEvent.LLMResponse = model.LLMResponse{
			Content: &genai.Content{
				Role: genai.RoleModel,
				Parts: []*genai.Part{
					genai.NewPartFromCodeExecutionResult(outcome, output),
				},
			},
		}
		resultEvent.Actions.StateDelta = codeExecCtx.GetStateDelta()
		resultEvent.Actions.ArtifactDelta = artifactDelta

		resp.Content = nil
		if !yield(resultEvent, nil) {
			return
		}
	}
}

func sessionStateOf(ctx agent.InvocationContext) session.State {
	if ctx == nil || ctx.Session() == nil {
		return nil
	}
	return ctx.Session().State()
}

func normalizedCodeBlockDelimiters(cfg codeexecution.Config) []codeexecution.Delimiter {
	var valid []codeexecution.Delimiter
	for _, d := range cfg.CodeBlockDelimiters {
		if d.Start != "" && d.End != "" {
			valid = append(valid, d)
		}
	}
	if len(valid) == 0 {
		return codeexecution.DefaultCodeBlockDelimiters()
	}
	return valid
}

func normalizedResultDelimiter(cfg codeexecution.Config) codeexecution.Delimiter {
	if cfg.ExecutionResultDelimiters.Start == "" && cfg.ExecutionResultDelimiters.End == "" {
		return codeexecution.DefaultExecutionResultDelimiters()
	}
	return cfg.ExecutionResultDelimiters
}

func splitThoughtParts(parts []*genai.Part) (thoughts, nonThoughts []*genai.Part) {
	for _, p := range parts {
		if p == nil {
			continue
		}
		if p.Thought {
			thoughts = append(thoughts, p)
		} else {
			nonThoughts = append(nonThoughts, p)
		}
	}
	return thoughts, nonThoughts
}

// extractCodeAndTruncateParts searches non-thought parts for the earliest code
// block matching any delimiter pair. Each delimiter pair is quoted individually
// so multiple delimiters cannot cross-match or have alternation pipes escaped.
//
// When a match is found, all parts before the matching part and any text before
// the opening delimiter are preserved, followed by an ExecutableCode part;
// everything after the closing delimiter is truncated.
func extractCodeAndTruncateParts(parts []*genai.Part, delimiters []codeexecution.Delimiter) (string, []*genai.Part, bool) {
	regexps := make([]*regexp.Regexp, 0, len(delimiters))
	for _, d := range delimiters {
		if d.Start == "" || d.End == "" {
			continue
		}
		pattern := "(?s)" + regexp.QuoteMeta(d.Start) + "(.*?)" + regexp.QuoteMeta(d.End)
		regexps = append(regexps, regexp.MustCompile(pattern))
	}
	if len(regexps) == 0 {
		return "", nil, false
	}

	for i, part := range parts {
		if part == nil || part.Text == "" {
			continue
		}
		bestStart := -1
		var bestCode string
		for _, re := range regexps {
			loc := re.FindStringSubmatchIndex(part.Text)
			if loc == nil {
				continue
			}
			if bestStart == -1 || loc[0] < bestStart {
				bestStart = loc[0]
				bestCode = part.Text[loc[2]:loc[3]]
			}
		}
		if bestStart == -1 {
			continue
		}

		kept := make([]*genai.Part, 0, i+2)
		kept = append(kept, parts[:i]...)
		if leading := part.Text[:bestStart]; leading != "" {
			kept = append(kept, genai.NewPartFromText(leading))
		}
		kept = append(kept, genai.NewPartFromExecutableCode(bestCode, genai.LanguagePython))
		return bestCode, kept, true
	}
	return "", nil, false
}

func buildCodeExecutionResultPart(result *codeexecution.CodeExecutionResult, savedNames []string) (genai.Outcome, string) {
	if result.Stderr != "" {
		return genai.OutcomeFailed, result.Stderr
	}
	var out strings.Builder
	out.WriteString(result.Stdout)
	if len(savedNames) > 0 {
		if out.Len() > 0 && !strings.HasSuffix(result.Stdout, "\n") {
			out.WriteByte('\n')
		}
		out.WriteString("Saved output files:\n")
		for _, name := range savedNames {
			out.WriteString(name)
			out.WriteByte('\n')
		}
	}
	return genai.OutcomeOK, out.String()
}

// convertCodeExecutionParts converts ExecutableCode and CodeExecutionResult
// parts in req.Contents into plain text blocks wrapped in the configured
// delimiters so models without native code-execution part support can read
// prior execution turns. Stored session contents are never mutated in place.
func convertCodeExecutionParts(req *model.LLMRequest, codeDelim, resultDelim codeexecution.Delimiter) {
	if req == nil || len(req.Contents) == 0 {
		return
	}
	for i, c := range req.Contents {
		if c == nil || len(c.Parts) == 0 {
			continue
		}
		needsConvert := false
		hasCodeResult := false
		hasNonResult := false
		for _, p := range c.Parts {
			if p == nil {
				continue
			}
			if p.ExecutableCode != nil {
				needsConvert = true
				hasNonResult = true
			} else if p.CodeExecutionResult != nil {
				needsConvert = true
				hasCodeResult = true
			} else if !p.Thought {
				hasNonResult = true
			}
		}
		if !needsConvert {
			continue
		}

		cloned := &genai.Content{
			Role:  c.Role,
			Parts: make([]*genai.Part, len(c.Parts)),
		}
		for j, p := range c.Parts {
			if p == nil {
				continue
			}
			switch {
			case p.ExecutableCode != nil:
				cloned.Parts[j] = genai.NewPartFromText(codeDelim.Start + p.ExecutableCode.Code + codeDelim.End)
			case p.CodeExecutionResult != nil:
				cloned.Parts[j] = genai.NewPartFromText(resultDelim.Start + p.CodeExecutionResult.Output + resultDelim.End)
			default:
				cloned.Parts[j] = p
			}
		}
		if hasCodeResult && !hasNonResult {
			cloned.Role = genai.RoleUser
		}
		req.Contents[i] = cloned
	}
}

func extractDataFilesForCodeExecution(ctx agent.InvocationContext, req *model.LLMRequest, codeExecCtx *codeexecution.CodeExecutionContext) (*session.Event, error) {
	if req == nil || len(req.Contents) == 0 {
		return nil, nil
	}
	existingNames := codeExecCtx.ProcessedFileNames()
	existingSet := make(map[string]bool, len(existingNames))
	for _, n := range existingNames {
		existingSet[n] = true
	}

	artifactDelta := make(map[string]int64)
	var newlyExtracted []string
	fileCounter := len(existingNames)

	for i, c := range req.Contents {
		if c == nil || len(c.Parts) == 0 {
			continue
		}
		var newParts []*genai.Part
		changed := false
		for _, p := range c.Parts {
			if p == nil || p.InlineData == nil {
				if changed {
					newParts = append(newParts, p)
				}
				continue
			}
			ext, supported := supportedDataFileMIMETypes[canonicalMIMEType(p.InlineData.MIMEType)]
			if !supported {
				if changed {
					newParts = append(newParts, p)
				}
				continue
			}
			if ctx.Artifacts() == nil {
				return nil, errors.New("codeexecution: artifact service is not initialized")
			}

			fileName := sanitizeArtifactName(p.InlineData.DisplayName)
			if fileName == "" {
				fileCounter++
				fileName = fmt.Sprintf("data_file_%d%s", fileCounter, ext)
			}
			if !existingSet[fileName] {
				saveResp, err := ctx.Artifacts().Save(ctx, fileName, genai.NewPartFromBytes(p.InlineData.Data, p.InlineData.MIMEType))
				if err != nil {
					return nil, fmt.Errorf("codeexecution: failed to save input data file artifact: %w", err)
				}
				artifactDelta[fileName] = saveResp.Version
				existingSet[fileName] = true
				newlyExtracted = append(newlyExtracted, fileName)
			}

			if !changed {
				changed = true
				newParts = make([]*genai.Part, 0, len(c.Parts))
				for _, prev := range c.Parts {
					if prev == p {
						break
					}
					newParts = append(newParts, prev)
				}
			}
			newParts = append(newParts, genai.NewPartFromText(fmt.Sprintf("Available file: %s", fileName)))
		}
		if changed {
			req.Contents[i] = &genai.Content{
				Role:  c.Role,
				Parts: newParts,
			}
		}
	}

	if len(newlyExtracted) > 0 {
		codeExecCtx.AddProcessedFileNames(newlyExtracted...)
	}
	allFiles := codeExecCtx.ProcessedFileNames()
	if len(allFiles) > 0 {
		utils.AppendInstructions(req, fmt.Sprintf("%s\nAvailable files: %s", dataFileExplorationInstruction, strings.Join(allFiles, ", ")))
	}
	if len(newlyExtracted) == 0 {
		return nil, nil
	}

	ev := session.NewEvent(ctx, ctx.InvocationID())
	ev.Author = ctx.Agent().Name()
	ev.Branch = ctx.Branch()
	ev.IsolationScope = ctx.IsolationScope()
	ev.Actions.StateDelta = codeExecCtx.GetStateDelta()
	ev.Actions.ArtifactDelta = artifactDelta
	return ev, nil
}

func loadInputFileArtifacts(ctx agent.InvocationContext, names []string) ([]*codeexecution.File, error) {
	if len(names) == 0 {
		return nil, nil
	}
	if ctx.Artifacts() == nil {
		return nil, errors.New("codeexecution: artifact service is not initialized")
	}
	files := make([]*codeexecution.File, 0, len(names))
	for _, name := range names {
		loaded, err := ctx.Artifacts().Load(ctx, name)
		if err != nil {
			return nil, fmt.Errorf("codeexecution: failed to load input artifact: %w", err)
		}
		if loaded == nil || loaded.Part == nil || loaded.Part.InlineData == nil {
			continue
		}
		files = append(files, &codeexecution.File{
			Name:     name,
			Content:  slices.Clone(loaded.Part.InlineData.Data),
			MIMEType: loaded.Part.InlineData.MIMEType,
		})
	}
	return files, nil
}

func saveBuiltInInlineArtifacts(ctx agent.InvocationContext, resp *model.LLMResponse) (*session.Event, error) {
	if resp == nil || resp.Content == nil || len(resp.Content.Parts) == 0 {
		return nil, nil
	}

	hasInline := false
	for _, p := range resp.Content.Parts {
		if p != nil && p.InlineData != nil {
			hasInline = true
			break
		}
	}
	if !hasInline {
		return nil, nil
	}
	if ctx.Artifacts() == nil {
		return nil, errors.New("codeexecution: artifact service is not initialized")
	}

	artifactDelta := make(map[string]int64)
	newParts := make([]*genai.Part, len(resp.Content.Parts))
	fileIndex := 0
	for i, p := range resp.Content.Parts {
		if p == nil || p.InlineData == nil {
			newParts[i] = p
			continue
		}
		fileIndex++
		name := sanitizeArtifactName(p.InlineData.DisplayName)
		if name == "" {
			name = fmt.Sprintf("code_execution_output_%d%s", fileIndex, extensionForMIME(p.InlineData.MIMEType))
		}
		saveResp, err := ctx.Artifacts().Save(ctx, name, genai.NewPartFromBytes(p.InlineData.Data, p.InlineData.MIMEType))
		if err != nil {
			return nil, fmt.Errorf("codeexecution: failed to save inline artifact: %w", err)
		}
		artifactDelta[name] = saveResp.Version
		newParts[i] = genai.NewPartFromText(fmt.Sprintf("Saved artifact %q (version %d).", name, saveResp.Version))
	}

	resp.Content = &genai.Content{
		Role:  resp.Content.Role,
		Parts: newParts,
	}

	ev := session.NewEvent(ctx, ctx.InvocationID())
	ev.Author = ctx.Agent().Name()
	ev.Branch = ctx.Branch()
	ev.IsolationScope = ctx.IsolationScope()
	ev.Actions.ArtifactDelta = artifactDelta
	return ev, nil
}

func canonicalMIMEType(raw string) string {
	mediaType, _, err := mime.ParseMediaType(raw)
	if err != nil {
		return strings.ToLower(strings.TrimSpace(raw))
	}
	return strings.ToLower(mediaType)
}

func extensionForMIME(mimeType string) string {
	mt := canonicalMIMEType(mimeType)
	if ext, ok := supportedDataFileMIMETypes[mt]; ok {
		return ext
	}
	switch mt {
	case "image/png":
		return ".png"
	case "image/jpeg":
		return ".jpg"
	case "image/svg+xml":
		return ".svg"
	case "application/pdf":
		return ".pdf"
	}
	if exts, err := mime.ExtensionsByType(mt); err == nil && len(exts) > 0 {
		slices.Sort(exts)
		return exts[0]
	}
	return ".bin"
}

func sanitizeArtifactName(displayName string) string {
	base := filepath.Base(strings.TrimSpace(displayName))
	if base == "" || base == "." || base == "/" || base == ".." {
		return ""
	}
	return base
}
