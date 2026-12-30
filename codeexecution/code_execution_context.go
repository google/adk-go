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

package codeexecution

import (
	"encoding/json"
	"maps"
	"slices"
	"time"

	"google.golang.org/adk/v2/session"
)

const (
	contextKey              = "_code_execution_context"
	sessionIDKey            = "_code_execution_session_id"
	processedFileNamesKey   = "processed_input_files"
	codeExecutionResultsKey = "_code_execution_results"
	errorCountKeyPrefix     = "temp:_code_execution_error_counts"
)

// CodeExecutionContext manages persistent and per-invocation code execution
// metadata stored in a [session.State].
//
// Every map or slice written to session state or returned from [GetStateDelta]
// is copied so that stored session state is never mutated in place. This keeps
// concurrent sub-agents (such as under a parallel agent) and concurrent
// session readers free of data races.
type CodeExecutionContext struct {
	sessionState session.State
	contextState map[string]any
}

// NewCodeExecutionContext initializes a [CodeExecutionContext] backed by
// sessionState. A nil sessionState is handled gracefully using an ephemeral
// in-memory context map.
func NewCodeExecutionContext(sessionState session.State) *CodeExecutionContext {
	return &CodeExecutionContext{
		sessionState: sessionState,
		contextState: loadContextState(sessionState),
	}
}

// GetStateDelta returns a deep copy of the persistent context state delta ready
// to attach to an event's EventActions.StateDelta.
func (c *CodeExecutionContext) GetStateDelta() map[string]any {
	return map[string]any{
		contextKey: deepCopyMap(c.contextState),
	}
}

// ExecutionID returns the stateful code execution session ID, or "" if unset.
func (c *CodeExecutionContext) ExecutionID() string {
	id, _ := c.contextState[sessionIDKey].(string)
	return id
}

// SetExecutionID updates the stateful code execution session ID and writes an
// immutable copy of the context map back to session state.
func (c *CodeExecutionContext) SetExecutionID(id string) {
	c.contextState = deepCopyMap(c.contextState)
	c.contextState[sessionIDKey] = id
	c.persistContextState()
}

// ProcessedFileNames returns a copy of the list of input file names already
// extracted and stored for code execution in this session.
func (c *CodeExecutionContext) ProcessedFileNames() []string {
	return decodeStringSlice(c.contextState[processedFileNamesKey])
}

// AddProcessedFileNames records file names that have been extracted for code
// execution without mutating any previously stored slice or map.
func (c *CodeExecutionContext) AddProcessedFileNames(names ...string) {
	if len(names) == 0 {
		return
	}
	existing := c.ProcessedFileNames()
	seen := make(map[string]bool, len(existing))
	for _, n := range existing {
		seen[n] = true
	}
	updated := slices.Clone(existing)
	for _, n := range names {
		if n != "" && !seen[n] {
			seen[n] = true
			updated = append(updated, n)
		}
	}
	c.contextState = deepCopyMap(c.contextState)
	c.contextState[processedFileNamesKey] = updated
	c.persistContextState()
}

// ClearInputFiles removes any tracked processed input file names from the
// context state.
func (c *CodeExecutionContext) ClearInputFiles() {
	c.contextState = deepCopyMap(c.contextState)
	delete(c.contextState, processedFileNamesKey)
	c.persistContextState()
}

// ErrorCount returns the number of consecutive code execution errors recorded
// for invocationID.
func (c *CodeExecutionContext) ErrorCount(invocationID string) int {
	counts := c.loadErrorCounts()
	return counts[invocationID]
}

// IncrementErrorCount increments and persists the consecutive error count for
// invocationID using copy-on-write on session state.
func (c *CodeExecutionContext) IncrementErrorCount(invocationID string) {
	counts := c.loadErrorCounts()
	counts[invocationID]++
	c.saveErrorCounts(counts)
}

// ResetErrorCount resets the consecutive error count for invocationID to zero
// using copy-on-write on session state.
func (c *CodeExecutionContext) ResetErrorCount(invocationID string) {
	counts := c.loadErrorCounts()
	delete(counts, invocationID)
	c.saveErrorCounts(counts)
}

// UpdateCodeExecutionResult appends a code execution record for invocationID
// into session state using copy-on-write so no existing map or slice is mutated
// in place.
func (c *CodeExecutionContext) UpdateCodeExecutionResult(invocationID, code, stdout, stderr string) {
	results := c.loadResults()
	entry := map[string]any{
		"code":      code,
		"result":    stdout,
		"stderr":    stderr,
		"timestamp": time.Now().UTC().Format(time.RFC3339Nano),
	}
	existing := results[invocationID]
	updated := make([]map[string]any, len(existing)+1)
	copy(updated, existing)
	updated[len(existing)] = entry
	results[invocationID] = updated
	c.saveResults(results)
}

func (c *CodeExecutionContext) persistContextState() {
	if c.sessionState == nil {
		return
	}
	_ = c.sessionState.Set(contextKey, deepCopyMap(c.contextState))
}

func (c *CodeExecutionContext) loadErrorCounts() map[string]int {
	if c.sessionState == nil {
		return make(map[string]int)
	}
	raw, err := c.sessionState.Get(errorCountKeyPrefix)
	if err != nil {
		return make(map[string]int)
	}
	return decodeStringIntMap(raw)
}

func (c *CodeExecutionContext) saveErrorCounts(counts map[string]int) {
	if c.sessionState == nil {
		return
	}
	_ = c.sessionState.Set(errorCountKeyPrefix, maps.Clone(counts))
}

func (c *CodeExecutionContext) loadResults() map[string][]map[string]any {
	if c.sessionState == nil {
		return make(map[string][]map[string]any)
	}
	raw, err := c.sessionState.Get(codeExecutionResultsKey)
	if err != nil {
		return make(map[string][]map[string]any)
	}
	return decodeResultsMap(raw)
}

func (c *CodeExecutionContext) saveResults(results map[string][]map[string]any) {
	if c.sessionState == nil {
		return
	}
	copied := make(map[string][]map[string]any, len(results))
	for k, list := range results {
		listCopy := make([]map[string]any, len(list))
		for i, item := range list {
			listCopy[i] = deepCopyMap(item)
		}
		copied[k] = listCopy
	}
	_ = c.sessionState.Set(codeExecutionResultsKey, copied)
}

func loadContextState(state session.State) map[string]any {
	if state == nil {
		return make(map[string]any)
	}
	raw, err := state.Get(contextKey)
	if err != nil {
		return make(map[string]any)
	}
	if m, ok := raw.(map[string]any); ok {
		return deepCopyMap(m)
	}
	return make(map[string]any)
}

func decodeStringSlice(raw any) []string {
	switch v := raw.(type) {
	case []string:
		return slices.Clone(v)
	case []any:
		out := make([]string, 0, len(v))
		for _, elem := range v {
			if s, ok := elem.(string); ok {
				out = append(out, s)
			}
		}
		return out
	default:
		return nil
	}
}

func decodeStringIntMap(raw any) map[string]int {
	out := make(map[string]int)
	switch v := raw.(type) {
	case map[string]int:
		maps.Copy(out, v)
	case map[string]any:
		for k, elem := range v {
			switch n := elem.(type) {
			case int:
				out[k] = n
			case int64:
				out[k] = int(n)
			case float64:
				out[k] = int(n)
			case json.Number:
				if parsed, err := n.Int64(); err == nil {
					out[k] = int(parsed)
				}
			}
		}
	}
	return out
}

func decodeResultsMap(raw any) map[string][]map[string]any {
	out := make(map[string][]map[string]any)
	switch v := raw.(type) {
	case map[string][]map[string]any:
		for k, list := range v {
			copied := make([]map[string]any, len(list))
			for i, item := range list {
				copied[i] = deepCopyMap(item)
			}
			out[k] = copied
		}
	case map[string]any:
		for k, listRaw := range v {
			switch list := listRaw.(type) {
			case []map[string]any:
				copied := make([]map[string]any, len(list))
				for i, item := range list {
					copied[i] = deepCopyMap(item)
				}
				out[k] = copied
			case []any:
				copied := make([]map[string]any, 0, len(list))
				for _, elem := range list {
					if m, ok := elem.(map[string]any); ok {
						copied = append(copied, deepCopyMap(m))
					}
				}
				out[k] = copied
			}
		}
	}
	return out
}

func deepCopyMap(src map[string]any) map[string]any {
	if src == nil {
		return make(map[string]any)
	}
	dst := make(map[string]any, len(src))
	for k, v := range src {
		dst[k] = deepCopyValue(v)
	}
	return dst
}

func deepCopyValue(v any) any {
	switch x := v.(type) {
	case map[string]any:
		return deepCopyMap(x)
	case map[string]int:
		return maps.Clone(x)
	case []string:
		return slices.Clone(x)
	case []byte:
		return slices.Clone(x)
	case []map[string]any:
		out := make([]map[string]any, len(x))
		for i, item := range x {
			out[i] = deepCopyMap(item)
		}
		return out
	case []any:
		out := make([]any, len(x))
		for i, item := range x {
			out[i] = deepCopyValue(item)
		}
		return out
	default:
		return x
	}
}
