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

// Package contextfilter provides a plugin that reduces the contents sent to
// the model, keeping only the most recent invocations and optionally applying
// a custom filter.
//
//	p, err := contextfilter.New(contextfilter.Config{NumInvocationsToKeep: 3, RemoveAmount: 1})
//	if err != nil {
//		return err
//	}
//	r, err := runner.New(runner.Config{..., PluginConfig: runner.PluginConfig{Plugins: []*plugin.Plugin{p}}})
//
// It is a port of adk-python's ContextFilterPlugin
// (src/google/adk/plugins/context_filter_plugin.py).
//
// EXPERIMENTAL: this package is not yet stable API. Anything here may change or
// be removed in a later version without notice.
package contextfilter

import (
	"errors"
	"fmt"
	"slices"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
)

// DefaultName is the plugin name used when [Config.Name] is empty.
const DefaultName = "context_filter_plugin"

// Config configures the plugin returned by [New].
type Config struct {
	// NumInvocationsToKeep is the number of most recent invocations to keep.
	// An invocation starts with one or more consecutive user contents that
	// are not function responses, and runs until the next such start, so it
	// can hold several model turns and tool calls. Contents that a tool adds
	// to the request after its function response, such as a loaded artifact,
	// belong to the invocation of the call. Zero or a negative value disables
	// the truncation.
	NumInvocationsToKeep int

	// RemoveAmount is the number of invocations above NumInvocationsToKeep
	// the contents must reach before they are truncated: the truncation runs
	// only when the contents hold at least NumInvocationsToKeep +
	// RemoveAmount invocations, and then cuts them back to the last
	// NumInvocationsToKeep. It must be at least 1; 1 truncates as soon as
	// there are more invocations than kept.
	RemoveAmount int

	// CustomFilter, if set, is applied to a copy of the contents after the
	// truncation. If it returns an error, the request's contents are left
	// unchanged and the model call fails with that error.
	CustomFilter func(contents []*genai.Content) ([]*genai.Content, error)

	// Name is the plugin name. It defaults to [DefaultName].
	Name string
}

// New returns a plugin whose BeforeModelCallback filters the request's
// contents as cfg describes and lets the model call proceed.
//
// It returns an error if cfg.NumInvocationsToKeep is positive and
// cfg.RemoveAmount is less than 1.
//
// If CustomFilter returns an error, BeforeModelCallback returns it wrapped,
// which stops the model call, and the request's contents are left exactly as
// they were. adk-python logs such a failure and continues with the unfiltered
// contents; this plugin fails instead, since ADK has no logger for library
// code and dropping the error would hide it.
func New(cfg Config) (*plugin.Plugin, error) {
	if cfg.NumInvocationsToKeep > 0 && cfg.RemoveAmount < 1 {
		return nil, errors.New("remove_amount must be at least 1")
	}
	name := cfg.Name
	if name == "" {
		name = DefaultName
	}
	return plugin.New(plugin.Config{
		Name: name,
		BeforeModelCallback: func(ctx agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
			contents, err := filter(ctx, cfg, req.Contents)
			if err != nil {
				return nil, fmt.Errorf("context filter plugin %q: custom filter: %w", name, err)
			}
			req.Contents = contents
			return nil, nil
		},
	})
}

func filter(ctx agent.Context, cfg Config, contents []*genai.Content) ([]*genai.Content, error) {
	if keep := cfg.NumInvocationsToKeep; keep > 0 {
		starts := invocationStartIndices(contents)
		if last := len(starts) - 1; last >= 0 && addedByTool(ctx, contents, starts[last]) {
			starts = starts[:last]
		}
		if len(starts) >= keep+cfg.RemoveAmount {
			split := adjustSplitIndex(contents, starts[len(starts)-keep])
			contents = contents[split:]
		}
	}
	if cfg.CustomFilter != nil {
		return cfg.CustomFilter(slices.Clone(contents))
	}
	return contents, nil
}

// adjustSplitIndex moves split left until no kept function response is
// separated from its function call, and returns it. Calls and responses
// without an ID are not paired.
func adjustSplitIndex(contents []*genai.Content, split int) int {
	needed := map[string]bool{}
	for i, c := range slices.Backward(contents) {
		if c != nil {
			for _, p := range slices.Backward(c.Parts) {
				if p == nil {
					continue
				}
				if p.FunctionResponse != nil && p.FunctionResponse.ID != "" {
					needed[p.FunctionResponse.ID] = true
				}
				if p.FunctionCall != nil && p.FunctionCall.ID != "" {
					delete(needed, p.FunctionCall.ID)
				}
			}
		}
		if i <= split && len(needed) == 0 {
			return i
		}
	}
	return 0
}

// invocationStartIndices returns the index of the first content of each
// invocation: the first of each run of consecutive user contents that are
// not function responses.
func invocationStartIndices(contents []*genai.Content) []int {
	var starts []int
	prevUser := false
	for i, c := range contents {
		user := isUserInput(c)
		if user && !prevUser {
			starts = append(starts, i)
		}
		prevUser = user
	}
	return starts
}

// otherAgentHeader is the first text of a content in which ADK shows an agent
// what another agent said or did.
const otherAgentHeader = "For context:"

// addedByTool reports whether tools added the contents from start on, which
// they do after their function responses. Two other user contents can follow a
// function response, and both start an invocation: the user's message, after an
// invocation that ended with a tool call, and the reply of another agent.
//
// adk-python counts contents that tools add too, and so drops the user's
// question when it keeps only the last invocation (context_filter_plugin.py,
// _get_invocation_start_indices).
func addedByTool(ctx agent.Context, contents []*genai.Content, start int) bool {
	if start == 0 || len(utils.FunctionResponses(contents[start-1])) == 0 {
		return false
	}
	message := ctx.UserContent()
	return !slices.ContainsFunc(contents[start:], func(c *genai.Content) bool {
		// Only the text is compared, because ADK can clear the display name
		// of a file in the request.
		text := utils.TextParts(c)
		return !isUserInput(c) ||
			isUserInput(message) && slices.Equal(text, utils.TextParts(message)) ||
			len(text) > 0 && text[0] == otherAgentHeader
	})
}

// isUserInput reports whether c is user input rather than tool output, which
// also has the user role.
func isUserInput(c *genai.Content) bool {
	if c == nil || c.Role != genai.RoleUser {
		return false
	}
	for _, p := range c.Parts {
		if p != nil && p.FunctionResponse != nil {
			return false
		}
	}
	return true
}
