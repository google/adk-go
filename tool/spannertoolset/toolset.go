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

package spannertoolset

import (
	"context"
	_ "embed"
	"fmt"
	"slices"
	"strings"

	"github.com/google/jsonschema-go/jsonschema"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// listTableNamesDescription is adk-python's docstring for the tool, without
// the arguments Go tools do not have.
//
//go:embed descriptions/list_table_names.txt
var listTableNamesDescription string

// New returns a toolset with the spanner_list_table_names tool of adk-python's
// SpannerToolset.
//
// New creates the HTTP client the tools share, so it fails when cfg is invalid
// or, with the default credentials, when no Application Default Credentials
// are available. The client ignores the cancellation of ctx, and some
// credential types keep its values for fetching tokens later. The toolset is
// safe for concurrent use.
func New(ctx context.Context, cfg Config) (tool.Toolset, error) {
	c, err := newClient(ctx, cfg)
	if err != nil {
		return nil, err
	}
	s := &spanner{client: c}
	listTableNames, err := newTool("spanner_list_table_names", listTableNamesDescription, s.listTableNames)
	if err != nil {
		return nil, err
	}
	return &toolset{tools: []tool.Tool{listTableNames}}, nil
}

type toolset struct {
	tools []tool.Tool
}

func (*toolset) Name() string { return "spanner_toolset" }

func (t *toolset) Tools(agent.ReadonlyContext) ([]tool.Tool, error) {
	return slices.Clone(t.tools), nil
}

// spanner is what the tools share.
type spanner struct {
	client *client
}

// newTool wraps run as a function tool named name. An error from run is
// returned to the model as an error result, unless the call's context ended.
func newTool[TArgs any](name, description string, run func(agent.Context, TArgs) (any, error)) (tool.Tool, error) {
	schema, err := jsonschema.For[TArgs](nil)
	if err != nil {
		return nil, fmt.Errorf("spannertoolset: inferring the input schema of %s: %w", name, err)
	}
	return functiontool.New(functiontool.Config{
		Name:        name,
		Description: strings.TrimRight(description, "\n"),
		InputSchema: schema,
	}, func(ctx agent.Context, args TArgs) (any, error) {
		result, err := run(ctx, args)
		if err != nil {
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			return errorDetails(err.Error()), nil
		}
		return result, nil
	})
}

// errorDetails is what a tool returns to the model when its call fails, in
// adk-python's format.
func errorDetails(details string) map[string]any {
	return map[string]any{
		"status":        "ERROR",
		"error_details": details,
	}
}

// success is what a tool returns to the model when its call succeeds, with
// the result under key, in adk-python's format.
func success(key string, value any) map[string]any {
	return map[string]any{
		"status": "SUCCESS",
		key:      value,
	}
}
