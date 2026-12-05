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
	"fmt"
	"iter"
	"maps"
	"net/http"
	"slices"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// basicRequestProcessor populates the LLMRequest
// with the agent's LLM generation configs.
func basicRequestProcessor(ctx agent.InvocationContext, req *model.LLMRequest, f *Flow) iter.Seq2[*session.Event, error] {
	// reference: adk-python src/google/adk/flows/llm_flows/basic.py
	return func(yield func(*session.Event, error) bool) {
		llmAgent := asLLMAgent(ctx.Agent())
		if llmAgent == nil {
			return // do nothing.
		}

		state := llmAgent.internal()

		config, err := clone(state.GenerateContentConfig)
		if err != nil {
			yield(nil, fmt.Errorf("clone generation config: %w", err))
			return
		}
		req.Config = config
		if req.Config == nil {
			req.Config = &genai.GenerateContentConfig{}
		}

		if rc := ctx.RunConfig(); rc != nil {
			if runHTTP := runHTTPOptionsFor(state.Model, rc.HTTPOptions); runHTTP != nil {
				if err := mergeRunConfigHTTPOptions(req.Config, runHTTP); err != nil {
					yield(nil, fmt.Errorf("clone run HTTP options: %w", err))
					return
				}
			}
			if labels := runLabelsFor(state.Model, rc.Labels); len(labels) > 0 {
				if req.Config.Labels == nil {
					req.Config.Labels = make(map[string]string, len(labels))
				}
				maps.Copy(req.Config.Labels, labels)
			}
		}

		// Set OutputSchema directly if no tools are present or native combo support exists.
		// Otherwise, OutputSchemaRequestProcessor will be used to provide a tool-based workaround.
		//
		// Task-mode agents skip OutputSchema configuration entirely:
		// structured output for tasks is collected via the FinishTaskTool's
		// declaration (the model emits the value inside the finish_task
		// FC args, not as a structured text response).
		if state.Mode != ModeTask {
			schema, err := outputSchemaFor(ctx, state)
			if err != nil {
				yield(nil, fmt.Errorf("clone output schema: %w", err))
				return
			}
			if schema != nil && !needOutputSchemaProcessor(state) {
				req.Config.ResponseSchema = schema
				req.Config.ResponseMIMEType = "application/json"
			}
		}

		// TODO: missing features
		//  populate LLMRequest LiveConnectConfig setting
	}
}

// runHTTPOptionsFor returns the part of the run's HTTP options opts to merge
// into a request for llm: all of opts, or what llm keeps of them as a
// model.RunHTTPOptionsFilter.
func runHTTPOptionsFor(llm model.LLM, opts *genai.HTTPOptions) *genai.HTTPOptions {
	if opts == nil {
		return nil
	}
	if f, ok := llm.(model.RunHTTPOptionsFilter); ok {
		return f.RunHTTPOptions(opts)
	}
	return opts
}

// runLabelsFor returns the run's labels to merge into a request for llm: all
// of *labels, or what llm keeps of them as a model.RunLabelsFilter. It returns
// nil for nil labels.
func runLabelsFor(llm model.LLM, labels *map[string]string) map[string]string {
	if labels == nil {
		return nil
	}
	if f, ok := llm.(model.RunLabelsFilter); ok {
		return f.RunLabels(*labels)
	}
	return *labels
}

// mergeRunConfigHTTPOptions merges the invocation's RunConfig.HTTPOptions into
// cfg.HTTPOptions, following adk-python's _merge_run_config_http_options
// (flows/llm_flows/basic.py:36-60). cfg must be a per-request copy.
// If runHTTP cannot be copied, it returns an error and leaves cfg unchanged.
//
// When the agent sets no HTTPOptions, the request gets a copy of runHTTP,
// BaseURL and APIVersion included. Otherwise only the request-time fields
// (Headers, Timeout, RetryOptions, ExtraBody) are merged, and the agent's
// BaseURL and APIVersion stay: adk-python drops runHTTP's BaseURL and
// APIVersion in that case, and ADK keeps that behavior.
func mergeRunConfigHTTPOptions(cfg *genai.GenerateContentConfig, runHTTP *genai.HTTPOptions) error {
	options, err := clone(runHTTP)
	if err != nil {
		return err
	}
	if cfg.HTTPOptions == nil {
		options.Headers = canonicalizeHeaders(options.Headers)
		cfg.HTTPOptions = options
		return nil
	}
	cfg.HTTPOptions.Headers = canonicalizeHeaders(cfg.HTTPOptions.Headers)
	if len(options.Headers) > 0 {
		if cfg.HTTPOptions.Headers == nil {
			cfg.HTTPOptions.Headers = make(http.Header, len(options.Headers))
		}
		for k, vals := range options.Headers {
			cfg.HTTPOptions.Headers[http.CanonicalHeaderKey(k)] = vals
		}
	}
	if options.Timeout != nil {
		cfg.HTTPOptions.Timeout = options.Timeout
	}
	if options.RetryOptions != nil {
		cfg.HTTPOptions.RetryOptions = options.RetryOptions
	}
	if options.ExtraBody != nil {
		cfg.HTTPOptions.ExtraBody = options.ExtraBody
	}
	return nil
}

// canonicalizeHeaders returns a copy of h with every name in
// http.CanonicalHeaderKey form, so names that differ only in case collapse to
// one header. It returns nil for nil.
func canonicalizeHeaders(h http.Header) http.Header {
	if h == nil {
		return nil
	}
	out := make(http.Header, len(h))
	for k, vals := range h {
		out[http.CanonicalHeaderKey(k)] = slices.Clone(vals)
	}
	return out
}

// CloneGenerateContentConfig copies cfg's data containers recursively, including
// values held in interfaces. A nil cfg produces a nil copy. Values with
// unexported fields in empty interfaces may become JSON snapshots, changing
// their dynamic Go type. Reflective copying returns an error on cycles or
// excessive nesting. JSON snapshots use JSON serialization.
func CloneGenerateContentConfig(cfg *genai.GenerateContentConfig) (*genai.GenerateContentConfig, error) {
	return clone(cfg)
}
