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
	"fmt"
	"iter"
	"maps"
	"net/http"
	"reflect"
	"slices"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/llminternal/googlellm"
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

		req.Config = clone(state.GenerateContentConfig)
		if req.Config == nil {
			req.Config = &genai.GenerateContentConfig{}
		}

		if rc := ctx.RunConfig(); rc != nil {
			if runHTTP := runHTTPOptionsFor(state.Model, rc.HTTPOptions); runHTTP != nil {
				mergeRunConfigHTTPOptions(req.Config, runHTTP)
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
		if state.Mode != ModeTask && liveSettingsFrom(ctx, f) == nil {
			if schema := outputSchemaFor(ctx, state); schema != nil && !needOutputSchemaProcessor(state) {
				req.Config.ResponseSchema = schema
				req.Config.ResponseMIMEType = "application/json"
			}
		}

		if live := liveSettingsFrom(ctx, f); live != nil {
			modelName := req.Model
			if f.Model != nil {
				modelName = f.Model.Name()
			}
			req.LiveConnectConfig = newLiveConnectConfig(live, req.Config, modelName)
		}
	}
}

type liveSettingsKey struct{ flow *Flow }

func withLiveSettings(ctx agent.InvocationContext, f *Flow, live *agent.LiveRunConfig) agent.InvocationContext {
	return ctx.WithContext(context.WithValue(ctx, liveSettingsKey{flow: f}, live))
}

func liveSettingsFrom(ctx context.Context, f *Flow) *agent.LiveRunConfig {
	live, _ := ctx.Value(liveSettingsKey{flow: f}).(*agent.LiveRunConfig)
	return live
}

func newLiveConnectConfig(live *agent.LiveRunConfig, cfg *genai.GenerateContentConfig, modelName string) *genai.LiveConnectConfig {
	live = CloneLiveRunConfig(live)
	if live == nil {
		live = &agent.LiveRunConfig{}
	}
	if cfg == nil {
		cfg = &genai.GenerateContentConfig{}
	}
	lcc := &genai.LiveConnectConfig{
		ResponseModalities:       live.ResponseModalities,
		SpeechConfig:             live.SpeechConfig,
		SessionResumption:        live.SessionResumption,
		InputAudioTranscription:  resolveAudioTranscription(live.InputAudioTranscription, live.DisableInputAudioTranscription),
		OutputAudioTranscription: resolveAudioTranscription(live.OutputAudioTranscription, live.DisableOutputAudioTranscription),
		RealtimeInputConfig:      live.RealtimeInputConfig,
		ContextWindowCompression: live.ContextWindowCompression,
		ExplicitVADSignal:        live.ExplicitVADSignal,
		AvatarConfig:             live.AvatarConfig,
		TranslationConfig:        live.TranslationConfig,
		Temperature:              clone(cfg.Temperature),
		TopP:                     clone(cfg.TopP),
		TopK:                     clone(cfg.TopK),
		MaxOutputTokens:          cfg.MaxOutputTokens,
		Seed:                     clone(cfg.Seed),
		MediaResolution:          cfg.MediaResolution,
	}
	if !googlellm.IsGemini3xLive(modelName) {
		if live.EnableAffectiveDialog {
			lcc.EnableAffectiveDialog = new(true)
		} else if live.EnableAffectiveDialogSet {
			lcc.EnableAffectiveDialog = new(false)
		}
		lcc.Proactivity = live.Proactivity
	}
	return lcc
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
// (flows/llm_flows/basic.py:36-60). cfg must be a per-request copy; runHTTP is
// never written, and nothing mutable from it is shared with cfg.
//
// When the agent sets no HTTPOptions, the request gets a copy of runHTTP,
// BaseURL and APIVersion included. Otherwise only the request-time fields
// (Headers, Timeout, RetryOptions, ExtraBody) are merged, and the agent's
// BaseURL and APIVersion stay: adk-python drops runHTTP's BaseURL and
// APIVersion in that case, and ADK keeps that behavior.
func mergeRunConfigHTTPOptions(cfg *genai.GenerateContentConfig, runHTTP *genai.HTTPOptions) {
	if cfg.HTTPOptions == nil {
		cfg.HTTPOptions = clone(runHTTP)
		cfg.HTTPOptions.Headers = canonicalizeHeaders(cfg.HTTPOptions.Headers)
		return
	}
	cfg.HTTPOptions.Headers = canonicalizeHeaders(cfg.HTTPOptions.Headers)
	if len(runHTTP.Headers) > 0 {
		if cfg.HTTPOptions.Headers == nil {
			cfg.HTTPOptions.Headers = make(http.Header, len(runHTTP.Headers))
		}
		for k, vals := range runHTTP.Headers {
			cfg.HTTPOptions.Headers[http.CanonicalHeaderKey(k)] = slices.Clone(vals)
		}
	}
	if runHTTP.Timeout != nil {
		cfg.HTTPOptions.Timeout = clone(runHTTP.Timeout)
	}
	if runHTTP.RetryOptions != nil {
		cfg.HTTPOptions.RetryOptions = clone(runHTTP.RetryOptions)
	}
	if runHTTP.ExtraBody != nil {
		cfg.HTTPOptions.ExtraBody = clone(runHTTP.ExtraBody)
	}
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

// CloneGenerateContentConfig returns a copy of cfg, or nil for nil, so callers
// can set per-request fields without mutating the shared value. It makes the
// same copy basicRequestProcessor makes for every agent request: pointers,
// slices, maps, and struct fields are copied recursively, while values held in
// interface-typed fields, such as HTTPOptions.ExtraBody entries or
// ResponseJsonSchema, remain shared with cfg. A time.Time, such as those of a
// Google Search TimeRangeFilter, is copied by value.
func CloneGenerateContentConfig(cfg *genai.GenerateContentConfig) *genai.GenerateContentConfig {
	return clone(cfg)
}

// clone returns a deep copy of the src.
// NOTE: this panics on a struct with unexported fields that it walks into,
// other than a time.Time. A value held in an interface is not walked.
func clone[M any](src M) M {
	val := reflect.ValueOf(src)

	// Handle nil pointers
	if val.Kind() == reflect.Pointer && val.IsNil() {
		var zero M
		return zero
	}

	srcIsPointer := val.Kind() == reflect.Pointer

	// Dereference pointer to get the underlying value
	if srcIsPointer {
		val = val.Elem()
	}

	// Create a new instance of the same type
	newVal := reflect.New(val.Type()).Elem()

	// Recursively copy fields
	deepCopy(val, newVal)

	// Return as the original type
	if srcIsPointer {
		return newVal.Addr().Interface().(M)
	}
	return newVal.Interface().(M)
}

// deepCopy copies src to dst using reflect. dst must be settable and hold
// either the zero value of src's type or a shallow copy of src. Structs,
// pointers, slices and maps are copied recursively; values of every other
// kind, including interfaces and arrays, are assigned, so what an interface
// holds stays shared. A time.Time is assigned too: its fields are
// unexported, and the time package intends it to be copied by value.
//
// It writes into dst in place and copies slices of assigned kinds, such as
// []byte, with one reflect.Copy, so it allocates only the pointers, slices
// and maps of the copy, not a temporary per field, element or byte.
func deepCopy(src, dst reflect.Value) {
	switch src.Kind() {
	case reflect.Struct:
		// Assign every field, then replace the ones that need a deep copy.
		dst.Set(src)
		if src.Type() == timeType {
			return
		}
		for i := range src.NumField() {
			// dst is settable, so its field is settable exactly when the
			// field is exported.
			field := dst.Field(i)
			if !field.CanSet() {
				t := src.Type()
				panic(fmt.Sprintf("deepCopy: unexported field %q in type %q", t.Field(i).Name, t.Name()))
			}
			if !assignedKind(field.Kind()) {
				deepCopy(src.Field(i), field)
			}
		}
	case reflect.Slice:
		if src.IsNil() {
			return
		}
		s := reflect.MakeSlice(src.Type(), src.Len(), src.Cap())
		if assignedKind(src.Type().Elem().Kind()) {
			reflect.Copy(s, src)
		} else {
			for i := range src.Len() {
				deepCopy(src.Index(i), s.Index(i))
			}
		}
		dst.Set(s)
	case reflect.Map:
		if src.IsNil() {
			return
		}
		t := src.Type()
		m := reflect.MakeMapWithSize(t, src.Len())
		// Copies of the key and value of each entry; SetMapIndex stores
		// its own copies of them, so they are reused.
		key, val := reflect.New(t.Key()).Elem(), reflect.New(t.Elem()).Elem()
		deepKey, deepVal := !assignedKind(t.Key().Kind()), !assignedKind(t.Elem().Kind())
		var iter reflect.MapIter
		iter.Reset(src)
		for iter.Next() {
			if deepKey {
				key.SetZero()
				deepCopy(iter.Key(), key)
			} else {
				key.SetIterKey(&iter)
			}
			if deepVal {
				val.SetZero()
				deepCopy(iter.Value(), val)
			} else {
				val.SetIterValue(&iter)
			}
			m.SetMapIndex(key, val)
		}
		dst.Set(m)
	case reflect.Pointer:
		if src.IsNil() {
			return
		}
		// Create a new pointer and deep copy the underlying value
		newPtr := reflect.New(src.Elem().Type())
		deepCopy(src.Elem(), newPtr.Elem())
		dst.Set(newPtr)
	default:
		// For basic types, direct assignment is sufficient
		dst.Set(src)
	}
}

// timeType is the one struct type with unexported fields that deepCopy
// assigns rather than walks.
var timeType = reflect.TypeFor[time.Time]()

// assignedKind reports whether deepCopy copies values of kind k by plain
// assignment.
func assignedKind(k reflect.Kind) bool {
	switch k {
	case reflect.Struct, reflect.Slice, reflect.Map, reflect.Pointer:
		return false
	}
	return true
}
