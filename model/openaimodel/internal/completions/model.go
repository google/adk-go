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

package completions

import (
	"context"
	"fmt"
	"iter"
	"slices"
	"time"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/packages/param"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/internal/llminternal/converters"
	"google.golang.org/adk/v2/internal/telemetry/genaiprovider"
	"google.golang.org/adk/v2/model"

	"google.golang.org/adk/v2/model/openaimodel/internal/shared"
)

// Model talks to the Chat Completions API, the surface OpenAI-compatible
// third-party providers implement. It is what openaimodel.NewModel returns for
// a ClientConfig whose API is openaimodel.APIChatCompletions.
type Model struct {
	client *openai.Client
	name   string
	caps   model.Capabilities
}

// Name returns the model name a request is sent with when it does not name
// one itself.
func (m *Model) Name() string { return m.name }

func (m *Model) Capabilities() model.Capabilities {
	return m.caps
}

// RunHTTPOptions returns the fields of a run's HTTP options the Chat Completions
// endpoint accepts; see shared.RunHTTPOptions.
func (m *Model) RunHTTPOptions(opts *genai.HTTPOptions) *genai.HTTPOptions {
	return shared.RunHTTPOptions(opts)
}

// RunLabels returns no labels, because the Chat Completions API has no request
// labels. The agent flow therefore merges none of a run's labels into a
// request (see agent.RunConfig.Labels).
func (m *Model) RunLabels(map[string]string) map[string]string { return nil }

// GenerateContent converts a generic LLMRequest into a Chat Completions request
// and calls the API, streaming or not.
func (m *Model) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	if req == nil {
		return shared.SingleErrorSequence(shared.ErrRequestNil)
	}
	params, err := buildParams(m.name, req)
	if err != nil {
		return shared.SingleErrorSequence(err)
	}
	params.Messages = appendContinuation(params.Messages)
	timeout := shared.RequestTimeout(req.Config)
	if stream {
		return m.generateStream(ctx, params, timeout)
	}
	return m.generate(ctx, params, timeout)
}

// generate runs one blocking Chat Completions call.
func (m *Model) generate(ctx context.Context, params openai.ChatCompletionNewParams, timeout time.Duration) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		// Shadowed, not reassigned: the closure captures ctx by reference, so
		// assigning to it would leave a second range over this sequence
		// starting from the deadline the first one already canceled.
		ctx := ctx
		if timeout > 0 {
			var cancel context.CancelFunc
			ctx, cancel = context.WithTimeout(ctx, timeout)
			defer cancel()
		}
		resp, err := m.client.Chat.Completions.New(ctx, params)
		if err != nil {
			yield(nil, fmt.Errorf("openai: call failed: %w", err))
			return
		}
		genaiResp, err := convertCompletion(resp)
		if err != nil {
			yield(nil, err)
			return
		}
		traceInvalidUsage(ctx, resp.Usage)
		llmResp := converters.Genai2LLMResponse(genaiResp)
		attachMetadata(llmResp, resp)
		yield(llmResp, nil)
	}
}

// generateStream runs one streamed Chat Completions call, yielding a partial
// per delta and one final response built from the accumulated turn.
func (m *Model) generateStream(ctx context.Context, params openai.ChatCompletionNewParams, timeout time.Duration) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		ctx := ctx
		if timeout > 0 {
			var cancel context.CancelFunc
			ctx, cancel = context.WithTimeout(ctx, timeout)
			defer cancel()
		}
		// Chat Completions reports usage on a streamed turn only when asked, so
		// a streamed turn would otherwise account for nothing.
		params.StreamOptions.IncludeUsage = param.NewOpt(true)

		stream := m.client.Chat.Completions.NewStreaming(ctx, params)
		defer func() { _ = stream.Close() }()

		aggregator := llminternal.NewStreamingResponseAggregator()
		translator := newStreamTranslator()

		for stream.Next() {
			genaiResp, err := translator.process(stream.Current())
			if err != nil {
				yield(nil, err)
				return
			}
			if genaiResp == nil {
				continue
			}
			for resp, err := range aggregator.ProcessResponse(ctx, genaiResp) {
				if err == nil {
					attachMetadata(resp, translator.completion())
				}
				if !yield(resp, err) {
					return
				}
			}
		}
		if err := stream.Err(); err != nil {
			yield(nil, err)
			return
		}

		final := aggregator.Close()
		completion := translator.completion()
		genaiResp, err := convertCompletion(completion)
		switch {
		case err == nil && !shared.CarriesContent(final):
			// The deltas contributed nothing that survived aggregation, which is
			// what a turn of nothing but tool calls looks like. The snapshot
			// holds the whole turn.
			final = converters.Genai2LLMResponse(genaiResp)
		case err == nil:
			// Only the snapshot states the turn's tool calls, so it replaces the
			// aggregate whenever it retains everything already streamed, and
			// otherwise the streamed text stands with the snapshot's calls added.
			content := genaiResp.Candidates[0].Content
			if shared.CompletedContentSupersedes(final.Content, content) {
				final.Content = content
			} else {
				kept, _, _ := shared.PartsWithoutCalls(final.Content)
				final.Content = &genai.Content{
					Role:  final.Content.Role,
					Parts: slices.Concat(kept, functionCallParts(content)),
				}
			}
		case shared.CarriesContent(final) && shared.IsEmptyOutput(err):
			// The snapshot holds nothing but the deltas produced a turn, so
			// report it rather than fail a call the model answered. An unusable
			// snapshot, such as a tool call whose arguments do not parse, fails
			// as blocking does: only it states the calls, so dropping one would
			// pass the turn off as whole.
		default:
			yield(nil, err)
			return
		}
		if final == nil {
			return
		}
		finalizeStreamResponse(ctx, final, completion, translator.usage)
		yield(final, nil)
	}
}

// functionCallParts returns the parts of content that carry a function call.
func functionCallParts(content *genai.Content) []*genai.Part {
	var calls []*genai.Part
	for _, part := range content.Parts {
		if part != nil && part.FunctionCall != nil {
			calls = append(calls, part)
		}
	}
	return calls
}

// finalizeStreamResponse closes out a streamed turn. Deltas carry no finish
// reason or usage, so this is the one response that reports them: the finish
// reason from the accumulated snapshot, and usage from the latest report, if
// any arrived.
func finalizeStreamResponse(ctx context.Context, final *model.LLMResponse, completion *openai.ChatCompletion, usage *openai.CompletionUsage) {
	final.TurnComplete = true
	// A provider that ignores stream_options reports no usage, and zeros would
	// say a turn that did real work cost nothing; the Responses path leaves
	// usage unset in the same case.
	final.UsageMetadata = nil
	if usage != nil {
		final.UsageMetadata = convertUsage(*usage)
		traceInvalidUsage(ctx, *usage)
	}
	if completion == nil {
		return
	}
	attachMetadata(final, completion)
	if completion.Model != "" {
		final.ModelVersion = completion.Model
	}
	if len(completion.Choices) == 0 {
		// Nothing said why the turn ended, and reading that as a clean stop
		// would have a caller that retries on anything but STOP accept a
		// partial answer as final.
		final.FinishReason = genai.FinishReasonUnspecified
		return
	}
	choice := completion.Choices[0]
	final.FinishReason = finishReason(choice.FinishReason)
	final.LogprobsResult = convertLogprobs(choice.Logprobs)
}

// attachMetadata records the response ID and model, under the same keys the
// Responses path uses. The model is a plain string here, which is what the key
// has always been documented to carry.
func attachMetadata(resp *model.LLMResponse, completion *openai.ChatCompletion) {
	if resp == nil || completion == nil || completion.ID == "" {
		return
	}
	if resp.CustomMetadata == nil {
		resp.CustomMetadata = map[string]any{}
	}
	resp.CustomMetadata["openai_response_id"] = completion.ID
	resp.CustomMetadata["openai_model"] = completion.Model
}

// New returns a Model talking to the Chat Completions API as modelName.
func New(client *openai.Client, modelName string, caps model.Capabilities) *Model {
	return &Model{client: client, name: modelName, caps: caps}
}

// OpenAIModel is a [Model] served by OpenAI's own endpoint.
type OpenAIModel struct {
	*Model
}

var _ genaiprovider.Reporter = OpenAIModel{}

// GenAIProvider returns openai.
func (OpenAIModel) GenAIProvider() genaiprovider.Name {
	return "openai"
}
