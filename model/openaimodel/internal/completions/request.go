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
	"errors"
	"fmt"
	"slices"
	"strings"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/packages/param"
	oaishared "github.com/openai/openai-go/v3/shared"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/llminternal/converters"
	"google.golang.org/adk/v2/internal/typeutil"
	"google.golang.org/adk/v2/model"

	"google.golang.org/adk/v2/model/openaimodel/internal/shared"
)

// The message roles Chat Completions accepts from a caller. The tool role is
// absent on purpose: it comes from a function response, never from a content
// role.
const (
	roleUser      = "user"
	roleAssistant = "assistant"
	roleSystem    = "system"
	roleDeveloper = "developer"
)

// buildParams converts a generic LLMRequest into Chat Completions request
// params.
func buildParams(modelName string, req *model.LLMRequest) (openai.ChatCompletionNewParams, error) {
	if req == nil {
		return openai.ChatCompletionNewParams{}, shared.ErrRequestNil
	}

	params := openai.ChatCompletionNewParams{Model: modelName}
	if req.Model != "" {
		params.Model = req.Model
	}

	messages, err := convertContents(req.Contents)
	if err != nil {
		return openai.ChatCompletionNewParams{}, err
	}
	if len(messages) == 0 {
		return openai.ChatCompletionNewParams{}, shared.ErrNoContents
	}
	params.Messages = messages

	// Runs after the messages exist, because the system instruction joins them
	// as the first one rather than as a field of its own.
	if err := applyGenerationConfig(&params, req.Config); err != nil {
		return openai.ChatCompletionNewParams{}, err
	}

	tools, err := convertTools(req.Config)
	if err != nil {
		return openai.ChatCompletionNewParams{}, err
	}
	if len(tools) > 0 {
		params.Tools = tools
	}

	if cfg := req.Config; cfg != nil && cfg.ToolConfig != nil {
		choice, err := convertToolChoice(cfg.ToolConfig)
		if err != nil {
			return openai.ChatCompletionNewParams{}, err
		}
		// Only alongside tools: the API rejects a tool_choice sent without
		// them, "none" included, so a turn whose toolset came up empty would
		// fail. adk-python's LiteLLM path drops it in the same case.
		if choice != nil && len(tools) > 0 {
			params.ToolChoice = *choice
		}
	}

	return params, nil
}

// convertContents converts ADK contents into a Chat Completions message
// list. One content can produce several messages, because a tool result is a
// message of its own rather than a part of the turn that carried it.
func convertContents(contents []*genai.Content) ([]openai.ChatCompletionMessageParamUnion, error) {
	var (
		messages []openai.ChatCompletionMessageParamUnion
		tracker  shared.CallTracker
	)
	for _, content := range contents {
		if content == nil || len(content.Parts) == 0 {
			continue
		}
		converted, err := convertContent(content, &tracker)
		if err != nil {
			return nil, err
		}
		messages = append(messages, converted...)
	}
	return messages, nil
}

// appendContinuation appends a user message with
// converters.ContinuationPrompt when messages end on an assistant message, so
// the model is asked to continue rather than handed a conversation it has
// already answered. It runs on the converted messages, so a model turn whose
// parts were all dropped does not count. adk-python appends the same turn
// (models/lite_llm.py, via BaseLlm._maybe_append_user_content).
func appendContinuation(messages []openai.ChatCompletionMessageParamUnion) []openai.ChatCompletionMessageParamUnion {
	if len(messages) == 0 || messages[len(messages)-1].OfAssistant == nil {
		return messages
	}
	return append(messages, openai.UserMessage(converters.ContinuationPrompt))
}

// convertContent converts one content into the messages it becomes: a tool
// message per function response, then at most one message for the rest.
func convertContent(content *genai.Content, tracker *shared.CallTracker) ([]openai.ChatCompletionMessageParamUnion, error) {
	role, err := normalizeRole(genai.Role(content.Role))
	if err != nil {
		return nil, err
	}

	var (
		messages []openai.ChatCompletionMessageParamUnion
		texts    []string
		calls    []openai.ChatCompletionMessageToolCallUnionParam
		// pieces holds the turn's text and media in arrival order, because a
		// user message that carries media is a list of parts and "describe
		// this:" has to stay ahead of the image it introduces. texts is the
		// same text without the media, for the turns that stay a plain string.
		pieces   []contentPiece
		hasMedia bool
	)
	for _, part := range content.Parts {
		if part == nil {
			continue
		}
		// Checked first, so a field this package cannot send is named even when
		// text or a call on the same part would otherwise carry it out unnoticed.
		// Media is excluded from the report because it is emitted below.
		if field := shared.UnsupportedPayload(part, shared.PartFieldMedia, shared.PartFieldCodeExecution); field != "" {
			return nil, fmt.Errorf("openai: unsupported content part: %s", field)
		}
		// Code execution has no wire field here. It goes out as the same
		// fenced text the Responses path sends, so a Gemini turn replayed
		// into this conversation is not dropped.
		codeText := shared.CodeExecutionText(part)
		// Classified before any of the part is emitted, so media that cannot be
		// labeled fails the request instead of leaving with the text beside it.
		media, err := shared.ClassifyMedia(part)
		if err != nil {
			return nil, err
		}
		if len(media) > 0 && part.FunctionResponse != nil {
			// A tool message carries text only, so the media would be dropped
			// without a word.
			return nil, fmt.Errorf("openai: media on a function response part is not supported: %s", media[0].MIMEType)
		}
		// Text is read apart from a call or a response because one part can
		// carry both. Reasoning and signatures are dropped, as on the Responses
		// path: Chat Completions has no field for either.
		sendText := part.Text != "" && !part.Thought
		if sendText {
			texts = append(texts, part.Text)
			pieces = append(pieces, contentPiece{text: part.Text})
		}
		if codeText != "" {
			texts = append(texts, codeText)
			pieces = append(pieces, contentPiece{text: codeText})
		}
		for i := range media {
			pieces = append(pieces, contentPiece{media: &media[i]})
			hasMedia = true
		}
		switch {
		case part.FunctionCall != nil:
			call, err := newToolCall(tracker, part.FunctionCall)
			if err != nil {
				return nil, err
			}
			calls = append(calls, *call)
		case part.FunctionResponse != nil:
			msg, err := newToolMessage(tracker, part.FunctionResponse)
			if err != nil {
				return nil, err
			}
			messages = append(messages, *msg)
		case !sendText && codeText == "" && len(media) == 0 && !shared.ReplayedReasoning(part):
			return nil, errors.New("openai: unsupported content part: carries nothing to send")
		}
	}
	if len(calls) > 0 && role != roleAssistant {
		// Only an assistant message carries tool calls, and dropping them would
		// leave their results answering calls the request never made.
		return nil, fmt.Errorf("openai: function call in a %s turn: only model turns can carry calls", role)
	}
	if hasMedia {
		userMsg, err := newMediaMessage(role, pieces)
		if err != nil {
			return nil, err
		}
		return append(messages, *userMsg), nil
	}

	text := joinText(texts)
	switch {
	case role == roleAssistant:
		if text == "" && len(calls) == 0 {
			break
		}
		msg := openai.ChatCompletionAssistantMessageParam{ToolCalls: calls}
		if text != "" {
			msg.Content.OfString = param.NewOpt(text)
		}
		messages = append(messages, openai.ChatCompletionMessageParamUnion{OfAssistant: &msg})
	case text == "":
	case role == roleSystem:
		messages = append(messages, openai.SystemMessage(text))
	case role == roleDeveloper:
		messages = append(messages, openai.DeveloperMessage(text))
	default:
		messages = append(messages, openai.UserMessage(text))
	}
	return messages, nil
}

// contentPiece is one piece of a message, held in the order it arrived: either
// text or a classified media value, never both.
type contentPiece struct {
	text  string
	media *shared.Media
}

// newMediaMessage builds the user message for a turn that carries media. Only a
// user message can: an assistant message's content is text or a refusal, and a
// system or developer message's is text, so media in those turns is refused
// rather than dropped.
func newMediaMessage(role string, pieces []contentPiece) (*openai.ChatCompletionMessageParamUnion, error) {
	parts := make([]openai.ChatCompletionContentPartUnionParam, 0, len(pieces))
	for _, piece := range pieces {
		if piece.media == nil {
			if strings.TrimSpace(piece.text) == "" {
				continue
			}
			parts = append(parts, openai.TextContentPart(piece.text))
			continue
		}
		switch role {
		case roleAssistant:
			return nil, fmt.Errorf("%w: %s", shared.ErrMediaOnAssistantTurn, piece.media.MIMEType)
		case roleSystem, roleDeveloper:
			return nil, fmt.Errorf("openai: media in a %s message is not supported: %s", role, piece.media.MIMEType)
		}
		part, err := newMediaPart(*piece.media)
		if err != nil {
			return nil, err
		}
		parts = append(parts, part)
	}
	msg := openai.UserMessage(parts)
	return &msg, nil
}

// imageInputDetail is the detail level every image input carries, named rather
// than left to the server's default so that the request says what was meant.
// genai.Part.MediaResolution is the caller's way to ask for a level, and it is
// refused while media is sent rather than mapped onto this field; see
// shared.UnsupportedPayload.
const imageInputDetail = "auto"

// newMediaPart builds the content part for one classified media value. The kind
// picks the wire field and the source picks how that field names the bytes.
// Errors name the kind and the source and never the URI, which can be a
// presigned URL.
//
// adk-python's Chat Completions converter uses image_url for the inline blobs
// it emits, regardless of MIME type, and drops FileData with non-HTTP URIs.
// This converter uses the declared media kind and rejects unsupported sources
// so files are not mislabeled as images or silently lost.
func newMediaPart(m shared.Media) (openai.ChatCompletionContentPartUnionParam, error) {
	switch m.Kind {
	case shared.MediaKindImage:
		image := openai.ChatCompletionContentPartImageImageURLParam{Detail: imageInputDetail}
		switch m.Source {
		case shared.MediaSourceData:
			image.URL = m.DataURL()
		case shared.MediaSourceURL:
			image.URL = m.URL
		default:
			// image_url has no field for an uploaded file's id.
			return openai.ChatCompletionContentPartUnionParam{}, fmt.Errorf("openai: unsupported media source for an image on Chat Completions: %s", m.Source)
		}
		return openai.ImageContentPart(image), nil
	case shared.MediaKindFile:
		file := openai.ChatCompletionContentPartFileFileParam{}
		switch m.Source {
		case shared.MediaSourceData:
			file.FileData = param.NewOpt(m.DataURL())
			if m.Filename != "" {
				file.Filename = param.NewOpt(m.Filename)
			}
		case shared.MediaSourceFileID:
			file.FileID = param.NewOpt(m.FileID)
		default:
			// The file part has file_data and file_id and no location to fetch.
			return openai.ChatCompletionContentPartUnionParam{}, fmt.Errorf("openai: unsupported media source for a file on Chat Completions: %s", m.Source)
		}
		return openai.FileContentPart(file), nil
	default:
		// Audio and video are labeled by the classifier and refused here, as on
		// the Responses endpoint.
		return openai.ChatCompletionContentPartUnionParam{}, fmt.Errorf("%w: %s", shared.ErrUnsupportedMIMEType, m.MIMEType)
	}
}

// normalizeRole maps a genai content role onto a Chat Completions message role. The
// system and developer roles survive rather than folding into user, which is
// what adk-python's LiteLLM path does, because Chat Completions has both.
func normalizeRole(role genai.Role) (string, error) {
	switch role {
	case "", genai.RoleUser:
		return roleUser, nil
	case genai.RoleModel:
		return roleAssistant, nil
	case roleSystem:
		return roleSystem, nil
	case roleDeveloper:
		return roleDeveloper, nil
	default:
		return "", fmt.Errorf("openai: unsupported role %q", role)
	}
}

// joinText flattens a turn's text parts into the one string a Chat
// Completions message carries, dropping parts holding only whitespace.
func joinText(texts []string) string {
	var b strings.Builder
	for _, text := range texts {
		if strings.TrimSpace(text) == "" {
			continue
		}
		if b.Len() > 0 {
			b.WriteString("\n")
		}
		b.WriteString(text)
	}
	return b.String()
}

// newToolCall converts a function call into the tool call an assistant
// message carries.
func newToolCall(tracker *shared.CallTracker, fc *genai.FunctionCall) (*openai.ChatCompletionMessageToolCallUnionParam, error) {
	if fc.Name == "" {
		return nil, shared.ErrFunctionCallMissingName
	}
	callID := tracker.TakeCallID(fc)
	args, err := shared.MarshalFunctionArgs(fc.Args)
	if err != nil {
		return nil, err
	}
	return &openai.ChatCompletionMessageToolCallUnionParam{
		OfFunction: &openai.ChatCompletionMessageFunctionToolCallParam{
			ID: callID,
			Function: openai.ChatCompletionMessageFunctionToolCallFunctionParam{
				Name:      fc.Name,
				Arguments: args,
			},
		},
	}, nil
}

// newToolMessage converts a function response into the tool-role message
// that answers its call.
func newToolMessage(tracker *shared.CallTracker, fr *genai.FunctionResponse) (*openai.ChatCompletionMessageParamUnion, error) {
	callID, err := tracker.ResolveResponseID(fr)
	if err != nil {
		return nil, err
	}
	payload, err := typeutil.MarshalJSONNoHTMLEscape(fr.Response)
	if err != nil {
		return nil, fmt.Errorf("openai: marshal function response: %w", err)
	}
	msg := openai.ToolMessage(string(payload), callID)
	return &msg, nil
}

// serviceTiers maps genai's processing tiers onto the Chat Completions
// equivalents, reading an unspecified tier the way the Responses path does.
var serviceTiers = map[genai.ServiceTier]openai.ChatCompletionNewParamsServiceTier{
	genai.ServiceTierUnspecified: openai.ChatCompletionNewParamsServiceTierDefault,
	genai.ServiceTierStandard:    openai.ChatCompletionNewParamsServiceTierDefault,
	genai.ServiceTierFlex:        openai.ChatCompletionNewParamsServiceTierFlex,
	genai.ServiceTierPriority:    openai.ChatCompletionNewParamsServiceTierPriority,
}

// supportedConfigFields adds the fields only Chat Completions can express to the
// ones both endpoints support, so this endpoint does not refuse them.
var supportedConfigFields = append(slices.Clone(shared.SupportedConfigFields),
	"StopSequences", "PresencePenalty", "FrequencyPenalty", "Seed")

// applyGenerationConfig translates the generation config onto Chat
// Completions params. Stop sequences, the penalties and seed are translated
// here and rejected on the Responses path, because only this endpoint has them.
func applyGenerationConfig(params *openai.ChatCompletionNewParams, cfg *genai.GenerateContentConfig) error {
	if cfg == nil {
		return nil
	}
	if cfg.Temperature != nil {
		params.Temperature = param.NewOpt(float64(*cfg.Temperature))
	}
	if cfg.TopP != nil {
		params.TopP = param.NewOpt(float64(*cfg.TopP))
	}
	if cfg.TopK != nil {
		// Chat Completions has no top_k either, and forwarding it would trade a
		// clear error for a field the provider ignores.
		return shared.ErrTopKNotSupported
	}
	if cfg.MaxOutputTokens > 0 {
		params.MaxCompletionTokens = param.NewOpt(int64(cfg.MaxOutputTokens))
	}
	if len(cfg.StopSequences) > 0 {
		// Sent whatever its length: OpenAI documents a limit of four, but
		// compatible providers differ, and a 400 naming the field diagnoses it
		// better than a guess made here.
		params.Stop = openai.ChatCompletionNewParamsStopUnion{OfStringArray: cfg.StopSequences}
	}
	if cfg.CandidateCount > 1 {
		// The API has "n", but a genai response carries one candidate and the
		// rest of this package assumes it.
		return shared.ErrMultipleCandidatesNotSupported
	}
	if cfg.FrequencyPenalty != nil {
		params.FrequencyPenalty = param.NewOpt(float64(*cfg.FrequencyPenalty))
	}
	if cfg.PresencePenalty != nil {
		params.PresencePenalty = param.NewOpt(float64(*cfg.PresencePenalty))
	}
	if cfg.Seed != nil {
		params.Seed = param.NewOpt(int64(*cfg.Seed))
	}
	if cfg.ResponseLogprobs {
		// top_logprobs is refused without this, so it is set whenever logprobs
		// are asked for at all.
		params.Logprobs = param.NewOpt(true)
		if cfg.Logprobs != nil {
			params.TopLogprobs = param.NewOpt(int64(*cfg.Logprobs))
		}
	}
	if cfg.SystemInstruction != nil {
		inst, err := shared.FlattenContentText(cfg.SystemInstruction)
		if err != nil {
			return fmt.Errorf("openai: system instruction: %w", err)
		}
		if inst != "" {
			// There is no instructions field here, so the instruction leads the
			// conversation as a system message.
			params.Messages = append([]openai.ChatCompletionMessageParamUnion{openai.SystemMessage(inst)}, params.Messages...)
		}
	}
	if cfg.ResponseMIMEType != "" && cfg.ResponseMIMEType != "text/plain" && cfg.ResponseMIMEType != "application/json" {
		return fmt.Errorf("%w: %s", shared.ErrUnsupportedMIMEType, cfg.ResponseMIMEType)
	}
	if cfg.ResponseMIMEType == "application/json" || cfg.ResponseSchema != nil || cfg.ResponseJsonSchema != nil {
		format, err := newResponseFormat(cfg)
		if err != nil {
			return err
		}
		params.ResponseFormat = *format
	}
	if shared.HasUnsupportedLabels(cfg.Labels) {
		return shared.ErrLabelsNotSupported
	}
	if cfg.SafetySettings != nil {
		return shared.ErrSafetySettingsNotSupported
	}
	// IncludeThoughts is accepted and ignored: this endpoint has no reasoning
	// summary to ask for, and refusing it would break a config that works
	// against Responses.
	effort, err := shared.ReasoningEffortFor(cfg.ThinkingConfig)
	if err != nil {
		return err
	}
	params.ReasoningEffort = effort
	if cfg.ServiceTier != "" {
		tier, ok := serviceTiers[cfg.ServiceTier]
		if !ok {
			return fmt.Errorf("%w: ServiceTier %q", shared.ErrUnsupportedConfigField, cfg.ServiceTier)
		}
		params.ServiceTier = tier
	}
	if err := shared.RejectUntranslatableValues(cfg); err != nil {
		return err
	}
	// Last, so the named errors above win when a caller sets both.
	return shared.RejectUnsupportedConfigFields(cfg, supportedConfigFields)
}

// newResponseFormat builds the response_format Chat Completions takes,
// carrying the same schema the Responses path puts under text.format.
func newResponseFormat(cfg *genai.GenerateContentConfig) (*openai.ChatCompletionNewParamsResponseFormatUnion, error) {
	if cfg.ResponseSchema == nil && cfg.ResponseJsonSchema == nil {
		obj := oaishared.NewResponseFormatJSONObjectParam()
		return &openai.ChatCompletionNewParamsResponseFormatUnion{OfJSONObject: &obj}, nil
	}
	var (
		schema map[string]any
		err    error
	)
	if cfg.ResponseJsonSchema != nil {
		schema, err = shared.NormalizeResponseSchema(cfg.ResponseJsonSchema)
	} else {
		schema, err = shared.SchemaToMap(cfg.ResponseSchema)
	}
	if err != nil {
		return nil, err
	}
	shared.EnforceStrictOpenAISchema(schema)
	return &openai.ChatCompletionNewParamsResponseFormatUnion{
		OfJSONSchema: &oaishared.ResponseFormatJSONSchemaParam{
			JSONSchema: oaishared.ResponseFormatJSONSchemaJSONSchemaParam{
				Name:   shared.ResponseFormatName(cfg.ResponseSchema),
				Schema: schema,
				Strict: param.NewOpt(true),
			},
		},
	}, nil
}
