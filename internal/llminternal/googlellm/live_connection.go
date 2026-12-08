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

package googlellm

import (
	"context"
	"errors"
	"fmt"
	"log"
	"reflect"
	"slices"
	"strings"

	"github.com/gorilla/websocket"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
)

// LiveConnection wraps the underlying GenAI SDK live session.
type LiveConnection struct {
	// Using the correct Session type from the GenAI SDK.
	sdkSession *genai.Session

	modelName               string
	inputTranscriptionText  string
	outputTranscriptionText string
	lastGroundingMetadata   *genai.GroundingMetadata
	pendingText             string
	pendingIsThought        bool
	bufferedResponses       []*model.LLMResponse
}

var _ model.LiveConnection = (*LiveConnection)(nil)

// NewLiveConnection creates a new LiveConnection.
func NewLiveConnection(session *genai.Session, modelName string) *LiveConnection {
	return &LiveConnection{
		sdkSession: session,
		modelName:  modelName,
	}
}

// SendHistory sends the conversation history to prime the session.
func (c *LiveConnection) SendHistory(ctx context.Context, history []*genai.Content) error {
	if c == nil || c.sdkSession == nil {
		return model.ErrLiveConnectionClosed
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	// TODO: genai seems to be missing initial_history_in_client_content flag
	isGemini31 := strings.Contains(c.modelName, "gemini-3.1")
	if isGemini31 {
		log.Printf("skipping sending history for gemini 3.1\n") //nolint:forbidigo // pre-slog call site
		return nil
	}
	log.Printf("sending preprocessed content %d\n", len(history)) //nolint:forbidigo // pre-slog call site

	var filteredHistory []*genai.Content
	for _, content := range history {
		if content == nil {
			continue
		}
		var filteredParts []*genai.Part
		for _, part := range content.Parts {
			if part == nil {
				continue
			}
			if part.InlineData != nil && strings.HasPrefix(part.InlineData.MIMEType, "audio/") {
				continue
			}
			if IsInternalLiveArtifactPart(part) {
				continue
			}
			sendPart, ok := withoutThoughtSignature(part)
			if !ok {
				continue
			}
			filteredParts = append(filteredParts, sendPart)
		}
		if len(filteredParts) > 0 {
			filteredHistory = append(filteredHistory, &genai.Content{
				Parts: filteredParts,
				Role:  content.Role,
			})
		}
	}
	log.Printf("sending history: of size %d\n", len(filteredHistory)) //nolint:forbidigo // pre-slog call site
	turnComplete := len(filteredHistory) > 0 && filteredHistory[len(filteredHistory)-1].Role == "user"
	if len(filteredHistory) > 0 {
		err := c.sdkSession.SendClientContent(genai.LiveClientContentInput{
			Turns:        filteredHistory,
			TurnComplete: &turnComplete,
		})
		if err != nil {
			return fmt.Errorf("failed to send history: %w", err)
		}
	}

	return nil
}

// withoutThoughtSignature returns part without its thought signature, and
// false when nothing is left to send once the signature is gone.
//
// A thought signature is an opaque token that only the model which produced
// it can read back. History seeded from a text session carries the text
// model's signatures, and the Live API closes the connection with 1007
// ("PassbackContext should be decrypted before reaching here") when it is
// sent one. The part is copied so the session event keeps its signature for
// later text turns.
func withoutThoughtSignature(part *genai.Part) (*genai.Part, bool) {
	if len(part.ThoughtSignature) == 0 {
		return part, true
	}
	stripped := *part
	stripped.ThoughtSignature = nil
	// A signature can arrive on a part of its own, possibly marked as a
	// thought; without the signature such a part says nothing. Fields that
	// only describe other content do not keep the part alive either:
	// PartMetadata is the caller's bookkeeping (an empty map is not zero to
	// reflect, yet it encodes to nothing), and the media and speech settings
	// apply to text or media that the part does not carry.
	rest := stripped
	rest.Thought = false
	rest.PartMetadata = nil
	rest.VideoMetadata = nil
	rest.MediaResolution = nil
	rest.MediaProcessing = ""
	rest.SpeechMetadata = nil
	if reflect.ValueOf(rest).IsZero() {
		return nil, false
	}
	return &stripped, true
}

func allFunctionResponses(parts []*genai.Part) bool {
	if len(parts) == 0 {
		return false
	}
	for _, p := range parts {
		if p == nil || p.FunctionResponse == nil {
			return false
		}
	}
	return true
}

// SendContent sends unary content or function responses to the model.
// When partial is true and content does not consist solely of FunctionResponse
// parts, content is sent via SendClientContent with TurnComplete set to false.
func (c *LiveConnection) SendContent(ctx context.Context, content *genai.Content, partial bool) error {
	if c == nil || c.sdkSession == nil {
		return model.ErrLiveConnectionClosed
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if content == nil || len(content.Parts) == 0 {
		return fmt.Errorf("empty content")
	}

	if allFunctionResponses(content.Parts) {
		var functionResponses []*genai.FunctionResponse
		for _, part := range content.Parts {
			if part != nil && part.FunctionResponse != nil {
				functionResponses = append(functionResponses, part.FunctionResponse)
			}
		}
		err := c.sdkSession.SendToolResponse(genai.LiveToolResponseInput{
			FunctionResponses: functionResponses,
		})
		if err != nil {
			return fmt.Errorf("failed to send tool response: %w", err)
		}
		log.Printf("sending tool response\n") //nolint:forbidigo // pre-slog call site
	} else {
		if !partial && IsGemini3xLive(c.modelName) && len(content.Parts) == 1 && content.Parts[0] != nil && content.Parts[0].Text != "" {
			log.Printf("Attempting to send text via SendRealtimeInput\n") //nolint:forbidigo // pre-slog call site
			err := c.sdkSession.SendRealtimeInput(genai.LiveRealtimeInput{
				Text: content.Parts[0].Text,
			})
			if err != nil {
				return fmt.Errorf("failed to send realtime text: %w", err)
			}
			return nil
		}

		err := c.sdkSession.SendClientContent(genai.LiveClientContentInput{
			Turns:        []*genai.Content{content},
			TurnComplete: new(!partial),
		})
		if err != nil {
			return fmt.Errorf("failed to send content: %w", err)
		}
	}

	return nil
}

// SendRealtime sends real-time input (audio/video).
func (c *LiveConnection) SendRealtime(ctx context.Context, input any) error {
	if c == nil || c.sdkSession == nil {
		return model.ErrLiveConnectionClosed
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	switch v := input.(type) {
	case *genai.Blob:
		if v == nil {
			return errors.New("nil real-time blob")
		}
		if v.MIMEType == "" {
			// Detect PNG by signature: \x89PNG\r\n\x1a\n
			isPNG := len(v.Data) >= 8 &&
				v.Data[0] == 0x89 && v.Data[1] == 0x50 && v.Data[2] == 0x4E && v.Data[3] == 0x47 &&
				v.Data[4] == 0x0D && v.Data[5] == 0x0A && v.Data[6] == 0x1A && v.Data[7] == 0x0A

			blob := *v
			if isPNG {
				blob.MIMEType = "image/png"
			} else {
				blob.MIMEType = "audio/pcm"
			}
			v = &blob
		}

		if IsGemini3xLive(c.modelName) || isGemini35LiveTranslate(c.modelName) {
			if strings.HasPrefix(v.MIMEType, "image/") {
				return c.sdkSession.SendRealtimeInput(genai.LiveRealtimeInput{
					Video: v,
				})
			}
			// Everything else goes to the audio field, where genai rejects a type
			// other than audio/*. the Live API client drops such a blob with a warning; ADK has
			// no logger for library code yet, so the error goes to the caller.
			return c.sdkSession.SendRealtimeInput(genai.LiveRealtimeInput{
				Audio: v,
			})
		}

		return c.sdkSession.SendRealtimeInput(genai.LiveRealtimeInput{
			Media: v,
		})
	case *genai.ActivityStart:
		log.Printf("sending activity start\n") //nolint:forbidigo // pre-slog call site
		return c.sdkSession.SendRealtimeInput(genai.LiveRealtimeInput{
			ActivityStart: v,
		})
	case *genai.ActivityEnd:
		log.Printf("sending activity end\n") //nolint:forbidigo // pre-slog call site
		return c.sdkSession.SendRealtimeInput(genai.LiveRealtimeInput{
			ActivityEnd: v,
		})
	default:
		return fmt.Errorf("unsupported real-time input type: %T", input)
	}
}

// SendAudioStreamEnd signals the end of the audio input stream to the model.
func (c *LiveConnection) SendAudioStreamEnd(ctx context.Context) error {
	if c == nil || c.sdkSession == nil {
		return model.ErrLiveConnectionClosed
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return c.sdkSession.SendRealtimeInput(genai.LiveRealtimeInput{
		AudioStreamEnd: true,
	})
}

// SendContextUpdate replaces the open session's system instruction or declared
// tools without reconnecting.
//
// Only Gemini 3.x Live models (excluding Live Translate) support mid-session
// context updates; calling SendContextUpdate on any other model or on a nil
// LiveConnection returns an error wrapping [errors.ErrUnsupported] without
// writing to the underlying session.
//
// When update.SystemInstruction is non-empty, it is sent as a system-role text
// content; an empty string keeps the current system instruction. When
// update.Tools is nil, the current tool declarations are kept; when non-nil,
// the declared tools are replaced with the non-nil elements of update.Tools
// (a non-nil empty slice clears all declared tools).
//
// Returns ctx.Err() if ctx is canceled before sending, an error wrapping
// [model.ErrLiveConnectionClosed] if the underlying session is nil, or a
// wrapped transport error if writing to the session fails.
func (c *LiveConnection) SendContextUpdate(ctx context.Context, update model.LiveContextUpdate) error {
	if c == nil || !IsGemini3xLive(c.modelName) {
		var name string
		if c != nil {
			name = c.modelName
		}
		return fmt.Errorf("context updates require a Gemini 3.x Live model, not %q: %w", name, errors.ErrUnsupported)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if c.sdkSession == nil {
		return fmt.Errorf("failed to send context update: %w", model.ErrLiveConnectionClosed)
	}

	var wire genai.LiveClientContextUpdate
	if update.SystemInstruction != "" {
		wire.SystemInstruction = genai.NewContentFromText(update.SystemInstruction, "system")
	}
	if update.Tools != nil {
		tools := make([]*genai.Tool, 0, len(update.Tools))
		for _, tool := range update.Tools {
			if tool != nil {
				tools = append(tools, tool)
			}
		}
		wire.Tools = &genai.LiveClientContextUpdateTools{
			Tools: tools,
		}
	}

	if err := c.sdkSession.SendContextUpdate(wire); err != nil {
		return fmt.Errorf("failed to send context update: %w", err)
	}
	return nil
}

// Recv receives a response from the live server connection. Every non-nil
// response carries the identifier the server gave the connection in its
// setupComplete message, as LiveSessionID; it is empty when the server gave
// none.
func (c *LiveConnection) Recv(ctx context.Context) (*model.LLMResponse, error) {
	if c == nil || c.sdkSession == nil {
		return nil, model.ErrLiveConnectionClosed
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	resp, err := c.recv(ctx)
	// Stamped here rather than where each response is built, so buffered
	// responses carry it too.
	if resp != nil && c.sdkSession.SetupComplete != nil {
		resp.LiveSessionID = c.sdkSession.SetupComplete.SessionID
	}
	return resp, err
}

func (c *LiveConnection) recv(ctx context.Context) (*model.LLMResponse, error) {
	if len(c.bufferedResponses) > 0 {
		resp := c.bufferedResponses[0]
		c.bufferedResponses = c.bufferedResponses[1:]
		return resp, nil
	}

	msg, err := c.sdkSession.Receive()
	if err != nil {
		if isNormalLiveClose(err) {
			return nil, fmt.Errorf("%w: %w", model.ErrLiveConnectionClosed, err)
		}
		return nil, fmt.Errorf("failed to receive message: %w", err)
	}

	if msg == nil {
		return nil, nil
	}

	return c.processServerMessage(msg), nil
}

func (c *LiveConnection) processServerMessage(msg *genai.LiveServerMessage) *model.LLMResponse {
	var usage *genai.GenerateContentResponseUsageMetadata
	if msg.UsageMetadata != nil {
		usage = liveUsageMetadata(msg.UsageMetadata)
	}

	hasResumption := msg.SessionResumptionUpdate != nil
	var resumptionHandle string
	if hasResumption {
		resumptionHandle = msg.SessionResumptionUpdate.NewHandle
	}
	takeMetadata := func(resp *model.LLMResponse) {
		if usage != nil {
			resp.UsageMetadata = usage
			usage = nil
		}
		if hasResumption {
			resp.SessionResumptionHandle = resumptionHandle
			hasResumption = false
			resumptionHandle = ""
		}
	}

	var callParts []*genai.Part
	if msg.ToolCall != nil {
		for _, call := range msg.ToolCall.FunctionCalls {
			if call != nil {
				callParts = append(callParts, &genai.Part{FunctionCall: call})
			}
		}
	}

	var responses []*model.LLMResponse

	if msg.ServerContent != nil {
		content := msg.ServerContent
		if content.GroundingMetadata != nil {
			c.lastGroundingMetadata = mergeGroundingMetadata(c.lastGroundingMetadata, content.GroundingMetadata)
		}

		var inChunk, outChunk *model.LLMResponse
		if content.InputTranscription != nil {
			text := content.InputTranscription.Text
			if IsGemini3xLive(c.modelName) {
				if text != "" {
					inChunk = &model.LLMResponse{
						InputTranscription: &genai.Transcription{
							Text:     text,
							Finished: true,
						},
					}
				}
			} else if !content.InputTranscription.Finished && text != "" {
				c.inputTranscriptionText += text
				inChunk = &model.LLMResponse{
					InputTranscription: &genai.Transcription{Text: text},
					Partial:            true,
				}
			} else if content.InputTranscription.Finished {
				inChunk = &model.LLMResponse{
					InputTranscription: &genai.Transcription{
						Text:     completeTranscriptionText(c.inputTranscriptionText, text),
						Finished: true,
					},
				}
				c.inputTranscriptionText = ""
			}
		}

		if content.OutputTranscription != nil {
			text := content.OutputTranscription.Text
			if !content.OutputTranscription.Finished && text != "" {
				c.outputTranscriptionText += text
				outChunk = &model.LLMResponse{
					OutputTranscription: &genai.Transcription{Text: text},
					Partial:             true,
				}
			} else if content.OutputTranscription.Finished {
				outChunk = &model.LLMResponse{
					OutputTranscription: &genai.Transcription{
						Text:     completeTranscriptionText(c.outputTranscriptionText, text),
						Finished: true,
					},
				}
				c.outputTranscriptionText = ""
			}
		}

		hasModelTurnParts := content.ModelTurn != nil && len(content.ModelTurn.Parts) > 0
		if hasModelTurnParts {
			willFlush := content.TurnComplete || content.Interrupted || msg.ToolCall != nil
			var flushedIndices map[int]bool
			var accumulatedIndices []int
			sawText := false
			markFlushed := func() {
				if len(accumulatedIndices) == 0 {
					return
				}
				if flushedIndices == nil {
					flushedIndices = make(map[int]bool, len(accumulatedIndices))
				}
				for _, idx := range accumulatedIndices {
					flushedIndices[idx] = true
				}
				accumulatedIndices = nil
			}
			for i, part := range content.ModelTurn.Parts {
				if part == nil {
					continue
				}
				if part.Text != "" {
					if c.pendingText != "" && part.Thought != c.pendingIsThought {
						responses = append(responses, buildFullTextResponse(c.pendingText, c.pendingIsThought, nil, false))
						c.pendingText = ""
						c.pendingIsThought = false
						markFlushed()
					}
					c.pendingText += part.Text
					c.pendingIsThought = part.Thought
					sawText = true
					accumulatedIndices = append(accumulatedIndices, i)
				} else if c.pendingText != "" && part.InlineData == nil {
					responses = append(responses, buildFullTextResponse(c.pendingText, c.pendingIsThought, c.lastGroundingMetadata, false))
					c.pendingText = ""
					c.pendingIsThought = false
					c.lastGroundingMetadata = nil
					markFlushed()
				}
			}
			if willFlush {
				markFlushed()
			}
			var remainingParts []*genai.Part
			for i, part := range content.ModelTurn.Parts {
				if part == nil || flushedIndices[i] {
					continue
				}
				remainingParts = append(remainingParts, part)
			}
			if len(remainingParts) > 0 {
				resp := &model.LLMResponse{
					Content: &genai.Content{
						Role:  content.ModelTurn.Role,
						Parts: remainingParts,
					},
					Partial:     sawText,
					Interrupted: content.Interrupted,
				}
				if !content.TurnComplete {
					resp.GroundingMetadata = content.GroundingMetadata
				}
				takeMetadata(resp)
				responses = append(responses, resp)
			}
		} else if !content.TurnComplete && !content.Interrupted && len(callParts) == 0 && (content.GroundingMetadata != nil || hasResumption) {
			resp := &model.LLMResponse{
				GroundingMetadata: content.GroundingMetadata,
			}
			takeMetadata(resp)
			responses = append(responses, resp)
		}

		if !content.TurnComplete && !content.Interrupted &&
			inChunk != nil && outChunk != nil && inChunk.Partial && outChunk.Partial &&
			!hasModelTurnParts && len(callParts) == 0 && content.GroundingMetadata == nil {
			responses = append(responses, &model.LLMResponse{
				InputTranscription:  inChunk.InputTranscription,
				OutputTranscription: outChunk.OutputTranscription,
				Partial:             true,
			})
		} else {
			if inChunk != nil {
				responses = append(responses, inChunk)
			}
			if outChunk != nil {
				responses = append(responses, outChunk)
			}
		}

		if content.GenerationComplete || content.TurnComplete || content.Interrupted {
			responses = c.appendFlushedTranscriptions(responses)
		}

		if content.TurnComplete {
			if c.pendingText != "" {
				responses = append(responses, buildFullTextResponse(c.pendingText, c.pendingIsThought, c.lastGroundingMetadata, content.Interrupted))
				c.pendingText = ""
				c.pendingIsThought = false
				c.lastGroundingMetadata = nil
			}
			if len(callParts) > 0 {
				responses = append(responses, &model.LLMResponse{
					Content: &genai.Content{
						Role:  genai.RoleModel,
						Parts: callParts,
					},
					GroundingMetadata: c.lastGroundingMetadata,
				})
				c.lastGroundingMetadata = nil
			}
			turnGrounding := content.GroundingMetadata
			if turnGrounding == nil {
				turnGrounding = c.lastGroundingMetadata
			}
			if turnGrounding == nil && IsGemini3xLive(c.modelName) {
				turnGrounding = &genai.GroundingMetadata{}
			}
			resp := &model.LLMResponse{
				TurnComplete:      true,
				Interrupted:       content.Interrupted,
				GroundingMetadata: turnGrounding,
			}
			takeMetadata(resp)
			responses = append(responses, resp)
			c.lastGroundingMetadata = nil
		} else if content.Interrupted {
			if c.pendingText != "" {
				resp := buildFullTextResponse(c.pendingText, c.pendingIsThought, c.lastGroundingMetadata, true)
				takeMetadata(resp)
				responses = append(responses, resp)
				c.pendingText = ""
				c.pendingIsThought = false
				c.lastGroundingMetadata = nil
			} else {
				// On Interrupted without TurnComplete and no pending text, yield
				// a separate Interrupted response carrying the last grounding
				// metadata even if earlier non-text parts were emitted.
				resp := &model.LLMResponse{
					Interrupted:       true,
					GroundingMetadata: c.lastGroundingMetadata,
				}
				takeMetadata(resp)
				responses = append(responses, resp)
				c.lastGroundingMetadata = nil
			}
		}
	}

	if msg.ToolCall != nil && (msg.ServerContent == nil || !msg.ServerContent.TurnComplete) {
		if c.pendingText != "" {
			responses = append(responses, buildFullTextResponse(c.pendingText, c.pendingIsThought, c.lastGroundingMetadata, false))
			c.pendingText = ""
			c.pendingIsThought = false
			c.lastGroundingMetadata = nil
		}
		if len(callParts) > 0 {
			resp := &model.LLMResponse{
				Content: &genai.Content{
					Role:  genai.RoleModel,
					Parts: callParts,
				},
				GroundingMetadata: c.lastGroundingMetadata,
			}
			takeMetadata(resp)
			c.lastGroundingMetadata = nil
			responses = append(responses, resp)
		}
	}

	if hasResumption || usage != nil {
		resp := &model.LLMResponse{}
		takeMetadata(resp)
		responses = append(responses, resp)
	}

	if msg.VoiceActivity != nil {
		responses = append(responses, &model.LLMResponse{VoiceActivity: msg.VoiceActivity})
	}

	if msg.GoAway != nil {
		responses = append(responses, &model.LLMResponse{GoAway: msg.GoAway})
	}

	if len(responses) == 0 {
		return &model.LLMResponse{}
	}
	if len(responses) > 1 {
		c.bufferedResponses = append(c.bufferedResponses, responses[1:]...)
	}
	return responses[0]
}

func buildFullTextResponse(text string, isThought bool, grounding *genai.GroundingMetadata, interrupted bool) *model.LLMResponse {
	return &model.LLMResponse{
		Content: &genai.Content{
			Role: genai.RoleModel,
			Parts: []*genai.Part{{
				Text:    text,
				Thought: isThought,
			}},
		},
		GroundingMetadata: grounding,
		Interrupted:       interrupted,
	}
}

func isNormalLiveClose(err error) bool {
	if closeErr, ok := errors.AsType[*websocket.CloseError](err); ok && closeErr.Code == websocket.CloseNormalClosure {
		return true
	}
	if apiErr, ok := errors.AsType[genai.APIError](err); ok && apiErr.Code == websocket.CloseNormalClosure {
		return true
	}
	if apiErr, ok := errors.AsType[*genai.APIError](err); ok && apiErr != nil && apiErr.Code == websocket.CloseNormalClosure {
		return true
	}
	return false
}

func (c *LiveConnection) appendFlushedTranscriptions(dst []*model.LLMResponse) []*model.LLMResponse {
	if c.inputTranscriptionText != "" {
		dst = append(dst, &model.LLMResponse{
			InputTranscription: &genai.Transcription{
				Text:     c.inputTranscriptionText,
				Finished: true,
			},
		})
		c.inputTranscriptionText = ""
	}
	if c.outputTranscriptionText != "" {
		dst = append(dst, &model.LLMResponse{
			OutputTranscription: &genai.Transcription{
				Text:     c.outputTranscriptionText,
				Finished: true,
			},
		})
		c.outputTranscriptionText = ""
	}
	return dst
}

func completeTranscriptionText(accumulated, incoming string) string {
	if incoming == "" {
		return accumulated
	}
	if accumulated == "" || accumulated == incoming {
		return incoming
	}
	return accumulated + incoming
}

func mergeGroundingMetadata(existing, incoming *genai.GroundingMetadata) *genai.GroundingMetadata {
	if existing == nil {
		return incoming
	}
	if incoming == nil {
		return existing
	}

	merged := &genai.GroundingMetadata{
		WebSearchQueries:             mergeUniqueStrings(existing.WebSearchQueries, incoming.WebSearchQueries),
		RetrievalQueries:             mergeUniqueStrings(existing.RetrievalQueries, incoming.RetrievalQueries),
		ImageSearchQueries:           mergeUniqueStrings(existing.ImageSearchQueries, incoming.ImageSearchQueries),
		SearchEntryPoint:             existing.SearchEntryPoint,
		RetrievalMetadata:            existing.RetrievalMetadata,
		GoogleMapsWidgetContextToken: existing.GoogleMapsWidgetContextToken,
		SourceFlaggingUris:           slices.Clone(existing.SourceFlaggingUris),
	}

	if incoming.SearchEntryPoint != nil {
		merged.SearchEntryPoint = incoming.SearchEntryPoint
	}
	if incoming.RetrievalMetadata != nil {
		merged.RetrievalMetadata = incoming.RetrievalMetadata
	}
	if incoming.GoogleMapsWidgetContextToken != "" {
		merged.GoogleMapsWidgetContextToken = incoming.GoogleMapsWidgetContextToken
	}
	if len(incoming.SourceFlaggingUris) > 0 {
		merged.SourceFlaggingUris = slices.Clone(incoming.SourceFlaggingUris)
	}

	chunkOffset := int32(len(existing.GroundingChunks))
	if len(existing.GroundingChunks) > 0 || len(incoming.GroundingChunks) > 0 {
		merged.GroundingChunks = make([]*genai.GroundingChunk, 0, len(existing.GroundingChunks)+len(incoming.GroundingChunks))
		merged.GroundingChunks = append(merged.GroundingChunks, existing.GroundingChunks...)
		merged.GroundingChunks = append(merged.GroundingChunks, incoming.GroundingChunks...)
	}

	if len(existing.GroundingSupports) > 0 || len(incoming.GroundingSupports) > 0 {
		merged.GroundingSupports = make([]*genai.GroundingSupport, 0, len(existing.GroundingSupports)+len(incoming.GroundingSupports))
		for _, s := range existing.GroundingSupports {
			merged.GroundingSupports = append(merged.GroundingSupports, cloneGroundingSupport(s, 0))
		}
		for _, s := range incoming.GroundingSupports {
			merged.GroundingSupports = append(merged.GroundingSupports, cloneGroundingSupport(s, chunkOffset))
		}
	}

	return merged
}

func mergeUniqueStrings(existing, incoming []string) []string {
	if len(existing) == 0 && len(incoming) == 0 {
		return nil
	}
	out := slices.Clone(existing)
	for _, s := range incoming {
		if !slices.Contains(out, s) {
			out = append(out, s)
		}
	}
	return out
}

func cloneGroundingSupport(s *genai.GroundingSupport, chunkOffset int32) *genai.GroundingSupport {
	if s == nil {
		return nil
	}
	cp := *s
	cp.ConfidenceScores = slices.Clone(s.ConfidenceScores)
	cp.RenderedParts = slices.Clone(s.RenderedParts)
	if len(s.GroundingChunkIndices) > 0 {
		cp.GroundingChunkIndices = make([]int32, len(s.GroundingChunkIndices))
		for i, idx := range s.GroundingChunkIndices {
			cp.GroundingChunkIndices[i] = idx + chunkOffset
		}
	} else {
		cp.GroundingChunkIndices = nil
	}
	return &cp
}

// liveUsageMetadata converts the Live API token usage to the usage type that
// [model.LLMResponse] carries. The Live API names output tokens
// ResponseTokenCount and ResponseTokensDetails, where the GenerateContent type
// calls them CandidatesTokenCount and CandidatesTokensDetails. the Live API client maps
// the fields the same way.
func liveUsageMetadata(u *genai.UsageMetadata) *genai.GenerateContentResponseUsageMetadata {
	return &genai.GenerateContentResponseUsageMetadata{
		PromptTokenCount:           u.PromptTokenCount,
		CachedContentTokenCount:    u.CachedContentTokenCount,
		CandidatesTokenCount:       u.ResponseTokenCount,
		TotalTokenCount:            u.TotalTokenCount,
		ThoughtsTokenCount:         u.ThoughtsTokenCount,
		ToolUsePromptTokenCount:    u.ToolUsePromptTokenCount,
		PromptTokensDetails:        u.PromptTokensDetails,
		CacheTokensDetails:         u.CacheTokensDetails,
		CandidatesTokensDetails:    u.ResponseTokensDetails,
		ToolUsePromptTokensDetails: u.ToolUsePromptTokensDetails,
		TrafficType:                u.TrafficType,
	}
}

// Close closes the live server connection.
func (c *LiveConnection) Close() error {
	if c == nil || c.sdkSession == nil {
		return nil
	}
	return c.sdkSession.Close()
}
