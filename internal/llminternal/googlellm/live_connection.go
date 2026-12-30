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
	"fmt"
	"log"
	"reflect"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/model"
)

// LiveConnection wraps the underlying GenAI SDK live session.
type LiveConnection struct {
	// Using the correct Session type from the GenAI SDK.
	sdkSession *genai.Session

	modelName string
	// Even an empty transcription marks a partial event in the runner.
	// Keep the chunks until that event can be paired with a final one.
	inputChunks  []string
	outputChunks []string

	// CanceledToolIDs identifies the calls the server canceled in the most
	// recent Recv. This control message does not appear in model history.
	CanceledToolIDs []string
}

// NewLiveConnection creates a new LiveConnection.
func NewLiveConnection(session *genai.Session, modelName string) *LiveConnection {
	return &LiveConnection{
		sdkSession: session,
		modelName:  modelName,
	}
}

// SendHistory sends the conversation history to prime the session.
func (c *LiveConnection) SendHistory(ctx context.Context, history []*genai.Content) error {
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
	rest.DocumentMetadata = nil
	rest.SpreadsheetMetadata = nil
	rest.AudioMetadata = nil
	rest.ImageMetadata = nil
	if reflect.ValueOf(rest).IsZero() {
		return nil, false
	}
	return &stripped, true
}

// SendContent sends unary content or function responses to the model.
func (c *LiveConnection) SendContent(ctx context.Context, content *genai.Content) error {
	if content == nil || len(content.Parts) == 0 {
		return fmt.Errorf("empty content")
	}

	if content.Parts[0].FunctionResponse != nil {
		var functionResponses []*genai.FunctionResponse
		for _, part := range content.Parts {
			if part.FunctionResponse != nil {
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
		if IsGemini3OrNewerLive(c.modelName) && len(content.Parts) == 1 && content.Parts[0].Text != "" {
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
			TurnComplete: new(true),
		})
		if err != nil {
			return fmt.Errorf("failed to send content: %w", err)
		}
	}

	return nil
}

// SendRealtime sends real-time input (audio/video).
func (c *LiveConnection) SendRealtime(ctx context.Context, input any) error {
	switch v := input.(type) {
	case *genai.Blob:
		if v.MIMEType == "" {
			// Detect PNG by signature: \x89PNG\r\n\x1a\n
			isPNG := len(v.Data) >= 8 &&
				v.Data[0] == 0x89 && v.Data[1] == 0x50 && v.Data[2] == 0x4E && v.Data[3] == 0x47 &&
				v.Data[4] == 0x0D && v.Data[5] == 0x0A && v.Data[6] == 0x1A && v.Data[7] == 0x0A

			if isPNG {
				v.MIMEType = "image/png"
			} else {
				v.MIMEType = "audio/pcm"
			}
		}

		if IsGemini3OrNewerLive(c.modelName) || isGeminiLiveTranslate(c.modelName) {
			if strings.HasPrefix(v.MIMEType, "image/") {
				return c.sdkSession.SendRealtimeInput(genai.LiveRealtimeInput{
					Video: v,
				})
			}
			// Everything else goes to the audio field, where genai rejects a type
			// other than audio/*. adk-python drops such a blob with a warning; ADK has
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

// Recv reads one server frame. The event loop assembles transcripts in
// delivery order so the reader can process cancellations during a tool call.
func (c *LiveConnection) Recv(ctx context.Context) (*model.LLMResponse, error) {
	c.CanceledToolIDs = nil
	msg, err := c.sdkSession.Receive()
	if err != nil {
		return nil, fmt.Errorf("failed to receive message: %w", err)
	}

	if msg == nil {
		return nil, nil
	}

	if msg.ToolCallCancellation != nil {
		c.CanceledToolIDs = msg.ToolCallCancellation.IDs
	}
	resp := &model.LLMResponse{}
	if msg.UsageMetadata != nil {
		resp.UsageMetadata = liveUsageMetadata(msg.UsageMetadata)
	}

	if msg.SessionResumptionUpdate != nil {
		resp.SessionResumptionHandle = msg.SessionResumptionUpdate.NewHandle
		return resp, nil
	}

	if msg.ServerContent != nil {
		content := msg.ServerContent
		if content.ModelTurn != nil {
			resp.Content = content.ModelTurn
		}
		resp.TurnComplete = content.TurnComplete
		resp.Interrupted = content.Interrupted

		if content.InputTranscription != nil {
			resp.InputTranscription = content.InputTranscription
			resp.Partial = true // Mark chunks as partial so they are not saved to session
		}
		if content.OutputTranscription != nil {
			resp.OutputTranscription = content.OutputTranscription
			resp.Partial = true // Mark chunks as partial so they are not saved to session
		}
	}
	if msg.ToolCall != nil {
		if resp.Content == nil {
			resp.Content = &genai.Content{Role: "model"}
		}
		for _, call := range msg.ToolCall.FunctionCalls {
			if call != nil {
				resp.Content.Parts = append(resp.Content.Parts, &genai.Part{
					FunctionCall: call,
				})
			}
		}
	}

	return resp, nil
}

// TrackTranscriptions records a frame before it is delivered and returns
// any final transcripts that must precede it. Only the event loop calls
// this method and FlushTranscriptions.
func (c *LiveConnection) TrackTranscriptions(resp *model.LLMResponse) []*model.LLMResponse {
	if tr := resp.InputTranscription; tr != nil {
		c.inputChunks = append(c.inputChunks, tr.Text)
	}
	if tr := resp.OutputTranscription; tr != nil {
		c.outputChunks = append(c.outputChunks, tr.Text)
	}
	if !resp.TurnComplete && !resp.Interrupted {
		return nil
	}
	// Repeating the last chunks on the boundary event would put the
	// runner back into transcription mode after receiving the finals.
	resp.InputTranscription = nil
	resp.OutputTranscription = nil
	return c.FlushTranscriptions()
}

// FlushTranscriptions finishes the input and output received so far, once.
func (c *LiveConnection) FlushTranscriptions() []*model.LLMResponse {
	var final []*model.LLMResponse
	if len(c.inputChunks) > 0 {
		final = append(final, &model.LLMResponse{
			InputTranscription: &genai.Transcription{Text: strings.Join(c.inputChunks, ""), Finished: true},
		})
		c.inputChunks = nil
	}
	if len(c.outputChunks) > 0 {
		final = append(final, &model.LLMResponse{
			OutputTranscription: &genai.Transcription{Text: strings.Join(c.outputChunks, ""), Finished: true},
		})
		c.outputChunks = nil
	}
	return final
}

// liveUsageMetadata converts the Live API token usage to the usage type that
// [model.LLMResponse] carries. The Live API names output tokens
// ResponseTokenCount and ResponseTokensDetails, where the GenerateContent type
// calls them CandidatesTokenCount and CandidatesTokensDetails. adk-python maps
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
	if c.sdkSession != nil {
		return c.sdkSession.Close()
	}
	return nil
}
