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

package adka2a

import (
	"context"
	"fmt"
	"slices"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/a2aproject/a2a-go/v2/log"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/session"
)

type inputRequiredProcessor struct {
	reqCtx        *a2asrv.ExecutorContext
	event         *a2a.TaskStatusUpdateEvent
	partConverter GenAIPartConverter
	// addedParts holds the recorded parts; a part that a later event repeats is recorded once.
	addedParts []*genai.Part
	// callIDs holds the ids of the long-running function calls collected so far, so that their responses are
	// recognized whatever the part converter makes of the calls.
	callIDs map[string]struct{}
}

func newInputRequiredProcessor(reqCtx *a2asrv.ExecutorContext, partConverter GenAIPartConverter) *inputRequiredProcessor {
	return &inputRequiredProcessor{
		reqCtx:        reqCtx,
		partConverter: partConverter,
		callIDs:       map[string]struct{}{},
	}
}

// process handles long-running function tool calls by accumulating them for the final task status update.
// If a part was incorporated into the final task status update the original event is modified to not include it,
// so that parts are not duplicated in the response.
// Only a non-partial event's calls and responses are recorded. A partial event's long-running parts are removed
// from it and not recorded: a call that no non-partial event carries does not make the task input-required.
func (p *inputRequiredProcessor) process(ctx context.Context, event *session.Event) (*session.Event, error) {
	resp := event.LLMResponse
	if resp.Content == nil {
		return event, nil
	}

	var longRunningCallIDs []string
	var inputRequiredParts []*genai.Part
	var remainingParts []*genai.Part
	for _, part := range resp.Content.Parts {
		callID := ""
		if part.FunctionCall != nil && slices.Contains(event.LongRunningToolIDs, part.FunctionCall.ID) {
			callID = part.FunctionCall.ID
			if callID != "" && !event.Partial {
				p.callIDs[callID] = struct{}{}
			}
		}
		if p.isLongRunningResponse(part) {
			callID = part.FunctionResponse.ID
		}
		if callID == "" {
			remainingParts = append(remainingParts, part)
			continue
		}
		if event.Partial {
			continue
		}
		added := slices.ContainsFunc(p.addedParts, func(p *genai.Part) bool {
			if part.FunctionCall != nil && p.FunctionCall != nil && part.FunctionCall.ID == p.FunctionCall.ID {
				return true
			}
			return part.FunctionResponse != nil && p.FunctionResponse != nil && part.FunctionResponse.ID == p.FunctionResponse.ID
		})
		if added {
			continue
		}
		p.addedParts = append(p.addedParts, part)
		inputRequiredParts = append(inputRequiredParts, part)
		longRunningCallIDs = append(longRunningCallIDs, callID)
	}

	if len(inputRequiredParts) > 0 {
		a2aParts, err := p.convertParts(ctx, event, inputRequiredParts, longRunningCallIDs)
		if err != nil {
			return nil, fmt.Errorf("failed to convert input required parts to A2A parts: %w", err)
		}

		markLongRunning(a2aParts)

		switch {
		case len(a2aParts) == 0:
		case p.event != nil:
			p.event.Status.Message.Parts = append(p.event.Status.Message.Parts, a2aParts...)
		default:
			// input-required also for a credential request: the a2a-go v2 server ends an execution only at a
			// terminal or input-required event (a2aevent.IsFinal), so an auth-required final would leave it open.
			// The v0.3 executor of package server/adka2a reports a credential request as auth-required.
			msg := a2a.NewMessage(a2a.MessageRoleAgent, a2aParts...)
			p.event = a2a.NewStatusUpdateEvent(p.reqCtx, a2a.TaskStateInputRequired, msg)
		}
	}

	if len(remainingParts) == len(resp.Content.Parts) {
		return event, nil
	}

	modifiedEvent := *event
	newContent := *resp.Content
	newContent.Parts = remainingParts
	modifiedEvent.LLMResponse.Content = &newContent

	return &modifiedEvent, nil
}

// markLongRunning sets adk_is_long_running on every function-call data part of parts, whichever part converter
// produced it.
func markLongRunning(parts []*a2a.Part) {
	for _, part := range parts {
		if _, ok := functionCallData(part); ok {
			part.SetMeta(a2aDataPartMetaLongRunningKey, true)
		}
	}
}

// markLongRunningByID sets adk_is_long_running on every function-call data part of parts whose data id is
// a string in ids.
func markLongRunningByID(parts []*a2a.Part, ids []string) {
	for _, part := range parts {
		data, ok := functionCallData(part)
		if !ok {
			continue
		}
		if id, ok := data["id"].(string); ok && slices.Contains(ids, id) {
			part.SetMeta(a2aDataPartMetaLongRunningKey, true)
		}
	}
}

// functionCallData returns the data of part and true when part is a function-call data part with a map
// payload.
func functionCallData(part *a2a.Part) (map[string]any, bool) {
	if part.Meta()[a2aDataPartMetaTypeKey] != a2aDataPartTypeFunctionCall {
		return nil, false
	}
	data, ok := part.Data().(map[string]any)
	return data, ok
}

// droppedAll reports whether long-running parts were collected and every one of them converted to no A2A part.
func (p *inputRequiredProcessor) droppedAll() bool {
	return len(p.addedParts) > 0 && p.event == nil
}

func (p *inputRequiredProcessor) convertParts(ctx context.Context, event *session.Event, parts []*genai.Part, longRunningCallIDs []string) ([]*a2a.Part, error) {
	if p.partConverter == nil {
		return ToA2AParts(parts, longRunningCallIDs)
	}
	result := make([]*a2a.Part, 0, len(parts))
	for i, part := range parts {
		converted, err := p.partConverter(ctx, event, part)
		if err != nil {
			return nil, err
		}
		if result, err = converters.AppendConverted(result, converted); err != nil {
			return nil, fmt.Errorf("part %d: %w", i, err)
		}
	}
	return result, nil
}

func (p *inputRequiredProcessor) isLongRunningResponse(part *genai.Part) bool {
	if part.FunctionResponse == nil {
		return false
	}
	id := part.FunctionResponse.ID
	if id == "" {
		return false
	}
	_, ok := p.callIDs[id]
	return ok
}

// HandleInputRequired checks if the input message contains responses to all function calls
// that happened during the previous invocation and were recorded in the status message of a Task
// in the input-required or auth-required state.
// If a non-nil event is returned the invoking code needs to use the event as the result of the execution.
//
// For such a task, when content lacks a function response for a pending call, it returns a status update in the
// task's own state whose parts are the pending parts and one text part naming the first call without a response.
// It returns nil when every pending call is answered or the task is in another state, and an error when the status
// message cannot be parsed. content must not be nil.
//
// The pending calls are the function-call data parts of the status message marked adk_is_long_running, or every
// function call of the message when none is marked.
func HandleInputRequired(reqCtx *a2asrv.ExecutorContext, content *genai.Content) (*a2a.TaskStatusUpdateEvent, error) {
	if reqCtx.StoredTask == nil {
		return nil, nil
	}
	task, statusMsg := reqCtx.StoredTask, reqCtx.StoredTask.Status.Message
	state := task.Status.State
	if (state != a2a.TaskStateInputRequired && state != a2a.TaskStateAuthRequired) || statusMsg == nil {
		return nil, nil
	}

	calls, err := pendingFunctionCalls(statusMsg)
	if err != nil {
		return nil, err
	}

	for _, call := range calls {
		hasMatchingResponse := slices.ContainsFunc(content.Parts, func(p *genai.Part) bool {
			return p.FunctionResponse != nil && p.FunctionResponse.ID == call.ID
		})
		if !hasMatchingResponse {
			parts := makeInputMissingErrorMessage(statusMsg.Parts, call.ID)
			msg := a2a.NewMessageForTask(a2a.MessageRoleAgent, reqCtx.StoredTask, parts...)
			event := a2a.NewStatusUpdateEvent(reqCtx, state, msg)
			return event, nil
		}
	}
	return nil, nil
}

func getSubagentTasksToCancel(ctx context.Context, status a2a.TaskStatus, session session.Session) ([]subagentTask, error) {
	pendingCallIDs, err := getPendingLongRunningCallIDs(status)
	if err != nil {
		return nil, fmt.Errorf("malformed task status: %w", err)
	}
	if len(pendingCallIDs) == 0 {
		return nil, nil
	}

	foundCalls, foundTaskIDs := map[string]bool{}, 0
	var tasksToCancel []subagentTask
	events := session.Events()
	for i := events.Len() - 1; i >= 0; i-- {
		event := events.At(i)
		for _, call := range utils.FunctionCalls(event.Content) {
			if !slices.Contains(pendingCallIDs, call.ID) {
				continue
			}
			if foundCalls[call.ID] {
				log.Warn(ctx, "duplicate function call id", "id", call.ID)
				continue
			}
			foundCalls[call.ID] = true
			if taskID, _ := GetA2ATaskInfo(event); taskID != "" {
				tasksToCancel = append(tasksToCancel, subagentTask{agentName: event.Author, taskID: taskID})
				foundTaskIDs++
			}
		}
		if len(foundCalls) == len(pendingCallIDs) {
			break
		}
	}

	if len(foundCalls) < len(pendingCallIDs) {
		log.Warn(ctx, "could not find all function calls from status message", "found", len(foundCalls), "total", len(pendingCallIDs))
	}

	if foundTaskIDs < len(foundCalls) {
		log.Warn(ctx, "not all function calls had a taskID", "found_calls", len(foundCalls), "found_ids", foundTaskIDs)
	}

	return tasksToCancel, nil
}

func getPendingLongRunningCallIDs(status a2a.TaskStatus) ([]string, error) {
	statusMsg := status.Message
	if (status.State != a2a.TaskStateInputRequired && status.State != a2a.TaskStateAuthRequired) || statusMsg == nil {
		return nil, nil
	}
	calls, err := pendingFunctionCalls(statusMsg)
	if err != nil {
		return nil, err
	}
	callIDs := make([]string, 0, len(calls))
	for _, call := range calls {
		callIDs = append(callIDs, call.ID)
	}
	return callIDs, nil
}

// pendingFunctionCalls returns the function calls of msg that a continuation must answer: the function-call
// data parts marked adk_is_long_running when msg marks at least one, and every function call otherwise.
func pendingFunctionCalls(msg *a2a.Message) ([]*genai.FunctionCall, error) {
	var all, marked []*genai.FunctionCall
	for i, part := range msg.Parts {
		converted, err := ToGenAIPart(part)
		if err != nil {
			return nil, fmt.Errorf("failed to parse task status message: part %d: %w", i, err)
		}
		if converted == nil || converted.FunctionCall == nil {
			continue
		}
		all = append(all, converted.FunctionCall)
		if part.Meta()[a2aDataPartMetaLongRunningKey] == true {
			marked = append(marked, converted.FunctionCall)
		}
	}
	if len(marked) > 0 {
		return marked, nil
	}
	return all, nil
}

func makeInputMissingErrorMessage(inputRequiredParts []*a2a.Part, callID string) []*a2a.Part {
	errPart := a2a.NewTextPart(fmt.Sprintf("no input provided for function call ID %q", callID))
	errPart.SetMeta("validation_error", true)

	var preservedParts []*a2a.Part
	for _, p := range inputRequiredParts {
		if meta := p.Meta(); meta != nil {
			if v, ok := meta["validation_error"].(bool); ok && v {
				continue
			}
		}
		preservedParts = append(preservedParts, p)
	}
	return append(preservedParts, errPart)
}

type subagentTask struct {
	agentName string
	taskID    a2a.TaskID
}
