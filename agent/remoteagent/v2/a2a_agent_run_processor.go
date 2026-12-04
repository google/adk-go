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

package remoteagent

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	iremoteagent "google.golang.org/adk/v2/internal/agent/remoteagent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/converters"
	"google.golang.org/adk/v2/server/adka2a/v2"
	"google.golang.org/adk/v2/session"
)

type streamTaskNormalizer struct {
	task *a2a.Task
}

func cloneValueMap(m map[string]any) map[string]any {
	if m == nil {
		return nil
	}
	out := make(map[string]any, len(m))
	for k, v := range m {
		out[k] = cloneValue(v)
	}
	return out
}

func cloneValue(v any) any {
	switch tv := v.(type) {
	case map[string]any:
		return cloneValueMap(tv)
	case []any:
		out := make([]any, len(tv))
		for i, item := range tv {
			out[i] = cloneValue(item)
		}
		return out
	case []byte:
		return slices.Clone(tv)
	default:
		return v
	}
}

func cloneA2APart(p *a2a.Part) *a2a.Part {
	if p == nil {
		return nil
	}
	cp := *p
	switch c := p.Content.(type) {
	case a2a.Raw:
		cp.Content = slices.Clone(c)
	case a2a.Data:
		cp.Content = a2a.Data{Value: cloneValue(c.Value)}
	}
	cp.Metadata = cloneValueMap(p.Metadata)
	return &cp
}

func cloneA2AParts(parts a2a.ContentParts) a2a.ContentParts {
	if parts == nil {
		return nil
	}
	out := make(a2a.ContentParts, len(parts))
	for i, p := range parts {
		out[i] = cloneA2APart(p)
	}
	return out
}

func cloneA2AMessage(m *a2a.Message) *a2a.Message {
	if m == nil {
		return nil
	}
	cp := *m
	cp.Extensions = slices.Clone(m.Extensions)
	cp.Metadata = cloneValueMap(m.Metadata)
	cp.Parts = cloneA2AParts(m.Parts)
	cp.ReferenceTasks = slices.Clone(m.ReferenceTasks)
	return &cp
}

func cloneA2AArtifact(a *a2a.Artifact) *a2a.Artifact {
	if a == nil {
		return nil
	}
	cp := *a
	cp.Extensions = slices.Clone(a.Extensions)
	cp.Metadata = cloneValueMap(a.Metadata)
	cp.Parts = cloneA2AParts(a.Parts)
	return &cp
}

func cloneA2ATask(t *a2a.Task) *a2a.Task {
	if t == nil {
		return nil
	}
	cp := *t
	if t.Artifacts != nil {
		cp.Artifacts = make([]*a2a.Artifact, len(t.Artifacts))
		for i, a := range t.Artifacts {
			cp.Artifacts[i] = cloneA2AArtifact(a)
		}
	}
	if t.History != nil {
		cp.History = make([]*a2a.Message, len(t.History))
		for i, m := range t.History {
			cp.History[i] = cloneA2AMessage(m)
		}
	}
	cp.Metadata = cloneValueMap(t.Metadata)
	cp.Status.Message = cloneA2AMessage(t.Status.Message)
	if t.Status.Timestamp != nil {
		ts := *t.Status.Timestamp
		cp.Status.Timestamp = &ts
	}
	return &cp
}

func appendArtifactToTask(task *a2a.Task, update *a2a.TaskArtifactUpdateEvent) {
	if task == nil || update == nil || update.Artifact == nil {
		return
	}
	incoming := cloneA2AArtifact(update.Artifact)
	for i, existing := range task.Artifacts {
		if existing != nil && existing.ID == incoming.ID {
			if update.Append {
				existing.Parts = append(existing.Parts, incoming.Parts...)
				if incoming.Name != "" {
					existing.Name = incoming.Name
				}
				if incoming.Description != "" {
					existing.Description = incoming.Description
				}
				if len(incoming.Extensions) > 0 {
					existing.Extensions = slices.Clone(incoming.Extensions)
				}
				if len(incoming.Metadata) > 0 {
					if existing.Metadata == nil {
						existing.Metadata = make(map[string]any, len(incoming.Metadata))
					}
					maps.Copy(existing.Metadata, incoming.Metadata)
				}
			} else {
				task.Artifacts[i] = incoming
			}
			return
		}
	}
	task.Artifacts = append(task.Artifacts, incoming)
}

func (n *streamTaskNormalizer) ensureTask(taskID a2a.TaskID, contextID string) *a2a.Task {
	if n.task == nil {
		n.task = &a2a.Task{
			ID:        taskID,
			ContextID: contextID,
		}
	} else {
		if n.task.ID == "" && taskID != "" {
			n.task.ID = taskID
		}
		if n.task.ContextID == "" && contextID != "" {
			n.task.ContextID = contextID
		}
	}
	return n.task
}

// observe folds streamed task, status-update, and artifact-update items into a
// per-invocation running Task aggregate. For *a2a.Task items it returns a
// deep clone of the incoming Task payload while carrying over earlier
// streamed artifacts in n.task for subsequent updates; for update items it
// returns a deep clone of n.task; for *a2a.Message or nil items it returns
// nil.
func (n *streamTaskNormalizer) observe(a2aEvent a2a.Event) *a2a.Task {
	switch ev := a2aEvent.(type) {
	case nil, *a2a.Message:
		return nil
	case *a2a.Task:
		if ev == nil {
			return nil
		}
		running := n.task
		aggregate := cloneA2ATask(ev)
		if running != nil && len(running.Artifacts) > 0 {
			known := make(map[a2a.ArtifactID]struct{}, len(aggregate.Artifacts))
			for _, a := range aggregate.Artifacts {
				if a != nil {
					known[a.ID] = struct{}{}
				}
			}
			for _, a := range running.Artifacts {
				if a == nil {
					continue
				}
				if _, ok := known[a.ID]; !ok {
					aggregate.Artifacts = append(aggregate.Artifacts, cloneA2AArtifact(a))
				}
			}
		}
		if running != nil && len(running.History) > 0 && len(aggregate.History) == 0 {
			aggregate.History = make([]*a2a.Message, len(running.History))
			for i, m := range running.History {
				aggregate.History[i] = cloneA2AMessage(m)
			}
		}
		n.task = aggregate
		return cloneA2ATask(ev)
	case *a2a.TaskArtifactUpdateEvent:
		if ev == nil {
			return nil
		}
		task := n.ensureTask(ev.TaskID, ev.ContextID)
		if ev.Artifact != nil {
			appendArtifactToTask(task, ev)
		}
		return cloneA2ATask(task)
	case *a2a.TaskStatusUpdateEvent:
		if ev == nil {
			return nil
		}
		task := n.ensureTask(ev.TaskID, ev.ContextID)
		if ev.Status.Message != nil {
			task.History = append(task.History, cloneA2AMessage(ev.Status.Message))
		}
		task.Status = ev.Status
		task.Status.Message = cloneA2AMessage(ev.Status.Message)
		if ev.Status.Timestamp != nil {
			ts := *ev.Status.Timestamp
			task.Status.Timestamp = &ts
		}
		if len(ev.Metadata) > 0 {
			if task.Metadata == nil {
				task.Metadata = make(map[string]any, len(ev.Metadata))
			}
			maps.Copy(task.Metadata, cloneValueMap(ev.Metadata))
		}
		return cloneA2ATask(task)
	default:
		return nil
	}
}

type artifactAggregation struct {
	parts []*genai.Part
	// text holds the accumulated text of textPart, the part streamed chunks
	// are being appended to, so appending does not recopy it on every chunk.
	text       strings.Builder
	textPart   *genai.Part
	citations  *genai.CitationMetadata
	grounding  *genai.GroundingMetadata
	customMeta map[string]any
	usage      *genai.GenerateContentResponseUsageMetadata
}

type a2aAgentRunProcessor struct {
	config         A2AConfig
	serverConfig   *iremoteagent.A2AServerConfig
	partConverter  adka2a.A2APartConverter
	request        *a2a.SendMessageRequest
	normalizer     streamTaskNormalizer
	latestRespTask *a2a.Task

	// partial event contents emitted before the terminal event
	aggregations map[a2a.ArtifactID]*artifactAggregation
	// used to emit aggregations in the order of last update
	aggregationOrder []a2a.ArtifactID
}

func newRunProcessor(config A2AConfig, request *a2a.SendMessageRequest, serverConfigs ...*iremoteagent.A2AServerConfig) *a2aAgentRunProcessor {
	var sc *iremoteagent.A2AServerConfig
	if len(serverConfigs) > 0 {
		sc = serverConfigs[0]
	}
	return &a2aAgentRunProcessor{
		config:        config,
		serverConfig:  sc,
		request:       request,
		partConverter: config.A2APartConverter,
		aggregations:  make(map[a2a.ArtifactID]*artifactAggregation),
	}
}

func (p *a2aAgentRunProcessor) observeEvent(a2aEvent a2a.Event) *a2a.Task {
	respTask := p.normalizer.observe(a2aEvent)
	if respTask != nil {
		p.latestRespTask = respTask
	}
	return respTask
}

func (p *a2aAgentRunProcessor) lastTask() *a2a.Task {
	return p.latestRespTask
}

// aggregatePartial stores contents of partial events to emit them with the terminal event.
// It can modify the original event or return a new event to emit before the provided event.
func (p *a2aAgentRunProcessor) aggregatePartial(ctx agent.InvocationContext, a2aEvent a2a.Event, event *session.Event) []*session.Event {
	// ADK partial events should be aggregated by ADK and emitted as a non-partial artifact update.
	// That's why we skip them regardless of the actual isPartial value.
	// This is the legacy [adka2a.OutputMode].
	if a2aEvent != nil && adka2a.IsPartialFlagSet(a2aEvent.Meta()) {
		return []*session.Event{event}
	}

	// RemoteAgent event stream finished, emit any aggregated events data we have before the final event
	if statusUpdate, ok := a2aEvent.(*a2a.TaskStatusUpdateEvent); ok && statusUpdate.Status.State.Terminal() {
		return append(p.flushAggregations(ctx), event)
	}

	// RemoteAgent published a snapshot which should have all the data we potentially aggregated.
	// Reset the aggregation so that it is not published twice.
	if _, ok := a2aEvent.(*a2a.Task); ok {
		p.resetAggregations()
		return []*session.Event{event}
	}

	update, ok := a2aEvent.(*a2a.TaskArtifactUpdateEvent)
	if !ok { // do not aggregate status updates
		return []*session.Event{event}
	}

	if !update.Append { // non-append event resets aggregation
		p.removeAggregation(update.Artifact.ID)
		if update.LastChunk { // non-append event which is the last chunk must already be non-partial
			event.Partial = false
			return []*session.Event{event}
		}
	}

	aggregation := p.aggregations[update.Artifact.ID]
	if aggregation == nil {
		aggregation = &artifactAggregation{}
		p.aggregations[update.Artifact.ID] = aggregation
	}

	p.updateAggregation(update.Artifact.ID, aggregation, event)

	if !update.LastChunk {
		return []*session.Event{event}
	}

	// emit partial last chunk and follow by the non-partial aggregated event
	p.removeAggregation(update.Artifact.ID)
	return []*session.Event{event, p.buildNonPartialAggregation(ctx, aggregation)}
}

func (p *a2aAgentRunProcessor) resetAggregations() {
	p.aggregations = map[a2a.ArtifactID]*artifactAggregation{}
	p.aggregationOrder = nil
}

func (p *a2aAgentRunProcessor) flushAggregations(ctx agent.InvocationContext) []*session.Event {
	var events []*session.Event
	for _, aid := range p.aggregationOrder {
		if agg, ok := p.aggregations[aid]; ok {
			events = append(events, p.buildNonPartialAggregation(ctx, agg))
		}
	}
	p.resetAggregations()
	return events
}

func (p *a2aAgentRunProcessor) removeAggregation(aid a2a.ArtifactID) {
	delete(p.aggregations, aid)
	p.removeFromOrder(aid)
}

func (p *a2aAgentRunProcessor) removeFromOrder(aid a2a.ArtifactID) {
	p.aggregationOrder = slices.DeleteFunc(p.aggregationOrder, func(id a2a.ArtifactID) bool {
		return id == aid
	})
}

func (p *a2aAgentRunProcessor) updateAggregation(aid a2a.ArtifactID, agg *artifactAggregation, event *session.Event) {
	if event.Content != nil {
		for _, part := range event.Content.Parts {
			if part.Text != "" { // collapse small text-block parts to bigger text blocks
				if len(agg.parts) > 0 {
					lastPart := agg.parts[len(agg.parts)-1]
					// check if last part is a text block of the same 'Thought' type
					if lastPart.Text != "" && lastPart.Thought == part.Thought {
						if agg.textPart != lastPart {
							agg.text.Reset()
							agg.text.WriteString(lastPart.Text)
							agg.textPart = lastPart
						}
						agg.text.WriteString(part.Text)
						lastPart.Text = agg.text.String()
						continue
					}
				}
				agg.parts = append(agg.parts, &genai.Part{
					Text:    part.Text,
					Thought: part.Thought,
				})
			} else {
				agg.parts = append(agg.parts, part)
			}
		}
	}

	if event.CitationMetadata != nil {
		if agg.citations == nil {
			agg.citations = &genai.CitationMetadata{}
		}
		agg.citations.Citations = append(agg.citations.Citations, event.CitationMetadata.Citations...)
	}
	if event.CustomMetadata != nil {
		if agg.customMeta == nil {
			agg.customMeta = make(map[string]any)
		}
		maps.Copy(agg.customMeta, event.CustomMetadata)
	}
	if event.GroundingMetadata != nil {
		agg.grounding = event.GroundingMetadata
	}
	if event.UsageMetadata != nil { // cumulative
		agg.usage = event.UsageMetadata
	}

	p.removeFromOrder(aid)
	p.aggregationOrder = append(p.aggregationOrder, aid)
}

func (p *a2aAgentRunProcessor) buildNonPartialAggregation(ctx agent.InvocationContext, agg *artifactAggregation) *session.Event {
	parts := agg.parts
	result := adka2a.NewRemoteAgentEvent(ctx)
	result.Content = genai.NewContentFromParts(parts, genai.RoleModel)
	result.CustomMetadata = agg.customMeta
	result.GroundingMetadata = agg.grounding
	result.CitationMetadata = agg.citations
	result.UsageMetadata = agg.usage
	return result
}

// convertToSessionEvent converts A2A client SendStreamingMessage result to a session event. Returns nil if nothing should be emitted.
func a2aEventMeta(ev a2a.Event) map[string]any {
	switch v := ev.(type) {
	case nil:
		return nil
	case *a2a.Task:
		if v == nil {
			return nil
		}
		return v.Meta()
	case *a2a.TaskStatusUpdateEvent:
		if v == nil {
			return nil
		}
		return v.Meta()
	case *a2a.TaskArtifactUpdateEvent:
		if v == nil {
			return nil
		}
		return v.Meta()
	case *a2a.Message:
		if v == nil {
			return nil
		}
		return v.Meta()
	default:
		if isTypedNil(ev) {
			return nil
		}
		return ev.Meta()
	}
}

func nonNilPartConverter(pc adka2a.A2APartConverter) adka2a.A2APartConverter {
	if pc != nil {
		return pc
	}
	return func(_ context.Context, _ a2a.Event, part *a2a.Part) ([]*genai.Part, error) {
		return converters.Single(adka2a.ToGenAIPart(part))
	}
}

func stampSlotTaskMetadata(event *session.Event, responseTask *a2a.Task, rawEvent a2a.Event) {
	if event == nil {
		return
	}
	if msg, ok := rawEvent.(*a2a.Message); ok && msg != nil {
		if msg.ContextID != "" {
			if event.CustomMetadata == nil {
				event.CustomMetadata = map[string]any{}
			}
			event.CustomMetadata[adka2a.ToADKMetaKey("context_id")] = msg.ContextID
		}
		return
	}
	if responseTask == nil {
		return
	}
	if responseTask.ID == "" && responseTask.ContextID == "" {
		return
	}
	if event.CustomMetadata == nil {
		event.CustomMetadata = map[string]any{}
	}
	if responseTask.ID != "" {
		event.CustomMetadata[adka2a.ToADKMetaKey("task_id")] = string(responseTask.ID)
	}
	if responseTask.ContextID != "" {
		event.CustomMetadata[adka2a.ToADKMetaKey("context_id")] = responseTask.ContextID
	}
}

// stampLegacyTaskIDs writes task's ids over the event's legacy ids: a2a:task_id is
// string(task.ID) always, the empty string included; a2a:context_id is task.ContextID
// when it is not empty. event and task are non-nil.
func stampLegacyTaskIDs(event *session.Event, task *a2a.Task) {
	if event.CustomMetadata == nil {
		event.CustomMetadata = map[string]any{}
	}
	event.CustomMetadata[adka2a.ToADKMetaKey("task_id")] = string(task.ID)
	if task.ContextID != "" {
		event.CustomMetadata[adka2a.ToADKMetaKey("context_id")] = task.ContextID
	}
}

func (p *a2aAgentRunProcessor) convertToSessionEvent(ctx agent.InvocationContext, a2aEvent a2a.Event, responseTask *a2a.Task, err error) (*session.Event, error) {
	if err != nil {
		return nil, err
	}

	// A task, status update or artifact update is judged by the aggregated
	// task's metadata, into which a status update's metadata is merged and an
	// artifact update's is not; a message, which has no aggregated task, by its
	// own metadata. Nothing carries over from one item to the next.
	selectionMeta := a2aEventMeta(a2aEvent)
	if responseTask != nil {
		selectionMeta = responseTask.Meta()
	}
	isADKExt := hasADKExtensionMeta(selectionMeta)

	var (
		event   *session.Event
		ranSlot bool
	)
	if isADKExt && a2aEvent != nil && !isTypedNil(a2aEvent) {
		pc := nonNilPartConverter(p.partConverter)
		switch typed := a2aEvent.(type) {
		case *a2a.Task:
			if p.config.TaskConverter != nil {
				ranSlot = true
				event, err = p.config.TaskConverter(ctx, typed, pc)
			}
		case *a2a.TaskStatusUpdateEvent:
			if p.config.StatusUpdateConverter != nil {
				ranSlot = true
				event, err = p.config.StatusUpdateConverter(ctx, typed, pc)
			}
		case *a2a.TaskArtifactUpdateEvent:
			if p.config.ArtifactUpdateConverter != nil {
				ranSlot = true
				event, err = p.config.ArtifactUpdateConverter(ctx, typed, pc)
			}
		case *a2a.Message:
			if p.config.MessageConverter != nil {
				ranSlot = true
				event, err = p.config.MessageConverter(ctx, typed, pc)
			}
		}
		if ranSlot {
			if err != nil {
				return nil, fmt.Errorf("failed to convert a2aEvent: %w", err)
			}
			stampSlotTaskMetadata(event, responseTask, a2aEvent)
		}
	}

	if !ranSlot {
		if isADKExt {
			event, err = adka2a.ToSessionEventWithParts(ctx, a2aEvent, p.partConverter)
		} else {
			event, err = adka2a.LegacyResponseToSessionEvent(ctx, a2aEvent, p.partConverter)
			if err == nil && event != nil && responseTask != nil {
				stampLegacyTaskIDs(event, responseTask)
			}
		}
		if err != nil {
			return nil, fmt.Errorf("failed to convert a2aEvent: %w", err)
		}
	}

	if event != nil {
		p.updateCustomMetadata(event, a2aEvent, responseTask)
	}

	return event, nil
}

func hasADKExtensionMeta(meta map[string]any) bool {
	return isTruthy(meta[adka2a.ADKExtensionURI])
}

func (p *a2aAgentRunProcessor) runBeforeA2ARequestCallbacks(ctx agent.InvocationContext) (*session.Event, error) {
	cctx := icontext.NewCallbackContext(ctx)
	for _, callback := range p.config.BeforeRequestCallbacks {
		if cbResp, cbErr := callback(cctx, p.request); cbResp != nil || cbErr != nil {
			return cbResp, cbErr
		}
	}
	return nil, nil
}

func (p *a2aAgentRunProcessor) runBeforeRequestInterceptors(ctx agent.InvocationContext) (*session.Event, error) {
	if len(p.config.RequestInterceptors) == 0 {
		return nil, nil
	}
	cctx := icontext.NewCallbackContext(ctx)
	for _, ri := range p.config.RequestInterceptors {
		if ri.BeforeRequest == nil {
			continue
		}
		if cbResp, cbErr := ri.BeforeRequest(cctx, p.request); cbResp != nil || cbErr != nil {
			return cbResp, cbErr
		}
	}
	return nil, nil
}

func (p *a2aAgentRunProcessor) runAfterA2ARequestCallbacks(ctx agent.InvocationContext, resp *session.Event, err error) (*session.Event, error) {
	if resp == nil && err == nil {
		return nil, nil
	}
	cctx := icontext.NewCallbackContext(ctx)
	for _, callback := range p.config.AfterRequestCallbacks {
		if cbEvent, cbErr := callback(cctx, p.request, resp, err); cbEvent != nil || cbErr != nil {
			return cbEvent, cbErr
		}
	}
	return nil, nil
}

func (p *a2aAgentRunProcessor) runAfterRequestInterceptors(ctx agent.InvocationContext, a2aResp a2a.Event, resp *session.Event) (out *session.Event, ran, keep bool, err error) {
	if resp == nil {
		return nil, false, false, nil
	}
	if len(p.config.RequestInterceptors) == 0 {
		return resp, false, true, nil
	}
	var cctx agent.Context
	for _, ri := range slices.Backward(p.config.RequestInterceptors) {
		if ri.AfterRequest == nil {
			continue
		}
		if cctx == nil {
			cctx = icontext.NewCallbackContext(ctx)
		}
		ran = true
		next, riErr := ri.AfterRequest(cctx, p.request, a2aResp, resp)
		if riErr != nil {
			return nil, ran, false, riErr
		}
		if next == nil {
			return nil, ran, false, nil
		}
		resp = next
	}
	return resp, ran, true, nil
}

func (p *a2aAgentRunProcessor) serializeRequestPayload() (any, error) {
	if p.request == nil {
		return nil, nil
	}
	var v any = p.request
	if p.serverConfig != nil && p.serverConfig.SerializeRequest != nil {
		v = p.serverConfig.SerializeRequest(p.request)
	}
	if v == nil {
		return nil, nil
	}
	return converters.ToMapStructure(v)
}

func (p *a2aAgentRunProcessor) serializeResponsePayload(rawResponse a2a.Event, responseTask *a2a.Task) (any, error) {
	if rawResponse == nil && responseTask == nil {
		return nil, nil
	}
	var v any = rawResponse
	if responseTask != nil {
		v = responseTask
	}
	if p.serverConfig != nil && p.serverConfig.SerializeResponse != nil {
		var err error
		v, err = p.serverConfig.SerializeResponse(rawResponse, responseTask)
		if err != nil {
			return nil, err
		}
	}
	if v == nil {
		return nil, nil
	}
	return converters.ToMapStructure(v)
}

func (p *a2aAgentRunProcessor) updateCustomMetadata(event *session.Event, rawResponse a2a.Event, responseTask *a2a.Task) {
	if event == nil {
		return
	}
	hasRequest := p.request != nil && event.TurnComplete
	hasResponse := rawResponse != nil || responseTask != nil
	if !hasRequest && !hasResponse {
		return
	}
	if event.CustomMetadata == nil {
		event.CustomMetadata = map[string]any{}
	}
	if hasRequest {
		payload, err := p.serializeRequestPayload()
		if err == nil {
			if payload != nil {
				event.CustomMetadata[adka2a.ToADKMetaKey("request")] = payload
			}
		} else {
			event.CustomMetadata[adka2a.ToADKMetaKey("request_codec_error")] = err.Error()
		}
	}
	if hasResponse {
		payload, err := p.serializeResponsePayload(rawResponse, responseTask)
		if err == nil {
			if payload != nil {
				event.CustomMetadata[adka2a.ToADKMetaKey("response")] = payload
			}
		} else {
			event.CustomMetadata[adka2a.ToADKMetaKey("response_codec_error")] = err.Error()
		}
	}
}
