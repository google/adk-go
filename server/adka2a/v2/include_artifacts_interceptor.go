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
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"slices"

	"github.com/a2aproject/a2a-go/v2/a2a"

	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/session"
)

// NewIncludeArtifactsInA2AEventInterceptor returns an [ExecuteInterceptor] whose AfterEvent hook attaches saved ADK
// artifacts referenced by adkEvent.Actions.ArtifactDelta as [a2a.TaskArtifactUpdateEvent] values after the
// converted event.
//
// When event is a non-nil [*a2a.TaskStatusUpdateEvent] or [*a2a.TaskArtifactUpdateEvent], ctx.ArtifactService()
// is non-nil, and adkEvent is non-nil with a non-empty Actions.ArtifactDelta, AfterEvent loads each entry sorted
// ascending by filename via ctx.ArtifactService().Load (using ctx.AppName(), ctx.UserID(), and ctx.SessionID())
// and converts each non-nil part with [ToA2APart]. Each converted part is appended as a new
// [*a2a.TaskArtifactUpdateEvent] carrying event's TaskID and ContextID, Artifact{ID: "<filename>_<version>",
// Name: filename, Parts: [*a2a.Part]}, Append: false, LastChunk: true, and a shallow clone of event's metadata
// with adk_partial overwritten to false when it was true. Entries whose artifact or version is missing (errors
// wrapping [io/fs.ErrNotExist]), nil loaded parts, or parts for which [ToA2APart] returns nil are skipped.
//
// AfterEvent never modifies adkEvent or adkEvent.Actions.ArtifactDelta. Each adkEvent pointer is processed at most
// once per execution on its first eligible A2A event, even when all entries are skipped or produce no parts; later
// A2A events converted or fanned out from the same adkEvent return []a2a.Event{event}, nil. When event is not an
// eligible type, ctx.ArtifactService() is nil, adkEvent has no artifact delta, or no entry produces an A2A part,
// AfterEvent returns []a2a.Event{event}, nil unchanged.
//
// Pre: ctx must not be nil when AfterEvent is called directly. When event is nil or a typed nil update, AfterEvent
// returns []a2a.Event{event}, nil without loading artifacts.
// Failure: returns nil and an error wrapping the cause if ArtifactService.Load returns an error other than
// [io/fs.ErrNotExist], if [ToA2APart] returns an error, or if ctx is nil. The execution stops and no appended
// artifact update from that call is returned. Under the executor's default OutputMode without an
// [ADKEventConverterProvider], ADK events with no content parts produce no A2A event, so AfterEvent is not called
// for them.
//
// The returned ExecuteInterceptor holds no per-execution or mutable state and is safe for concurrent use across
// concurrent executions on a shared [Executor].
func NewIncludeArtifactsInA2AEventInterceptor() ExecuteInterceptor {
	return ExecuteInterceptor{
		AfterEvent: func(ctx InterceptorContext, event a2a.Event, adkEvent *session.Event) ([]a2a.Event, error) {
			if ctx == nil {
				return nil, errors.New("interceptor context is nil")
			}
			var (
				taskInfo a2a.TaskInfo
				srcMeta  map[string]any
			)
			switch v := event.(type) {
			case *a2a.TaskStatusUpdateEvent:
				if v == nil {
					return []a2a.Event{event}, nil
				}
				taskInfo = v.TaskInfo()
				srcMeta = v.Metadata
			case *a2a.TaskArtifactUpdateEvent:
				if v == nil {
					return []a2a.Event{event}, nil
				}
				taskInfo = v.TaskInfo()
				srcMeta = v.Metadata
			default:
				return []a2a.Event{event}, nil
			}

			artifactService := ctx.ArtifactService()
			if artifactService == nil || adkEvent == nil || len(adkEvent.Actions.ArtifactDelta) == 0 {
				return []a2a.Event{event}, nil
			}
			if !ctx.markArtifactsProcessed(adkEvent) {
				return []a2a.Event{event}, nil
			}

			filenames := slices.Sorted(maps.Keys(adkEvent.Actions.ArtifactDelta))
			var appended []a2a.Event
			for _, filename := range filenames {
				version := adkEvent.Actions.ArtifactDelta[filename]
				resp, err := artifactService.Load(ctx, &artifact.LoadRequest{
					AppName:   ctx.AppName(),
					UserID:    ctx.UserID(),
					SessionID: ctx.SessionID(),
					FileName:  filename,
					Version:   &version,
				})
				if errors.Is(err, fs.ErrNotExist) {
					continue
				}
				if err != nil {
					return nil, fmt.Errorf("load artifact: %w", err)
				}
				if resp == nil || resp.Part == nil {
					continue
				}
				a2aPart, err := ToA2APart(resp.Part, nil)
				if err != nil {
					return nil, fmt.Errorf("convert artifact part: %w", err)
				}
				if a2aPart == nil {
					continue
				}
				appended = append(appended, &a2a.TaskArtifactUpdateEvent{
					TaskID:    taskInfo.TaskID,
					ContextID: taskInfo.ContextID,
					Artifact: &a2a.Artifact{
						ID:    a2a.ArtifactID(fmt.Sprintf("%s_%d", filename, version)),
						Name:  filename,
						Parts: a2a.ContentParts{a2aPart},
					},
					Metadata:  cloneArtifactEventMetadata(srcMeta),
					Append:    false,
					LastChunk: true,
				})
			}
			if len(appended) == 0 {
				return []a2a.Event{event}, nil
			}
			out := make([]a2a.Event, 1, 1+len(appended))
			out[0] = event
			return append(out, appended...), nil
		},
	}
}

func cloneArtifactEventMetadata(srcMeta map[string]any) map[string]any {
	cloned := maps.Clone(srcMeta)
	if IsPartial(cloned) {
		cloned[metadataPartialKey] = false
	}
	return cloned
}
