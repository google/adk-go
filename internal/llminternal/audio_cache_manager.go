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

package llminternal

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

// AudioCacheManager manages audio and visual frame caching and flushing for live streaming flows.
type AudioCacheManager struct {
	mu              sync.Mutex
	inputCache      [][]byte
	outputCache     [][]byte
	inputStartTime  time.Time
	outputStartTime time.Time
	inputMimeType   string
	outputMimeType  string
	visualInput     []visualFrame
	maxVisualFrames int
}

// NewAudioCacheManager creates a new AudioCacheManager.
func NewAudioCacheManager() *AudioCacheManager {
	return &AudioCacheManager{
		inputMimeType:   "audio/pcm",
		outputMimeType:  "audio/pcm",
		maxVisualFrames: defaultMaxVisualCacheFrames,
	}
}

func newAudioCacheManagerWithMaxVisualFrames(maxFrames int) (*AudioCacheManager, error) {
	if maxFrames < 1 {
		return nil, errors.New("max visual cache frames must be at least 1")
	}
	mgr := NewAudioCacheManager()
	mgr.maxVisualFrames = maxFrames
	return mgr, nil
}

// CacheInput caches incoming user audio data.
func (m *AudioCacheManager) CacheInput(ctx context.Context, data []byte, mimeType string) {
	if mimeType != "" && !strings.HasPrefix(mimeType, "audio/") {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.inputCache) == 0 {
		m.inputStartTime = platform.Now(ctx)
		if mimeType != "" {
			m.inputMimeType = mimeType
		}
	}
	m.inputCache = append(m.inputCache, data)
}

// CacheOutput caches outgoing model audio data.
func (m *AudioCacheManager) CacheOutput(ctx context.Context, data []byte, mimeType string) {
	if mimeType != "" && !strings.HasPrefix(mimeType, "audio/") {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.outputCache) == 0 {
		m.outputStartTime = platform.Now(ctx)
		if mimeType != "" {
			m.outputMimeType = mimeType
		}
	}
	m.outputCache = append(m.outputCache, data)
}

// CacheVisualFrame caches an incoming user image frame for the next turn flush.
// Only MIME types starting with "image/" (case-sensitive) with non-empty byte
// payloads are kept. Up to maxVisualFrames (default 600) frames are retained,
// dropping the oldest first. The payload slice is cloned on entry.
func (m *AudioCacheManager) CacheVisualFrame(ctx context.Context, data []byte, mimeType string) {
	if !strings.HasPrefix(mimeType, "image/") || len(data) == 0 {
		return
	}
	copied := slices.Clone(data)

	m.mu.Lock()
	defer m.mu.Unlock()
	limit := m.maxVisualFrames
	if limit < 1 {
		limit = defaultMaxVisualCacheFrames
	}
	if excess := len(m.visualInput) + 1 - limit; excess > 0 {
		copy(m.visualInput, m.visualInput[excess:])
		clear(m.visualInput[len(m.visualInput)-excess:])
		m.visualInput = m.visualInput[:len(m.visualInput)-excess]
	}
	m.visualInput = append(m.visualInput, visualFrame{
		data:      copied,
		mimeType:  mimeType,
		timestamp: platform.Now(ctx).Round(0),
	})
}

type pendingAudioCache struct {
	chunks    [][]byte
	cacheType string
	mimeType  string
	startTime time.Time
}

type artifactMetadataSaver interface {
	SaveWithMetadata(ctx context.Context, name string, data *genai.Part, customMetadata map[string]any) (*artifact.SaveResponse, error)
}

func saveArtifactWithMetadata(ctx context.Context, arts agent.Artifacts, name string, part *genai.Part, customMetadata map[string]any) (*artifact.SaveResponse, error) {
	if len(customMetadata) > 0 {
		if saver, ok := arts.(artifactMetadataSaver); ok {
			return saver.SaveWithMetadata(ctx, name, part, customMetadata)
		}
	}
	return arts.Save(ctx, name, part)
}

func artifactServiceMissing(arts agent.Artifacts) bool {
	if arts == nil {
		return true
	}
	_, missing := arts.(interface{ ArtifactServiceErr() error })
	return missing
}

// FlushCaches detaches and saves the requested audio and visual caches to the
// artifact service, returning file-data events in fixed order: user audio,
// model audio, then user visual frames.
//
// When flushUser is true, both user audio and user visual frames are flushed;
// when flushUser is false, both stay cached for a later turn completion.
// Each requested cache is emptied before its artifact save begins, so media
// cached while a save is in flight belongs to the next flush and failed caches
// are dropped. Caches are flushed independently: a save failure on one cache
// leaves the remaining caches to be detached, saved, and returned.
//
// If multiple caches fail, the returned error joins all failures with
// errors.Join. When some caches succeed and others fail, FlushCaches returns
// both the created events and the non-nil joined error. If ctx is canceled
// before or during a flush, requested caches remain emptied, remaining saves
// are skipped, and FlushCaches returns any events already created together with
// the joined error (including ctx.Err()). If ctx, ctx.Session(), or the
// artifact service is missing, requested caches are still emptied and
// FlushCaches returns (nil, nil).
//
// Preconditions: m is non-nil (constructed with NewAudioCacheManager for the
// default audio/pcm MIME type). When ctx, ctx.Session(), and ctx.Artifacts()
// are all present, ctx.Agent() must be non-nil.
// Safe for concurrent use with CacheInput, CacheOutput, CacheVisualFrame, and
// other FlushCaches calls.
func (m *AudioCacheManager) FlushCaches(ctx agent.InvocationContext, flushUser, flushModel bool) ([]*session.Event, error) {
	return m.flushCaches(ctx, flushUser, flushModel, flushUser)
}

func (m *AudioCacheManager) flushCaches(ctx agent.InvocationContext, flushUserAudio, flushModelAudio, flushUserVisual bool) ([]*session.Event, error) {
	var (
		pendingAudio  []pendingAudioCache
		pendingVisual []visualFrame
	)

	m.mu.Lock()
	if flushUserAudio && len(m.inputCache) > 0 {
		pendingAudio = append(pendingAudio, pendingAudioCache{
			chunks:    m.inputCache,
			cacheType: "input_audio",
			mimeType:  m.inputMimeType,
			startTime: m.inputStartTime,
		})
		m.inputCache = nil
	}
	if flushModelAudio && len(m.outputCache) > 0 {
		pendingAudio = append(pendingAudio, pendingAudioCache{
			chunks:    m.outputCache,
			cacheType: "output_audio",
			mimeType:  m.outputMimeType,
			startTime: m.outputStartTime,
		})
		m.outputCache = nil
	}
	if flushUserVisual && len(m.visualInput) > 0 {
		pendingVisual = m.visualInput
		m.visualInput = nil
	}
	m.mu.Unlock()

	if (len(pendingAudio) == 0 && len(pendingVisual) == 0) || ctx == nil || artifactServiceMissing(ctx.Artifacts()) || ctx.Session() == nil {
		return nil, nil
	}

	var (
		events []*session.Event
		errs   []error
	)
	for _, p := range pendingAudio {
		if err := ctx.Err(); err != nil {
			errs = append(errs, err)
			return events, errors.Join(errs...)
		}
		ev, err := m.flushCache(ctx, p.chunks, p.cacheType, p.mimeType, p.startTime)
		if err != nil {
			errs = append(errs, err)
			continue
		}
		if ev != nil {
			events = append(events, ev)
		}
	}
	if len(pendingVisual) > 0 {
		if err := ctx.Err(); err != nil {
			errs = append(errs, err)
			return events, errors.Join(errs...)
		}
		ev, err := m.flushVisualCache(ctx, pendingVisual)
		if err != nil {
			errs = append(errs, err)
		} else if ev != nil {
			events = append(events, ev)
		}
	}

	return events, errors.Join(errs...)
}

func (m *AudioCacheManager) flushCache(ctx agent.InvocationContext, cache [][]byte, cacheType, mimeType string, startTime time.Time) (*session.Event, error) {
	if len(cache) == 0 || ctx == nil || artifactServiceMissing(ctx.Artifacts()) || ctx.Session() == nil {
		return nil, nil
	}

	var buf bytes.Buffer
	for _, chunk := range cache {
		buf.Write(chunk)
	}
	combinedData := buf.Bytes()

	timestamp := startTime.UnixMilli()
	ext := audioFileExtension(mimeType)

	filename := fmt.Sprintf("adk_live_audio_storage_%s_%d.%s", cacheType, timestamp, ext)

	part := genai.NewPartFromBytes(combinedData, mimeType)
	resp, err := ctx.Artifacts().Save(ctx, filename, part)
	if err != nil {
		return nil, fmt.Errorf("failed to save audio artifact: %w", err)
	}

	author := ctx.Agent().Name()
	role := "model"
	if cacheType == "input_audio" {
		author = "user"
		role = "user"
	}

	return buildLiveArtifactEvent(ctx, author, role, filename, mimeType, resp.Version, startTime), nil
}

func (m *AudioCacheManager) flushVisualCache(ctx agent.InvocationContext, frames []visualFrame) (*session.Event, error) {
	if len(frames) == 0 || ctx == nil || artifactServiceMissing(ctx.Artifacts()) || ctx.Session() == nil {
		return nil, nil
	}

	clamped := clampFrameTimestamps(frames)
	archiveBytes, customMetadata, startMs, err := packVisualFrames(clamped)
	if err != nil {
		return nil, fmt.Errorf("failed to pack visual frames: %w", err)
	}

	filename := fmt.Sprintf("adk_live_visual_storage_input_visual_%d.zip", startMs)
	part := genai.NewPartFromBytes(archiveBytes, visualFramesZipMIMEType)
	resp, err := saveArtifactWithMetadata(ctx, ctx.Artifacts(), filename, part, customMetadata)
	if err != nil {
		return nil, fmt.Errorf("failed to save visual frame archive: %w", err)
	}

	return buildLiveArtifactEvent(ctx, "user", "user", filename, visualFramesZipMIMEType, resp.Version, clamped[0].timestamp), nil
}

func buildLiveArtifactEvent(ctx agent.InvocationContext, author, role, filename, mimeType string, version int64, timestamp time.Time) *session.Event {
	sess := ctx.Session()
	artifactRef := fmt.Sprintf("artifact://%s/%s/%s/%s/%s#%d", sess.AppName(), sess.UserID(), sess.ID(), googlellm.LiveArtifactNamespace, filename, version)

	ev := session.NewEvent(ctx, ctx.InvocationID())
	ev.Author = author
	ev.Branch = ctx.Branch()
	ev.Timestamp = timestamp
	ev.Content = &genai.Content{
		Role: role,
		Parts: []*genai.Part{
			{
				FileData: &genai.FileData{
					FileURI:  artifactRef,
					MIMEType: mimeType,
				},
			},
		},
	}
	return ev
}

func audioFileExtension(mimeType string) string {
	after, ok := strings.CutPrefix(mimeType, "audio/")
	if !ok {
		return "pcm"
	}
	if sub, _, ok := strings.Cut(after, ";"); ok {
		after = sub
	}
	after = strings.TrimSpace(after)
	if idx := strings.LastIndex(after, "/"); idx >= 0 {
		after = strings.TrimSpace(after[idx+1:])
	}
	if after == "" || after == "." || after == ".." || strings.Contains(after, `\`) {
		return "pcm"
	}
	return after
}
