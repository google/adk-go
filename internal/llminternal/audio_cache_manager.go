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
	artifactinternal "google.golang.org/adk/v2/internal/artifact"
	"google.golang.org/adk/v2/internal/llminternal/googlellm"
	"google.golang.org/adk/v2/platform"
	"google.golang.org/adk/v2/session"
)

// AudioCacheManager manages audio and visual frame caching and flushing for
// live streaming flows.
type AudioCacheManager struct {
	// flushMu serializes FlushCaches calls so concurrent flushes complete in
	// order while mu protects only the in-memory slices (keeping CacheInput,
	// CacheOutput, and CacheVisualFrame non-blocking during artifact I/O).
	// Lock order: flushMu -> mu.
	flushMu         sync.Mutex
	mu              sync.Mutex
	inputCache      [][]byte
	outputCache     [][]byte
	inputStartTime  time.Time
	outputStartTime time.Time
	// First chunk's MIME type per flush; raw byte concatenation assumes a
	// single continuous audio format within each turn.
	inputMimeType  string
	outputMimeType string
	visualInput    []visualFrame
}

// NewAudioCacheManager creates a new AudioCacheManager.
func NewAudioCacheManager() *AudioCacheManager {
	return &AudioCacheManager{
		inputMimeType:  "audio/pcm",
		outputMimeType: "audio/pcm",
	}
}

// CacheInput appends an incoming user audio chunk to the input cache.
// Non-empty MIME types without an "audio/" prefix are ignored. An empty
// mimeType defaults to "audio/pcm" when starting a new cache; callers that want
// to drop unlabeled blobs should filter before calling CacheInput. The payload
// slice is cloned on entry. Safe for concurrent use.
func (m *AudioCacheManager) CacheInput(ctx context.Context, data []byte, mimeType string) {
	if mimeType != "" && !strings.HasPrefix(mimeType, "audio/") {
		return
	}
	copied := bytes.Clone(data)
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.inputCache) == 0 {
		m.inputStartTime = platform.Now(ctx)
		if mimeType != "" {
			m.inputMimeType = mimeType
		} else {
			m.inputMimeType = "audio/pcm"
		}
	}
	m.inputCache = append(m.inputCache, copied)
}

// CacheOutput appends an outgoing model audio chunk to the output cache.
// Non-empty MIME types without an "audio/" prefix are ignored. An empty
// mimeType defaults to "audio/pcm" when starting a new cache; callers that want
// to drop unlabeled blobs should filter before calling CacheOutput. The payload
// slice is cloned on entry. Safe for concurrent use.
func (m *AudioCacheManager) CacheOutput(ctx context.Context, data []byte, mimeType string) {
	if mimeType != "" && !strings.HasPrefix(mimeType, "audio/") {
		return
	}
	copied := bytes.Clone(data)
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.outputCache) == 0 {
		m.outputStartTime = platform.Now(ctx)
		if mimeType != "" {
			m.outputMimeType = mimeType
		} else {
			m.outputMimeType = "audio/pcm"
		}
	}
	m.outputCache = append(m.outputCache, copied)
}

// CacheVisualFrame appends an incoming user image frame for the next turn
// flush. Only MIME types starting with "image/" (case-sensitive) with non-empty
// payloads are kept. Up to 600 frames are retained in FIFO order, dropping the
// oldest first. The payload slice is cloned on entry. Safe for concurrent use.
func (m *AudioCacheManager) CacheVisualFrame(ctx context.Context, data []byte, mimeType string) {
	if !strings.HasPrefix(mimeType, "image/") || len(data) == 0 {
		return
	}
	copied := slices.Clone(data)

	m.mu.Lock()
	defer m.mu.Unlock()
	frame := visualFrame{
		data:      copied,
		mimeType:  mimeType,
		timestamp: platform.Now(ctx).Round(0),
	}
	if len(m.visualInput) >= maxVisualCacheFrames {
		copy(m.visualInput, m.visualInput[1:])
		m.visualInput[len(m.visualInput)-1] = frame
		return
	}
	m.visualInput = append(m.visualInput, frame)
}

type pendingAudioCache struct {
	chunks    [][]byte
	cacheType string
	mimeType  string
	startTime time.Time
}

// FlushCaches detaches and saves the requested audio and visual caches to the
// artifact service, returning file-data events in fixed order: user audio,
// model audio, then user visual frames.
//
// When flushUser is true, both user audio and user visual frames are flushed;
// when flushUser is false, both remain cached for a later turn completion.
//
// Each requested cache is emptied before its artifact save begins, so data
// cached while a save is in flight belongs to the next flush and failed caches
// are dropped. Caches are flushed independently: a save failure on one cache
// leaves the other requested caches to be saved and returned.
//
// If multiple caches fail, the returned error joins all failures with
// errors.Join. When some caches succeed and others fail, FlushCaches returns
// both the created events and the non-nil joined error. Flushing model audio
// requires a non-nil ctx.Agent(); if it is nil, that cache fails with an error
// before calling Save. If ctx is canceled before or during a flush, requested
// caches remain emptied, remaining saves are skipped, and FlushCaches returns
// any events already created together with the joined error (including
// ctx.Err()). If ctx is nil, or ctx.Session() or ctx.Artifacts() returns nil,
// requested caches are still emptied and FlushCaches returns (nil, nil).
//
// Preconditions: m is non-nil. Safe for concurrent use with CacheInput,
// CacheOutput, CacheVisualFrame, and other FlushCaches calls.
func (m *AudioCacheManager) FlushCaches(ctx agent.InvocationContext, flushUser, flushModel bool) ([]*session.Event, error) {
	m.flushMu.Lock()
	defer m.flushMu.Unlock()

	var (
		pending       []pendingAudioCache
		pendingVisual []visualFrame
	)

	m.mu.Lock()
	if flushUser && len(m.inputCache) > 0 {
		pending = append(pending, pendingAudioCache{
			chunks:    m.inputCache,
			cacheType: "input_audio",
			mimeType:  m.inputMimeType,
			startTime: m.inputStartTime,
		})
		m.inputCache = nil
	}
	if flushModel && len(m.outputCache) > 0 {
		pending = append(pending, pendingAudioCache{
			chunks:    m.outputCache,
			cacheType: "output_audio",
			mimeType:  m.outputMimeType,
			startTime: m.outputStartTime,
		})
		m.outputCache = nil
	}
	if flushUser && len(m.visualInput) > 0 {
		pendingVisual = m.visualInput
		m.visualInput = nil
	}
	m.mu.Unlock()

	if (len(pending) == 0 && len(pendingVisual) == 0) || ctx == nil {
		return nil, nil
	}
	arts := ctx.Artifacts()
	sess := ctx.Session()
	if arts == nil || sess == nil {
		return nil, nil
	}

	var (
		events []*session.Event
		errs   []error
	)
	for _, p := range pending {
		if err := ctx.Err(); err != nil {
			errs = append(errs, err)
			return events, errors.Join(errs...)
		}
		ev, err := m.flushCache(ctx, arts, sess, p)
		if err != nil {
			errs = append(errs, err)
			continue
		}
		events = append(events, ev)
	}

	if len(pendingVisual) > 0 {
		if err := ctx.Err(); err != nil {
			errs = append(errs, err)
			return events, errors.Join(errs...)
		}
		ev, err := m.flushVisualCache(ctx, arts, sess, pendingVisual)
		if err != nil {
			errs = append(errs, err)
		} else if ev != nil {
			events = append(events, ev)
		}
	}

	return events, errors.Join(errs...)
}

func (m *AudioCacheManager) flushCache(ctx agent.InvocationContext, arts agent.Artifacts, sess session.Session, p pendingAudioCache) (*session.Event, error) {
	author := "user"
	role := "user"
	if p.cacheType != "input_audio" {
		if ctx.Agent() == nil {
			return nil, fmt.Errorf("failed to flush %s cache: agent is nil", p.cacheType)
		}
		author = ctx.Agent().Name()
		role = "model"
	}

	var buf bytes.Buffer
	for _, chunk := range p.chunks {
		buf.Write(chunk)
	}
	combinedData := buf.Bytes()

	timestamp := p.startTime.UnixMilli()
	ext := audioFileExtension(p.mimeType)
	filename := fmt.Sprintf("adk_live_audio_storage_%s_%d.%s", p.cacheType, timestamp, ext)

	part := genai.NewPartFromBytes(combinedData, p.mimeType)
	resp, err := arts.Save(ctx, filename, part)
	if err != nil {
		return nil, fmt.Errorf("failed to save %s artifact: %w", p.cacheType, err)
	}

	artifactRef := fmt.Sprintf("artifact://%s/%s/%s/%s/%s#%d", sess.AppName(), sess.UserID(), sess.ID(), googlellm.LiveArtifactNamespace, filename, resp.Version)

	ev := session.NewEvent(ctx, ctx.InvocationID())
	ev.Author = author
	// Deliberate divergence from adk-python (_realtime_cache_manager.py:91-106):
	// stamp the invocation branch so flushed audio events stay scoped to
	// sub-agent branches in contents_processor.go.
	ev.Branch = ctx.Branch()
	ev.Timestamp = p.startTime
	ev.Content = &genai.Content{
		Role: role,
		Parts: []*genai.Part{
			{
				FileData: &genai.FileData{
					FileURI:  artifactRef,
					MIMEType: p.mimeType,
				},
			},
		},
	}

	return ev, nil
}

func (m *AudioCacheManager) flushVisualCache(ctx agent.InvocationContext, arts agent.Artifacts, sess session.Session, frames []visualFrame) (*session.Event, error) {
	clamped := clampFrameTimestamps(frames)
	archiveBytes, customMetadata, startMs, err := packVisualFrames(clamped)
	if err != nil {
		return nil, fmt.Errorf("failed to pack visual frames: %w", err)
	}

	filename := fmt.Sprintf("adk_live_visual_storage_input_visual_%d.zip", startMs)
	part := genai.NewPartFromBytes(archiveBytes, visualFramesZipMIMEType)
	resp, err := artifactinternal.SaveWithMetadata(ctx, arts, filename, part, customMetadata)
	if err != nil {
		return nil, fmt.Errorf("failed to save visual frame archive: %w", err)
	}

	artifactRef := fmt.Sprintf("artifact://%s/%s/%s/%s/%s#%d", sess.AppName(), sess.UserID(), sess.ID(), googlellm.LiveArtifactNamespace, filename, resp.Version)

	ev := session.NewEvent(ctx, ctx.InvocationID())
	ev.Author = "user"
	ev.Branch = ctx.Branch()
	ev.Timestamp = clamped[0].timestamp
	ev.Content = &genai.Content{
		Role: "user",
		Parts: []*genai.Part{
			{
				FileData: &genai.FileData{
					FileURI:  artifactRef,
					MIMEType: visualFramesZipMIMEType,
				},
			},
		},
	}

	return ev, nil
}

func audioFileExtension(mimeType string) string {
	after, ok := strings.CutPrefix(mimeType, "audio/")
	if !ok {
		return "pcm"
	}
	after, _, _ = strings.Cut(after, ";")
	after = strings.TrimSpace(after)
	if !isValidAudioExtension(after) {
		return "pcm"
	}
	return after
}

func isValidAudioExtension(s string) bool {
	if s == "" || strings.HasSuffix(s, ".") || strings.Contains(s, "..") {
		return false
	}
	for i := range len(s) {
		c := s[i]
		isAlnum := (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
		if i == 0 {
			if !isAlnum {
				return false
			}
			continue
		}
		if !isAlnum && c != '.' && c != '_' && c != '+' && c != '-' {
			return false
		}
	}
	return true
}
