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
	"archive/zip"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"time"
)

const (
	visualFramesFormatVersion   = 1
	visualFramesType            = "video_frame_sequence"
	visualFramesDefaultMIMEType = "image/jpeg"
	visualFramesMetadataFile    = "metadata.json"
	visualFramesDir             = "frames"
	visualFramesZipMIMEType     = "application/zip"
	maxVisualCacheFrames        = 600
)

// visualFrameMIMEExtensions maps recognized image MIME types to canonical file
// extensions matching Python's stdlib mimetypes table so archived member names
// stay deterministic across hosts.
var visualFrameMIMEExtensions = map[string]string{
	"image/avif":               "avif",
	"image/bmp":                "bmp",
	"image/gif":                "gif",
	"image/heic":               "heic",
	"image/heif":               "heif",
	"image/ief":                "ief",
	"image/jpeg":               "jpeg",
	"image/jpg":                "jpeg",
	"image/pict":               "pict",
	"image/png":                "png",
	"image/svg+xml":            "svg",
	"image/tiff":               "tiff",
	"image/vnd.microsoft.icon": "ico",
	"image/webp":               "webp",
	"image/x-cmu-raster":       "ras",
	"image/x-portable-anymap":  "pnm",
	"image/x-portable-bitmap":  "pbm",
	"image/x-portable-graymap": "pgm",
	"image/x-portable-pixmap":  "ppm",
	"image/x-rgb":              "rgb",
	"image/x-xbitmap":          "xbm",
	"image/x-xpixmap":          "xpm",
	"image/x-xwindowdump":      "xwd",
}

type visualFrame struct {
	data      []byte
	mimeType  string
	timestamp time.Time
}

type visualFrameManifestEntry struct {
	FrameIndex int    `json:"frameIndex"`
	OffsetMs   int64  `json:"offsetMs"`
	FileName   string `json:"fileName"`
	MIMEType   string `json:"mimeType"`
	SizeBytes  int    `json:"sizeBytes"`
}

type visualFrameManifest struct {
	FormatVersion    int                        `json:"formatVersion"`
	Type             string                     `json:"type"`
	FrameCount       int                        `json:"frameCount"`
	StartTimestampMs int64                      `json:"startTimestampMs"`
	EndTimestampMs   int64                      `json:"endTimestampMs"`
	DurationMs       int64                      `json:"durationMs"`
	EstimatedFPS     float64                    `json:"estimatedFps"`
	Frames           []visualFrameManifestEntry `json:"frames"`
}

// roundTimeToUnixMilli rounds t to the nearest whole millisecond since the Unix
// epoch using half-to-even tie-breaking.
func roundTimeToUnixMilli(t time.Time) int64 {
	sec := t.Unix()
	nsec := int64(t.Nanosecond())
	ms := sec*1000 + nsec/1_000_000
	rem := nsec % 1_000_000
	if rem > 500_000 || (rem == 500_000 && ms%2 != 0) {
		ms++
	}
	return ms
}

// visualFrameExtension resolves the archive member file extension for mimeType,
// normalizing image/jpg to "jpeg" and falling back to "jpeg" for empty or
// unrecognized values.
func visualFrameExtension(mimeType string) string {
	raw := mimeType
	if base, _, ok := strings.Cut(raw, ";"); ok {
		raw = base
	}
	raw = strings.ToLower(strings.TrimSpace(raw))
	if ext, ok := visualFrameMIMEExtensions[raw]; ok {
		return ext
	}
	return "jpeg"
}

// clampFrameTimestamps returns a copy of frames whose wall-clock timestamps are
// non-decreasing, clamping any backwards wall-clock step to the prior maximum.
// Monotonic clock readings are stripped via Round(0) so comparisons match the
// wall-clock values serialized into the manifest.
func clampFrameTimestamps(frames []visualFrame) []visualFrame {
	if len(frames) == 0 {
		return nil
	}
	clamped := make([]visualFrame, len(frames))
	latest := frames[0].timestamp.Round(0)
	for i, f := range frames {
		ts := f.timestamp.Round(0)
		if ts.After(latest) {
			latest = ts
		}
		clamped[i] = visualFrame{
			data:      f.data,
			mimeType:  f.mimeType,
			timestamp: latest,
		}
	}
	return clamped
}

// packVisualFrames packs non-empty, non-decreasing visual frames into an
// uncompressed, unencrypted ZIP archive together with metadata.json and returns
// the archive bytes, summary custom metadata (the manifest without frames), and
// the rounded start timestamp in Unix milliseconds used for the archive filename.
func packVisualFrames(frames []visualFrame) ([]byte, map[string]any, int64, error) {
	if len(frames) == 0 {
		return nil, nil, 0, errors.New("cannot pack an empty frame list")
	}
	prev := frames[0].timestamp.Round(0)
	timestampsMs := make([]int64, len(frames))
	for i, f := range frames {
		if len(f.data) == 0 {
			return nil, nil, 0, fmt.Errorf("frame %d must contain non-empty byte data", i)
		}
		ts := f.timestamp.Round(0)
		if ts.Before(prev) {
			return nil, nil, 0, fmt.Errorf("frame %d timestamp precedes previous frame", i)
		}
		prev = ts
		timestampsMs[i] = roundTimeToUnixMilli(ts)
	}

	startMs := timestampsMs[0]
	endMs := timestampsMs[len(timestampsMs)-1]
	durationMs := endMs - startMs
	frameCount := len(frames)
	var estimatedFPS float64
	if durationMs > 0 {
		estimatedFPS = math.RoundToEven(float64(frameCount-1)*1000.0/float64(durationMs)*100.0) / 100.0
	}

	entries := make([]visualFrameManifestEntry, frameCount)
	for i, f := range frames {
		mimeType := strings.ToLower(f.mimeType)
		if mimeType == "" {
			mimeType = visualFramesDefaultMIMEType
		}
		entries[i] = visualFrameManifestEntry{
			FrameIndex: i,
			OffsetMs:   timestampsMs[i] - startMs,
			FileName:   fmt.Sprintf("%s/frame_%04d.%s", visualFramesDir, i, visualFrameExtension(mimeType)),
			MIMEType:   mimeType,
			SizeBytes:  len(f.data),
		}
	}

	manifest := visualFrameManifest{
		FormatVersion:    visualFramesFormatVersion,
		Type:             visualFramesType,
		FrameCount:       frameCount,
		StartTimestampMs: startMs,
		EndTimestampMs:   endMs,
		DurationMs:       durationMs,
		EstimatedFPS:     estimatedFPS,
		Frames:           entries,
	}

	manifestBytes, err := json.MarshalIndent(manifest, "", "  ")
	if err != nil {
		return nil, nil, 0, fmt.Errorf("marshal visual frame manifest: %w", err)
	}

	// Preallocate the ZIP buffer (payloads + manifest + per-entry local/central
	// headers and data descriptors) to avoid multi-copy reallocations on large
	// frame sequences.
	totalBytes := len(manifestBytes) + 256
	for i, entry := range entries {
		totalBytes += len(frames[i].data) + 2*len(entry.FileName) + 128
	}
	var buf bytes.Buffer
	buf.Grow(totalBytes)
	zw := zip.NewWriter(&buf)
	for i, entry := range entries {
		if err := writeStoredZipMember(zw, entry.FileName, frames[i].data); err != nil {
			_ = zw.Close()
			return nil, nil, 0, fmt.Errorf("write frame member %q: %w", entry.FileName, err)
		}
	}
	if err := writeStoredZipMember(zw, visualFramesMetadataFile, manifestBytes); err != nil {
		_ = zw.Close()
		return nil, nil, 0, fmt.Errorf("write %s: %w", visualFramesMetadataFile, err)
	}
	if err := zw.Close(); err != nil {
		return nil, nil, 0, fmt.Errorf("close visual frame archive: %w", err)
	}

	summaryMetadata := map[string]any{
		"formatVersion":    manifest.FormatVersion,
		"type":             manifest.Type,
		"frameCount":       manifest.FrameCount,
		"startTimestampMs": manifest.StartTimestampMs,
		"endTimestampMs":   manifest.EndTimestampMs,
		"durationMs":       manifest.DurationMs,
		"estimatedFps":     manifest.EstimatedFPS,
	}
	return buf.Bytes(), summaryMetadata, startMs, nil
}

func writeStoredZipMember(zw *zip.Writer, name string, data []byte) error {
	w, err := zw.CreateHeader(&zip.FileHeader{
		Name:   name,
		Method: zip.Store,
	})
	if err != nil {
		return err
	}
	_, err = w.Write(data)
	return err
}
