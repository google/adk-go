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
	"io"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
)

func readZipMember(t *testing.T, f *zip.File) []byte {
	t.Helper()
	rc, err := f.Open()
	if err != nil {
		t.Fatalf("open zip member %q: %v", f.Name, err)
	}
	defer func() { _ = rc.Close() }()
	data, err := io.ReadAll(rc)
	if err != nil {
		t.Fatalf("read zip member %q: %v", f.Name, err)
	}
	return data
}

func TestPackVisualFrames_LayoutAndManifest(t *testing.T) {
	t.Parallel()

	frame0 := []byte{0xff, 0xd8, 0xff, 0x00, 0x01}
	frame1 := []byte{0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a}
	frame2 := []byte("RIFF\x00\x00\x00\x00WEBP")

	frames := []visualFrame{
		{data: frame0, mimeType: "image/jpeg", timestamp: time.Unix(10, 0).UTC()},
		{data: frame1, mimeType: "image/png", timestamp: time.Unix(10, 250_000_000).UTC()},
		{data: frame2, mimeType: "image/webp", timestamp: time.Unix(10, 500_000_000).UTC()},
	}

	archiveBytes, summary, startMs, err := packVisualFrames(frames)
	if err != nil {
		t.Fatalf("packVisualFrames failed: %v", err)
	}
	if startMs != 10000 {
		t.Errorf("startMs = %d, want 10000", startMs)
	}

	wantSummary := map[string]any{
		"formatVersion":    1,
		"type":             "video_frame_sequence",
		"frameCount":       3,
		"startTimestampMs": int64(10000),
		"endTimestampMs":   int64(10500),
		"durationMs":       int64(500),
		"estimatedFps":     4.0,
	}
	if diff := cmp.Diff(wantSummary, summary); diff != "" {
		t.Errorf("summary metadata mismatch (-want +got):\n%s", diff)
	}
	if _, hasFrames := summary["frames"]; hasFrames {
		t.Errorf("summary metadata unexpectedly contains %q key", "frames")
	}

	zr, err := zip.NewReader(bytes.NewReader(archiveBytes), int64(len(archiveBytes)))
	if err != nil {
		t.Fatalf("zip.NewReader failed: %v", err)
	}

	gotNames := make([]string, len(zr.File))
	members := make(map[string][]byte, len(zr.File))
	for i, f := range zr.File {
		gotNames[i] = f.Name
		if f.Method != zip.Store {
			t.Errorf("member %q Method = %d, want zip.Store (%d)", f.Name, f.Method, zip.Store)
		}
		if f.Flags&0x61 != 0 {
			t.Errorf("member %q Flags = 0x%x, want encryption/unsupported bits (0x61) clear", f.Name, f.Flags)
		}
		members[f.Name] = readZipMember(t, f)
	}

	wantNames := []string{
		"frames/frame_0000.jpeg",
		"frames/frame_0001.png",
		"frames/frame_0002.webp",
		"metadata.json",
	}
	if diff := cmp.Diff(wantNames, gotNames); diff != "" {
		t.Fatalf("zip member list mismatch (-want +got):\n%s", diff)
	}

	if !bytes.Equal(members["frames/frame_0000.jpeg"], frame0) {
		t.Errorf("frame 0 bytes mismatch")
	}
	if !bytes.Equal(members["frames/frame_0001.png"], frame1) {
		t.Errorf("frame 1 bytes mismatch")
	}
	if !bytes.Equal(members["frames/frame_0002.webp"], frame2) {
		t.Errorf("frame 2 bytes mismatch")
	}

	var gotManifest visualFrameManifest
	if err := json.Unmarshal(members["metadata.json"], &gotManifest); err != nil {
		t.Fatalf("unmarshal metadata.json failed: %v", err)
	}
	wantManifest := visualFrameManifest{
		FormatVersion:    1,
		Type:             "video_frame_sequence",
		FrameCount:       3,
		StartTimestampMs: 10000,
		EndTimestampMs:   10500,
		DurationMs:       500,
		EstimatedFPS:     4.0,
		Frames: []visualFrameManifestEntry{
			{FrameIndex: 0, OffsetMs: 0, FileName: "frames/frame_0000.jpeg", MIMEType: "image/jpeg", SizeBytes: len(frame0)},
			{FrameIndex: 1, OffsetMs: 250, FileName: "frames/frame_0001.png", MIMEType: "image/png", SizeBytes: len(frame1)},
			{FrameIndex: 2, OffsetMs: 500, FileName: "frames/frame_0002.webp", MIMEType: "image/webp", SizeBytes: len(frame2)},
		},
	}
	if diff := cmp.Diff(wantManifest, gotManifest); diff != "" {
		t.Errorf("metadata.json mismatch (-want +got):\n%s", diff)
	}
}

func TestPackVisualFrames_SingleFrameAndZeroDurationFPS(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name           string
		frames         []visualFrame
		wantDurationMs int64
		wantFPS        float64
		wantFiles      []string
		wantMIMETypes  []string
	}{
		{
			name: "single frame",
			frames: []visualFrame{
				{data: []byte("png-bytes"), mimeType: "image/png", timestamp: time.Unix(20, 0).UTC()},
			},
			wantDurationMs: 0,
			wantFPS:        0.0,
			wantFiles:      []string{"frames/frame_0000.png"},
			wantMIMETypes:  []string{"image/png"},
		},
		{
			name: "two frames sharing one millisecond",
			frames: []visualFrame{
				{data: []byte("a"), mimeType: "", timestamp: time.Unix(20, 100_000).UTC()},
				{data: []byte("bb"), mimeType: "IMAGE/PNG", timestamp: time.Unix(20, 400_000).UTC()},
			},
			wantDurationMs: 0,
			wantFPS:        0.0,
			wantFiles:      []string{"frames/frame_0000.jpeg", "frames/frame_0001.png"},
			wantMIMETypes:  []string{"image/jpeg", "image/png"},
		},
		{
			name: "fractional fps rounded to two decimals",
			frames: []visualFrame{
				{data: []byte("a"), mimeType: "image/jpeg", timestamp: time.Unix(0, 0).UTC()},
				{data: []byte("b"), mimeType: "image/jpeg", timestamp: time.Unix(0, 200_000_000).UTC()},
				{data: []byte("c"), mimeType: "image/jpeg", timestamp: time.Unix(0, 500_000_000).UTC()},
				{data: []byte("d"), mimeType: "image/jpeg", timestamp: time.Unix(0, 700_000_000).UTC()},
			},
			wantDurationMs: 700,
			wantFPS:        4.29,
			wantFiles: []string{
				"frames/frame_0000.jpeg",
				"frames/frame_0001.jpeg",
				"frames/frame_0002.jpeg",
				"frames/frame_0003.jpeg",
			},
			wantMIMETypes: []string{"image/jpeg", "image/jpeg", "image/jpeg", "image/jpeg"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			archiveBytes, summary, _, err := packVisualFrames(tc.frames)
			if err != nil {
				t.Fatalf("packVisualFrames failed: %v", err)
			}
			if summary["durationMs"] != tc.wantDurationMs {
				t.Errorf("summary[durationMs] = %v, want %d", summary["durationMs"], tc.wantDurationMs)
			}
			if summary["estimatedFps"] != tc.wantFPS {
				t.Errorf("summary[estimatedFps] = %v, want %v", summary["estimatedFps"], tc.wantFPS)
			}

			zr, err := zip.NewReader(bytes.NewReader(archiveBytes), int64(len(archiveBytes)))
			if err != nil {
				t.Fatalf("zip.NewReader failed: %v", err)
			}
			var manifest visualFrameManifest
			for _, f := range zr.File {
				if f.Name == visualFramesMetadataFile {
					if err := json.Unmarshal(readZipMember(t, f), &manifest); err != nil {
						t.Fatalf("unmarshal metadata.json: %v", err)
					}
				}
			}
			gotFiles := make([]string, len(manifest.Frames))
			gotMIMEs := make([]string, len(manifest.Frames))
			for i, entry := range manifest.Frames {
				gotFiles[i] = entry.FileName
				gotMIMEs[i] = entry.MIMEType
			}
			if diff := cmp.Diff(tc.wantFiles, gotFiles); diff != "" {
				t.Errorf("manifest frame file names mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.wantMIMETypes, gotMIMEs); diff != "" {
				t.Errorf("manifest frame MIME types mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestPackVisualFrames_MillisecondRoundingConsistency(t *testing.T) {
	t.Parallel()

	frames := []visualFrame{
		{data: []byte("f0"), mimeType: "image/jpeg", timestamp: time.Unix(0, 400_000).UTC()},
		{data: []byte("f1"), mimeType: "image/jpeg", timestamp: time.Unix(0, 1_600_000).UTC()},
	}
	archiveBytes, summary, startMs, err := packVisualFrames(frames)
	if err != nil {
		t.Fatalf("packVisualFrames failed: %v", err)
	}
	if startMs != 0 {
		t.Errorf("startMs = %d, want 0", startMs)
	}
	if summary["startTimestampMs"] != int64(0) || summary["endTimestampMs"] != int64(2) || summary["durationMs"] != int64(2) {
		t.Errorf("summary timestamps = (%v, %v, %v), want (0, 2, 2)", summary["startTimestampMs"], summary["endTimestampMs"], summary["durationMs"])
	}

	zr, err := zip.NewReader(bytes.NewReader(archiveBytes), int64(len(archiveBytes)))
	if err != nil {
		t.Fatalf("zip.NewReader failed: %v", err)
	}
	var manifest visualFrameManifest
	for _, f := range zr.File {
		if f.Name == visualFramesMetadataFile {
			if err := json.Unmarshal(readZipMember(t, f), &manifest); err != nil {
				t.Fatalf("unmarshal metadata.json: %v", err)
			}
		}
	}
	wantOffsets := []int64{0, 2}
	gotOffsets := []int64{manifest.Frames[0].OffsetMs, manifest.Frames[1].OffsetMs}
	if diff := cmp.Diff(wantOffsets, gotOffsets); diff != "" {
		t.Errorf("offsetMs mismatch (-want +got):\n%s", diff)
	}

	for _, tc := range []struct {
		name string
		t    time.Time
		want int64
	}{
		{name: "exact half rounds to even down", t: time.Unix(100, 500_000).UTC(), want: 100000},
		{name: "exact half rounds to even up", t: time.Unix(100, 1_500_000).UTC(), want: 100002},
		{name: "just below half", t: time.Unix(100, 499_999).UTC(), want: 100000},
		{name: "just above half", t: time.Unix(100, 500_001).UTC(), want: 100001},
		{name: "negative half to even up", t: time.Unix(-2, 999_500_000).UTC(), want: -1000},
		{name: "negative half to even down", t: time.Unix(-1, 500_000).UTC(), want: -1000},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := roundTimeToUnixMilli(tc.t); got != tc.want {
				t.Errorf("roundTimeToUnixMilli(%v) = %d, want %d", tc.t, got, tc.want)
			}
		})
	}
}

func TestClampFrameTimestamps(t *testing.T) {
	t.Parallel()

	if got := clampFrameTimestamps(nil); got != nil {
		t.Errorf("clampFrameTimestamps(nil) = %v, want nil", got)
	}

	t150 := time.UnixMilli(150).UTC()
	t180 := time.UnixMilli(180).UTC()
	t200 := time.UnixMilli(200).UTC()
	t250 := time.UnixMilli(250).UTC()
	input := []visualFrame{
		{data: []byte("0"), mimeType: "image/jpeg", timestamp: t200},
		{data: []byte("1"), mimeType: "image/jpeg", timestamp: t150},
		{data: []byte("2"), mimeType: "image/jpeg", timestamp: t180},
		{data: []byte("3"), mimeType: "image/jpeg", timestamp: t250},
	}

	got := clampFrameTimestamps(input)
	wantTimestamps := []time.Time{t200, t200, t200, t250}
	gotTimestamps := make([]time.Time, len(got))
	for i, f := range got {
		gotTimestamps[i] = f.timestamp
	}
	if diff := cmp.Diff(wantTimestamps, gotTimestamps); diff != "" {
		t.Errorf("clamped timestamps mismatch (-want +got):\n%s", diff)
	}
	if !input[1].timestamp.Equal(t150) {
		t.Errorf("clampFrameTimestamps mutated input slice: input[1].timestamp = %v, want %v", input[1].timestamp, t150)
	}

	t.Run("strips monotonic clock readings", func(t *testing.T) {
		t.Parallel()
		// time.Now() carries a monotonic reading; Round(0) drops it.
		now := time.Now()
		clamped := clampFrameTimestamps([]visualFrame{
			{data: []byte("0"), mimeType: "image/jpeg", timestamp: now},
			{data: []byte("1"), mimeType: "image/jpeg", timestamp: now.Add(5 * time.Millisecond)},
		})
		// == / != compare the monotonic reading too, so this holds only once it is stripped.
		if clamped[0].timestamp != clamped[0].timestamp.Round(0) {
			t.Errorf("clamped[0].timestamp still carries monotonic reading: %v", clamped[0].timestamp)
		}
		if clamped[1].timestamp != clamped[1].timestamp.Round(0) {
			t.Errorf("clamped[1].timestamp still carries monotonic reading: %v", clamped[1].timestamp)
		}
	})
}

func TestVisualFrameExtension(t *testing.T) {
	t.Parallel()

	tests := []struct {
		mimeType string
		want     string
	}{
		{mimeType: "image/avif", want: "avif"},
		{mimeType: "image/bmp", want: "bmp"},
		{mimeType: "image/gif", want: "gif"},
		{mimeType: "image/heic", want: "heic"},
		{mimeType: "image/heif", want: "heif"},
		{mimeType: "image/ief", want: "ief"},
		{mimeType: "image/jpeg", want: "jpeg"},
		{mimeType: "image/jpg", want: "jpeg"},
		{mimeType: "image/pict", want: "pict"},
		{mimeType: "image/png", want: "png"},
		{mimeType: "image/svg+xml", want: "svg"},
		{mimeType: "image/tiff", want: "tiff"},
		{mimeType: "image/vnd.microsoft.icon", want: "ico"},
		{mimeType: "image/webp", want: "webp"},
		{mimeType: "image/x-cmu-raster", want: "ras"},
		{mimeType: "image/x-portable-anymap", want: "pnm"},
		{mimeType: "image/x-portable-bitmap", want: "pbm"},
		{mimeType: "image/x-portable-graymap", want: "pgm"},
		{mimeType: "image/x-portable-pixmap", want: "ppm"},
		{mimeType: "image/x-rgb", want: "rgb"},
		{mimeType: "image/x-xbitmap", want: "xbm"},
		{mimeType: "image/x-xpixmap", want: "xpm"},
		{mimeType: "image/x-xwindowdump", want: "xwd"},
		{mimeType: "image/png;codecs=foo", want: "png"},
		{mimeType: "IMAGE/PNG", want: "png"},
		{mimeType: "  image/webp ; quality=80 ", want: "webp"},
		{mimeType: "", want: "jpeg"},
		{mimeType: "image/unknown", want: "jpeg"},
		{mimeType: "image/../../etc/passwd", want: "jpeg"},
		{mimeType: `image/..\x`, want: "jpeg"},
	}

	for _, tc := range tests {
		t.Run(tc.mimeType, func(t *testing.T) {
			t.Parallel()
			if got := visualFrameExtension(tc.mimeType); got != tc.want {
				t.Errorf("visualFrameExtension(%q) = %q, want %q", tc.mimeType, got, tc.want)
			}
		})
	}

	if got := visualFrameMemberName(7, "image/png"); got != "frames/frame_0007.png" {
		t.Errorf("visualFrameMemberName(7, image/png) = %q, want %q", got, "frames/frame_0007.png")
	}
	if visualFramesZipMIMEType != "application/zip" {
		t.Errorf("visualFramesZipMIMEType = %q, want %q", visualFramesZipMIMEType, "application/zip")
	}
	if defaultMaxVisualCacheFrames != 600 {
		t.Errorf("defaultMaxVisualCacheFrames = %d, want 600", defaultMaxVisualCacheFrames)
	}
}

func TestPackVisualFrames_RejectsInvalidInput(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name   string
		frames []visualFrame
	}{
		{
			name:   "empty frame slice",
			frames: nil,
		},
		{
			name: "nil frame payload",
			frames: []visualFrame{
				{data: nil, mimeType: "image/jpeg", timestamp: time.Unix(1, 0).UTC()},
			},
		},
		{
			name: "empty frame payload",
			frames: []visualFrame{
				{data: []byte("ok"), mimeType: "image/jpeg", timestamp: time.Unix(1, 0).UTC()},
				{data: []byte{}, mimeType: "image/jpeg", timestamp: time.Unix(2, 0).UTC()},
			},
		},
		{
			name: "decreasing timestamps",
			frames: []visualFrame{
				{data: []byte("a"), mimeType: "image/jpeg", timestamp: time.Unix(2, 0).UTC()},
				{data: []byte("b"), mimeType: "image/jpeg", timestamp: time.Unix(1, 0).UTC()},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if _, _, _, err := packVisualFrames(tc.frames); err == nil {
				t.Errorf("packVisualFrames(%s) succeeded, want error", tc.name)
			}
		})
	}
}
