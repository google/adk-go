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

package store

import (
	"context"
	"errors"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"testing"
	"time"

	"google.golang.org/adk/v2/artifact/fileartifact/internal/layout"
)

func TestMetadataCreateTimeOverflow(t *testing.T) {
	for _, tc := range []struct {
		name   string
		val    *float64
		wantOK bool
		want   time.Time
	}{
		{"nil", nil, false, time.Time{}},
		{"normal", new(1767323045.123456), true, time.Date(2026, time.January, 2, 3, 4, 5, 123456000, time.UTC)},
		{"zero", new(0.0), true, time.Unix(0, 0).UTC()},
		{"negative valid", new(-1.5), true, time.UnixMicro(-1500000).UTC()},
		{"positive overflow", new(1e20), false, time.Time{}},
		{"negative overflow", new(-1e20), false, time.Time{}},
		{"max int64 boundary", new(float64(math.MaxInt64) / 1e6), false, time.Time{}},
		{"NaN", new(math.NaN()), false, time.Time{}},
		{"+Inf", new(math.Inf(1)), false, time.Time{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, ok := (Metadata{CreateTime: tc.val}).createTime()
			if ok != tc.wantOK {
				t.Fatalf("createTime() ok = %v, want %v (got %v)", ok, tc.wantOK, got)
			}
			if ok && !got.Equal(tc.want) {
				t.Errorf("createTime() = %v, want %v", got, tc.want)
			}
		})
	}
}

func TestReserveVersionHonorsCanceledContext(t *testing.T) {
	root := t.TempDir()
	dir, err := os.OpenRoot(root)
	if err != nil {
		t.Fatalf("OpenRoot() failed: %v", err)
	}
	defer func() { _ = dir.Close() }() // Test cleanup of read/write dir handle.

	for i := range 5 {
		if err := dir.Mkdir("."+strconv.Itoa(i)+".pending", dirMode); err != nil {
			t.Fatalf("Mkdir() failed: %v", err)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, _, err := reserveVersion(ctx, dir); !errors.Is(err, context.Canceled) {
		t.Errorf("reserveVersion(canceled) err = %v, want context.Canceled", err)
	}
}

// When opening the latest version directory fails with an unexpected error
// (not fs.ErrNotExist), readVersion must stop and surface the error instead
// of silently falling back to an older version.
func TestReadVersionStopsOnOpenError(t *testing.T) {
	if runtime.GOOS == "windows" || os.Geteuid() == 0 {
		t.Skip("chmod 0000 does not block directory open on Windows or as root")
	}
	root := t.TempDir()
	st, err := New(root)
	if err != nil {
		t.Fatalf("New() failed: %v", err)
	}
	location, err := layout.ResolveNewLocation("app", "user", "session", "file.txt")
	if err != nil {
		t.Fatalf("ResolveNewLocation() failed: %v", err)
	}
	for _, text := range []string{"v0", "v1"} {
		if _, err := st.Save(t.Context(), location, []byte(text), Metadata{
			FileName:       "file.txt",
			CustomMetadata: map[string]any{},
		}); err != nil {
			t.Fatalf("Save(%s) failed: %v", text, err)
		}
	}
	v1Dir := filepath.Join(root, "apps", "app", "users", "user", "sessions", "session", "artifacts", "file.txt", "versions", "1")
	if err := os.Chmod(v1Dir, 0o000); err != nil {
		t.Fatalf("Chmod() failed: %v", err)
	}
	t.Cleanup(func() { _ = os.Chmod(v1Dir, 0o700) })

	if _, _, err := st.Load(t.Context(), location, nil); !errors.Is(err, fs.ErrPermission) {
		t.Errorf("Load(latest) on unreadable v1: err = %v, want fs.ErrPermission", err)
	}
}
