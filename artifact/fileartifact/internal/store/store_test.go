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
	"encoding/json"
	"errors"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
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
	location, err := layout.ResolveLocation("app", "user", "session", "file.txt")
	if err != nil {
		t.Fatalf("ResolveLocation() failed: %v", err)
	}
	for _, text := range []string{"v0", "v1"} {
		if _, err := st.Save(t.Context(), location, []byte(text), Metadata{
			FileName: "file.txt",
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

func TestSavePreservesRawCustomMetadataJSON(t *testing.T) {
	root := t.TempDir()
	st, err := New(root)
	if err != nil {
		t.Fatalf("New() failed: %v", err)
	}
	location, err := layout.ResolveLocation("app", "user", "session", "file.txt")
	if err != nil {
		t.Fatalf("ResolveLocation() failed: %v", err)
	}
	// 9007199254740993 = 2^53 + 1, which loses precision if round-tripped through float64.
	const rawCustom = `{"big":9007199254740993,"flag":true}`
	v, err := st.Save(t.Context(), location, []byte("hello"), Metadata{
		FileName:       "file.txt",
		CustomMetadata: json.RawMessage(rawCustom),
	})
	if err != nil {
		t.Fatalf("Save() failed: %v", err)
	}
	metaPath := filepath.Join(root, "apps", "app", "users", "user", "sessions", "session", "artifacts", "file.txt", "versions", strconv.FormatInt(v, 10), layout.MetadataFile)
	onDisk, err := os.ReadFile(metaPath)
	if err != nil {
		t.Fatalf("ReadFile(%s) failed: %v", metaPath, err)
	}
	if !strings.Contains(string(onDisk), "9007199254740993") {
		t.Errorf("metadata.json = %s, want exact integer 9007199254740993 preserved on disk", onDisk)
	}

	gotInfo, err := st.VersionInfo(t.Context(), location, &v)
	if err != nil {
		t.Fatalf("VersionInfo() failed: %v", err)
	}
	if _, ok := gotInfo.CustomMetadata["big"].(float64); !ok {
		t.Errorf("VersionInfo() CustomMetadata[big] type = %T, want float64", gotInfo.CustomMetadata["big"])
	}
	if gotInfo.CustomMetadata["flag"] != true {
		t.Errorf("VersionInfo() CustomMetadata[flag] = %v, want true", gotInfo.CustomMetadata["flag"])
	}
}

func TestDeleteSweepsStalePendingOnly(t *testing.T) {
	root := t.TempDir()
	st, err := New(root)
	if err != nil {
		t.Fatalf("New() failed: %v", err)
	}
	location, err := layout.ResolveLocation("app", "user", "session", "file.txt")
	if err != nil {
		t.Fatalf("ResolveLocation() failed: %v", err)
	}
	if _, err := st.Save(t.Context(), location, []byte("v0"), Metadata{FileName: "file.txt"}); err != nil {
		t.Fatalf("Save() failed: %v", err)
	}

	versionsDir := filepath.Join(root, "apps", "app", "users", "user", "sessions", "session", "artifacts", "file.txt", "versions")
	freshPending := filepath.Join(versionsDir, ".1.pending")
	stalePending := filepath.Join(versionsDir, ".2.pending")
	for _, p := range []string{freshPending, stalePending} {
		if err := os.Mkdir(p, 0o700); err != nil {
			t.Fatalf("Mkdir(%s) failed: %v", p, err)
		}
		if err := os.WriteFile(filepath.Join(p, "file.txt"), []byte("partial"), 0o600); err != nil {
			t.Fatalf("WriteFile(%s) failed: %v", p, err)
		}
	}
	staleTime := time.Now().Add(-(stalePendingTTL + time.Hour))
	if err := os.Chtimes(stalePending, staleTime, staleTime); err != nil {
		t.Fatalf("Chtimes(%s) failed: %v", stalePending, err)
	}

	if err := st.Delete(t.Context(), location, nil); err != nil {
		t.Fatalf("Delete() failed: %v", err)
	}
	if _, err := os.Stat(stalePending); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("stale pending dir stat err = %v, want fs.ErrNotExist", err)
	}
	if _, err := os.Stat(freshPending); err != nil {
		t.Errorf("fresh pending dir should survive Delete, got stat err = %v", err)
	}

	// Once the remaining .pending dir becomes stale too, Delete sweeps it and
	// prunes the now-empty artifact directory.
	if err := os.Chtimes(freshPending, staleTime, staleTime); err != nil {
		t.Fatalf("Chtimes(%s) failed: %v", freshPending, err)
	}
	if err := st.Delete(t.Context(), location, nil); err != nil {
		t.Fatalf("second Delete() failed: %v", err)
	}
	if _, err := os.Stat(versionsDir); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("versionsDir should be pruned once all stale pending dirs are swept, stat err = %v", err)
	}
}

func TestStoreSaveLoadVersionsVersionInfoDelete(t *testing.T) {
	root := t.TempDir()
	st, err := New(root)
	if err != nil {
		t.Fatalf("New() failed: %v", err)
	}
	loc, err := layout.ResolveLocation("app", "alice", "s1", "docs/report.txt")
	if err != nil {
		t.Fatalf("ResolveLocation() failed: %v", err)
	}

	// Missing artifact errors wrap fs.ErrNotExist; deleting missing is a no-op.
	if _, _, err := st.Load(t.Context(), loc, nil); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("Load(missing) err = %v, want fs.ErrNotExist", err)
	}
	if _, err := st.VersionInfo(t.Context(), loc, nil); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("VersionInfo(missing) err = %v, want fs.ErrNotExist", err)
	}
	if _, err := st.Versions(t.Context(), loc); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("Versions(missing) err = %v, want fs.ErrNotExist", err)
	}
	if err := st.Delete(t.Context(), loc, nil); err != nil {
		t.Errorf("Delete(missing) err = %v, want nil", err)
	}

	ts := float64(time.Date(2026, time.January, 2, 3, 4, 5, 0, time.UTC).UnixMicro()) / 1e6
	for i := range 11 {
		v, err := st.Save(t.Context(), loc, []byte("payload-"+strconv.Itoa(i)), Metadata{
			FileName:       "docs/report.txt",
			MIMEType:       "image/png",
			DisplayName:    "Report",
			CustomMetadata: json.RawMessage(`{"step":` + strconv.Itoa(i) + `}`),
			CreateTime:     &ts,
		})
		if err != nil {
			t.Fatalf("Save(%d) failed: %v", i, err)
		}
		if v != int64(i) {
			t.Fatalf("Save(%d) version = %d, want %d", i, v, i)
		}
	}

	// Non-canonical version dirs, .pending/.deleted dirs, and stray files are ignored.
	versionsDir := filepath.Join(root, filepath.FromSlash(loc.VersionsPath()))
	for _, dir := range []string{"01", "+2", ".99.pending", ".0.stray.deleted"} {
		if err := os.Mkdir(filepath.Join(versionsDir, dir), 0o700); err != nil {
			t.Fatalf("Mkdir(%s) failed: %v", dir, err)
		}
	}
	if err := os.WriteFile(filepath.Join(versionsDir, "99"), []byte("not-a-dir"), 0o600); err != nil {
		t.Fatalf("WriteFile(stray) failed: %v", err)
	}

	wantVersions := []int64{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10}
	gotVersions, err := st.Versions(t.Context(), loc)
	if err != nil || !slices.Equal(gotVersions, wantVersions) {
		t.Fatalf("Versions() = (%v, %v), want %v", gotVersions, err, wantVersions)
	}

	// Load latest and explicit version, plus negative/out-of-range version checks.
	data, meta, err := st.Load(t.Context(), loc, nil)
	if err != nil || string(data) != "payload-10" || meta.MIMEType != "image/png" || meta.DisplayName != "Report" {
		t.Fatalf("Load(latest) = (%q, %+v, %v)", data, meta, err)
	}
	v1 := int64(1)
	data, _, err = st.Load(t.Context(), loc, &v1)
	if err != nil || string(data) != "payload-1" {
		t.Fatalf("Load(1) = (%q, %v), want payload-1", data, err)
	}
	neg := int64(-1)
	if _, _, err := st.Load(t.Context(), loc, &neg); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("Load(-1) err = %v, want fs.ErrNotExist", err)
	}
	missing := int64(99)
	if _, _, err := st.Load(t.Context(), loc, &missing); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("Load(99) err = %v, want fs.ErrNotExist", err)
	}

	// VersionInfo derives CanonicalURI from disk even if metadata.json disagrees.
	info, err := st.VersionInfo(t.Context(), loc, nil)
	if err != nil {
		t.Fatalf("VersionInfo(latest) failed: %v", err)
	}
	if info.Version != 10 || info.CorruptMetadata || info.CustomMetadata["step"] != float64(10) {
		t.Errorf("VersionInfo(latest) = %+v", info)
	}
	if !strings.HasSuffix(info.CanonicalURI, "/versions/10/report.txt") {
		t.Errorf("CanonicalURI = %q, want suffix /versions/10/report.txt", info.CanonicalURI)
	}

	// Delete a single version (and sweep leftover .deleted stray).
	v10 := int64(10)
	if err := st.Delete(t.Context(), loc, &v10); err != nil {
		t.Fatalf("Delete(10) failed: %v", err)
	}
	if _, err := os.Stat(filepath.Join(versionsDir, ".0.stray.deleted")); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("leftover .deleted dir should be swept on Delete, stat err = %v", err)
	}
	data, _, err = st.Load(t.Context(), loc, nil)
	if err != nil || string(data) != "payload-9" {
		t.Fatalf("Load(latest) after Delete(10) = (%q, %v), want payload-9", data, err)
	}

	// Delete remaining versions; after removing stray test entries, Delete prunes empty dirs.
	for _, entry := range []string{"01", "+2", ".99.pending", "99"} {
		_ = os.RemoveAll(filepath.Join(versionsDir, entry))
	}
	if err := st.Delete(t.Context(), loc, nil); err != nil {
		t.Fatalf("Delete(all) failed: %v", err)
	}
	if _, err := st.Versions(t.Context(), loc); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("Versions() after Delete(all) err = %v, want fs.ErrNotExist", err)
	}
	if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(loc.ScopePath))); err != nil {
		t.Errorf("scope directory should remain after Delete: %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(loc.ScopePath), "docs")); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("empty artifact parent dir should be pruned, stat err = %v", err)
	}
}

func TestStoreListScope(t *testing.T) {
	root := t.TempDir()
	st, err := New(root)
	if err != nil {
		t.Fatalf("New() failed: %v", err)
	}
	scopes, err := layout.ResolveScopes("app", "alice", "s1")
	if err != nil {
		t.Fatalf("ResolveScopes() failed: %v", err)
	}
	sessScope, userScope := scopes[0], scopes[1]

	// Missing scope directory returns nil, nil.
	if got, err := st.ListScope(t.Context(), sessScope); err != nil || got != nil {
		t.Fatalf("ListScope(missing) = (%v, %v), want (nil, nil)", got, err)
	}

	// Save flat, nested, parent+child, reserved-parent, and user-scoped artifacts.
	for _, name := range []string{
		"a.txt",
		"doc",
		"doc/nested.txt",
		"metadata.json/report.txt",
		"dir /file.txt",
		"user:shared.txt",
		"user:user:nested.txt",
	} {
		loc, err := layout.ResolveLocation("app", "alice", "s1", name)
		if err != nil {
			t.Fatalf("ResolveLocation(%q) failed: %v", name, err)
		}
		if _, err := st.Save(t.Context(), loc, []byte("x"), Metadata{FileName: name}); err != nil {
			t.Fatalf("Save(%q) failed: %v", name, err)
		}
	}

	// Add unpublished and unaddressable directories that ListScope must skip.
	sessRoot := filepath.Join(root, filepath.FromSlash(sessScope.Path))
	for _, dir := range []string{
		filepath.Join(sessRoot, "unpublished", "versions", ".0.pending"),
		filepath.Join(sessRoot, "metadata.json", "versions", "0"),
		filepath.Join(sessRoot, " leading", "x", "versions", "0"),
		filepath.Join(sessRoot, "user:shadow", "versions", "0"),
	} {
		if err := os.MkdirAll(dir, 0o700); err != nil {
			t.Fatalf("MkdirAll(%s) failed: %v", dir, err)
		}
	}
	if err := os.WriteFile(filepath.Join(sessRoot, "stray-file"), []byte("x"), 0o600); err != nil {
		t.Fatalf("WriteFile(stray) failed: %v", err)
	}

	gotSess, err := st.ListScope(t.Context(), sessScope)
	if err != nil {
		t.Fatalf("ListScope(session) failed: %v", err)
	}
	slices.Sort(gotSess)
	wantSess := []string{"a.txt", "dir /file.txt", "doc", "doc/nested.txt", "metadata.json/report.txt"}
	if !slices.Equal(gotSess, wantSess) {
		t.Errorf("ListScope(session) = %v, want %v", gotSess, wantSess)
	}

	gotUser, err := st.ListScope(t.Context(), userScope)
	if err != nil {
		t.Fatalf("ListScope(user) failed: %v", err)
	}
	slices.Sort(gotUser)
	wantUser := []string{"user:shared.txt", "user:user:nested.txt"}
	if !slices.Equal(gotUser, wantUser) {
		t.Errorf("ListScope(user) = %v, want %v", gotUser, wantUser)
	}
}

func TestStoreCorruptAndMissingMetadata(t *testing.T) {
	loc, err := layout.ResolveLocation("app", "alice", "s1", "file.bin")
	if err != nil {
		t.Fatalf("ResolveLocation() failed: %v", err)
	}

	for _, tc := range []struct {
		name string
		raw  string
	}{
		{"invalid UTF-8", "\xff"},
		{"invalid JSON", "{"},
		{"empty", ""},
		{"null", "null"},
		{"array", "[]"},
		{"customMetadata array", `{"fileName":"file.bin","mimeType":"image/png","customMetadata":[],"createTime":1}`},
		{"wrong field type", `{"fileName":"file.bin","mimeType":7,"createTime":1}`},
	} {
		t.Run("corrupt "+tc.name, func(t *testing.T) {
			root := t.TempDir()
			st, err := New(root)
			if err != nil {
				t.Fatalf("New() failed: %v", err)
			}
			if _, err := st.Save(t.Context(), loc, []byte("bytes"), Metadata{FileName: "file.bin", MIMEType: "image/png"}); err != nil {
				t.Fatalf("Save() failed: %v", err)
			}
			verDir := filepath.Join(root, filepath.FromSlash(loc.VersionsPath()), "0")
			if err := os.WriteFile(filepath.Join(verDir, layout.MetadataFile), []byte(tc.raw), 0o600); err != nil {
				t.Fatalf("WriteFile() failed: %v", err)
			}
			modTime := time.Date(2026, time.January, 2, 3, 4, 5, 0, time.UTC)
			payload := filepath.Join(verDir, "file.bin")
			if err := os.Chtimes(payload, modTime, modTime); err != nil {
				t.Fatalf("Chtimes() failed: %v", err)
			}

			info, err := st.VersionInfo(t.Context(), loc, nil)
			if err != nil {
				t.Fatalf("VersionInfo() failed: %v", err)
			}
			if !info.CorruptMetadata || !info.CreateTime.Equal(modTime) || info.CustomMetadata != nil {
				t.Errorf("VersionInfo() = %+v, want CorruptMetadata=true CreateTime=%v CustomMetadata=nil", info, modTime)
			}
			data, meta, err := st.Load(t.Context(), loc, nil)
			if err != nil || string(data) != "bytes" || meta.MIMEType != "" {
				t.Errorf("Load() = (%q, %+v, %v), want bytes with empty metadata", data, meta, err)
			}

			// Removing payload too causes VersionInfo's fallback stat to return fs.ErrNotExist.
			if err := os.Remove(payload); err != nil {
				t.Fatalf("Remove(payload) failed: %v", err)
			}
			if _, err := st.VersionInfo(t.Context(), loc, nil); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("VersionInfo(missing payload) err = %v, want fs.ErrNotExist", err)
			}
		})
	}

	t.Run("missing metadata steps back on latest", func(t *testing.T) {
		root := t.TempDir()
		st, err := New(root)
		if err != nil {
			t.Fatalf("New() failed: %v", err)
		}
		for _, body := range []string{"v0", "v1"} {
			if _, err := st.Save(t.Context(), loc, []byte(body), Metadata{FileName: "file.bin"}); err != nil {
				t.Fatalf("Save(%s) failed: %v", body, err)
			}
		}
		if err := os.Remove(filepath.Join(root, filepath.FromSlash(loc.VersionsPath()), "1", layout.MetadataFile)); err != nil {
			t.Fatalf("Remove(v1 metadata) failed: %v", err)
		}
		data, _, err := st.Load(t.Context(), loc, nil)
		if err != nil || string(data) != "v0" {
			t.Fatalf("Load(latest) = (%q, %v), want fallback to v0", data, err)
		}
		v1 := int64(1)
		if _, _, err := st.Load(t.Context(), loc, &v1); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("Load(explicit v1) err = %v, want fs.ErrNotExist", err)
		}
	})
}

type countingContext struct {
	context.Context
	checks *int
	limit  int
}

func (c countingContext) Err() error {
	*c.checks++
	if *c.checks >= c.limit {
		return context.Canceled
	}
	return nil
}

type vanishingContext struct {
	context.Context
	triggerPath string
	removeDir   string
}

func (c vanishingContext) Err() error {
	if _, err := os.Stat(c.triggerPath); err == nil {
		_ = os.RemoveAll(c.removeDir)
	}
	return nil
}

func TestStoreCancellationAndVanishingSave(t *testing.T) {
	loc, err := layout.ResolveLocation("app", "alice", "s1", "dir/file.txt")
	if err != nil {
		t.Fatalf("ResolveLocation() failed: %v", err)
	}
	scopes, err := layout.ResolveScopes("app", "alice", "s1")
	if err != nil {
		t.Fatalf("ResolveScopes() failed: %v", err)
	}

	t.Run("mid-save cancellation aborts and prunes", func(t *testing.T) {
		root := t.TempDir()
		st, err := New(root)
		if err != nil {
			t.Fatalf("New() failed: %v", err)
		}
		canceled := 0
		for limit := 1; ; limit++ {
			ctx := countingContext{Context: t.Context(), checks: new(int), limit: limit}
			_, err := st.Save(ctx, loc, []byte("x"), Metadata{FileName: "dir/file.txt"})
			if err == nil {
				break
			}
			canceled++
			if !errors.Is(err, context.Canceled) {
				t.Fatalf("Save() canceled at check %d: err = %v, want context.Canceled", limit, err)
			}
			if _, statErr := os.Stat(filepath.Join(root, filepath.FromSlash(loc.ScopePath), "dir")); !errors.Is(statErr, fs.ErrNotExist) {
				t.Fatalf("canceled Save() at check %d left dir behind: %v", limit, statErr)
			}
		}
		if canceled < 2 {
			t.Errorf("Save() canceled %d times, want at least 2 context checks", canceled)
		}
	})

	t.Run("storage vanishing mid-save strips fs.ErrNotExist", func(t *testing.T) {
		root := t.TempDir()
		st, err := New(root)
		if err != nil {
			t.Fatalf("New() failed: %v", err)
		}
		versionsDir := filepath.Join(root, filepath.FromSlash(loc.VersionsPath()))
		ctx := vanishingContext{
			Context:     t.Context(),
			triggerPath: filepath.Join(versionsDir, ".0.pending", "file.txt"),
			removeDir:   versionsDir,
		}
		_, err = st.Save(ctx, loc, []byte("x"), Metadata{FileName: "dir/file.txt"})
		if err == nil || errors.Is(err, fs.ErrNotExist) {
			t.Errorf("Save() with vanished storage err = %v, want non-nil error not wrapping fs.ErrNotExist", err)
		}
	})

	t.Run("pre-canceled context on reads and list", func(t *testing.T) {
		root := t.TempDir()
		st, err := New(root)
		if err != nil {
			t.Fatalf("New() failed: %v", err)
		}
		if _, err := st.Save(t.Context(), loc, []byte("x"), Metadata{FileName: "dir/file.txt"}); err != nil {
			t.Fatalf("Save() failed: %v", err)
		}
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		if _, _, err := st.Load(ctx, loc, nil); !errors.Is(err, context.Canceled) {
			t.Errorf("Load(canceled) err = %v", err)
		}
		if _, err := st.VersionInfo(ctx, loc, nil); !errors.Is(err, context.Canceled) {
			t.Errorf("VersionInfo(canceled) err = %v", err)
		}
		if _, err := st.Versions(ctx, loc); !errors.Is(err, context.Canceled) {
			t.Errorf("Versions(canceled) err = %v", err)
		}
		if err := st.Delete(ctx, loc, nil); !errors.Is(err, context.Canceled) {
			t.Errorf("Delete(canceled) err = %v", err)
		}
		if _, err := st.ListScope(ctx, scopes[0]); !errors.Is(err, context.Canceled) {
			t.Errorf("ListScope(canceled) err = %v", err)
		}
	})
}

func TestStoreConcurrentSavesAndDeleteReads(t *testing.T) {
	root := t.TempDir()
	loc, err := layout.ResolveLocation("app", "alice", "s1", "dir/file.txt")
	if err != nil {
		t.Fatalf("ResolveLocation() failed: %v", err)
	}

	const savers = 16
	versions := make([]int64, savers)
	var wg sync.WaitGroup
	for i := range savers {
		wg.Go(func() {
			st, err := New(root)
			if err != nil {
				t.Errorf("New() failed: %v", err)
				return
			}
			v, err := st.Save(t.Context(), loc, []byte("v-"+strconv.Itoa(i)), Metadata{FileName: "dir/file.txt"})
			if err != nil {
				t.Errorf("Save(%d) failed: %v", i, err)
				return
			}
			versions[i] = v
		})
	}
	wg.Wait()
	slices.Sort(versions)
	for i := range savers {
		if versions[i] != int64(i) {
			t.Fatalf("concurrent versions = %v, want 0..%d", versions, savers-1)
		}
	}

	// Concurrent Save, Delete, and Load(latest) must never fail with unexpected errors.
	st, err := New(root)
	if err != nil {
		t.Fatalf("New() failed: %v", err)
	}
	var rw sync.WaitGroup
	rw.Go(func() {
		for range 15 {
			if _, err := st.Save(t.Context(), loc, []byte("live"), Metadata{FileName: "dir/file.txt"}); err != nil {
				t.Errorf("concurrent Save() failed: %v", err)
				return
			}
		}
	})
	rw.Go(func() {
		for range 15 {
			if err := st.Delete(t.Context(), loc, nil); err != nil {
				t.Errorf("concurrent Delete() failed: %v", err)
				return
			}
		}
	})
	rw.Go(func() {
		for range 30 {
			_, _, err := st.Load(t.Context(), loc, nil)
			if err != nil && !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("concurrent Load() err = %v, want nil or fs.ErrNotExist", err)
				return
			}
		}
	})
	rw.Wait()
}
