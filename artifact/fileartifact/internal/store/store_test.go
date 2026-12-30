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
	if got, ok := gotInfo.CustomMetadata["big"].(json.Number); !ok || got != "9007199254740993" {
		t.Errorf("VersionInfo() CustomMetadata[big] type = %T (exact match: %v), want json.Number", gotInfo.CustomMetadata["big"], ok && got == "9007199254740993")
	}
	if gotInfo.CustomMetadata["flag"] != true {
		t.Errorf("VersionInfo() CustomMetadata[flag] = %v, want true", gotInfo.CustomMetadata["flag"])
	}
}

func TestSaveMetadataValidationAndEncoding(t *testing.T) {
	root := t.TempDir()
	st, err := New(root)
	if err != nil {
		t.Fatalf("New() failed: %v", err)
	}
	loc, err := layout.ResolveLocation("app", "alice", "s1", "file.txt")
	if err != nil {
		t.Fatalf("ResolveLocation() failed: %v", err)
	}

	// Nil CustomMetadata defaults to "{}" and nil CreateTime is omitted on disk
	// so adk-python's Pydantic model never sees null values it rejects.
	v0, err := st.Save(t.Context(), loc, []byte("v0"), Metadata{FileName: "file.txt"})
	if err != nil {
		t.Fatalf("Save(v0) failed: %v", err)
	}
	rawV0, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(loc.VersionsPath()), strconv.FormatInt(v0, 10), layout.MetadataFile))
	if err != nil {
		t.Fatalf("ReadFile(v0 metadata) failed: %v", err)
	}
	var fieldsV0 map[string]json.RawMessage
	if err := json.Unmarshal(rawV0, &fieldsV0); err != nil {
		t.Fatalf("Unmarshal(v0 metadata) failed: %v", err)
	}
	if _, exists := fieldsV0["createTime"]; exists {
		t.Errorf("v0 metadata.json = %s, want createTime omitted when nil", rawV0)
	}
	if string(fieldsV0["customMetadata"]) != "{}" {
		t.Errorf("v0 metadata.json customMetadata = %s, want {}", fieldsV0["customMetadata"])
	}

	// Non-nil pointer to 0.0 is still written as "createTime":0.
	v1, err := st.Save(t.Context(), loc, []byte("v1"), Metadata{
		FileName:   "file.txt",
		CreateTime: new(0.0),
	})
	if err != nil {
		t.Fatalf("Save(v1) failed: %v", err)
	}
	rawV1, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(loc.VersionsPath()), strconv.FormatInt(v1, 10), layout.MetadataFile))
	if err != nil {
		t.Fatalf("ReadFile(v1 metadata) failed: %v", err)
	}
	var fieldsV1 map[string]json.RawMessage
	if err := json.Unmarshal(rawV1, &fieldsV1); err != nil {
		t.Fatalf("Unmarshal(v1 metadata) failed: %v", err)
	}
	if string(fieldsV1["createTime"]) != "0" {
		t.Errorf("v1 metadata.json createTime = %s, want 0", fieldsV1["createTime"])
	}

	// Non-object, malformed, or non-UTF-8 CustomMetadata is rejected with
	// fs.ErrInvalid before touching or pruning the filesystem.
	badLoc, err := layout.ResolveLocation("app", "alice", "s1", "bad-meta.txt")
	if err != nil {
		t.Fatalf("ResolveLocation(bad) failed: %v", err)
	}
	// Pre-create an empty versions dir so moving validation after claimVersion
	// (where Save's error path prunes empty dirs) is caught immediately.
	badVersionsDir := filepath.Join(root, filepath.FromSlash(badLoc.VersionsPath()))
	if err := os.MkdirAll(badVersionsDir, 0o700); err != nil {
		t.Fatalf("MkdirAll(badVersionsDir) failed: %v", err)
	}
	for _, tc := range []struct {
		name string
		raw  string
	}{
		{"null", "null"},
		{"array", "[]"},
		{"number", "123"},
		{"string", `"str"`},
		{"whitespace only", "   "},
		{"malformed JSON", "{"},
		{"invalid UTF-8 inside string", "{\"a\":\"\xff\"}"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := st.Save(t.Context(), badLoc, []byte("x"), Metadata{
				FileName:       "bad-meta.txt",
				CustomMetadata: json.RawMessage(tc.raw),
			}); !errors.Is(err, fs.ErrInvalid) {
				t.Errorf("Save(CustomMetadata=%q) err = %v, want fs.ErrInvalid", tc.raw, err)
			}
			if _, statErr := os.Stat(badVersionsDir); statErr != nil {
				t.Errorf("rejected Save(%q) pruned pre-existing empty versions dir: %v", tc.raw, statErr)
			}
		})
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

	// A versions dir holding only .0.pending has no published versions.
	versionsDir := filepath.Join(root, filepath.FromSlash(loc.VersionsPath()))
	if err := os.MkdirAll(filepath.Join(versionsDir, ".0.pending"), 0o700); err != nil {
		t.Fatalf("MkdirAll(.0.pending) failed: %v", err)
	}
	if _, err := st.Versions(t.Context(), loc); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("Versions(pending only) err = %v, want fs.ErrNotExist", err)
	}
	if err := os.RemoveAll(versionsDir); err != nil {
		t.Fatalf("RemoveAll(versionsDir) failed: %v", err)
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
	for _, dir := range []string{"01", "+2", "-1", ".99.pending", ".0.stray.deleted"} {
		if err := os.Mkdir(filepath.Join(versionsDir, dir), 0o700); err != nil {
			t.Fatalf("Mkdir(%s) failed: %v", dir, err)
		}
	}
	if err := os.WriteFile(filepath.Join(versionsDir, "-1", "report.txt"), []byte("neg-payload"), 0o600); err != nil {
		t.Fatalf("WriteFile(-1 payload) failed: %v", err)
	}
	if err := os.WriteFile(filepath.Join(versionsDir, "-1", layout.MetadataFile), []byte(`{"fileName":"docs/report.txt","version":-1,"customMetadata":{},"createTime":1}`), 0o600); err != nil {
		t.Fatalf("WriteFile(-1 metadata) failed: %v", err)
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

	// Load and VersionInfo zero write-only metadata fields (FileName, Version,
	// CanonicalURI) and derive Version and CanonicalURI from disk even if
	// metadata.json is tampered with.
	tampered := `{"fileName":"evil.txt","mimeType":"image/png","displayName":"Report","version":999,"canonicalUri":"file:///etc/passwd","customMetadata":{"step":10},"createTime":1767323045}`
	if err := os.WriteFile(filepath.Join(versionsDir, "10", layout.MetadataFile), []byte(tampered), 0o600); err != nil {
		t.Fatalf("WriteFile(tampered metadata) failed: %v", err)
	}
	_, loadedMeta, err := st.Load(t.Context(), loc, nil)
	if err != nil {
		t.Fatalf("Load(tampered) failed: %v", err)
	}
	if loadedMeta.FileName != "" || loadedMeta.Version != 0 || loadedMeta.CanonicalURI != "" {
		t.Errorf("Load() exposed untrusted metadata fields: %+v", loadedMeta)
	}
	info, err := st.VersionInfo(t.Context(), loc, nil)
	if err != nil {
		t.Fatalf("VersionInfo(latest) failed: %v", err)
	}
	if info.Version != 10 || info.CorruptMetadata || info.CustomMetadata["step"] != json.Number("10") {
		t.Errorf("VersionInfo(latest) = %+v", info)
	}
	if info.Metadata.FileName != "" || info.Metadata.Version != 0 || info.Metadata.CanonicalURI != "" {
		t.Errorf("VersionInfo().Metadata exposed untrusted fields: %+v", info.Metadata)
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
	for _, entry := range []string{"01", "+2", "-1", ".99.pending", "99"} {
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
		{"invalid UTF-8 inside a string", "{\"fileName\":\"file.bin\",\"mimeType\":\"image/\xffpng\",\"createTime\":1}"},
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

		// Removing the last remaining version's metadata.json too exits the
		// latest-read loop with fs.ErrNotExist instead of spinning.
		if err := os.Remove(filepath.Join(root, filepath.FromSlash(loc.VersionsPath()), "0", layout.MetadataFile)); err != nil {
			t.Fatalf("Remove(v0 metadata) failed: %v", err)
		}
		if _, _, err := st.Load(t.Context(), loc, nil); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("Load(latest, all missing metadata) err = %v, want fs.ErrNotExist", err)
		}
		if _, err := st.VersionInfo(t.Context(), loc, nil); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("VersionInfo(latest, all missing metadata) err = %v, want fs.ErrNotExist", err)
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

	t.Run("pre-canceled save does not prune existing empty dirs", func(t *testing.T) {
		root := t.TempDir()
		st, err := New(root)
		if err != nil {
			t.Fatalf("New() failed: %v", err)
		}
		versionsDir := filepath.Join(root, filepath.FromSlash(loc.VersionsPath()))
		if err := os.MkdirAll(versionsDir, 0o700); err != nil {
			t.Fatalf("MkdirAll() failed: %v", err)
		}
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		if _, err := st.Save(ctx, loc, []byte("x"), Metadata{FileName: "dir/file.txt"}); !errors.Is(err, context.Canceled) {
			t.Fatalf("Save(pre-canceled) err = %v, want context.Canceled", err)
		}
		if _, err := os.Stat(versionsDir); err != nil {
			t.Errorf("pre-canceled Save() pruned pre-existing empty dir: %v", err)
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
	for range 4 {
		rw.Go(func() {
			for range 25 {
				if _, err := st.Save(t.Context(), loc, []byte("live"), Metadata{FileName: "dir/file.txt"}); err != nil {
					t.Errorf("concurrent Save() failed: %v", err)
					return
				}
			}
		})
	}
	for range 4 {
		rw.Go(func() {
			for range 25 {
				if err := st.Delete(t.Context(), loc, nil); err != nil {
					t.Errorf("concurrent Delete() failed: %v", err)
					return
				}
			}
		})
	}
	for range 2 {
		rw.Go(func() {
			for range 40 {
				_, _, err := st.Load(t.Context(), loc, nil)
				if err != nil && !errors.Is(err, fs.ErrNotExist) {
					t.Errorf("concurrent Load() err = %v, want nil or fs.ErrNotExist", err)
					return
				}
			}
		})
	}
	rw.Wait()
}

type hookContext struct {
	context.Context
	calls *int
	onErr func(call int)
}

func (c hookContext) Err() error {
	*c.calls++
	if c.onErr != nil {
		c.onErr(*c.calls)
	}
	return c.Context.Err()
}

func TestReadLatestVersionConcurrentDeleteRelist(t *testing.T) {
	loc, err := layout.ResolveLocation("app", "alice", "s1", "file.txt")
	if err != nil {
		t.Fatalf("ResolveLocation() failed: %v", err)
	}

	t.Run("relists when version deleted after open", func(t *testing.T) {
		root := t.TempDir()
		st, err := New(root)
		if err != nil {
			t.Fatalf("New() failed: %v", err)
		}
		for _, body := range []string{"v0", "v1"} {
			if _, err := st.Save(t.Context(), loc, []byte(body), Metadata{FileName: "file.txt"}); err != nil {
				t.Fatalf("Save(%s) failed: %v", body, err)
			}
		}
		versions, err := st.fs.openDir(t.Context(), loc.VersionsPath())
		if err != nil {
			t.Fatalf("openDir() failed: %v", err)
		}
		defer closeRoot(versions)

		var (
			seen    []int64
			gotData []byte
		)
		err = readLatestVersion(t.Context(), versions, func(dir *os.Root, v int64) error {
			seen = append(seen, v)
			if len(seen) == 1 {
				one := int64(1)
				if err := removeVersions(t.Context(), versions, &one); err != nil {
					t.Fatal(err)
				}
				// Re-save version 1 immediately so relisting visits [1 1] and
				// reads the new payload, whereas stepping back in the stale
				// list would visit [1 0] and read v0.
				if vNew, err := st.Save(t.Context(), loc, []byte("v1-recreated"), Metadata{FileName: "file.txt"}); err != nil || vNew != 1 {
					t.Fatalf("re-Save() = (%d, %v), want (1, nil)", vNew, err)
				}
			}
			data, err := dir.ReadFile(loc.PayloadName())
			if err != nil {
				return wrapError("read artifact payload", err)
			}
			gotData = data
			return nil
		})
		if err != nil {
			t.Fatalf("readLatestVersion() err = %v, want nil", err)
		}
		if !slices.Equal(seen, []int64{1, 1}) {
			t.Errorf("readLatestVersion() visited %v, want [1 1] (proving relist rather than step-back)", seen)
		}
		if string(gotData) != "v1-recreated" {
			t.Errorf("readLatestVersion() payload = %q, want %q", gotData, "v1-recreated")
		}
	})

	t.Run("relists when version deleted before open", func(t *testing.T) {
		root := t.TempDir()
		st, err := New(root)
		if err != nil {
			t.Fatalf("New() failed: %v", err)
		}
		for _, body := range []string{"v0", "v1"} {
			if _, err := st.Save(t.Context(), loc, []byte(body), Metadata{FileName: "file.txt"}); err != nil {
				t.Fatalf("Save(%s) failed: %v", body, err)
			}
		}
		versions, err := st.fs.openDir(t.Context(), loc.VersionsPath())
		if err != nil {
			t.Fatalf("openDir() failed: %v", err)
		}
		defer closeRoot(versions)

		calls := 0
		var removeErr error
		ctx := hookContext{
			Context: t.Context(),
			calls:   &calls,
			onErr: func(call int) {
				// Call 1 runs before listVersions; call 2 runs right before openSubdir("1").
				if call == 2 {
					one := int64(1)
					removeErr = removeVersions(t.Context(), versions, &one)
				}
			},
		}
		var seen []int64
		err = readLatestVersion(ctx, versions, func(_ *os.Root, v int64) error {
			seen = append(seen, v)
			return nil
		})
		if removeErr != nil {
			t.Fatalf("removeVersions(1) failed: %v", removeErr)
		}
		if err != nil {
			t.Fatalf("readLatestVersion() err = %v, want nil", err)
		}
		if !slices.Equal(seen, []int64{0}) {
			t.Errorf("readLatestVersion() visited %v, want [0]", seen)
		}
		if calls < 4 {
			t.Errorf("ctx.Err() calls = %d, want >= 4 (proving relist ran after openSubdir miss; stepping back makes 3)", calls)
		}
	})

	t.Run("bounds repeated relists", func(t *testing.T) {
		root := t.TempDir()
		st, err := New(root)
		if err != nil {
			t.Fatalf("New() failed: %v", err)
		}
		if _, err := st.Save(t.Context(), loc, []byte("v0"), Metadata{FileName: "file.txt"}); err != nil {
			t.Fatalf("Save() failed: %v", err)
		}
		versions, err := st.fs.openDir(t.Context(), loc.VersionsPath())
		if err != nil {
			t.Fatalf("openDir() failed: %v", err)
		}
		defer closeRoot(versions)

		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()
		attempts := 0
		err = readLatestVersion(ctx, versions, func(_ *os.Root, _ int64) error {
			attempts++
			if err := versions.Rename("0", ".0.churn"); err != nil {
				t.Fatalf("Rename() failed: %v", err)
			}
			if err := versions.RemoveAll(".0.churn"); err != nil {
				t.Fatalf("RemoveAll() failed: %v", err)
			}
			if err := versions.Mkdir("0", dirMode); err != nil {
				t.Fatalf("Mkdir() failed: %v", err)
			}
			return fs.ErrNotExist
		})
		if err == nil || errors.Is(err, fs.ErrNotExist) || errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("readLatestVersion(churn) err = %v, want non-ErrNotExist retry limit error", err)
		}
		if attempts != maxReadAttempts {
			t.Errorf("readLatestVersion(churn) attempts = %d, want %d", attempts, maxReadAttempts)
		}
	})
}

func TestClaimVersionRetriesOnPruneRace(t *testing.T) {
	root := t.TempDir()
	st, err := New(root)
	if err != nil {
		t.Fatalf("New() failed: %v", err)
	}
	loc, err := layout.ResolveLocation("app", "alice", "s1", "dir/file.txt")
	if err != nil {
		t.Fatalf("ResolveLocation() failed: %v", err)
	}
	versionsDir := filepath.Join(root, filepath.FromSlash(loc.VersionsPath()))

	calls := 0
	var removeErr error
	ctx := hookContext{
		Context: t.Context(),
		calls:   &calls,
		onErr: func(call int) {
			// Call 1: Save leading check; call 2: mkdirAll; call 3: reserveVersion
			// after mkdirAll opened the empty versions directory.
			if call == 3 {
				removeErr = os.Remove(versionsDir)
			}
		},
	}
	v, err := st.Save(ctx, loc, []byte("ok"), Metadata{FileName: "dir/file.txt"})
	if removeErr != nil {
		t.Fatalf("os.Remove(versionsDir) at call 3 failed: %v", removeErr)
	}
	if err != nil {
		t.Fatalf("Save() after prune race failed: %v", err)
	}
	if v != 0 {
		t.Errorf("Save() version = %d, want 0", v)
	}
	if calls <= 4 {
		t.Errorf("ctx.Err() calls = %d, want > 4 (proving claimVersion retried)", calls)
	}
}

func TestSaveReturnsPermissionErrorWithoutRetrying(t *testing.T) {
	if runtime.GOOS == "windows" || os.Geteuid() == 0 {
		t.Skip("chmod 0500 does not block directory creation on Windows or as root")
	}
	root := t.TempDir()
	st, err := New(root)
	if err != nil {
		t.Fatalf("New() failed: %v", err)
	}
	loc, err := layout.ResolveLocation("app", "alice", "s1", "file.txt")
	if err != nil {
		t.Fatalf("ResolveLocation() failed: %v", err)
	}
	scopeDir := filepath.Join(root, filepath.FromSlash(loc.ScopePath))
	if err := os.MkdirAll(scopeDir, 0o700); err != nil {
		t.Fatalf("MkdirAll(scopeDir) failed: %v", err)
	}
	if err := os.Chmod(scopeDir, 0o500); err != nil {
		t.Fatalf("Chmod(0500) failed: %v", err)
	}
	t.Cleanup(func() { _ = os.Chmod(scopeDir, 0o700) })

	calls := 0
	ctx := hookContext{Context: t.Context(), calls: &calls}
	_, err = st.Save(ctx, loc, []byte("x"), Metadata{FileName: "file.txt"})
	if !errors.Is(err, fs.ErrPermission) {
		t.Fatalf("Save(read-only scope) err = %v, want fs.ErrPermission", err)
	}
	if _, ok := errors.AsType[*fs.PathError](err); ok {
		t.Errorf("Save(read-only scope) leaked *fs.PathError: %v", err)
	}
	// Call 1: Save leading ctx.Err(); call 2: mkdirAll leading ctx.Err().
	// More calls would mean claimVersion retried instead of failing immediately.
	if calls != 2 {
		t.Errorf("Save(read-only scope) ctx.Err() calls = %d, want 2 (no retries)", calls)
	}
}

// openPayload saves version 0 of loc and holds its payload file open, as a
// concurrent Load does. On Windows this blocks renaming the version directory.
func openPayload(t *testing.T, st *Store, loc layout.Location) *os.File {
	t.Helper()
	if _, err := st.Save(t.Context(), loc, []byte("x"), Metadata{}); err != nil {
		t.Fatalf("Save() failed: %v", err)
	}
	file, err := os.Open(filepath.Join(st.fs.rootDir, filepath.FromSlash(loc.PayloadPath(0))))
	if err != nil {
		t.Fatalf("Open(payload) failed: %v", err)
	}
	t.Cleanup(func() { _ = file.Close() })
	return file
}

func TestDeleteWaitsForOpenPayload(t *testing.T) {
	st, err := New(t.TempDir())
	if err != nil {
		t.Fatalf("New() failed: %v", err)
	}
	loc, err := layout.ResolveLocation("app", "alice", "s1", "file.txt")
	if err != nil {
		t.Fatalf("ResolveLocation() failed: %v", err)
	}
	file := openPayload(t, st, loc)
	time.AfterFunc(50*time.Millisecond, func() { _ = file.Close() })

	if err := st.Delete(t.Context(), loc, nil); err != nil {
		t.Errorf("Delete() while the payload is briefly open failed: %v", err)
	}
	if _, err := st.Versions(t.Context(), loc); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("Versions() after Delete() err = %v, want fs.ErrNotExist", err)
	}
}

func TestDeleteStopsWaitingWhenContextEnds(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("an open payload blocks Delete only on Windows")
	}
	st, err := New(t.TempDir())
	if err != nil {
		t.Fatalf("New() failed: %v", err)
	}
	loc, err := layout.ResolveLocation("app", "alice", "s1", "file.txt")
	if err != nil {
		t.Fatalf("ResolveLocation() failed: %v", err)
	}
	openPayload(t, st, loc)
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()

	if err := st.Delete(ctx, loc, nil); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("Delete() err = %v, want context.DeadlineExceeded", err)
	}
}

func TestLoadReturnsPermissionErrorWithoutRelisting(t *testing.T) {
	if runtime.GOOS == "windows" || os.Geteuid() == 0 {
		t.Skip("chmod 0600 does not block reading a directory's files on Windows or as root")
	}
	st, err := New(t.TempDir())
	if err != nil {
		t.Fatalf("New() failed: %v", err)
	}
	loc, err := layout.ResolveLocation("app", "alice", "s1", "file.txt")
	if err != nil {
		t.Fatalf("ResolveLocation() failed: %v", err)
	}
	if _, err := st.Save(t.Context(), loc, []byte("x"), Metadata{}); err != nil {
		t.Fatalf("Save() failed: %v", err)
	}
	dir := filepath.Join(st.fs.rootDir, filepath.FromSlash(loc.VersionsPath()), "0")
	if err := os.Chmod(dir, 0o600); err != nil {
		t.Fatalf("Chmod() failed: %v", err)
	}
	t.Cleanup(func() { _ = os.Chmod(dir, 0o700) })
	if _, _, err := st.Load(t.Context(), loc, nil); !errors.Is(err, fs.ErrPermission) {
		t.Errorf("Load() err = %v, want fs.ErrPermission", err)
	}
}
