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

package gcsartifact

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"net/http"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"cloud.google.com/go/storage"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/api/googleapi"
	"google.golang.org/api/iterator"
	"google.golang.org/genai"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/internal/artifact/tests"
)

// newGCSServiceForTesting creates a *gcsService backed by the in-memory fake. It
// stubs out the retry backoff so retry-heavy tests stay fast.
func newGCSServiceForTesting(bucketName string) *gcsService {
	client := newFakeClient()
	return &gcsService{
		bucketName:    bucketName,
		storageClient: client,
		bucket:        client.bucket(bucketName),
		sleep:         func(ctx context.Context, _ time.Duration) error { return ctx.Err() },
	}
}

// newGCSArtifactServiceForTesting creates a gcsService for the specified bucket using a mocked inmemory client
func newGCSArtifactServiceForTesting(bucketName string) (artifact.Service, error) {
	return newGCSServiceForTesting(bucketName), nil
}

func TestGCSArtifactService(t *testing.T) {
	factory := func(t *testing.T) (artifact.Service, error) {
		return newGCSArtifactServiceForTesting("new")
	}
	tests.TestArtifactService(t, "GCS", factory)
}

// TestGCSArtifactServiceLegacyRead runs the shared suite against the layout
// existing NewService callers get on upgrade.
func TestGCSArtifactServiceLegacyRead(t *testing.T) {
	factory := func(t *testing.T) (artifact.Service, error) {
		return newLayoutServiceForTesting(layoutLegacyRead), nil
	}
	tests.TestArtifactService(t, "GCS NewService", factory)
}

func TestDeleteMissingVersion(t *testing.T) {
	svc := newGCSServiceForTesting("bucket")
	if err := svc.Delete(t.Context(), &artifact.DeleteRequest{
		AppName: "app", UserID: "user", SessionID: "session", FileName: "file", Version: new(int64(0)),
	}); !errors.Is(err, storage.ErrObjectNotExist) {
		t.Errorf("Delete(missing version) = %v, want %v", err, storage.ErrObjectNotExist)
	}
}

func TestDeleteVersionErrors(t *testing.T) {
	for _, tc := range []struct {
		name    string
		err     error
		wantErr error
	}{
		{name: "success"},
		{name: "not found", err: storage.ErrObjectNotExist, wantErr: storage.ErrObjectNotExist},
		{name: "wrapped not found", err: fmt.Errorf("delete: %w", storage.ErrObjectNotExist), wantErr: storage.ErrObjectNotExist},
		{name: "permission denied", err: fs.ErrPermission, wantErr: fs.ErrPermission},
		{name: "canceled", err: context.Canceled, wantErr: context.Canceled},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := newGCSServiceForTesting("bucket")
			if _, err := svc.Save(t.Context(), saveReq()); err != nil {
				t.Fatalf("Save() failed: %v", err)
			}
			svc.bucket.(*fakeBucket).deleteErr = tc.err

			err := svc.Delete(t.Context(), &artifact.DeleteRequest{
				AppName: "app", UserID: "user", SessionID: "session", FileName: "file", Version: new(int64(0)),
			})
			if !errors.Is(err, tc.wantErr) {
				t.Errorf("Delete() = %v, want %v", err, tc.wantErr)
			}
		})
	}
}

func TestGCSArtifactVersionFields(t *testing.T) {
	firstCreateTime := time.Date(2026, time.August, 31, 12, 34, 56, 0, time.UTC)
	secondCreateTime := firstCreateTime.Add(time.Minute)
	recreateTime := secondCreateTime.Add(time.Minute)

	for _, tc := range []struct {
		name          string
		fileName      string
		saveSessionID string
		getSessionID  string
		uriPrefix     string
	}{
		{
			name:          "session scoped",
			fileName:      "file.txt",
			saveSessionID: "session",
			getSessionID:  "session",
			uriPrefix:     "gs://bucket/app/user/session/file.txt/",
		},
		{
			name:          "user scoped",
			fileName:      "user:file.txt",
			saveSessionID: "save-session",
			getSessionID:  "irrelevant-session",
			uriPrefix:     "gs://bucket/app/user/user/user:file.txt/",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := newGCSServiceForTesting("bucket")
			fb := svc.bucket.(*fakeBucket)
			fb.setNow(func() time.Time { return firstCreateTime })
			metadata := map[string]any{
				"string":  "value",
				"number":  42,
				"enabled": true,
			}
			if _, err := svc.Save(t.Context(), &artifact.SaveRequest{
				AppName: "app", UserID: "user", SessionID: tc.saveSessionID, FileName: tc.fileName,
				Part: genai.NewPartFromBytes([]byte("data"), "image/png"), CustomMetadata: metadata,
			}); err != nil {
				t.Fatalf("Save(v0) failed: %v", err)
			}
			metadata["string"] = "changed after save"

			fb.setNow(func() time.Time { return secondCreateTime })
			if _, err := svc.Save(t.Context(), &artifact.SaveRequest{
				AppName: "app", UserID: "user", SessionID: tc.saveSessionID, FileName: tc.fileName,
				Part: genai.NewPartFromText("text"),
			}); err != nil {
				t.Fatalf("Save(v1) failed: %v", err)
			}

			latest, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
				AppName: "app", UserID: "user", SessionID: tc.getSessionID, FileName: tc.fileName,
			})
			if err != nil {
				t.Fatalf("GetArtifactVersion(latest) failed: %v", err)
			}
			wantLatest := &artifact.ArtifactVersion{
				Version:        1,
				CanonicalURI:   tc.uriPrefix + "1",
				CustomMetadata: map[string]any{},
				CreateTime:     secondCreateTime,
				MimeType:       "text/plain",
			}
			if diff := cmp.Diff(wantLatest, latest.ArtifactVersion); diff != "" {
				t.Errorf("GetArtifactVersion(latest) mismatch (-want +got):\n%s", diff)
			}

			first, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
				AppName: "app", UserID: "user", SessionID: tc.getSessionID, FileName: tc.fileName, Version: new(int64(0)),
			})
			if err != nil {
				t.Fatalf("GetArtifactVersion(v0) failed: %v", err)
			}
			wantFirst := &artifact.ArtifactVersion{
				Version:      0,
				CanonicalURI: tc.uriPrefix + "0",
				CustomMetadata: map[string]any{
					"string":  "value",
					"number":  "42",
					"enabled": "true",
				},
				CreateTime: firstCreateTime,
				MimeType:   "image/png",
			}
			if diff := cmp.Diff(wantFirst, first.ArtifactVersion); diff != "" {
				t.Errorf("GetArtifactVersion(v0) mismatch (-want +got):\n%s", diff)
			}

			first.ArtifactVersion.CustomMetadata["string"] = "changed after read"
			again, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
				AppName: "app", UserID: "user", SessionID: tc.getSessionID, FileName: tc.fileName, Version: new(int64(0)),
			})
			if err != nil {
				t.Fatalf("second GetArtifactVersion(v0) failed: %v", err)
			}
			if diff := cmp.Diff(wantFirst, again.ArtifactVersion); diff != "" {
				t.Errorf("second GetArtifactVersion(v0) mismatch (-want +got):\n%s", diff)
			}

			if err := svc.Delete(t.Context(), &artifact.DeleteRequest{
				AppName: "app", UserID: "user", SessionID: tc.getSessionID, FileName: tc.fileName,
			}); err != nil {
				t.Fatalf("Delete() failed: %v", err)
			}
			fb.setNow(func() time.Time { return recreateTime })
			if _, err := svc.Save(t.Context(), &artifact.SaveRequest{
				AppName: "app", UserID: "user", SessionID: tc.saveSessionID, FileName: tc.fileName,
				Part: genai.NewPartFromBytes([]byte("new"), "application/octet-stream"),
			}); err != nil {
				t.Fatalf("Save(recreated) failed: %v", err)
			}
			recreated, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
				AppName: "app", UserID: "user", SessionID: tc.getSessionID, FileName: tc.fileName,
			})
			if err != nil {
				t.Fatalf("GetArtifactVersion(recreated) failed: %v", err)
			}
			wantRecreated := &artifact.ArtifactVersion{
				Version:        0,
				CanonicalURI:   tc.uriPrefix + "0",
				CustomMetadata: map[string]any{},
				CreateTime:     recreateTime,
				MimeType:       "application/octet-stream",
			}
			if diff := cmp.Diff(wantRecreated, recreated.ArtifactVersion); diff != "" {
				t.Errorf("GetArtifactVersion(recreated) mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestGCSArtifactServiceConcurrentSave checks that concurrent saves of the same
// artifact get distinct versions and none is overwritten. Pre-fix, colliding
// savers picked the same version and clobbered each other.
func TestGCSArtifactServiceConcurrentSave(t *testing.T) {
	srv, err := newGCSArtifactServiceForTesting("concurrent")
	if err != nil {
		t.Fatalf("failed to set up service: %v", err)
	}

	// Must stay <= maxSaveAttempts: a maximally-unlucky saver can lose one race
	// per other writer, so it may need up to savers attempts to land a version.
	const savers = 10

	var wg sync.WaitGroup
	gotVersions := make([]int64, savers)
	errs := make([]error, savers)
	for i := range savers {
		wg.Go(func() {
			resp, err := srv.Save(t.Context(), saveReq())
			if err != nil {
				errs[i] = err
				return
			}
			gotVersions[i] = resp.Version
		})
	}
	wg.Wait()

	for i, err := range errs {
		if err != nil {
			// Fail fast: a saver error leaves zeroed versions, which would make
			// the version diffs below noisy and misleading.
			t.Fatalf("saver %d: Save() failed: %v", i, err)
		}
	}

	slices.Sort(gotVersions)
	want := make([]int64, savers)
	for i := range want {
		want[i] = int64(i)
	}
	if diff := cmp.Diff(want, gotVersions); diff != "" {
		t.Errorf("returned versions mismatch (-want +got):\n%s", diff)
	}

	// The stored versions must match what Save reported (nothing overwritten).
	resp, err := srv.Versions(t.Context(), &artifact.VersionsRequest{
		AppName: "app", UserID: "user", SessionID: "session", FileName: "file",
	})
	if err != nil {
		t.Fatalf("Versions() failed: %v", err)
	}
	stored := resp.Versions
	slices.Sort(stored)
	if diff := cmp.Diff(want, stored); diff != "" {
		t.Errorf("stored versions mismatch (-want +got):\n%s", diff)
	}
}

func TestWriteArtifactChunkSize(t *testing.T) {
	buf := make([]byte, 16<<20)
	inline := func(data []byte) *genai.Part {
		return genai.NewPartFromBytes(data, "application/octet-stream")
	}
	both := inline([]byte("abc"))
	both.Text = strings.Repeat("x", 100)

	for _, tc := range []struct {
		name string
		part *genai.Part
		want []int
	}{
		{"0 B empty", inline([]byte{}), []int{1}},
		{"0 B nil", inline(nil), []int{1}},
		{"5 B", inline(buf[:5]), []int{6}},
		{"256 KiB - 1", inline(buf[:256*1024-1]), []int{262144}},
		{"256 KiB", inline(buf[:256*1024]), []int{262145}},
		{"256 KiB + 1", inline(buf[:256*1024+1]), []int{262146}},
		{"16 MiB - 1", inline(buf[:16*1024*1024-1]), []int{16777216}},
		{"16 MiB", inline(buf), nil},
		{"ASCII text", genai.NewPartFromText("hello"), []int{6}},
		{"UTF-8 text", genai.NewPartFromText("é"), []int{3}},
		{"inline data takes precedence over text", both, []int{4}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fb := newFakeClient().bucket("bucket").(*fakeBucket)
			if err := writeArtifact(t.Context(), fb.object("obj").ifNotExist(), tc.part, nil); err != nil {
				t.Fatalf("writeArtifact() failed: %v", err)
			}
			if got := fb.chunkSizeCalls; !slices.Equal(got, tc.want) {
				t.Errorf("SetChunkSize calls = %v, want %v", got, tc.want)
			}
		})
	}
}

// TestSaveReturnsWriteErrorWithoutRetry checks that a non-precondition write
// error is surfaced as-is and not retried.
func TestSaveReturnsWriteErrorWithoutRetry(t *testing.T) {
	svc := newGCSServiceForTesting("errtest")
	fb := svc.bucket.(*fakeBucket)
	wantErr := &googleapi.Error{Code: http.StatusInternalServerError, Message: "boom"}
	fb.closeErr = wantErr

	if _, err := svc.Save(t.Context(), saveReq()); !errors.Is(err, wantErr) {
		t.Fatalf("Save() err = %v, want %v", err, wantErr)
	}
	if got := fb.closeCalls; got != 1 {
		t.Errorf("write attempts = %d, want 1 (no retry on non-precondition error)", got)
	}
}

// TestSaveExhaustsRetriesOnPersistentConflict checks that Save gives up with
// ErrVersionConflict after maxSaveAttempts when every write hits a precondition
// failure.
func TestSaveExhaustsRetriesOnPersistentConflict(t *testing.T) {
	svc := newGCSServiceForTesting("errtest")
	fb := svc.bucket.(*fakeBucket)
	fb.closeErr = &googleapi.Error{Code: http.StatusPreconditionFailed}
	wantMetadata := map[string]string{"key": "value"}
	req := saveReq()
	req.FileName = "distinctive-name.txt"
	req.CustomMetadata = map[string]any{"key": "value"}

	_, err := svc.Save(t.Context(), req)
	if !errors.Is(err, ErrVersionConflict) {
		t.Fatalf("Save() err = %v, want ErrVersionConflict", err)
	}
	if strings.Contains(err.Error(), req.FileName) {
		t.Errorf("Save() err = %q, contains the filename", err)
	}
	if got := fb.closeCalls; got != maxSaveAttempts {
		t.Errorf("write attempts = %d, want %d", got, maxSaveAttempts)
	}
	if got := len(fb.metadataCalls); got != maxSaveAttempts {
		t.Fatalf("SetMetadata calls = %d, want %d", got, maxSaveAttempts)
	}
	for i, got := range fb.metadataCalls {
		if diff := cmp.Diff(wantMetadata, got); diff != "" {
			t.Errorf("SetMetadata call %d mismatch (-want +got):\n%s", i, diff)
		}
	}
	if got := len(fb.chunkSizeCalls); got != maxSaveAttempts {
		t.Fatalf("SetChunkSize calls = %d, want %d", got, maxSaveAttempts)
	}
	for i, got := range fb.chunkSizeCalls {
		if want := len(req.Part.InlineData.Data) + 1; got != want {
			t.Errorf("SetChunkSize call %d = %d, want %d", i, got, want)
		}
	}
}

// TestSaveCanceledDuringBackoff checks that Save returns the context error
// when the context ends while it waits to retry, without naming the file.
func TestSaveCanceledDuringBackoff(t *testing.T) {
	svc := newGCSServiceForTesting("errtest")
	fb := svc.bucket.(*fakeBucket)
	fb.closeErr = &googleapi.Error{Code: http.StatusPreconditionFailed}
	svc.sleep = func(context.Context, time.Duration) error { return context.Canceled }
	req := saveReq()
	req.FileName = "distinctive-name.txt"

	_, err := svc.Save(t.Context(), req)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Save() err = %v, want %v", err, context.Canceled)
	}
	if strings.Contains(err.Error(), req.FileName) {
		t.Errorf("Save() err = %q, contains the filename", err)
	}
	if got := fb.closeCalls; got != 1 {
		t.Errorf("write attempts = %d, want 1", got)
	}
}

// TestSaveZeroByteArtifact checks that an empty payload still creates a real,
// listable version. SaveRequest.Validate only requires Part.InlineData, so this
// is reachable through the public API, and treating "no bytes" as "no object"
// would make the second save overwrite the first.
func TestSaveZeroByteArtifact(t *testing.T) {
	svc := newGCSServiceForTesting("zerobyte")
	req := func() *artifact.SaveRequest {
		return &artifact.SaveRequest{
			AppName: "app", UserID: "user", SessionID: "session", FileName: "file",
			Part: genai.NewPartFromBytes([]byte{}, "application/octet-stream"),
		}
	}

	for want := range int64(2) {
		resp, err := svc.Save(t.Context(), req())
		if err != nil {
			t.Fatalf("Save() failed: %v", err)
		}
		if resp.Version != want {
			t.Errorf("Save() version = %d, want %d", resp.Version, want)
		}
	}

	versions, err := svc.Versions(t.Context(), &artifact.VersionsRequest{
		AppName: "app", UserID: "user", SessionID: "session", FileName: "file",
	})
	if err != nil {
		t.Fatalf("Versions() failed: %v", err)
	}
	slices.Sort(versions.Versions)
	if diff := cmp.Diff([]int64{0, 1}, versions.Versions); diff != "" {
		t.Errorf("stored versions mismatch (-want +got):\n%s", diff)
	}

	loaded, err := svc.Load(t.Context(), &artifact.LoadRequest{
		AppName: "app", UserID: "user", SessionID: "session", FileName: "file",
	})
	if err != nil {
		t.Fatalf("Load() failed: %v", err)
	}
	if got := loaded.Part.InlineData.Data; len(got) != 0 {
		t.Errorf("Load() data = %q, want empty", got)
	}
}

func TestDisplayNameRoundTrip(t *testing.T) {
	for _, tc := range []struct {
		name        string
		displayName string
		custom      map[string]any
		wantCustom  map[string]any
	}{
		{"no custom metadata", "Q3 report.pdf", nil, map[string]any{}},
		{"with custom metadata", "Q3 report.pdf", map[string]any{"k": "v"}, map[string]any{"k": "v"}},
		{"reserved key is ignored", "", map[string]any{"adkDisplayName": "x"}, map[string]any{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := newGCSServiceForTesting("display-name")
			req := saveReq()
			req.Part.InlineData.DisplayName = tc.displayName
			req.CustomMetadata = tc.custom
			if _, err := svc.Save(t.Context(), req); err != nil {
				t.Fatalf("Save() error = %v", err)
			}

			loaded, err := svc.Load(t.Context(), &artifact.LoadRequest{
				AppName: "app", UserID: "user", SessionID: "session", FileName: "file",
			})
			if err != nil {
				t.Fatalf("Load() error = %v", err)
			}
			if diff := cmp.Diff(req.Part, loaded.Part); diff != "" {
				t.Errorf("Load() part mismatch (-want +got):\n%s", diff)
			}

			version, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
				AppName: "app", UserID: "user", SessionID: "session", FileName: "file",
			})
			if err != nil {
				t.Fatalf("GetArtifactVersion() error = %v", err)
			}
			if diff := cmp.Diff(tc.wantCustom, version.ArtifactVersion.CustomMetadata); diff != "" {
				t.Errorf("custom metadata mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestGCSLegacyOneBasedObjects verifies that buckets written under the earlier
// 1-based numbering (objects /1, /2 with no /0) continue working without
// migration: nil addresses the latest version, explicit 0 reports not-found
// without deleting existing versions, explicit 1 loads object /1, and the next
// Save writes /3.
func TestGCSLegacyOneBasedObjects(t *testing.T) {
	ctx := t.Context()
	svc := newGCSServiceForTesting("legacy")
	for _, entry := range []struct {
		version int64
		text    string
	}{{1, "legacy v1"}, {2, "legacy v2"}} {
		obj := svc.bucket.object(buildBlobName("app", "user", "session", "file", entry.version))
		if err := writeArtifact(ctx, obj, genai.NewPartFromText(entry.text), nil); err != nil {
			t.Fatalf("seed v%d failed: %v", entry.version, err)
		}
	}

	latest, err := svc.Load(ctx, &artifact.LoadRequest{
		AppName: "app", UserID: "user", SessionID: "session", FileName: "file",
	})
	if err != nil {
		t.Fatalf("Load(latest) failed: %v", err)
	}
	if latest.Part == nil || latest.Part.InlineData == nil || string(latest.Part.InlineData.Data) != "legacy v2" {
		t.Fatalf("Load(latest) = %v, want legacy v2", latest.Part)
	}

	latestMeta, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{
		AppName: "app", UserID: "user", SessionID: "session", FileName: "file",
	})
	if err != nil {
		t.Fatalf("GetArtifactVersion(latest) failed: %v", err)
	}
	if latestMeta.ArtifactVersion.Version != 2 {
		t.Fatalf("GetArtifactVersion(latest).Version = %d, want 2", latestMeta.ArtifactVersion.Version)
	}

	v1, err := svc.Load(ctx, &artifact.LoadRequest{
		AppName: "app", UserID: "user", SessionID: "session", FileName: "file", Version: new(int64(1)),
	})
	if err != nil {
		t.Fatalf("Load(v1) failed: %v", err)
	}
	if v1.Part == nil || v1.Part.InlineData == nil || string(v1.Part.InlineData.Data) != "legacy v1" {
		t.Fatalf("Load(v1) = %v, want legacy v1", v1.Part)
	}

	if _, err := svc.Load(ctx, &artifact.LoadRequest{
		AppName: "app", UserID: "user", SessionID: "session", FileName: "file", Version: new(int64(0)),
	}); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("Load(v0) on legacy 1-based store err = %v, want %v", err, fs.ErrNotExist)
	}

	if _, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{
		AppName: "app", UserID: "user", SessionID: "session", FileName: "file", Version: new(int64(0)),
	}); !errors.Is(err, fs.ErrNotExist) {
		t.Fatalf("GetArtifactVersion(v0) on legacy 1-based store err = %v, want %v", err, fs.ErrNotExist)
	}

	if err := svc.Delete(ctx, &artifact.DeleteRequest{
		AppName: "app", UserID: "user", SessionID: "session", FileName: "file", Version: new(int64(0)),
	}); !errors.Is(err, storage.ErrObjectNotExist) {
		t.Fatalf("Delete(v0) on legacy 1-based store err = %v, want %v", err, storage.ErrObjectNotExist)
	}

	saved, err := svc.Save(ctx, &artifact.SaveRequest{
		AppName: "app", UserID: "user", SessionID: "session", FileName: "file",
		Part: genai.NewPartFromText("v3"),
	})
	if err != nil || saved.Version != 3 {
		t.Fatalf("Save() on legacy 1-based store = (%v, %v), want version 3", saved, err)
	}
}

// TestNotFoundIsWrappedSentinel checks that Load and GetArtifactVersion
// recognize storage.ErrObjectNotExist even when the storage client wraps it,
// which is how cloud.google.com/go/storage actually returns it in production
// (see storage.formatObjectErr, which always wraps NotFound as
// fmt.Errorf("%w: %w", ErrObjectNotExist, err)). A caller checking
// errors.Is(err, fs.ErrNotExist) must still get a match.
func TestNotFoundIsWrappedSentinel(t *testing.T) {
	wrapped := fmt.Errorf("%w: %w", storage.ErrObjectNotExist, errors.New("googleapi: Error 404: Not Found"))

	for _, tc := range []struct {
		name string
		call func(svc *gcsService) error
	}{
		{
			name: "Load",
			call: func(svc *gcsService) error {
				_, err := svc.Load(t.Context(), &artifact.LoadRequest{
					AppName: "app", UserID: "user", SessionID: "session", FileName: "file",
					Version: new(int64(0)),
				})
				return err
			},
		},
		{
			name: "GetArtifactVersion",
			call: func(svc *gcsService) error {
				_, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
					AppName: "app", UserID: "user", SessionID: "session", FileName: "file",
					Version: new(int64(0)),
				})
				return err
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := newGCSServiceForTesting("wrapped-not-exist")
			fb := svc.bucket.(*fakeBucket)
			fb.attrsErr = wrapped

			err := tc.call(svc)
			if !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("err = %v, want errors.Is(err, fs.ErrNotExist) = true", err)
			}
		})
	}
}

// TestGetArtifactVersionCanonicalURI checks the URI handed to a consumer is the
// gs:// form even though the object also has a MediaLink. MediaLink is an
// authenticated JSON API download URL: a model given it as the file_uri of a
// file_data part treats it as a web page and cannot read the object.
func TestGetArtifactVersionCanonicalURI(t *testing.T) {
	for _, tc := range []struct {
		name     string
		fileName string
		wantPath string
	}{
		{name: "session scoped", fileName: "file", wantPath: "app/user/session/file"},
		{name: "user namespaced", fileName: "user:file", wantPath: "app/user/user/user:file"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := newGCSServiceForTesting("demo-bucket")
			saved, err := svc.Save(t.Context(), &artifact.SaveRequest{
				AppName: "app", UserID: "user", SessionID: "session", FileName: tc.fileName,
				Part: genai.NewPartFromBytes([]byte("data"), "text/plain"),
			})
			if err != nil {
				t.Fatalf("Save() failed: %v", err)
			}

			// The assertion below only distinguishes the two forms while the
			// stored object actually has a MediaLink to be preferred over, so
			// pin that rather than leaving it to the fixture.
			blobName := buildBlobName("app", "user", "session", tc.fileName, saved.Version)
			attrs, err := svc.bucket.object(blobName).attrs(t.Context())
			if err != nil {
				t.Fatalf("attrs() failed: %v", err)
			}
			if attrs.MediaLink == "" {
				t.Fatal("stored object has no MediaLink, so this test cannot detect a regression")
			}

			resp, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
				AppName: "app", UserID: "user", SessionID: "session", FileName: tc.fileName,
			})
			if err != nil {
				t.Fatalf("GetArtifactVersion() failed: %v", err)
			}

			want := fmt.Sprintf("gs://demo-bucket/%s/%d", tc.wantPath, saved.Version)
			if got := resp.ArtifactVersion.CanonicalURI; got != want {
				t.Errorf("CanonicalURI = %q, want %q", got, want)
			}
		})
	}
}

func TestGetArtifactVersionCanonicalURIIsStoredObjectName(t *testing.T) {
	for _, tc := range []struct {
		name      string
		appName   string
		userID    string
		sessionID string
		fileName  string
	}{
		{
			name:      "session scoped special characters",
			appName:   "app one",
			userID:    "user/é",
			sessionID: "session%two",
			fileName:  "report 100%.txt",
		},
		{
			name:      "user scoped special characters",
			appName:   "app/one",
			userID:    "user two",
			sessionID: "session three",
			fileName:  "user:résumé %.txt",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := newGCSServiceForTesting("demo-bucket")
			saved, err := svc.Save(t.Context(), &artifact.SaveRequest{
				AppName: tc.appName, UserID: tc.userID, SessionID: tc.sessionID, FileName: tc.fileName,
				Part: genai.NewPartFromText("data"),
			})
			if err != nil {
				t.Fatalf("Save() failed: %v", err)
			}

			resp, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
				AppName: tc.appName, UserID: tc.userID, SessionID: tc.sessionID, FileName: tc.fileName,
			})
			if err != nil {
				t.Fatalf("GetArtifactVersion() failed: %v", err)
			}
			want := fmt.Sprintf("gs://demo-bucket/%s", buildBlobName(tc.appName, tc.userID, tc.sessionID, tc.fileName, saved.Version))
			if got := resp.ArtifactVersion.CanonicalURI; got != want {
				t.Error("CanonicalURI does not name the stored object")
			}
		})
	}
}

// TestBackoffDelayBounds checks the jittered backoff stays within [0, saveRetryMaxDelay].
func TestBackoffDelayBounds(t *testing.T) {
	for attempt := range maxSaveAttempts {
		if d := backoffDelay(attempt); d < 0 || d > saveRetryMaxDelay {
			t.Errorf("backoffDelay(%d) = %v, want within [0, %v]", attempt, d, saveRetryMaxDelay)
		}
	}
}

// TestIsPreconditionFailed covers both transports (HTTP *googleapi.Error and
// gRPC status), raw and wrapped, since Save's retry hinges on this detection.
func TestIsPreconditionFailed(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
		want bool
	}{
		{"nil", nil, false},
		{"generic", errors.New("boom"), false},
		{"http 412", &googleapi.Error{Code: http.StatusPreconditionFailed}, true},
		{"http 412 wrapped", fmt.Errorf("save: %w", &googleapi.Error{Code: http.StatusPreconditionFailed}), true},
		{"http 500", &googleapi.Error{Code: http.StatusInternalServerError}, false},
		{"grpc failed precondition", status.Error(codes.FailedPrecondition, "cond"), true},
		{"grpc failed precondition wrapped", fmt.Errorf("save: %w", status.Error(codes.FailedPrecondition, "cond")), true},
		{"grpc not found", status.Error(codes.NotFound, "nf"), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := isPreconditionFailed(tc.err); got != tc.want {
				t.Errorf("isPreconditionFailed(%v) = %v, want %v", tc.err, got, tc.want)
			}
		})
	}
}

// TestSleepContext checks that sleepContext honors a non-positive duration, an
// already-canceled context, and a normal short wait.
func TestSleepContext(t *testing.T) {
	if err := sleepContext(t.Context(), 0); err != nil {
		t.Errorf("sleepContext(_, 0) = %v, want nil", err)
	}

	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	if err := sleepContext(canceled, time.Hour); !errors.Is(err, context.Canceled) {
		t.Errorf("sleepContext(canceled, 1h) = %v, want context.Canceled", err)
	}

	if err := sleepContext(t.Context(), time.Millisecond); err != nil {
		t.Errorf("sleepContext(_, 1ms) = %v, want nil", err)
	}
}

func TestFakeBucketListAttrSelection(t *testing.T) {
	svc := newGCSServiceForTesting("bucket")
	if _, err := svc.Save(t.Context(), &artifact.SaveRequest{
		AppName: "app", UserID: "user", SessionID: "session", FileName: "file",
		Part:           genai.NewPartFromBytes([]byte("data"), "text/plain"),
		CustomMetadata: map[string]any{"k": "v"},
	}); err != nil {
		t.Fatalf("Save() failed: %v", err)
	}

	listOne := func(t *testing.T, q *storage.Query) *storage.ObjectAttrs {
		t.Helper()
		it := svc.bucket.objects(t.Context(), q)
		attrs, err := it.next()
		if err != nil {
			t.Fatalf("next() failed: %v", err)
		}
		if _, err := it.next(); err != iterator.Done {
			t.Fatalf("second next() = %v, want iterator.Done", err)
		}
		return attrs
	}

	nameOnly := &storage.Query{Prefix: "app/"}
	if err := nameOnly.SetAttrSelection([]string{"Name"}); err != nil {
		t.Fatalf("SetAttrSelection() failed: %v", err)
	}
	got := listOne(t, nameOnly)
	if got.Name != "app/user/session/file/0" {
		t.Errorf("Name = %q, want %q", got.Name, "app/user/session/file/0")
	}
	if got.Generation != 0 || got.ContentType != "" || got.Metadata != nil || !got.Created.IsZero() {
		t.Errorf("Name-only selection populated extra fields: %+v", got)
	}

	full := listOne(t, &storage.Query{Prefix: "app/"})
	if full.Name != "app/user/session/file/0" || full.Generation <= 0 || full.ContentType != "text/plain" || full.Metadata["k"] != "v" || full.Created.IsZero() {
		t.Errorf("unselected listing missing fields: %+v", full)
	}
}

// saveReq returns a minimal valid SaveRequest for the fixed test artifact.
func saveReq() *artifact.SaveRequest {
	return &artifact.SaveRequest{
		AppName: "app", UserID: "user", SessionID: "session", FileName: "file",
		Part: genai.NewPartFromBytes([]byte("data"), "text/plain"),
	}
}

// ---------------------------------- Mock Implementations -----------------------------------
// fakeClient implements the gcsClient interface for testing.
type fakeClient struct {
	inMemoryBucket gcsBucket
}

func newFakeClient() gcsClient {
	return &fakeClient{
		inMemoryBucket: &fakeBucket{
			blobs: make(map[string]*fakeBlob),
			now:   time.Now,
		},
	}
}

// Bucket returns the singleton in-memory bucket.
func (c *fakeClient) bucket(name string) gcsBucket {
	return c.inMemoryBucket
}

// fakeBucket implements the gcsBucket interface for testing.
type fakeBucket struct {
	mu      sync.Mutex
	blobs   map[string]*fakeBlob
	now     func() time.Time
	nextGen int64

	// Test hooks (guarded by mu): closeErr, when set, makes every writer Close
	// return it (a simulated write failure); closeCalls counts Close calls.
	closeErr   error
	closeCalls int
	// metadataCalls records the metadata set on every write attempt.
	metadataCalls []map[string]string
	// chunkSizeCalls distinguishes an unset chunk size from an explicit zero.
	chunkSizeCalls []int

	// attrsErr, when set, is returned by every object's attrs() call in place
	// of the default not-found/found behavior. Used to simulate the GCS
	// client library's wrapped storage.ErrObjectNotExist (see
	// TestNotFoundIsWrappedSentinel).
	attrsErr error
	// attrsErrs, when it holds an object's name, makes that object's attrs()
	// call return the error.
	attrsErrs map[string]error
	// afterAttrs, when set, runs after a successful attrs() call releases locks.
	afterAttrs func(name string)

	deleteErr error
	// deleteErrs, when it holds an object's name, makes deleting that object
	// return the error.
	deleteErrs map[string]error
	// readerErr, when set, is returned by every object's newReaderAt() call.
	readerErr error
	// listCalls counts calls to objects.
	listCalls int
}

func (f *fakeBucket) setNow(now func() time.Time) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.now = now
}

// object returns a handle to the named blob, creating an empty backing store on
// first use so repeat handles to the same name share state.
func (f *fakeBucket) object(name string) gcsObject {
	f.mu.Lock()
	defer f.mu.Unlock()
	b, ok := f.blobs[name]
	if !ok {
		b = &fakeBlob{name: name}
		f.blobs[name] = b
	}
	return &fakeObject{blob: b, bucket: f}
}

// queryAttrSelection reads storage.Query's unexported attrSelection slice set
// by SetAttrSelection so fakeBucket mirrors Cloud Storage partial responses.
func queryAttrSelection(q *storage.Query) []string {
	if q == nil {
		return nil
	}
	v := reflect.ValueOf(q).Elem().FieldByName("attrSelection")
	if !v.IsValid() || v.Kind() != reflect.Slice || v.Len() == 0 {
		return nil
	}
	out := make([]string, v.Len())
	for i := range v.Len() {
		out[i] = v.Index(i).String()
	}
	return out
}

// objects iterates the existing (written, not deleted) blobs matching the
// prefix, honoring the query's delimiter and attribute selection, snapshotting
// attributes at call time like a real GCS listing so a later delete can't
// retroactively change what this iterator returns.
func (f *fakeBucket) objects(ctx context.Context, q *storage.Query) gcsObjectIterator {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.listCalls++

	selection := queryAttrSelection(q)
	var attrs []*storage.ObjectAttrs
	seenPrefixes := map[string]bool{}
	for name, b := range f.blobs {
		if q != nil && q.Prefix != "" && !strings.HasPrefix(name, q.Prefix) {
			continue
		}
		b.mu.Lock()
		exists := b.exists
		contentType := b.contentType
		generation := b.generation
		created := b.created
		metadata := maps.Clone(b.metadata)
		b.mu.Unlock()
		if !exists {
			continue
		}
		// Like GCS, a delimiter folds every object nested below the prefix
		// into one synthetic entry carrying only Prefix.
		if q != nil && q.Delimiter != "" {
			if i := strings.Index(name[len(q.Prefix):], q.Delimiter); i >= 0 {
				p := name[:len(q.Prefix)+i+len(q.Delimiter)]
				if !seenPrefixes[p] {
					seenPrefixes[p] = true
					attrs = append(attrs, &storage.ObjectAttrs{Prefix: p})
				}
				continue
			}
		}
		if len(selection) == 0 {
			attrs = append(attrs, &storage.ObjectAttrs{
				Name:        name,
				Generation:  generation,
				ContentType: contentType,
				Created:     created,
				Metadata:    metadata,
			})
			continue
		}
		item := &storage.ObjectAttrs{}
		for _, field := range selection {
			switch field {
			case "Name":
				item.Name = name
			case "Generation":
				item.Generation = generation
			case "ContentType":
				item.ContentType = contentType
			case "Created":
				item.Created = created
			case "Metadata":
				item.Metadata = metadata
			}
		}
		attrs = append(attrs, item)
	}
	return &fakeObjectIterator{attrs: attrs}
}

// fakeBlob is the shared backing store for one object name; handles reference it
// by pointer so concurrent writers to the same name exercise the precondition.
type fakeBlob struct {
	mu   sync.Mutex
	name string
	// exists tracks presence separately from data: a handle can be taken
	// without creating an object, and a zero-byte artifact does exist (real GCS
	// creates and lists one).
	exists      bool
	data        []byte
	contentType string
	metadata    map[string]string
	created     time.Time
	generation  int64
}

// fakeObject is a handle to a fakeBlob, optionally carrying a does-not-exist
// precondition (mirrors storage.ObjectHandle.If(Conditions{DoesNotExist: true})).
type fakeObject struct {
	blob         *fakeBlob
	bucket       *fakeBucket
	mustNotExist bool
}

// newWriter returns a fake writer that commits data to the blob on Close.
func (o *fakeObject) newWriter(ctx context.Context) gcsWriter {
	return &fakeWriter{obj: o, buffer: &bytes.Buffer{}}
}

func (o *fakeObject) ifNotExist() gcsObject {
	return &fakeObject{blob: o.blob, bucket: o.bucket, mustNotExist: true}
}

// attrs returns fake attributes for the object.
func (o *fakeObject) attrs(ctx context.Context) (*storage.ObjectAttrs, error) {
	var afterAttrs func(string)
	if o.bucket != nil {
		o.bucket.mu.Lock()
		forced := o.bucket.attrsErr
		if err, ok := o.bucket.attrsErrs[o.blob.name]; ok {
			forced = err
		}
		afterAttrs = o.bucket.afterAttrs
		o.bucket.mu.Unlock()
		if forced != nil {
			return nil, forced
		}
	}
	b := o.blob
	b.mu.Lock()
	if !b.exists {
		b.mu.Unlock()
		return nil, storage.ErrObjectNotExist
	}
	// MediaLink is populated on every object real GCS returns. The fake left it
	// empty, which hid that CanonicalURI preferred it over the gs:// form.
	res := &storage.ObjectAttrs{
		Name:        b.name,
		Generation:  b.generation,
		Created:     b.created,
		ContentType: b.contentType,
		Metadata:    maps.Clone(b.metadata),
		MediaLink:   "https://storage.googleapis.com/download/storage/v1/b/bucket/o/" + b.name + "?alt=media",
	}
	name := b.name
	b.mu.Unlock()
	if afterAttrs != nil {
		afterAttrs(name)
	}
	return res, nil
}

// delete removes the object from the in-memory store.
func (o *fakeObject) delete(ctx context.Context) error {
	if o.bucket != nil {
		o.bucket.mu.Lock()
		forced := o.bucket.deleteErr
		if err, ok := o.bucket.deleteErrs[o.blob.name]; ok {
			forced = err
		}
		o.bucket.mu.Unlock()
		if forced != nil {
			return forced
		}
	}
	b := o.blob
	b.mu.Lock()
	defer b.mu.Unlock()
	if !b.exists {
		return storage.ErrObjectNotExist
	}
	b.exists = false
	b.data = nil
	b.contentType = ""
	b.metadata = nil
	b.created = time.Time{}
	b.generation = 0
	return nil
}

// newReaderAt returns a reader for the in-memory data if the object exists at
// the requested positive generation.
func (o *fakeObject) newReaderAt(ctx context.Context, generation int64) (io.ReadCloser, error) {
	if generation <= 0 {
		return nil, fmt.Errorf("object generation must be positive, got %d", generation)
	}
	if o.bucket != nil {
		o.bucket.mu.Lock()
		forced := o.bucket.readerErr
		o.bucket.mu.Unlock()
		if forced != nil {
			return nil, forced
		}
	}
	b := o.blob
	b.mu.Lock()
	defer b.mu.Unlock()
	if !b.exists || b.generation != generation {
		return nil, storage.ErrObjectNotExist
	}
	return io.NopCloser(bytes.NewReader(b.data)), nil
}

// fakeWriter is a helper type to simulate an *storage.Writer.
type fakeWriter struct {
	obj         *fakeObject
	buffer      *bytes.Buffer
	contentType string
	metadata    map[string]string
	started     bool
}

func (w *fakeWriter) Write(p []byte) (n int, err error) {
	w.started = true
	return w.buffer.Write(p)
}

// Close commits the buffered data under the blob lock, so a conditional write
// that loses the race sees the winner's data and returns HTTP 412 like GCS. A
// bucket-level closeErr hook lets tests force a write failure.
func (w *fakeWriter) Close() error {
	var gen int64
	now := time.Now
	if bkt := w.obj.bucket; bkt != nil {
		bkt.mu.Lock()
		bkt.closeCalls++
		forced := bkt.closeErr
		now = bkt.now
		if forced == nil {
			bkt.nextGen++
			gen = bkt.nextGen
		}
		bkt.mu.Unlock()
		if forced != nil {
			return forced
		}
	}

	b := w.obj.blob
	b.mu.Lock()
	defer b.mu.Unlock()
	if w.obj.mustNotExist && b.exists {
		return &googleapi.Error{Code: http.StatusPreconditionFailed, Message: "conditionNotMet"}
	}
	if gen == 0 {
		gen = b.generation + 1
	}
	b.data = w.buffer.Bytes()
	b.contentType = w.contentType
	b.metadata = maps.Clone(w.metadata)
	b.created = now()
	b.generation = gen
	b.exists = true
	return nil
}

// SetContentType implements the final piece of the interface.
func (w *fakeWriter) SetContentType(cType string) {
	if w.started {
		panic("SetContentType called after Write")
	}
	w.contentType = cType
}

func (w *fakeWriter) SetMetadata(metadata map[string]string) {
	if w.started {
		panic("SetMetadata called after Write")
	}
	w.metadata = maps.Clone(metadata)
	if bkt := w.obj.bucket; bkt != nil {
		bkt.mu.Lock()
		bkt.metadataCalls = append(bkt.metadataCalls, maps.Clone(metadata))
		bkt.mu.Unlock()
	}
}

func (w *fakeWriter) SetChunkSize(size int) {
	if w.started {
		panic("SetChunkSize called after Write")
	}
	if bkt := w.obj.bucket; bkt != nil {
		bkt.mu.Lock()
		bkt.chunkSizeCalls = append(bkt.chunkSizeCalls, size)
		bkt.mu.Unlock()
	}
}

// fakeObjectIterator returns attribute snapshots taken at list time.
type fakeObjectIterator struct {
	attrs []*storage.ObjectAttrs
	index int
}

// next returns the next object's attributes or an iterator.Done error.
func (i *fakeObjectIterator) next() (*storage.ObjectAttrs, error) {
	if i.index >= len(i.attrs) {
		return nil, iterator.Done
	}
	a := i.attrs[i.index]
	i.index++
	return a, nil
}

var (
	_ gcsClient         = (*fakeClient)(nil)
	_ gcsBucket         = (*fakeBucket)(nil)
	_ gcsObject         = (*fakeObject)(nil)
	_ gcsObjectIterator = (*fakeObjectIterator)(nil)
	_ gcsWriter         = (*fakeWriter)(nil)
)
