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
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"cloud.google.com/go/storage"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/api/option"
)

func TestGCSWriterWrapperSetMetadata(t *testing.T) {
	writer := &storage.Writer{}
	wrapper := &gcsWriterWrapper{w: writer}
	want := map[string]string{"key": "value"}

	wrapper.SetMetadata(want)

	if diff := cmp.Diff(want, writer.Metadata); diff != "" {
		t.Errorf("writer.Metadata mismatch (-want +got):\n%s", diff)
	}
}

func TestGCSWriterWrapperSetChunkSize(t *testing.T) {
	writer := &storage.Writer{}
	wrapper := &gcsWriterWrapper{w: writer}
	wrapper.SetChunkSize(4097)
	if got := writer.ChunkSize; got != 4097 {
		t.Errorf("writer.ChunkSize = %d, want 4097", got)
	}
}

// TestObjectWrapperIfNotExist checks that the wrapper puts the does-not-exist
// precondition on the wire. Everything else in this package tests against the
// fake, so without this a wrapper that dropped the condition would still pass
// while Save silently degraded to last-writer-wins. The client sends it as the
// ifGenerationMatch=0 query parameter on the upload URL.
func TestObjectWrapperIfNotExist(t *testing.T) {
	for _, tc := range []struct {
		name        string
		conditional bool
		want        string
	}{
		{"conditional", true, "0"},
		{"unconditional", false, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var got string
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				got = r.URL.Query().Get("ifGenerationMatch")
				if _, err := io.Copy(io.Discard, r.Body); err != nil {
					t.Errorf("draining request body failed: %v", err)
				}
				w.Header().Set("Content-Type", "application/json")
				if _, err := io.WriteString(w, `{"bucket":"bucket","name":"obj","generation":"1"}`); err != nil {
					t.Errorf("writing response failed: %v", err)
				}
			}))
			defer srv.Close()

			client, err := storage.NewClient(t.Context(), option.WithEndpoint(srv.URL), option.WithoutAuthentication())
			if err != nil {
				t.Fatalf("storage.NewClient() failed: %v", err)
			}
			t.Cleanup(func() {
				if err := client.Close(); err != nil {
					t.Errorf("client.Close() failed: %v", err)
				}
			})

			obj := (&gcsClientWrapper{client: client}).bucket("bucket").object("obj")
			if tc.conditional {
				obj = obj.ifNotExist()
			}
			w := obj.newWriter(t.Context())
			if _, err := w.Write([]byte("data")); err != nil {
				t.Fatalf("Write() failed: %v", err)
			}
			if err := w.Close(); err != nil {
				t.Fatalf("Close() failed: %v", err)
			}

			if got != tc.want {
				t.Errorf("ifGenerationMatch = %q, want %q", got, tc.want)
			}
		})
	}
}

// TestObjectWrapperNewReaderAt checks that newReaderAt pins the XML read to
// the requested generation via the generation query parameter, and rejects
// non-positive generations without sending a request.
func TestObjectWrapperNewReaderAt(t *testing.T) {
	t.Run("positive generation pins read", func(t *testing.T) {
		t.Setenv("STORAGE_EMULATOR_HOST", "")
		var gotGen string
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			gotGen = r.URL.Query().Get("generation")
			w.Header().Set("Content-Type", "text/plain")
			w.Header().Set("X-Goog-Generation", "42")
			w.Header().Set("X-Goog-Metageneration", "1")
			if _, err := io.WriteString(w, "hello"); err != nil {
				t.Errorf("writing response failed: %v", err)
			}
		}))
		defer srv.Close()

		client, err := storage.NewClient(t.Context(), option.WithEndpoint(srv.URL+"/storage/v1/"), option.WithoutAuthentication())
		if err != nil {
			t.Fatalf("storage.NewClient() failed: %v", err)
		}
		t.Cleanup(func() {
			if err := client.Close(); err != nil {
				t.Errorf("client.Close() failed: %v", err)
			}
		})

		obj := (&gcsClientWrapper{client: client}).bucket("bucket").object("obj")
		rc, err := obj.newReaderAt(t.Context(), 42)
		if err != nil {
			t.Fatalf("newReaderAt(42) failed: %v", err)
		}
		defer func() { _ = rc.Close() }()
		body, err := io.ReadAll(rc)
		if err != nil {
			t.Fatalf("ReadAll() failed: %v", err)
		}
		if string(body) != "hello" {
			t.Errorf("body = %q, want %q", body, "hello")
		}
		if gotGen != "42" {
			t.Errorf("generation query = %q, want %q", gotGen, "42")
		}
	})

	for _, tc := range []struct {
		name string
		gen  int64
	}{
		{"zero rejected", 0},
		{"negative rejected", -1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("STORAGE_EMULATOR_HOST", "")
			calls := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls++
				w.WriteHeader(http.StatusOK)
			}))
			defer srv.Close()

			client, err := storage.NewClient(t.Context(), option.WithEndpoint(srv.URL+"/storage/v1/"), option.WithoutAuthentication())
			if err != nil {
				t.Fatalf("storage.NewClient() failed: %v", err)
			}
			t.Cleanup(func() {
				if err := client.Close(); err != nil {
					t.Errorf("client.Close() failed: %v", err)
				}
			})

			obj := (&gcsClientWrapper{client: client}).bucket("bucket").object("obj")
			if _, err := obj.newReaderAt(t.Context(), tc.gen); err == nil {
				t.Errorf("newReaderAt(%d) succeeded, want error", tc.gen)
			}
			if calls != 0 {
				t.Errorf("newReaderAt(%d) made %d HTTP calls, want 0", tc.gen, calls)
			}
		})
	}
}
