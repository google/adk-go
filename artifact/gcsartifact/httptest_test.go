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

package gcsartifact

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"cloud.google.com/go/storage"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/api/option"
	"google.golang.org/genai"

	"google.golang.org/adk/artifact"
)

type fakeGCSObject struct {
	data        []byte
	contentType string
	metadata    map[string]string
	generation  int64
	created     time.Time
}

// fakeGCSServer is an in-process, stdlib-only Cloud Storage HTTP fake that
// handles the JSON and XML endpoints cloud.google.com/go/storage uses:
//   - GET    /storage/v1/b/{bucket}/o             (JSON list with prefix & delimiter)
//   - POST   /upload/storage/v1/b/{bucket}/o      (multipart upload with ifGenerationMatch=0)
//   - GET    /storage/v1/b/{bucket}/o/{object}    (JSON attrs or alt=media read)
//   - DELETE /storage/v1/b/{bucket}/o/{object}    (JSON delete)
//   - GET    /{bucket}/{object}                   (XML read)
type fakeGCSServer struct {
	mu                    sync.Mutex
	objects               map[string]map[string]*fakeGCSObject // bucket -> name -> object
	nextGen               int64
	xmlReads              int
	precond412            int
	collapseEmptySegments bool                      // when true, XML reads also collapse "//" (path.Clean)
	onNextUpload          func(bucket, name string) // optional hook run once before writing
	srv                   *httptest.Server
}

func newFakeGCSServer(t *testing.T) *fakeGCSServer {
	t.Helper()
	f := &fakeGCSServer{
		objects: make(map[string]map[string]*fakeGCSObject),
		nextGen: 1,
	}
	f.srv = httptest.NewServer(f)
	t.Cleanup(f.srv.Close)
	return f
}

func (f *fakeGCSServer) clientOptions() []option.ClientOption {
	return []option.ClientOption{
		option.WithEndpoint(f.srv.URL + "/storage/v1/"),
		option.WithoutAuthentication(),
	}
}

func (f *fakeGCSServer) put(bucket, name, contentType string, data []byte) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.objects[bucket] == nil {
		f.objects[bucket] = make(map[string]*fakeGCSObject)
	}
	gen := f.nextGen
	f.nextGen++
	f.objects[bucket][name] = &fakeGCSObject{
		data:        slices.Clone(data),
		contentType: contentType,
		generation:  gen,
		created:     time.Unix(1700000000, 0).UTC(),
	}
}

func (f *fakeGCSServer) names(bucket string) []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []string
	for name := range f.objects[bucket] {
		out = append(out, name)
	}
	slices.Sort(out)
	return out
}

func (f *fakeGCSServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	escapedPath := r.URL.EscapedPath()

	// Multipart upload: POST /upload/storage/v1/b/{bucket}/o
	if r.Method == http.MethodPost && strings.HasPrefix(escapedPath, "/upload/storage/v1/b/") {
		rest := strings.TrimPrefix(escapedPath, "/upload/storage/v1/b/")
		bucketEsc, tail, ok := strings.Cut(rest, "/")
		if ok && tail == "o" {
			bucket, err := url.PathUnescape(bucketEsc)
			if err != nil {
				writeJSONError(w, http.StatusBadRequest, "bad bucket")
				return
			}
			f.handleUpload(w, r, bucket)
			return
		}
	}

	// JSON API: /storage/v1/b/{bucket}/o[/{object}]
	if strings.HasPrefix(escapedPath, "/storage/v1/b/") {
		rest := strings.TrimPrefix(escapedPath, "/storage/v1/b/")
		bucketEsc, tail, ok := strings.Cut(rest, "/")
		if !ok {
			writeJSONError(w, http.StatusNotFound, "not found")
			return
		}
		bucket, err := url.PathUnescape(bucketEsc)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, "bad bucket")
			return
		}
		if tail == "o" && r.Method == http.MethodGet {
			f.handleList(w, r, bucket)
			return
		}
		if objEsc, ok := strings.CutPrefix(tail, "o/"); ok {
			// Real GCS JSON endpoints require the object segment to be fully
			// %2F-escaped and return 404 for an unescaped "/".
			if objEsc == "" || strings.Contains(objEsc, "/") {
				writeJSONError(w, http.StatusNotFound, "object name must not contain unescaped /")
				return
			}
			objName, err := url.PathUnescape(objEsc)
			if err != nil {
				writeJSONError(w, http.StatusBadRequest, "bad object name")
				return
			}
			switch r.Method {
			case http.MethodGet:
				if r.URL.Query().Get("alt") == "media" {
					f.handleRead(w, r, bucket, objName, false)
				} else {
					f.handleGetAttrs(w, r, bucket, objName)
				}
				return
			case http.MethodDelete:
				f.handleDelete(w, bucket, objName)
				return
			}
		}
	}

	// XML API read: GET|HEAD /{bucket}/{object}
	if (r.Method == http.MethodGet || r.Method == http.MethodHead) && strings.HasPrefix(escapedPath, "/") && !strings.HasPrefix(escapedPath, "/storage/") && !strings.HasPrefix(escapedPath, "/upload/") {
		trimmed := strings.TrimPrefix(escapedPath, "/")
		bucketEsc, objEsc, ok := strings.Cut(trimmed, "/")
		if ok && bucketEsc != "" && objEsc != "" {
			bucket, err1 := url.PathUnescape(bucketEsc)
			objName, err2 := url.PathUnescape(objEsc)
			if err1 == nil && err2 == nil {
				f.handleRead(w, r, bucket, objName, true)
				return
			}
		}
	}

	writeJSONError(w, http.StatusNotFound, fmt.Sprintf("unhandled %s %s", r.Method, escapedPath))
}

func (f *fakeGCSServer) handleUpload(w http.ResponseWriter, r *http.Request, bucket string) {
	mediaType, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil || !strings.HasPrefix(mediaType, "multipart/") {
		writeJSONError(w, http.StatusBadRequest, "expected multipart upload")
		return
	}
	mr := multipart.NewReader(r.Body, params["boundary"])

	// First part: JSON object metadata.
	metaPart, err := mr.NextPart()
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "missing metadata part")
		return
	}
	var meta struct {
		Name        string            `json:"name"`
		ContentType string            `json:"contentType"`
		Metadata    map[string]string `json:"metadata"`
	}
	if err := json.NewDecoder(metaPart).Decode(&meta); err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid metadata JSON")
		return
	}
	if meta.Name == "" {
		meta.Name = r.URL.Query().Get("name")
	}
	if meta.Name == "" {
		writeJSONError(w, http.StatusBadRequest, "missing object name")
		return
	}

	// Second part: object payload.
	dataPart, err := mr.NextPart()
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "missing media part")
		return
	}
	data, err := io.ReadAll(dataPart)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, "reading media failed")
		return
	}
	ct := meta.ContentType
	if ct == "" {
		ct = dataPart.Header.Get("Content-Type")
	}

	f.mu.Lock()
	hook := f.onNextUpload
	f.onNextUpload = nil
	f.mu.Unlock()
	if hook != nil {
		hook(bucket, meta.Name)
	}

	f.mu.Lock()
	defer f.mu.Unlock()
	if f.objects[bucket] == nil {
		f.objects[bucket] = make(map[string]*fakeGCSObject)
	}
	if r.URL.Query().Get("ifGenerationMatch") == "0" {
		if _, exists := f.objects[bucket][meta.Name]; exists {
			f.precond412++
			writeJSONError(w, http.StatusPreconditionFailed, "At least one of the pre-conditions you specified did not hold.")
			return
		}
	}
	gen := f.nextGen
	f.nextGen++
	obj := &fakeGCSObject{
		data:        data,
		contentType: ct,
		metadata:    meta.Metadata,
		generation:  gen,
		created:     time.Unix(1700000000, 0).UTC(),
	}
	f.objects[bucket][meta.Name] = obj
	writeJSON(w, http.StatusOK, f.jsonObject(bucket, meta.Name, obj))
}

func (f *fakeGCSServer) handleList(w http.ResponseWriter, r *http.Request, bucket string) {
	prefix := r.URL.Query().Get("prefix")
	delimiter := r.URL.Query().Get("delimiter")

	f.mu.Lock()
	bkt := f.objects[bucket]
	var allNames []string
	for name := range bkt {
		if strings.HasPrefix(name, prefix) {
			allNames = append(allNames, name)
		}
	}
	slices.Sort(allNames)

	var items []map[string]any
	prefixSet := make(map[string]bool)
	for _, name := range allNames {
		rest := strings.TrimPrefix(name, prefix)
		if delimiter != "" {
			if i := strings.Index(rest, delimiter); i >= 0 {
				prefixSet[prefix+rest[:i+len(delimiter)]] = true
				continue
			}
		}
		items = append(items, f.jsonObject(bucket, name, bkt[name]))
	}
	f.mu.Unlock()

	var prefixes []string
	for p := range prefixSet {
		prefixes = append(prefixes, p)
	}
	slices.Sort(prefixes)

	writeJSON(w, http.StatusOK, map[string]any{
		"kind":     "storage#objects",
		"items":    items,
		"prefixes": prefixes,
	})
}

func (f *fakeGCSServer) handleGetAttrs(w http.ResponseWriter, r *http.Request, bucket, name string) {
	var wantGen int64
	hasGen := false
	if genStr := r.URL.Query().Get("generation"); genStr != "" {
		g, err := strconv.ParseInt(genStr, 10, 64)
		if err != nil || g <= 0 {
			writeJSONError(w, http.StatusBadRequest, "Invalid generation")
			return
		}
		wantGen, hasGen = g, true
	}

	f.mu.Lock()
	obj := f.objects[bucket][name]
	var payload map[string]any
	if obj != nil && (!hasGen || obj.generation == wantGen) {
		payload = f.jsonObject(bucket, name, obj)
	}
	f.mu.Unlock()

	if payload == nil {
		writeJSONError(w, http.StatusNotFound, "No such object")
		return
	}
	writeJSON(w, http.StatusOK, payload)
}

// removeDotSegments implements RFC 3986 section 5.2.4, resolving "." and ".."
// path segments without collapsing empty segments ("//").
func removeDotSegments(in string) string {
	var out string
	for in != "" {
		switch {
		case strings.HasPrefix(in, "../"):
			in = in[3:]
		case strings.HasPrefix(in, "./"):
			in = in[2:]
		case strings.HasPrefix(in, "/./"):
			in = in[2:]
		case in == "/.":
			in = "/"
		case strings.HasPrefix(in, "/../"):
			in = in[3:]
			if i := strings.LastIndexByte(out, '/'); i >= 0 {
				out = out[:i]
			} else {
				out = ""
			}
		case in == "/..":
			in = "/"
			if i := strings.LastIndexByte(out, '/'); i >= 0 {
				out = out[:i]
			} else {
				out = ""
			}
		case in == "." || in == "..":
			in = ""
		default:
			start := 0
			if in[0] == '/' {
				start = 1
			}
			if i := strings.IndexByte(in[start:], '/'); i >= 0 {
				out += in[:start+i]
				in = in[start+i:]
			} else {
				out += in
				in = ""
			}
		}
	}
	return out
}

func (f *fakeGCSServer) handleRead(w http.ResponseWriter, r *http.Request, bucket, name string, isXML bool) {
	var wantGen int64
	hasGen := false
	if genStr := r.URL.Query().Get("generation"); genStr != "" {
		g, err := strconv.ParseInt(genStr, 10, 64)
		if err != nil || g <= 0 {
			if isXML {
				http.Error(w, "Invalid generation", http.StatusBadRequest)
			} else {
				writeJSONError(w, http.StatusBadRequest, "Invalid generation")
			}
			return
		}
		wantGen, hasGen = g, true
	}

	f.mu.Lock()
	if isXML {
		f.xmlReads++
		if f.collapseEmptySegments {
			// Simulate a normalizing server or proxy that collapses empty
			// segments ("//") in addition to "." and "..".
			name = strings.TrimPrefix(path.Clean("/"+name), "/")
		} else {
			// Real Cloud Storage's XML API applies RFC 3986 remove_dot_segments
			// ("." and "..") while preserving empty segments ("//").
			name = strings.TrimPrefix(removeDotSegments("/"+name), "/")
		}
	}
	obj := f.objects[bucket][name]
	var data []byte
	var ct string
	var gen int64
	if obj != nil {
		data = slices.Clone(obj.data)
		ct = obj.contentType
		gen = obj.generation
	}
	f.mu.Unlock()

	if obj == nil || (hasGen && gen != wantGen) {
		if isXML {
			http.Error(w, "No such object", http.StatusNotFound)
		} else {
			writeJSONError(w, http.StatusNotFound, "No such object")
		}
		return
	}
	if ct != "" {
		w.Header().Set("Content-Type", ct)
	}
	w.Header().Set("X-Goog-Generation", strconv.FormatInt(gen, 10))
	w.Header().Set("X-Goog-Metageneration", "1")
	w.Header().Set("Content-Length", strconv.Itoa(len(data)))
	w.WriteHeader(http.StatusOK)
	if r.Method != http.MethodHead {
		_, _ = w.Write(data)
	}
}

func (f *fakeGCSServer) handleDelete(w http.ResponseWriter, bucket, name string) {
	f.mu.Lock()
	bkt := f.objects[bucket]
	_, exists := bkt[name]
	if exists {
		delete(bkt, name)
	}
	f.mu.Unlock()

	if !exists {
		writeJSONError(w, http.StatusNotFound, "No such object")
		return
	}
	w.WriteHeader(http.StatusNoContent)
}

func (f *fakeGCSServer) jsonObject(bucket, name string, obj *fakeGCSObject) map[string]any {
	m := map[string]any{
		"kind":           "storage#object",
		"bucket":         bucket,
		"name":           name,
		"contentType":    obj.contentType,
		"generation":     strconv.FormatInt(obj.generation, 10),
		"metageneration": "1",
		"size":           strconv.Itoa(len(obj.data)),
		"timeCreated":    obj.created.Format(time.RFC3339),
		"updated":        obj.created.Format(time.RFC3339),
		"mediaLink":      f.srv.URL + "/download/storage/v1/b/" + url.PathEscape(bucket) + "/o/" + url.PathEscape(name) + "?alt=media",
	}
	if len(obj.metadata) > 0 {
		m["metadata"] = obj.metadata
	}
	return m
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func writeJSONError(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]any{
		"error": map[string]any{
			"code":    code,
			"message": msg,
		},
	})
}

// loopbackOnlyTransport fails any request whose host differs from allowedHost,
// guaranteeing tests never reach an external endpoint.
type loopbackOnlyTransport struct {
	allowedHost string
	base        http.RoundTripper
}

func (tr *loopbackOnlyTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.URL.Host != tr.allowedHost {
		return nil, fmt.Errorf("blocked non-loopback request to host %q", req.URL.Host)
	}
	return tr.base.RoundTrip(req)
}

func newHTTPClientForFake(t *testing.T, srv *fakeGCSServer) *http.Client {
	t.Helper()
	u, err := url.Parse(srv.srv.URL)
	if err != nil {
		t.Fatalf("parsing fake server URL failed: %v", err)
	}
	base := srv.srv.Client().Transport
	if base == nil {
		base = http.DefaultTransport
	}
	return &http.Client{
		Transport: &loopbackOnlyTransport{
			allowedHost: u.Host,
			base:        base,
		},
	}
}

func newRealClientService(t *testing.T, srv *fakeGCSServer, ctor func(t *testing.T, bucket string, opts ...option.ClientOption) (artifact.Service, error), bucket string) artifact.Service {
	t.Helper()
	// Ensure STORAGE_EMULATOR_HOST from the outer environment cannot interfere
	// with option.WithEndpoint routing.
	t.Setenv("STORAGE_EMULATOR_HOST", "")
	opts := append(srv.clientOptions(), option.WithHTTPClient(newHTTPClientForFake(t, srv)))
	svc, err := ctor(t, bucket, opts...)
	if err != nil {
		t.Fatalf("constructor failed: %v", err)
	}
	gs := svc.(*gcsService)
	gs.sleep = func(ctx context.Context, _ time.Duration) error { return ctx.Err() }
	t.Cleanup(func() {
		if err := gs.storageClient.(*gcsClientWrapper).client.Close(); err != nil {
			t.Errorf("client.Close() failed: %v", err)
		}
	})
	return svc
}

// TestRemoveDotSegments pins the httptest fake's RFC 3986 section 5.2.4 path
// normalization: "." and ".." segments are resolved while empty segments ("//")
// stay literal.
func TestRemoveDotSegments(t *testing.T) {
	for _, tc := range []struct {
		in, want string
	}{
		{"/app/sales//john/s/f/1", "/app/sales//john/s/f/1"},
		{"/app/mallory/../sales~1john/s1/secret.txt/1", "/app/sales~1john/s1/secret.txt/1"},
		{"/app/a/./b/s1/f/1", "/app/a/b/s1/f/1"},
		{"/a//../b", "/a/b"},
		{"/a/b//", "/a/b//"},
		{"//leading", "//leading"},
		{"/a/b/.", "/a/b/"},
		{"/a/b/..", "/a/"},
		{"/../a", "/a"},
		{"/a/..b/.c/d", "/a/..b/.c/d"},
		{"/a/b/c/./../../g", "/a/g"},
		{"mid/content=5/../6", "mid/6"},
		{".", ""},
		{"..", ""},
		{"./a", "a"},
		{"../a", "a"},
	} {
		if got := removeDotSegments(tc.in); got != tc.want {
			t.Errorf("removeDotSegments(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

// TestFakeGCSServerInvalidGenerationReturns400 checks that the httptest fake
// answers 400 Bad Request on non-positive or invalid generation queries (like
// real GCS) and 404 Not Found on a positive mismatched generation.
func TestFakeGCSServerInvalidGenerationReturns400(t *testing.T) {
	srv := newFakeGCSServer(t)
	srv.put("bkt", "app/u/s/f/1", "text/plain", []byte("data"))
	httpClient := newHTTPClientForFake(t, srv)

	endpoints := []struct {
		name string
		url  func(gen string) string
	}{
		{"XML read", func(gen string) string {
			return srv.srv.URL + "/bkt/app/u/s/f/1?generation=" + gen
		}},
		{"JSON media read", func(gen string) string {
			return srv.srv.URL + "/storage/v1/b/bkt/o/" + url.PathEscape("app/u/s/f/1") + "?alt=media&generation=" + gen
		}},
		{"JSON attrs", func(gen string) string {
			return srv.srv.URL + "/storage/v1/b/bkt/o/" + url.PathEscape("app/u/s/f/1") + "?generation=" + gen
		}},
	}
	for _, ep := range endpoints {
		for _, tc := range []struct {
			gen        string
			wantStatus int
		}{
			{"0", http.StatusBadRequest},
			{"-1", http.StatusBadRequest},
			{"abc", http.StatusBadRequest},
			{"999", http.StatusNotFound},
			{"1", http.StatusOK},
		} {
			t.Run(fmt.Sprintf("%s/gen=%s", ep.name, tc.gen), func(t *testing.T) {
				resp, err := httpClient.Get(ep.url(tc.gen))
				if err != nil {
					t.Fatalf("GET failed: %v", err)
				}
				_, _ = io.Copy(io.Discard, resp.Body)
				_ = resp.Body.Close()
				if resp.StatusCode != tc.wantStatus {
					t.Errorf("status = %d, want %d", resp.StatusCode, tc.wantStatus)
				}
			})
		}
	}
}

// TestRealStorageClientRoundTrip drives the real cloud.google.com/go/storage
// client against the stdlib httptest Cloud Storage fake for New, NewService,
// and NewWithLegacyReadWrite: save/load/list/versions/getArtifactVersion/delete
// with ~0/~1 and "/" names, plain names unchanged, ifGenerationMatch=0 retry,
// attack blocked under NewService, and original collision kept apart.
func TestRealStorageClientRoundTrip(t *testing.T) {
	newStrict := func(t *testing.T, bucket string, opts ...option.ClientOption) (artifact.Service, error) {
		return New(t.Context(), bucket, opts...)
	}
	newStage2 := func(t *testing.T, bucket string, opts ...option.ClientOption) (artifact.Service, error) {
		return NewService(t.Context(), bucket, opts...)
	}
	newStage1 := func(t *testing.T, bucket string, opts ...option.ClientOption) (artifact.Service, error) {
		return NewWithLegacyReadWrite(t.Context(), bucket, opts...)
	}

	t.Run("plain names unchanged and full lifecycle", func(t *testing.T) {
		srv := newFakeGCSServer(t)
		svc := newRealClientService(t, srv, newStage2, "bkt")
		id := artifactID{"app", "alice", "sess1", "report.txt"}

		if got := id.save(t, svc, "v1-text"); got != 1 {
			t.Fatalf("Save #1 = %d, want 1", got)
		}
		if got := id.save(t, svc, "v2-text"); got != 2 {
			t.Fatalf("Save #2 = %d, want 2", got)
		}
		if diff := cmp.Diff([]string{"app/alice/sess1/report.txt/1", "app/alice/sess1/report.txt/2"}, srv.names("bkt")); diff != "" {
			t.Fatalf("plain object names mismatch (-want +got):\n%s", diff)
		}
		if got := id.load(t, svc, 0); got != "v2-text" {
			t.Errorf("Load(latest) = %q, want %q", got, "v2-text")
		}
		if got := id.load(t, svc, 1); got != "v1-text" {
			t.Errorf("Load(1) = %q, want %q", got, "v1-text")
		}
		if diff := cmp.Diff([]int64{1, 2}, id.versions(t, svc)); diff != "" {
			t.Errorf("Versions() mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"report.txt"}, id.list(t, svc)); diff != "" {
			t.Errorf("List() mismatch (-want +got):\n%s", diff)
		}
		verResp, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
			AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file,
		})
		if err != nil {
			t.Fatalf("GetArtifactVersion(latest) failed: %v", err)
		}
		if got, want := verResp.ArtifactVersion.CanonicalURI, "gs://bkt/app/alice/sess1/report.txt/2"; got != want || verResp.ArtifactVersion.Version != 2 {
			t.Errorf("GetArtifactVersion(latest) = (%q, %d), want (%q, 2)", got, verResp.ArtifactVersion.Version, want)
		}

		if err := svc.Delete(t.Context(), &artifact.DeleteRequest{
			AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file, Version: 1,
		}); err != nil {
			t.Fatalf("Delete(1) failed: %v", err)
		}
		if diff := cmp.Diff([]string{"app/alice/sess1/report.txt/2"}, srv.names("bkt")); diff != "" {
			t.Errorf("objects after Delete(1) mismatch (-want +got):\n%s", diff)
		}
		if err := svc.Delete(t.Context(), &artifact.DeleteRequest{
			AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file,
		}); err != nil {
			t.Fatalf("Delete(all) failed: %v", err)
		}
		if got := srv.names("bkt"); len(got) != 0 {
			t.Errorf("objects after Delete(all) = %q, want empty", got)
		}

		srv.mu.Lock()
		xmlReads := srv.xmlReads
		srv.mu.Unlock()
		if xmlReads == 0 {
			t.Errorf("expected XML GET reads to hit the httptest server, got xmlReads=%d", xmlReads)
		}
	})

	t.Run("encoded paths with tilde0 and tilde1 across New and NewService", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			ctor func(t *testing.T, bucket string, opts ...option.ClientOption) (artifact.Service, error)
		}{
			{"New", newStrict},
			{"NewService", newStage2},
		} {
			t.Run(tc.name, func(t *testing.T) {
				srv := newFakeGCSServer(t)
				svc := newRealClientService(t, srv, tc.ctor, "bkt")

				ids := []struct {
					id   artifactID
					obj  string
					body string
				}{
					{artifactID{"projects/p/locations/l", "sales/john", "s~1/a", "doc~0.pdf"}, "projects~1p~1locations~1l/sales~1john/s~01~1a/doc~00.pdf/1", "slash-and-tilde"},
					{artifactID{"app", "u~0~1", "s", "user:prefs~1.json"}, "app/u~00~01/user/user:prefs~01.json/1", "user-scoped-tilde"},
				}
				for _, item := range ids {
					if got := item.id.save(t, svc, item.body); got != 1 {
						t.Fatalf("Save(%+v) = %d, want 1", item.id, got)
					}
					if got := item.id.load(t, svc, 0); got != item.body {
						t.Errorf("Load(%+v, latest) = %q, want %q", item.id, got, item.body)
					}
					if got := item.id.load(t, svc, 1); got != item.body {
						t.Errorf("Load(%+v, 1) = %q, want %q", item.id, got, item.body)
					}
					if diff := cmp.Diff([]int64{1}, item.id.versions(t, svc)); diff != "" {
						t.Errorf("Versions(%+v) mismatch (-want +got):\n%s", item.id, diff)
					}
					if diff := cmp.Diff([]string{item.id.file}, item.id.list(t, svc)); diff != "" {
						t.Errorf("List(%+v) mismatch (-want +got):\n%s", item.id, diff)
					}
					verResp, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
						AppName: item.id.app, UserID: item.id.user, SessionID: item.id.session, FileName: item.id.file, Version: 1,
					})
					if err != nil {
						t.Fatalf("GetArtifactVersion(%+v) failed: %v", item.id, err)
					}
					if got, want := verResp.ArtifactVersion.CanonicalURI, "gs://bkt/"+item.obj; got != want {
						t.Errorf("CanonicalURI = %q, want %q", got, want)
					}
					if err := svc.Delete(t.Context(), &artifact.DeleteRequest{
						AppName: item.id.app, UserID: item.id.user, SessionID: item.id.session, FileName: item.id.file,
					}); err != nil {
						t.Fatalf("Delete(%+v) failed: %v", item.id, err)
					}
				}
				if got := srv.names("bkt"); len(got) != 0 {
					t.Errorf("objects left after Delete = %q, want empty", got)
				}
			})
		}
	})

	t.Run("ifGenerationMatch=0 triggers 412 retry and preserves existing version", func(t *testing.T) {
		srv := newFakeGCSServer(t)
		svc := newRealClientService(t, srv, newStage2, "bkt")
		id := artifactID{"app", "sales/john", "s", "f"}

		// Simulate a concurrent writer landing version 1 right before Save's upload.
		srv.mu.Lock()
		srv.onNextUpload = func(bucket, name string) {
			srv.put(bucket, name, "text/plain", []byte("raced-v1"))
		}
		srv.mu.Unlock()

		if got := id.save(t, svc, "retried-v2"); got != 2 {
			t.Fatalf("Save() after 412 race = version %d, want 2", got)
		}
		srv.mu.Lock()
		got412 := srv.precond412
		srv.mu.Unlock()
		if got412 != 1 {
			t.Errorf("412 precondition failures = %d, want 1", got412)
		}
		if got := id.load(t, svc, 1); got != "raced-v1" {
			t.Errorf("Load(1) = %q, want %q", got, "raced-v1")
		}
		if got := id.load(t, svc, 2); got != "retried-v2" {
			t.Errorf("Load(2) = %q, want %q", got, "retried-v2")
		}
	})

	t.Run("generation pin blocks normalizing-server double-slash decoy under NewService", func(t *testing.T) {
		ctx := t.Context()
		srv := newFakeGCSServer(t)
		srv.mu.Lock()
		srv.collapseEmptySegments = true
		srv.mu.Unlock()
		svc := newRealClientService(t, srv, newStage2, "norm-bucket")

		// Case 1: victim has an escaped object; decoy legacy object differs by "//".
		victimEscaped := artifactID{"app", "sales/john", "s", "secret.txt"}
		victimEscaped.save(t, svc, "victim-escaped-secret")
		const decoyEscaped = "app/sales~1john//s/secret.txt/1"
		srv.put("norm-bucket", decoyEscaped, "text/plain", []byte("decoy"))

		// Case 2: victim has a plain 5-segment object; decoy legacy object differs by "//".
		victimPlain := artifactID{"app", "sales", "john", "secret.txt"}
		victimPlain.save(t, svc, "victim-plain-secret")
		const decoyPlain = "app/sales//john/secret.txt/1"
		srv.put("norm-bucket", decoyPlain, "text/plain", []byte("decoy"))

		httpClient := newHTTPClientForFake(t, srv)
		for _, tc := range []struct {
			name         string
			victim       artifactID
			victimSecret string
			attacker     artifactID
			decoy        string
		}{
			{
				name:         "escaped victim via double-slash decoy",
				victim:       victimEscaped,
				victimSecret: "victim-escaped-secret",
				attacker:     artifactID{"app", "sales~1john/", "s", "secret.txt"},
				decoy:        decoyEscaped,
			},
			{
				name:         "plain victim via double-slash decoy",
				victim:       victimPlain,
				victimSecret: "victim-plain-secret",
				attacker:     artifactID{"app", "sales/", "john", "secret.txt"},
				decoy:        decoyPlain,
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				// Prove an unpinned XML GET collapses "//" and leaks the victim's secret.
				xmlResp, err := httpClient.Get(srv.srv.URL + "/norm-bucket/" + tc.decoy)
				if err != nil {
					t.Fatalf("direct XML GET failed: %v", err)
				}
				xmlBody, _ := io.ReadAll(xmlResp.Body)
				_ = xmlResp.Body.Close()
				if xmlResp.StatusCode != http.StatusOK || string(xmlBody) != tc.victimSecret {
					t.Fatalf("unpinned normalizing XML GET(%q) = (%d, %q), want (200, %q)", tc.decoy, xmlResp.StatusCode, xmlBody, tc.victimSecret)
				}

				// Load pins the XML read to the generation returned by attrs; the
				// normalized target has a different generation -> 404 -> fs.ErrNotExist.
				for _, ver := range []int64{0, 1} {
					if _, err := svc.Load(ctx, &artifact.LoadRequest{
						AppName: tc.attacker.app, UserID: tc.attacker.user, SessionID: tc.attacker.session, FileName: tc.attacker.file, Version: ver,
					}); !errors.Is(err, fs.ErrNotExist) {
						t.Errorf("attacker Load(%d) = %v, want %v", ver, err, fs.ErrNotExist)
					}
				}
				if got := tc.victim.load(t, svc, 0); got != tc.victimSecret {
					t.Errorf("victim Load(latest) = %q, want %q", got, tc.victimSecret)
				}
			})
		}
	})

	t.Run("attack blocked under NewService and original collision kept apart", func(t *testing.T) {
		srv := newFakeGCSServer(t)
		svc := newRealClientService(t, srv, newStage2, "bkt")

		// Original collision tuples + sales~1john attacker (session and user: scope).
		victimSession := artifactID{"app", "sales/john", "s", "secret.txt"}
		victimUser := artifactID{"app", "sales/john", "s", "user:secret.txt"}
		collidingSession := artifactID{"app", "sales", "john/s", "secret.txt"}
		collidingApp := artifactID{"app/sales", "john", "s", "secret.txt"}
		attackerSession := artifactID{"app", "sales~1john", "s", "secret.txt"}
		attackerUser := artifactID{"app", "sales~1john", "s/bypass", "user:secret.txt"}

		victimSession.save(t, svc, "victim-session-secret")
		victimUser.save(t, svc, "victim-user-secret")
		collidingSession.save(t, svc, "colliding-session-data")
		collidingApp.save(t, svc, "colliding-app-data")

		// Attacker cannot read, list, versions, getArtifactVersion, or delete victim's objects.
		for _, atk := range []artifactID{attackerSession, attackerUser} {
			if _, err := svc.Load(t.Context(), &artifact.LoadRequest{
				AppName: atk.app, UserID: atk.user, SessionID: atk.session, FileName: atk.file,
			}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("attacker Load(%+v, latest) = %v, want %v", atk, err, fs.ErrNotExist)
			}
			if _, err := svc.Load(t.Context(), &artifact.LoadRequest{
				AppName: atk.app, UserID: atk.user, SessionID: atk.session, FileName: atk.file, Version: 1,
			}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("attacker Load(%+v, 1) = %v, want %v", atk, err, fs.ErrNotExist)
			}
			if _, err := svc.Versions(t.Context(), &artifact.VersionsRequest{
				AppName: atk.app, UserID: atk.user, SessionID: atk.session, FileName: atk.file,
			}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("attacker Versions(%+v) = %v, want %v", atk, err, fs.ErrNotExist)
			}
			if _, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
				AppName: atk.app, UserID: atk.user, SessionID: atk.session, FileName: atk.file, Version: 1,
			}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("attacker GetArtifactVersion(%+v, 1) = %v, want %v", atk, err, fs.ErrNotExist)
			}
			if got := atk.list(t, svc); len(got) != 0 {
				t.Errorf("attacker List(%+v) = %q, want empty", atk, got)
			}
			if err := svc.Delete(t.Context(), &artifact.DeleteRequest{
				AppName: atk.app, UserID: atk.user, SessionID: atk.session, FileName: atk.file, Version: 1,
			}); !errors.Is(err, storage.ErrObjectNotExist) {
				t.Errorf("attacker Delete(%+v, 1) = %v, want %v", atk, err, storage.ErrObjectNotExist)
			}
		}

		// Attacker saves into its own isolated ~01 paths; every owner keeps its own data.
		if got := attackerSession.save(t, svc, "attacker-session"); got != 1 {
			t.Errorf("attackerSession Save = %d, want 1", got)
		}
		if got := attackerUser.save(t, svc, "attacker-user"); got != 1 {
			t.Errorf("attackerUser Save = %d, want 1", got)
		}

		for _, check := range []struct {
			id   artifactID
			want string
		}{
			{victimSession, "victim-session-secret"},
			{victimUser, "victim-user-secret"},
			{collidingSession, "colliding-session-data"},
			{collidingApp, "colliding-app-data"},
			{attackerSession, "attacker-session"},
			{attackerUser, "attacker-user"},
		} {
			if got := check.id.load(t, svc, 0); got != check.want {
				t.Errorf("Load(%+v) = %q, want %q", check.id, got, check.want)
			}
		}

		wantObjects := []string{
			"app/sales/john~1s/secret.txt/1",
			"app/sales~01john/s/secret.txt/1",
			"app/sales~01john/user/user:secret.txt/1",
			"app/sales~1john/s/secret.txt/1",
			"app/sales~1john/user/user:secret.txt/1",
			"app~1sales/john/s/secret.txt/1",
		}
		if diff := cmp.Diff(wantObjects, srv.names("bkt")); diff != "" {
			t.Errorf("stored object names mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("dot-segment decoy attack blocked under NewService and ../x accepted escaped", func(t *testing.T) {
		ctx := t.Context()
		srv := newFakeGCSServer(t)
		svc := newRealClientService(t, srv, newStage2, "dot-bucket")

		// Victim sales/john saves an escaped object under NewService.
		if _, err := svc.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: "sales/john", SessionID: "s1", FileName: "secret.txt",
			Part: genai.NewPartFromText("victim secret"),
		}); err != nil {
			t.Fatalf("victim Save() failed: %v", err)
		}
		// Plant a legacy decoy object whose raw path collapses via XML GET to
		// victim's escaped object "app/sales~1john/s1/secret.txt/1".
		const decoy = "app/mallory/../sales~1john/s1/secret.txt/1"
		srv.put("dot-bucket", decoy, "text/plain", []byte("decoy"))

		// Verify the fake's XML endpoint collapses ".." to victim's secret
		// (proving the attack would succeed without the dot-segment guard) and
		// that its JSON endpoint 404s unescaped "/".
		httpClient := newHTTPClientForFake(t, srv)
		xmlResp, err := httpClient.Get(srv.srv.URL + "/dot-bucket/" + decoy)
		if err != nil {
			t.Fatalf("direct XML GET failed: %v", err)
		}
		xmlBody, _ := io.ReadAll(xmlResp.Body)
		_ = xmlResp.Body.Close()
		if xmlResp.StatusCode != http.StatusOK || string(xmlBody) != "victim secret" {
			t.Fatalf("fake XML GET(%q) = (%d, %q), want (200, %q)", decoy, xmlResp.StatusCode, xmlBody, "victim secret")
		}
		jsonResp, err := httpClient.Get(srv.srv.URL + "/storage/v1/b/dot-bucket/o/app/sales~1john/s1/secret.txt/1")
		if err != nil {
			t.Fatalf("direct JSON GET failed: %v", err)
		}
		_ = jsonResp.Body.Close()
		if jsonResp.StatusCode != http.StatusNotFound {
			t.Fatalf("fake JSON GET with unescaped '/' = %d, want 404", jsonResp.StatusCode)
		}

		// Attacker mallory with SessionID "../sales~1john/s1" must not read,
		// inspect, list, version-list or delete through the legacy decoy.
		if _, err := svc.Load(ctx, &artifact.LoadRequest{AppName: "app", UserID: "mallory", SessionID: "../sales~1john/s1", FileName: "secret.txt"}); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("attacker Load(latest) = %v, want %v", err, fs.ErrNotExist)
		}
		if _, err := svc.Load(ctx, &artifact.LoadRequest{AppName: "app", UserID: "mallory", SessionID: "../sales~1john/s1", FileName: "secret.txt", Version: 1}); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("attacker Load(1) = %v, want %v", err, fs.ErrNotExist)
		}
		if _, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{AppName: "app", UserID: "mallory", SessionID: "../sales~1john/s1", FileName: "secret.txt"}); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("attacker GetArtifactVersion(latest) = %v, want %v", err, fs.ErrNotExist)
		}
		if _, err := svc.Versions(ctx, &artifact.VersionsRequest{AppName: "app", UserID: "mallory", SessionID: "../sales~1john/s1", FileName: "secret.txt"}); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("attacker Versions() = %v, want %v", err, fs.ErrNotExist)
		}
		list, err := svc.List(ctx, &artifact.ListRequest{AppName: "app", UserID: "mallory", SessionID: "../sales~1john/s1"})
		if err != nil {
			t.Fatalf("attacker List() failed: %v", err)
		}
		if len(list.FileNames) != 0 {
			t.Errorf("attacker List() = %v, want empty", list.FileNames)
		}
		if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: "app", UserID: "mallory", SessionID: "../sales~1john/s1", FileName: "secret.txt", Version: 1}); !errors.Is(err, storage.ErrObjectNotExist) {
			t.Errorf("attacker Delete(1) = %v, want %v", err, storage.ErrObjectNotExist)
		}

		// New and NewService still accept "../x" as an ID, stored escaped as "..~1x".
		for _, tc := range []struct {
			name string
			ctor func(t *testing.T, bucket string, opts ...option.ClientOption) (artifact.Service, error)
		}{
			{"New", newStrict},
			{"NewService", newStage2},
		} {
			s2Srv := newFakeGCSServer(t)
			s2 := newRealClientService(t, s2Srv, tc.ctor, "esc-dot-bucket")
			id := artifactID{"app", "../x", "s1", "f"}
			if got := id.save(t, s2, "escaped ok"); got != 1 {
				t.Fatalf("%s Save(../x) = version %d, want 1", tc.name, got)
			}
			if diff := cmp.Diff([]string{"app/..~1x/s1/f/1"}, s2Srv.names("esc-dot-bucket")); diff != "" {
				t.Fatalf("%s object names mismatch (-want +got):\n%s", tc.name, diff)
			}
			if got := id.load(t, s2, 0); got != "escaped ok" {
				t.Errorf("%s Load(../x) = %q, want %q", tc.name, got, "escaped ok")
			}
		}
	})

	t.Run("Stage 1 NewWithLegacyReadWrite writes legacy and reads both through real client", func(t *testing.T) {
		srv := newFakeGCSServer(t)
		svc := newRealClientService(t, srv, newStage1, "bkt")
		id := artifactID{"app", "sales~1john", "s", "f"}

		if got := id.save(t, svc, "stage1-v1"); got != 1 {
			t.Fatalf("Save #1 = %d, want 1", got)
		}
		if got := id.save(t, svc, "stage1-v2"); got != 2 {
			t.Fatalf("Save #2 = %d, want 2", got)
		}
		if diff := cmp.Diff([]string{"app/sales~1john/s/f/1", "app/sales~1john/s/f/2"}, srv.names("bkt")); diff != "" {
			t.Errorf("Stage 1 object names mismatch (-want +got):\n%s", diff)
		}
		if got := id.load(t, svc, 0); got != "stage1-v2" {
			t.Errorf("Load(latest) = %q, want %q", got, "stage1-v2")
		}
		if diff := cmp.Diff([]int64{1, 2}, id.versions(t, svc)); diff != "" {
			t.Errorf("Versions() mismatch (-want +got):\n%s", diff)
		}
		if diff := cmp.Diff([]string{"f"}, id.list(t, svc)); diff != "" {
			t.Errorf("List() mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("NewWithLegacyReadWrite rejects dot-segment Save and blocks decoy Load and List", func(t *testing.T) {
		ctx := t.Context()
		srv := newFakeGCSServer(t)
		svc := newRealClientService(t, srv, newStage1, "stage1-dot-bucket")

		srv.put("stage1-dot-bucket", "app/sales~1john/s1/secret.txt/1", "text/plain", []byte("victim secret"))
		srv.put("stage1-dot-bucket", "app/mallory/../sales~1john/s1/secret.txt/1", "text/plain", []byte("decoy"))

		if _, err := svc.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: "mallory", SessionID: "../sales~1john/s1", FileName: "secret.txt",
			Part: genai.NewPartFromText("planted"),
		}); err == nil || !strings.Contains(err.Error(), "SessionID") || strings.Contains(err.Error(), "sales~1john") {
			t.Errorf("Save(dot segment) = %v, want error naming SessionID without echoing value", err)
		}
		if _, err := svc.Load(ctx, &artifact.LoadRequest{AppName: "app", UserID: "mallory", SessionID: "../sales~1john/s1", FileName: "secret.txt"}); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("Load(decoy) = %v, want %v", err, fs.ErrNotExist)
		}
		list, err := svc.List(ctx, &artifact.ListRequest{AppName: "app", UserID: "mallory", SessionID: "../sales~1john/s1"})
		if err != nil {
			t.Fatalf("List(decoy) failed: %v", err)
		}
		if len(list.FileNames) != 0 {
			t.Errorf("List(decoy) = %v, want empty", list.FileNames)
		}
	})

	t.Run("Stage 1 Save and Load of sales//john round-trips", func(t *testing.T) {
		srv := newFakeGCSServer(t)
		svc := newRealClientService(t, srv, newStage1, "double-slash-bucket")
		id := artifactID{"app", "sales//john", "s", "f"}

		if got := id.save(t, svc, "v1-data"); got != 1 {
			t.Fatalf("Save #1 = %d, want 1", got)
		}
		if diff := cmp.Diff([]string{"app/sales//john/s/f/1"}, srv.names("double-slash-bucket")); diff != "" {
			t.Fatalf("stored object names mismatch (-want +got):\n%s", diff)
		}
		if got := id.load(t, svc, 0); got != "v1-data" {
			t.Errorf("Load(latest) = %q, want %q", got, "v1-data")
		}
		if got := id.load(t, svc, 1); got != "v1-data" {
			t.Errorf("Load(1) = %q, want %q", got, "v1-data")
		}
		if got := id.save(t, svc, "v2-data"); got != 2 {
			t.Fatalf("Save #2 = %d, want 2", got)
		}
		if got := id.load(t, svc, 0); got != "v2-data" {
			t.Errorf("Load(latest after v2) = %q, want %q", got, "v2-data")
		}

		srv.mu.Lock()
		xmlReads := srv.xmlReads
		srv.mu.Unlock()
		if xmlReads == 0 {
			t.Errorf("expected XML GET reads to hit the httptest server, got xmlReads=%d", xmlReads)
		}
	})

	t.Run("generation pin blocks normalizing-server double-slash decoy under NewWithLegacyReadWrite", func(t *testing.T) {
		ctx := t.Context()
		srv := newFakeGCSServer(t)
		srv.mu.Lock()
		srv.collapseEmptySegments = true
		srv.mu.Unlock()
		svc := newRealClientService(t, srv, newStage1, "stage1-norm-bucket")

		victimPlain := artifactID{"app", "sales", "john", "secret.txt"}
		victimPlain.save(t, svc, "victim-plain-secret")
		attackerPlain := artifactID{"app", "sales/", "john", "secret.txt"}
		attackerPlain.save(t, svc, "decoy-plain")

		victimSlash := artifactID{"app", "sales/john", "s", "secret.txt"}
		victimSlash.save(t, svc, "victim-slash-secret")
		attackerSlash := artifactID{"app", "sales//john", "s", "secret.txt"}
		attackerSlash.save(t, svc, "decoy-slash")

		httpClient := newHTTPClientForFake(t, srv)
		for _, tc := range []struct {
			name         string
			victim       artifactID
			victimSecret string
			attacker     artifactID
			decoy        string
		}{
			{
				name:         "plain victim via trailing-slash decoy",
				victim:       victimPlain,
				victimSecret: "victim-plain-secret",
				attacker:     attackerPlain,
				decoy:        "app/sales//john/secret.txt/1",
			},
			{
				name:         "slash victim via double-slash decoy",
				victim:       victimSlash,
				victimSecret: "victim-slash-secret",
				attacker:     attackerSlash,
				decoy:        "app/sales//john/s/secret.txt/1",
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				xmlResp, err := httpClient.Get(srv.srv.URL + "/stage1-norm-bucket/" + tc.decoy)
				if err != nil {
					t.Fatalf("direct XML GET failed: %v", err)
				}
				xmlBody, _ := io.ReadAll(xmlResp.Body)
				_ = xmlResp.Body.Close()
				if xmlResp.StatusCode != http.StatusOK || string(xmlBody) != tc.victimSecret {
					t.Fatalf("unpinned normalizing XML GET(%q) = (%d, %q), want (200, %q)", tc.decoy, xmlResp.StatusCode, xmlBody, tc.victimSecret)
				}

				for _, ver := range []int64{0, 1} {
					if _, err := svc.Load(ctx, &artifact.LoadRequest{
						AppName: tc.attacker.app, UserID: tc.attacker.user, SessionID: tc.attacker.session, FileName: tc.attacker.file, Version: ver,
					}); !errors.Is(err, fs.ErrNotExist) {
						t.Errorf("attacker Load(%d) = %v, want %v", ver, err, fs.ErrNotExist)
					}
				}
				if got := tc.victim.load(t, svc, 0); got != tc.victimSecret {
					t.Errorf("victim Load(latest) = %q, want %q", got, tc.victimSecret)
				}
			})
		}
	})
}
