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
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"maps"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"cloud.google.com/go/storage"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/api/iterator"
	"google.golang.org/api/option"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/artifact"
)

// fakeGCSServer is an in-memory HTTP fake speaking the subset of the Cloud
// Storage JSON and XML APIs used by cloud.google.com/go/storage.
type fakeGCSServer struct {
	mu      sync.Mutex
	objects map[string]map[string]*fakeGCSObject // bucket -> name -> object
	nextGen int64

	xmlReads         int
	xmlGenMismatches int
	jsonMetadataGets int
	uploads          int
	precondition412s int
	lists            int
	deletes          int

	// collapseEmptySegments, when true, makes the XML read endpoint collapse
	// repeated "/" segments in addition to RFC 3986 dot-segment removal,
	// simulating a normalizing server/proxy that collapses "//" too.
	collapseEmptySegments bool

	// afterList, when set, runs after handleList snapshots objects and releases mu.
	afterList func(listCount int)

	srv *httptest.Server
}

type fakeGCSObject struct {
	bucket      string
	name        string
	data        []byte
	contentType string
	metadata    map[string]string
	generation  int64
	created     time.Time
}

type gcsObjectResource struct {
	Kind           string            `json:"kind,omitempty"`
	Bucket         string            `json:"bucket,omitempty"`
	Name           string            `json:"name,omitempty"`
	Generation     string            `json:"generation,omitempty"`
	Metageneration string            `json:"metageneration,omitempty"`
	ContentType    string            `json:"contentType,omitempty"`
	Size           string            `json:"size,omitempty"`
	TimeCreated    string            `json:"timeCreated,omitempty"`
	Updated        string            `json:"updated,omitempty"`
	Metadata       map[string]string `json:"metadata,omitempty"`
}

func newFakeGCSServer(t *testing.T) *fakeGCSServer {
	t.Helper()
	f := &fakeGCSServer{
		objects: make(map[string]map[string]*fakeGCSObject),
	}
	f.srv = httptest.NewServer(http.HandlerFunc(f.serveHTTP))
	t.Cleanup(f.srv.Close)
	return f
}

func (f *fakeGCSServer) seed(bucket, name, contentType string, data []byte, metadata map[string]string) int64 {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.objects[bucket] == nil {
		f.objects[bucket] = make(map[string]*fakeGCSObject)
	}
	f.nextGen++
	f.objects[bucket][name] = &fakeGCSObject{
		bucket:      bucket,
		name:        name,
		data:        bytes.Clone(data),
		contentType: contentType,
		metadata:    maps.Clone(metadata),
		generation:  f.nextGen,
		created:     time.Now().UTC(),
	}
	return f.nextGen
}

func (f *fakeGCSServer) hasObject(bucket, name string) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	_, ok := f.objects[bucket][name]
	return ok
}

func (f *fakeGCSServer) objectNames(bucket string) []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	names := make([]string, 0, len(f.objects[bucket]))
	for name := range f.objects[bucket] {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}

func (f *fakeGCSServer) resource(obj *fakeGCSObject) gcsObjectResource {
	ts := obj.created.UTC().Format(time.RFC3339Nano)
	return gcsObjectResource{
		Kind:           "storage#object",
		Bucket:         obj.bucket,
		Name:           obj.name,
		Generation:     strconv.FormatInt(obj.generation, 10),
		Metageneration: "1",
		ContentType:    obj.contentType,
		Size:           strconv.Itoa(len(obj.data)),
		TimeCreated:    ts,
		Updated:        ts,
		Metadata:       maps.Clone(obj.metadata),
	}
}

func writeJSONError(w http.ResponseWriter, code int, msg string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{
			"code":    code,
			"message": msg,
		},
	})
}

func (f *fakeGCSServer) serveHTTP(w http.ResponseWriter, r *http.Request) {
	escapedPath := r.URL.EscapedPath()

	// Multipart upload: POST /upload/storage/v1/b/<bucket>/o (or /storage/v1/b/<bucket>/o).
	if r.Method == http.MethodPost {
		if bucket, ok := parseBucketObjectsPath(escapedPath, "/upload/storage/v1/b/"); ok {
			f.handleUpload(w, r, bucket)
			return
		}
		if bucket, ok := parseBucketObjectsPath(escapedPath, "/storage/v1/b/"); ok {
			f.handleUpload(w, r, bucket)
			return
		}
	}

	// JSON object list, metadata get, media get, and delete under /storage/v1/b/<bucket>/o...
	if rest, ok := strings.CutPrefix(escapedPath, "/storage/v1/b/"); ok {
		bucket, afterBucket, found := strings.Cut(rest, "/")
		if !found {
			writeJSONError(w, http.StatusNotFound, "unknown path")
			return
		}
		bucket, err := url.PathUnescape(bucket)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, "bad bucket path")
			return
		}
		if afterBucket == "o" && r.Method == http.MethodGet {
			f.handleList(w, r, bucket)
			return
		}
		if escapedObj, ok := strings.CutPrefix(afterBucket, "o/"); ok {
			// Real GCS JSON endpoints require the object segment to be fully
			// %2F-escaped and return 404 for an unescaped "/".
			if escapedObj == "" || strings.Contains(escapedObj, "/") {
				writeJSONError(w, http.StatusNotFound, "object name must not contain unescaped /")
				return
			}
			objName, err := url.PathUnescape(escapedObj)
			if err != nil {
				writeJSONError(w, http.StatusBadRequest, "bad object path")
				return
			}
			switch r.Method {
			case http.MethodGet:
				f.handleJSONGet(w, r, bucket, objName)
				return
			case http.MethodDelete:
				f.handleDelete(w, bucket, objName)
				return
			}
		}
	}

	// XML object read: GET /<bucket>/<object>
	if r.Method == http.MethodGet && strings.HasPrefix(escapedPath, "/") && !strings.HasPrefix(escapedPath, "/storage/") && !strings.HasPrefix(escapedPath, "/upload/") {
		trimmed := strings.TrimPrefix(escapedPath, "/")
		rawBucket, rawObj, ok := strings.Cut(trimmed, "/")
		if ok && rawBucket != "" && rawObj != "" {
			bucket, err1 := url.PathUnescape(rawBucket)
			objName, err2 := url.PathUnescape(rawObj)
			if err1 == nil && err2 == nil {
				f.handleXMLRead(w, r, bucket, objName)
				return
			}
		}
	}

	writeJSONError(w, http.StatusNotFound, "unhandled endpoint")
}

func parseBucketObjectsPath(escapedPath, prefix string) (string, bool) {
	rest, ok := strings.CutPrefix(escapedPath, prefix)
	if !ok {
		return "", false
	}
	rawBucket, tail, ok := strings.Cut(rest, "/")
	if !ok || tail != "o" {
		return "", false
	}
	bucket, err := url.PathUnescape(rawBucket)
	if err != nil || bucket == "" {
		return "", false
	}
	return bucket, true
}

// selectedItemFields parses the items(...) field selector from a Cloud Storage
// JSON API fields query parameter. It returns nil when every item field should
// be returned.
func selectedItemFields(fields string) map[string]bool {
	_, rest, ok := strings.Cut(fields, "items(")
	if !ok {
		return nil
	}
	inside, _, ok := strings.Cut(rest, ")")
	if !ok {
		return nil
	}
	selected := make(map[string]bool)
	for part := range strings.SplitSeq(inside, ",") {
		if field := strings.TrimSpace(part); field != "" {
			selected[field] = true
		}
	}
	return selected
}

func (f *fakeGCSServer) resourceWithFields(obj *fakeGCSObject, selected map[string]bool) gcsObjectResource {
	full := f.resource(obj)
	if selected == nil {
		return full
	}
	var res gcsObjectResource
	if selected["kind"] {
		res.Kind = full.Kind
	}
	if selected["bucket"] {
		res.Bucket = full.Bucket
	}
	if selected["name"] {
		res.Name = full.Name
	}
	if selected["generation"] {
		res.Generation = full.Generation
	}
	if selected["metageneration"] {
		res.Metageneration = full.Metageneration
	}
	if selected["contentType"] {
		res.ContentType = full.ContentType
	}
	if selected["size"] {
		res.Size = full.Size
	}
	if selected["timeCreated"] {
		res.TimeCreated = full.TimeCreated
	}
	if selected["updated"] {
		res.Updated = full.Updated
	}
	if selected["metadata"] {
		res.Metadata = full.Metadata
	}
	return res
}

func (f *fakeGCSServer) handleList(w http.ResponseWriter, r *http.Request, bucket string) {
	q := r.URL.Query()
	prefix := q.Get("prefix")
	delimiter := q.Get("delimiter")
	selected := selectedItemFields(q.Get("fields"))

	f.mu.Lock()
	f.lists++
	listCount := f.lists
	afterList := f.afterList
	bkt := f.objects[bucket]
	names := make([]string, 0, len(bkt))
	for name := range bkt {
		if prefix != "" && !strings.HasPrefix(name, prefix) {
			continue
		}
		names = append(names, name)
	}
	slices.Sort(names)

	var items []gcsObjectResource
	seenPrefixes := map[string]bool{}
	var prefixes []string
	for _, name := range names {
		if delimiter != "" {
			if i := strings.Index(name[len(prefix):], delimiter); i >= 0 {
				p := name[:len(prefix)+i+len(delimiter)]
				if !seenPrefixes[p] {
					seenPrefixes[p] = true
					prefixes = append(prefixes, p)
				}
				continue
			}
		}
		items = append(items, f.resourceWithFields(bkt[name], selected))
	}
	f.mu.Unlock()
	if afterList != nil {
		afterList(listCount)
	}

	slices.Sort(prefixes)
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{
		"kind":     "storage#objects",
		"items":    items,
		"prefixes": prefixes,
	})
}

func (f *fakeGCSServer) handleUpload(w http.ResponseWriter, r *http.Request, bucket string) {
	mediaType, params, err := mime.ParseMediaType(r.Header.Get("Content-Type"))
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, "invalid content-type")
		return
	}

	var (
		objName     string
		contentType string
		metadata    map[string]string
		data        []byte
	)

	if strings.HasPrefix(mediaType, "multipart/") {
		mr := multipart.NewReader(r.Body, params["boundary"])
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
		objName = meta.Name
		contentType = meta.ContentType
		metadata = meta.Metadata

		dataPart, err := mr.NextPart()
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, "missing media part")
			return
		}
		data, err = io.ReadAll(dataPart)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, "failed reading media part")
			return
		}
		if contentType == "" {
			contentType = dataPart.Header.Get("Content-Type")
		}
	} else {
		objName = r.URL.Query().Get("name")
		contentType = r.Header.Get("Content-Type")
		data, err = io.ReadAll(r.Body)
		if err != nil {
			writeJSONError(w, http.StatusBadRequest, "failed reading body")
			return
		}
	}

	if objName == "" {
		writeJSONError(w, http.StatusBadRequest, "missing object name")
		return
	}

	ifGenMatch := r.URL.Query().Get("ifGenerationMatch")

	f.mu.Lock()
	if f.objects[bucket] == nil {
		f.objects[bucket] = make(map[string]*fakeGCSObject)
	}
	if ifGenMatch == "0" {
		if _, exists := f.objects[bucket][objName]; exists {
			f.precondition412s++
			f.mu.Unlock()
			writeJSONError(w, http.StatusPreconditionFailed, "conditionNotMet")
			return
		}
	}
	f.uploads++
	f.nextGen++
	obj := &fakeGCSObject{
		bucket:      bucket,
		name:        objName,
		data:        bytes.Clone(data),
		contentType: contentType,
		metadata:    maps.Clone(metadata),
		generation:  f.nextGen,
		created:     time.Now().UTC(),
	}
	f.objects[bucket][objName] = obj
	res := f.resource(obj)
	f.mu.Unlock()

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(res)
}

func (f *fakeGCSServer) handleJSONGet(w http.ResponseWriter, r *http.Request, bucket, objName string) {
	var wantGen int64
	hasGen := false
	if genParam := r.URL.Query().Get("generation"); genParam != "" {
		g, err := strconv.ParseInt(genParam, 10, 64)
		if err != nil || g <= 0 {
			writeJSONError(w, http.StatusBadRequest, "invalid generation")
			return
		}
		wantGen, hasGen = g, true
	}

	f.mu.Lock()
	obj, ok := f.objects[bucket][objName]
	if !ok || (hasGen && obj.generation != wantGen) {
		f.mu.Unlock()
		writeJSONError(w, http.StatusNotFound, "No such object")
		return
	}
	if r.URL.Query().Get("alt") == "media" {
		data := bytes.Clone(obj.data)
		ct := obj.contentType
		gen := strconv.FormatInt(obj.generation, 10)
		f.mu.Unlock()
		if ct != "" {
			w.Header().Set("Content-Type", ct)
		}
		w.Header().Set("X-Goog-Generation", gen)
		w.Header().Set("X-Goog-Metageneration", "1")
		w.Header().Set("Content-Length", strconv.Itoa(len(data)))
		_, _ = w.Write(data)
		return
	}
	f.jsonMetadataGets++
	res := f.resource(obj)
	f.mu.Unlock()

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(res)
}

// removeDotSegments resolves "." and ".." path segments per RFC 3986 §5.2.4,
// keeping empty segments ("//") intact.
func removeDotSegments(p string) string {
	var out []string
	in := p
	for in != "" {
		switch {
		case strings.HasPrefix(in, "../"):
			in = in[3:]
		case strings.HasPrefix(in, "./"):
			in = in[2:]
		case strings.HasPrefix(in, "/./"):
			in = "/" + in[3:]
		case in == "/.":
			in = "/"
		case strings.HasPrefix(in, "/../"):
			in = "/" + in[4:]
			if len(out) > 0 {
				out = out[:len(out)-1]
			}
		case in == "/..":
			in = "/"
			if len(out) > 0 {
				out = out[:len(out)-1]
			}
		case in == "." || in == "..":
			in = ""
		default:
			start := 0
			if in[0] == '/' {
				start = 1
			}
			end := strings.IndexByte(in[start:], '/')
			if end < 0 {
				out = append(out, in)
				in = ""
			} else {
				out = append(out, in[:start+end])
				in = in[start+end:]
			}
		}
	}
	return strings.Join(out, "")
}

func (f *fakeGCSServer) handleXMLRead(w http.ResponseWriter, r *http.Request, bucket, objName string) {
	var wantGen int64
	hasGen := false
	if genParam := r.URL.Query().Get("generation"); genParam != "" {
		g, err := strconv.ParseInt(genParam, 10, 64)
		if err != nil || g <= 0 {
			w.Header().Set("Content-Type", "application/xml")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = io.WriteString(w, `<Error><Code>InvalidArgument</Code></Error>`)
			return
		}
		wantGen, hasGen = g, true
	}

	f.mu.Lock()
	collapseEmpty := f.collapseEmptySegments
	// Real Cloud Storage's XML API resolves "." and ".." path segments per
	// RFC 3986 remove_dot_segments, keeping empty segments ("//") distinct.
	// When collapseEmptySegments is set, tests also simulate a server that
	// collapses "//" segments.
	raw := "/" + objName
	if collapseEmpty {
		for strings.Contains(raw, "//") {
			raw = strings.ReplaceAll(raw, "//", "/")
		}
	}
	objName = strings.TrimPrefix(removeDotSegments(raw), "/")

	obj, ok := f.objects[bucket][objName]
	if !ok {
		f.mu.Unlock()
		w.Header().Set("Content-Type", "application/xml")
		w.WriteHeader(http.StatusNotFound)
		_, _ = io.WriteString(w, `<Error><Code>NoSuchKey</Code></Error>`)
		return
	}
	if hasGen && obj.generation != wantGen {
		f.xmlGenMismatches++
		f.mu.Unlock()
		w.Header().Set("Content-Type", "application/xml")
		w.WriteHeader(http.StatusNotFound)
		_, _ = io.WriteString(w, `<Error><Code>NoSuchKey</Code></Error>`)
		return
	}
	f.xmlReads++
	data := bytes.Clone(obj.data)
	ct := obj.contentType
	gen := strconv.FormatInt(obj.generation, 10)
	f.mu.Unlock()

	if ct != "" {
		w.Header().Set("Content-Type", ct)
	}
	w.Header().Set("X-Goog-Generation", gen)
	w.Header().Set("X-Goog-Metageneration", "1")
	w.Header().Set("Content-Length", strconv.Itoa(len(data)))
	_, _ = w.Write(data)
}

func (f *fakeGCSServer) handleDelete(w http.ResponseWriter, bucket, objName string) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if _, ok := f.objects[bucket][objName]; !ok {
		writeJSONError(w, http.StatusNotFound, "No such object")
		return
	}
	delete(f.objects[bucket], objName)
	f.deletes++
	w.WriteHeader(http.StatusNoContent)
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

func newHTTPClientForFake(t testing.TB, srv *httptest.Server) *http.Client {
	t.Helper()
	u, err := url.Parse(srv.URL)
	if err != nil {
		t.Fatalf("parsing fake server URL failed: %v", err)
	}
	base := srv.Client().Transport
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

func newRealClientService(t *testing.T, f *fakeGCSServer, ctor func(context.Context, string, ...option.ClientOption) (artifact.Service, error), bucket string) artifact.Service {
	t.Helper()
	t.Setenv("STORAGE_EMULATOR_HOST", "")
	svc, err := ctor(
		t.Context(),
		bucket,
		option.WithEndpoint(f.srv.URL+"/storage/v1/"),
		option.WithoutAuthentication(),
		option.WithHTTPClient(newHTTPClientForFake(t, f.srv)),
	)
	if err != nil {
		t.Fatalf("constructor failed: %v", err)
	}
	t.Cleanup(func() {
		if err := svc.(*gcsService).storageClient.(*gcsClientWrapper).client.Close(); err != nil {
			t.Errorf("storage client Close() failed: %v", err)
		}
	})
	return svc
}

type uploadRecorder struct {
	base http.RoundTripper

	mu         sync.Mutex
	requests   int
	uploadType string
	hasGetBody bool
}

func (rec *uploadRecorder) RoundTrip(req *http.Request) (*http.Response, error) {
	rec.mu.Lock()
	rec.requests++
	if rec.requests == 1 {
		rec.uploadType = req.URL.Query().Get("uploadType")
		rec.hasGetBody = req.GetBody != nil
	}
	rec.mu.Unlock()
	return rec.base.RoundTrip(req)
}

// newUploadObject drains uploads because fakeGCSServer stores bodies (skewing
// allocation measurements), returns 412 on rewrites and lacks resumable uploads.
func newUploadObject(t testing.TB, rec *uploadRecorder) gcsObject {
	t.Helper()
	t.Setenv("STORAGE_EMULATOR_HOST", "")
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if _, err := io.Copy(io.Discard, r.Body); err != nil {
			t.Errorf("draining upload failed: %v", err)
			return
		}
		switch {
		case r.URL.Query().Get("uploadType") == "resumable":
			w.Header().Set("Location", "http://"+r.Host+"/upload-session")
		case strings.HasSuffix(r.Header.Get("Content-Range"), "/*"):
			w.Header().Set("X-Http-Status-Code-Override", "308")
		default:
			w.Header().Set("Content-Type", "application/json")
			if _, err := io.WriteString(w, `{"bucket":"bucket","name":"obj","generation":"1"}`); err != nil {
				t.Errorf("writing upload response failed: %v", err)
			}
		}
	}))
	t.Cleanup(srv.Close)
	httpClient := newHTTPClientForFake(t, srv)
	if rec != nil {
		rec.base = httpClient.Transport
		httpClient.Transport = rec
	}
	client, err := storage.NewClient(t.Context(), option.WithEndpoint(srv.URL+"/storage/v1/"),
		option.WithoutAuthentication(), option.WithHTTPClient(httpClient))
	if err != nil {
		t.Fatalf("storage.NewClient() failed: %v", err)
	}
	t.Cleanup(func() {
		if err := client.Close(); err != nil {
			t.Errorf("client.Close() failed: %v", err)
		}
	})
	return (&gcsClientWrapper{client: client}).bucket("bucket").object("obj")
}

func TestWriteArtifactChunkSizeHTTP(t *testing.T) {
	for _, tc := range []struct {
		name     string
		data     []byte
		wantType string
	}{
		{"0 B", []byte{}, "multipart"},
		{"256 KiB", make([]byte, 256*1024), "multipart"},
		{"16 MiB", make([]byte, 16*1024*1024), "resumable"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rec := &uploadRecorder{}
			obj := newUploadObject(t, rec)
			part := genai.NewPartFromBytes(tc.data, "application/octet-stream")
			if err := writeArtifact(t.Context(), obj.ifNotExist(), part, nil); err != nil {
				t.Errorf("writeArtifact() failed: %v", err)
			}
			rec.mu.Lock()
			defer rec.mu.Unlock()
			if rec.uploadType != tc.wantType {
				t.Errorf("initial uploadType = %q, want %q", rec.uploadType, tc.wantType)
			}
			if tc.wantType == "multipart" {
				if rec.requests != 1 {
					t.Errorf("requests = %d, want 1", rec.requests)
				}
				if !rec.hasGetBody {
					t.Errorf("GetBody is nil, want replayable multipart body")
				}
			}
		})
	}

	// Keep this test serial: testing.Benchmark measures process-wide allocations.
	t.Run("1 KiB allocation ceiling", func(t *testing.T) {
		obj := newUploadObject(t, nil)
		part := genai.NewPartFromBytes(make([]byte, 1024), "application/octet-stream")
		ctx := t.Context()
		var runErr error
		r := testing.Benchmark(func(b *testing.B) {
			for b.Loop() {
				if err := writeArtifact(ctx, obj.ifNotExist(), part, nil); err != nil {
					runErr = err
					b.FailNow()
				}
			}
		})
		if runErr != nil {
			t.Fatalf("writeArtifact() failed: %v", runErr)
		}
		if r.N <= 0 {
			t.Fatal("benchmark recorded no uploads")
		}
		// Allow room for HTTP overhead above the 256 KiB buffer, but not the 16 MiB default.
		const budget = 4 << 20
		if got := r.AllocedBytesPerOp(); got >= budget {
			t.Errorf("allocated %d bytes per upload, want less than %d", got, budget)
		}
	})
}

func BenchmarkWriteArtifact(b *testing.B) {
	obj := newUploadObject(b, nil)
	for _, tc := range []struct {
		name string
		size int
	}{
		{"1KiB", 1 << 10},
		{"256KiB", 256 << 10},
		{"1MiB", 1 << 20},
		{"16MiB", 16 << 20},
	} {
		b.Run(tc.name, func(b *testing.B) {
			part := genai.NewPartFromBytes(make([]byte, tc.size), "application/octet-stream")
			ctx := b.Context()
			b.ReportAllocs()
			for b.Loop() {
				if err := writeArtifact(ctx, obj.ifNotExist(), part, nil); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestFakeGCSServerListAttrSelection(t *testing.T) {
	t.Setenv("STORAGE_EMULATOR_HOST", "")
	fake := newFakeGCSServer(t)
	fake.seed("bkt", "app/u/s/f/0", "text/plain", []byte("hi"), map[string]string{"k": "v"})

	client, err := storage.NewClient(
		t.Context(),
		option.WithEndpoint(fake.srv.URL+"/storage/v1/"),
		option.WithoutAuthentication(),
		option.WithHTTPClient(newHTTPClientForFake(t, fake.srv)),
	)
	if err != nil {
		t.Fatalf("storage.NewClient() failed: %v", err)
	}
	t.Cleanup(func() {
		if err := client.Close(); err != nil {
			t.Errorf("client.Close() failed: %v", err)
		}
	})

	listOne := func(t *testing.T, q *storage.Query) *storage.ObjectAttrs {
		t.Helper()
		it := client.Bucket("bkt").Objects(t.Context(), q)
		attrs, err := it.Next()
		if err != nil {
			t.Fatalf("Objects.Next() failed: %v", err)
		}
		if _, err := it.Next(); err != iterator.Done {
			t.Fatalf("second Objects.Next() = %v, want iterator.Done", err)
		}
		return attrs
	}

	nameOnly := &storage.Query{Prefix: "app/"}
	if err := nameOnly.SetAttrSelection([]string{"Name"}); err != nil {
		t.Fatalf("SetAttrSelection() failed: %v", err)
	}
	got := listOne(t, nameOnly)
	if got.Name != "app/u/s/f/0" {
		t.Errorf("Name = %q, want %q", got.Name, "app/u/s/f/0")
	}
	if got.Generation != 0 || got.ContentType != "" || got.Bucket != "" || got.Metadata != nil || !got.Created.IsZero() {
		t.Errorf("Name-only selection populated extra fields: %+v", got)
	}

	full := listOne(t, &storage.Query{Prefix: "app/"})
	if full.Name != "app/u/s/f/0" || full.Generation <= 0 || full.ContentType != "text/plain" || full.Bucket != "bkt" || full.Metadata["k"] != "v" || full.Created.IsZero() {
		t.Errorf("unselected listing missing fields: %+v", full)
	}
}

func TestRemoveDotSegments(t *testing.T) {
	for _, tc := range []struct {
		in, want string
	}{
		{"/a/b/c/./../../g", "/a/g"},
		{"mid/content=5/../6", "mid/6"},
		{"/app/sales//john/s1/f/0", "/app/sales//john/s1/f/0"},
		{"//leading/slash/0", "//leading/slash/0"},
		{"/app/mallory/../sales~1john/s1/secret.txt/0", "/app/sales~1john/s1/secret.txt/0"},
		{"/app/a//../b", "/app/a/b"},
		{"/a/b/.", "/a/b/"},
		{"/a/b/..", "/a/"},
		{"/..", "/"},
		{"/", "/"},
	} {
		if got := removeDotSegments(tc.in); got != tc.want {
			t.Errorf("removeDotSegments(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

// TestRealStorageClientEndToEnd drives the real cloud.google.com/go/storage
// client against the in-process httptest Cloud Storage fake across New,
// NewService and NewWithLegacyReadWrite.
func TestRealStorageClientEndToEnd(t *testing.T) {
	t.Run("tilde and slash names round trip", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			ctor func(context.Context, string, ...option.ClientOption) (artifact.Service, error)
		}{
			{"New", New},
			{"NewService", NewService},
		} {
			t.Run(tc.name, func(t *testing.T) {
				ctx := t.Context()
				fake := newFakeGCSServer(t)
				svc := newRealClientService(t, fake, tc.ctor, "test-bucket")

				cases := []struct {
					app, user, session, file string
					wantObject0              string
				}{
					{"app", "user", "session", "plain.txt", "app/user/session/plain.txt/0"},
					{"app", "user", "session", "user:plain.txt", "app/user/user/user:plain.txt/0"},
					{"projects/p/locations/l", "sales/john", "s~1/x", "report~0~1.pdf", "projects~1p~1locations~1l/sales~1john/s~01~1x/report~00~01.pdf/0"},
					{"app", "sales~1john", "s1", "user:prefs~0.json", "app/sales~01john/user/user:prefs~00.json/0"},
					{"app", "café/user", "s1", "report 100%~1.txt", "app/café~1user/s1/report 100%~01.txt/0"},
				}

				for _, c := range cases {
					r0, err := svc.Save(ctx, &artifact.SaveRequest{
						AppName: c.app, UserID: c.user, SessionID: c.session, FileName: c.file,
						Part:           genai.NewPartFromBytes([]byte("v0:"+c.file), "text/plain"),
						CustomMetadata: map[string]any{"tag": "initial"},
					})
					if err != nil {
						t.Fatalf("Save(v0 %q) failed: %v", c.file, err)
					}
					if r0.Version != 0 {
						t.Fatalf("Save(v0 %q) version = %d, want 0", c.file, r0.Version)
					}
					if !fake.hasObject("test-bucket", c.wantObject0) {
						t.Fatalf("expected object %q in fake GCS; got %v", c.wantObject0, fake.objectNames("test-bucket"))
					}

					r1, err := svc.Save(ctx, &artifact.SaveRequest{
						AppName: c.app, UserID: c.user, SessionID: c.session, FileName: c.file,
						Part: genai.NewPartFromText("v1:" + c.file),
					})
					if err != nil {
						t.Fatalf("Save(v1 %q) failed: %v", c.file, err)
					}
					if r1.Version != 1 {
						t.Fatalf("Save(v1 %q) version = %d, want 1", c.file, r1.Version)
					}

					if got := loadText(t, svc, &artifact.LoadRequest{AppName: c.app, UserID: c.user, SessionID: c.session, FileName: c.file}); got != "v1:"+c.file {
						t.Errorf("Load(latest %q) = %q, want %q", c.file, got, "v1:"+c.file)
					}
					if got := loadText(t, svc, &artifact.LoadRequest{AppName: c.app, UserID: c.user, SessionID: c.session, FileName: c.file, Version: new(int64(0))}); got != "v0:"+c.file {
						t.Errorf("Load(v0 %q) = %q, want %q", c.file, got, "v0:"+c.file)
					}

					meta, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{
						AppName: c.app, UserID: c.user, SessionID: c.session, FileName: c.file, Version: new(int64(0)),
					})
					if err != nil {
						t.Fatalf("GetArtifactVersion(v0 %q) failed: %v", c.file, err)
					}
					if wantURI := "gs://test-bucket/" + c.wantObject0; meta.ArtifactVersion.CanonicalURI != wantURI {
						t.Errorf("CanonicalURI = %q, want %q", meta.ArtifactVersion.CanonicalURI, wantURI)
					}
					if diff := cmp.Diff(map[string]any{"tag": "initial"}, meta.ArtifactVersion.CustomMetadata); diff != "" {
						t.Errorf("CustomMetadata mismatch (-want +got):\n%s", diff)
					}

					vers, err := svc.Versions(ctx, &artifact.VersionsRequest{AppName: c.app, UserID: c.user, SessionID: c.session, FileName: c.file})
					if err != nil {
						t.Fatalf("Versions(%q) failed: %v", c.file, err)
					}
					if diff := cmp.Diff([]int64{0, 1}, vers.Versions); diff != "" {
						t.Errorf("Versions(%q) mismatch (-want +got):\n%s", c.file, diff)
					}

					list, err := svc.List(ctx, &artifact.ListRequest{AppName: c.app, UserID: c.user, SessionID: c.session})
					if err != nil {
						t.Fatalf("List(%q) failed: %v", c.file, err)
					}
					if !slices.Contains(list.FileNames, c.file) {
						t.Errorf("List() = %v, want %q present", list.FileNames, c.file)
					}

					if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: c.app, UserID: c.user, SessionID: c.session, FileName: c.file, Version: new(int64(0))}); err != nil {
						t.Fatalf("Delete(v0 %q) failed: %v", c.file, err)
					}
					if fake.hasObject("test-bucket", c.wantObject0) {
						t.Errorf("Delete(v0) left %q", c.wantObject0)
					}
					if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: c.app, UserID: c.user, SessionID: c.session, FileName: c.file}); err != nil {
						t.Fatalf("Delete(all %q) failed: %v", c.file, err)
					}
				}

				if got := fake.objectNames("test-bucket"); len(got) != 0 {
					t.Errorf("objects left after deleting all: %v", got)
				}
				fake.mu.Lock()
				xmlReads, uploads, lists, deletes := fake.xmlReads, fake.uploads, fake.lists, fake.deletes
				fake.mu.Unlock()
				if xmlReads == 0 || uploads == 0 || lists == 0 || deletes == 0 {
					t.Errorf("expected real HTTP traffic across all APIs; got xmlReads=%d uploads=%d lists=%d deletes=%d", xmlReads, uploads, lists, deletes)
				}
			})
		}
	})

	t.Run("sales~1john attack blocked under NewService", func(t *testing.T) {
		ctx := t.Context()
		fake := newFakeGCSServer(t)
		svc := newRealClientService(t, fake, NewService, "sec-bucket")

		for _, file := range []string{"secret.txt", "user:secret.txt"} {
			if _, err := svc.Save(ctx, &artifact.SaveRequest{
				AppName: "app", UserID: "sales/john", SessionID: "s1", FileName: file,
				Part: genai.NewPartFromText("victim:" + file),
			}); err != nil {
				t.Fatalf("victim Save(%q) failed: %v", file, err)
			}
		}

		for _, file := range []string{"secret.txt", "user:secret.txt"} {
			if _, err := svc.Load(ctx, &artifact.LoadRequest{AppName: "app", UserID: "sales~1john", SessionID: "s1", FileName: file}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("attacker Load(latest %q) = %v, want %v", file, err, fs.ErrNotExist)
			}
			if _, err := svc.Load(ctx, &artifact.LoadRequest{AppName: "app", UserID: "sales~1john", SessionID: "s1", FileName: file, Version: new(int64(0))}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("attacker Load(v0 %q) = %v, want %v", file, err, fs.ErrNotExist)
			}
			if _, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{AppName: "app", UserID: "sales~1john", SessionID: "s1", FileName: file}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("attacker GetArtifactVersion(latest %q) = %v, want %v", file, err, fs.ErrNotExist)
			}
			if _, err := svc.GetArtifactVersion(ctx, &artifact.GetArtifactVersionRequest{AppName: "app", UserID: "sales~1john", SessionID: "s1", FileName: file, Version: new(int64(0))}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("attacker GetArtifactVersion(v0 %q) = %v, want %v", file, err, fs.ErrNotExist)
			}
			if _, err := svc.Versions(ctx, &artifact.VersionsRequest{AppName: "app", UserID: "sales~1john", SessionID: "s1", FileName: file}); !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("attacker Versions(%q) = %v, want %v", file, err, fs.ErrNotExist)
			}
			if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: "app", UserID: "sales~1john", SessionID: "s1", FileName: file, Version: new(int64(0))}); !errors.Is(err, storage.ErrObjectNotExist) {
				t.Errorf("attacker Delete(v0 %q) = %v, want %v", file, err, storage.ErrObjectNotExist)
			}
			if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: "app", UserID: "sales~1john", SessionID: "s1", FileName: file}); err != nil {
				t.Errorf("attacker Delete(all %q) = %v, want nil", file, err)
			}
		}

		list, err := svc.List(ctx, &artifact.ListRequest{AppName: "app", UserID: "sales~1john", SessionID: "s1"})
		if err != nil {
			t.Fatalf("attacker List() failed: %v", err)
		}
		if len(list.FileNames) != 0 {
			t.Errorf("attacker List() = %v, want empty", list.FileNames)
		}

		// Attacker's Save starts at v0 under its own escaped path and leaves victim intact.
		saved, err := svc.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: "sales~1john", SessionID: "s1", FileName: "secret.txt",
			Part: genai.NewPartFromText("attacker"),
		})
		if err != nil || saved.Version != 0 {
			t.Fatalf("attacker Save() = (%v, %v), want version 0", saved, err)
		}
		if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "sales/john", SessionID: "s1", FileName: "secret.txt"}); got != "victim:secret.txt" {
			t.Errorf("victim session file = %q, want victim:secret.txt", got)
		}
		if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "sales/john", SessionID: "s1", FileName: "user:secret.txt"}); got != "victim:user:secret.txt" {
			t.Errorf("victim user file = %q, want victim:user:secret.txt", got)
		}
	})

	t.Run("original slash boundary collision kept apart", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			ctor func(context.Context, string, ...option.ClientOption) (artifact.Service, error)
		}{
			{"New", New},
			{"NewService", NewService},
		} {
			t.Run(tc.name, func(t *testing.T) {
				ctx := t.Context()
				fake := newFakeGCSServer(t)
				svc := newRealClientService(t, fake, tc.ctor, "iso-bucket")

				if _, err := svc.Save(ctx, &artifact.SaveRequest{
					AppName: "app", UserID: "sales/john", SessionID: "s1", FileName: "itinerary.pdf",
					Part: genai.NewPartFromText("owner A"),
				}); err != nil {
					t.Fatalf("Save(owner A) failed: %v", err)
				}
				if _, err := svc.Save(ctx, &artifact.SaveRequest{
					AppName: "app", UserID: "sales", SessionID: "john/s1", FileName: "itinerary.pdf",
					Part: genai.NewPartFromText("owner B"),
				}); err != nil {
					t.Fatalf("Save(owner B) failed: %v", err)
				}

				wantObjects := []string{
					"app/sales/john~1s1/itinerary.pdf/0",
					"app/sales~1john/s1/itinerary.pdf/0",
				}
				if diff := cmp.Diff(wantObjects, fake.objectNames("iso-bucket")); diff != "" {
					t.Errorf("stored objects mismatch (-want +got):\n%s", diff)
				}
				if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "sales/john", SessionID: "s1", FileName: "itinerary.pdf"}); got != "owner A" {
					t.Errorf("owner A loaded %q, want owner A", got)
				}
				if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "sales", SessionID: "john/s1", FileName: "itinerary.pdf"}); got != "owner B" {
					t.Errorf("owner B loaded %q, want owner B", got)
				}
			})
		}
	})

	t.Run("NewService reads pre-existing legacy slash and plain-tilde objects", func(t *testing.T) {
		fake := newFakeGCSServer(t)
		fake.seed("mig-bucket", "app/sales/john/s1/itinerary.pdf/0", "text/plain", []byte("legacy slash"), nil)
		fake.seed("mig-bucket", "app/u/s/report~draft.pdf/0", "text/plain", []byte("legacy tilde"), nil)
		svc := newRealClientService(t, fake, NewService, "mig-bucket")

		if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "sales/john", SessionID: "s1", FileName: "itinerary.pdf"}); got != "legacy slash" {
			t.Errorf("Load(legacy slash) = %q, want legacy slash", got)
		}
		if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "report~draft.pdf"}); got != "legacy tilde" {
			t.Errorf("Load(legacy tilde) = %q, want legacy tilde", got)
		}
	})

	t.Run("plain names unchanged and same HTTP calls", func(t *testing.T) {
		ctx := t.Context()
		var listCounts []int
		for _, tc := range []struct {
			name string
			ctor func(context.Context, string, ...option.ClientOption) (artifact.Service, error)
		}{
			{"New", New},
			{"NewService", NewService},
		} {
			fake := newFakeGCSServer(t)
			svc := newRealClientService(t, fake, tc.ctor, "plain-bucket")
			for _, file := range []string{"plain.txt", "user:plain.txt"} {
				if _, err := svc.Save(ctx, &artifact.SaveRequest{
					AppName: "app", UserID: "user", SessionID: "session", FileName: file,
					Part: genai.NewPartFromText("ok:" + file),
				}); err != nil {
					t.Fatalf("%s Save(%q) failed: %v", tc.name, file, err)
				}
				if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "user", SessionID: "session", FileName: file}); got != "ok:"+file {
					t.Errorf("%s Load(%q) = %q, want ok:%s", tc.name, file, got, file)
				}
			}
			wantObjects := []string{
				"app/user/session/plain.txt/0",
				"app/user/user/user:plain.txt/0",
			}
			if diff := cmp.Diff(wantObjects, fake.objectNames("plain-bucket")); diff != "" {
				t.Errorf("%s stored objects mismatch (-want +got):\n%s", tc.name, diff)
			}
			list, err := svc.List(ctx, &artifact.ListRequest{AppName: "app", UserID: "user", SessionID: "session"})
			if err != nil {
				t.Fatalf("%s List() failed: %v", tc.name, err)
			}
			if diff := cmp.Diff([]string{"plain.txt", "user:plain.txt"}, list.FileNames); diff != "" {
				t.Errorf("%s List() mismatch (-want +got):\n%s", tc.name, diff)
			}
			fake.mu.Lock()
			listCounts = append(listCounts, fake.lists)
			fake.mu.Unlock()
		}
		if listCounts[0] != listCounts[1] {
			t.Errorf("plain-name HTTP list counts differ: New=%d NewService=%d", listCounts[0], listCounts[1])
		}
	})

	t.Run("ifGenerationMatch=0 precondition conflict retries and succeeds", func(t *testing.T) {
		ctx := t.Context()
		fake := newFakeGCSServer(t)
		svc := newRealClientService(t, fake, New, "race-bucket")
		svc.(*gcsService).sleep = func(ctx context.Context, _ time.Duration) error { return ctx.Err() }

		// Simulate a concurrent writer claiming version 0 right after Save's
		// first listing returns empty, forcing HTTP 412 and a retry to v1.
		fake.mu.Lock()
		fake.afterList = func(listCount int) {
			if listCount == 1 {
				fake.seed("race-bucket", "app/sales~1john/s1/doc~01.txt/0", "text/plain", []byte("racer"), nil)
			}
		}
		fake.mu.Unlock()

		resp, err := svc.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: "sales/john", SessionID: "s1", FileName: "doc~1.txt",
			Part: genai.NewPartFromText("after-retry"),
		})
		if err != nil {
			t.Fatalf("Save() failed: %v", err)
		}
		if resp.Version != 1 {
			t.Errorf("Save() version = %d, want 1", resp.Version)
		}
		fake.mu.Lock()
		got412 := fake.precondition412s
		fake.mu.Unlock()
		if got412 != 1 {
			t.Errorf("precondition 412 count = %d, want 1", got412)
		}
		if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "sales/john", SessionID: "s1", FileName: "doc~1.txt", Version: new(int64(0))}); got != "racer" {
			t.Errorf("v0 = %q, want racer", got)
		}
		if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "sales/john", SessionID: "s1", FileName: "doc~1.txt", Version: new(int64(1))}); got != "after-retry" {
			t.Errorf("v1 = %q, want after-retry", got)
		}
	})

	t.Run("generation pin blocks normalizing XML server redirect", func(t *testing.T) {
		ctx := t.Context()
		fake := newFakeGCSServer(t)
		fake.mu.Lock()
		fake.collapseEmptySegments = true
		fake.mu.Unlock()
		svc := newRealClientService(t, fake, NewService, "norm-bucket")

		// Case 1: victim sales/john saves an escaped object; a decoy under
		// "sales~1john/" (which keeps the legacy fallback because it holds "/"
		// and no dot segments) has a raw path containing "//" that collapses to
		// victim's escaped object on a "//"-normalizing XML server.
		if _, err := svc.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: "sales/john", SessionID: "s1", FileName: "secret.txt",
			Part: genai.NewPartFromText("victim escaped secret"),
		}); err != nil {
			t.Fatalf("victim Save() failed: %v", err)
		}
		const escapedTargetDecoy = "app/sales~1john//s1/secret.txt/0"
		fake.seed("norm-bucket", escapedTargetDecoy, "text/plain", []byte("decoy"), nil)

		// Case 2: victim has a legacy object under "sales/john"; a decoy under
		// "sales//john" collapses to it on a "//"-normalizing XML server.
		fake.seed("norm-bucket", "app/sales/john/s1/legacy.txt/0", "text/plain", []byte("victim legacy secret"), nil)
		const legacyTargetDecoy = "app/sales//john/s1/legacy.txt/0"
		fake.seed("norm-bucket", legacyTargetDecoy, "text/plain", []byte("decoy legacy"), nil)

		// Confirm direct unpinned XML reads redirect to each victim object,
		// proving that without the generation pin Load would leak them.
		httpClient := newHTTPClientForFake(t, fake.srv)
		for _, tc := range []struct {
			decoy string
			want  string
		}{
			{escapedTargetDecoy, "victim escaped secret"},
			{legacyTargetDecoy, "victim legacy secret"},
		} {
			resp, err := httpClient.Get(fake.srv.URL + "/norm-bucket/" + tc.decoy)
			if err != nil {
				t.Fatalf("direct XML GET(%q) failed: %v", tc.decoy, err)
			}
			body, _ := io.ReadAll(resp.Body)
			_ = resp.Body.Close()
			if resp.StatusCode != http.StatusOK || string(body) != tc.want {
				t.Fatalf("unpinned XML GET(%q) = (%d, %q), want (200, %q)", tc.decoy, resp.StatusCode, body, tc.want)
			}
		}

		// Pinned Load must fail with fs.ErrNotExist rather than returning
		// another owner's bytes.
		for _, tc := range []struct {
			name     string
			user     string
			fileName string
		}{
			{"escaped target via trailing slash", "sales~1john/", "secret.txt"},
			{"legacy target via double slash", "sales//john", "legacy.txt"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				fake.mu.Lock()
				before := fake.xmlGenMismatches
				fake.mu.Unlock()

				if _, err := svc.Load(ctx, &artifact.LoadRequest{
					AppName: "app", UserID: tc.user, SessionID: "s1", FileName: tc.fileName,
				}); !errors.Is(err, fs.ErrNotExist) {
					t.Errorf("Load(latest) = %v, want %v", err, fs.ErrNotExist)
				}
				if _, err := svc.Load(ctx, &artifact.LoadRequest{
					AppName: "app", UserID: tc.user, SessionID: "s1", FileName: tc.fileName, Version: new(int64(0)),
				}); !errors.Is(err, fs.ErrNotExist) {
					t.Errorf("Load(v0) = %v, want %v", err, fs.ErrNotExist)
				}

				fake.mu.Lock()
				mismatches := fake.xmlGenMismatches - before
				fake.mu.Unlock()
				if mismatches != 2 {
					t.Errorf("XML generation mismatches = %d, want 2 (Load must have sent pinned XML reads)", mismatches)
				}
			})
		}
	})

	t.Run("dot-segment decoy attack blocked under NewService and ../x accepted escaped", func(t *testing.T) {
		ctx := t.Context()
		fake := newFakeGCSServer(t)
		svc := newRealClientService(t, fake, NewService, "dot-bucket")

		// Victim sales/john saves an escaped object under NewService.
		if _, err := svc.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: "sales/john", SessionID: "s1", FileName: "secret.txt",
			Part: genai.NewPartFromText("victim secret"),
		}); err != nil {
			t.Fatalf("victim Save() failed: %v", err)
		}
		// Plant a legacy decoy object whose raw path collapses via XML GET to
		// victim's escaped object "app/sales~1john/s1/secret.txt/0".
		const decoy = "app/mallory/../sales~1john/s1/secret.txt/0"
		decoyGen := fake.seed("dot-bucket", decoy, "text/plain", []byte("decoy"), nil)

		// Verify the fake's XML endpoint collapses ".." to victim's secret when
		// unpinned, rejects it with 404 when pinned to the decoy's generation,
		// and that its JSON endpoint 404s unescaped "/".
		httpClient := newHTTPClientForFake(t, fake.srv)
		xmlResp, err := httpClient.Get(fake.srv.URL + "/dot-bucket/" + decoy)
		if err != nil {
			t.Fatalf("direct XML GET failed: %v", err)
		}
		xmlBody, _ := io.ReadAll(xmlResp.Body)
		_ = xmlResp.Body.Close()
		if xmlResp.StatusCode != http.StatusOK || string(xmlBody) != "victim secret" {
			t.Fatalf("fake XML GET(%q) = (%d, %q), want (200, %q)", decoy, xmlResp.StatusCode, xmlBody, "victim secret")
		}
		pinnedResp, err := httpClient.Get(fmt.Sprintf("%s/dot-bucket/%s?generation=%d", fake.srv.URL, decoy, decoyGen))
		if err != nil {
			t.Fatalf("pinned direct XML GET failed: %v", err)
		}
		_ = pinnedResp.Body.Close()
		if pinnedResp.StatusCode != http.StatusNotFound {
			t.Fatalf("pinned fake XML GET(%q, gen=%d) = %d, want 404", decoy, decoyGen, pinnedResp.StatusCode)
		}
		jsonResp, err := httpClient.Get(fake.srv.URL + "/storage/v1/b/dot-bucket/o/app/sales~1john/s1/secret.txt/0")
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
		if _, err := svc.Load(ctx, &artifact.LoadRequest{AppName: "app", UserID: "mallory", SessionID: "../sales~1john/s1", FileName: "secret.txt", Version: new(int64(0))}); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("attacker Load(v0) = %v, want %v", err, fs.ErrNotExist)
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
		if err := svc.Delete(ctx, &artifact.DeleteRequest{AppName: "app", UserID: "mallory", SessionID: "../sales~1john/s1", FileName: "secret.txt", Version: new(int64(0))}); !errors.Is(err, storage.ErrObjectNotExist) {
			t.Errorf("attacker Delete(v0) = %v, want %v", err, storage.ErrObjectNotExist)
		}

		// New and NewService still accept "../x" as an ID, stored escaped as "..~1x".
		for _, tc := range []struct {
			name string
			ctor func(context.Context, string, ...option.ClientOption) (artifact.Service, error)
		}{
			{"New", New},
			{"NewService", NewService},
		} {
			f2 := newFakeGCSServer(t)
			s2 := newRealClientService(t, f2, tc.ctor, "esc-dot-bucket")
			if _, err := s2.Save(ctx, &artifact.SaveRequest{
				AppName: "app", UserID: "../x", SessionID: "s1", FileName: "f",
				Part: genai.NewPartFromText("escaped ok"),
			}); err != nil {
				t.Fatalf("%s Save(../x) failed: %v", tc.name, err)
			}
			if !f2.hasObject("esc-dot-bucket", "app/..~1x/s1/f/0") {
				t.Fatalf("%s expected app/..~1x/s1/f/0; got %v", tc.name, f2.objectNames("esc-dot-bucket"))
			}
			if got := loadText(t, s2, &artifact.LoadRequest{AppName: "app", UserID: "../x", SessionID: "s1", FileName: "f"}); got != "escaped ok" {
				t.Errorf("%s Load(../x) = %q, want escaped ok", tc.name, got)
			}
		}
	})

	t.Run("NewWithLegacyReadWrite saves and loads ~1 IDs without conflict", func(t *testing.T) {
		ctx := t.Context()
		fake := newFakeGCSServer(t)
		svc := newRealClientService(t, fake, NewWithLegacyReadWrite, "stage1-bucket")

		r0, err := svc.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: "sales~1john", SessionID: "s1", FileName: "f",
			Part: genai.NewPartFromText("v0"),
		})
		if err != nil || r0.Version != 0 {
			t.Fatalf("Save(v0) = (%v, %v), want version 0", r0, err)
		}
		r1, err := svc.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: "sales~1john", SessionID: "s1", FileName: "f",
			Part: genai.NewPartFromText("v1"),
		})
		if err != nil || r1.Version != 1 {
			t.Fatalf("Save(v1) = (%v, %v), want version 1", r1, err)
		}
		if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "sales~1john", SessionID: "s1", FileName: "f"}); got != "v1" {
			t.Errorf("Load(latest) = %q, want v1", got)
		}
		wantObjects := []string{"app/sales~1john/s1/f/0", "app/sales~1john/s1/f/1"}
		if diff := cmp.Diff(wantObjects, fake.objectNames("stage1-bucket")); diff != "" {
			t.Errorf("stored objects mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("NewWithLegacyReadWrite rejects dot-segment Save and blocks decoy Load and List", func(t *testing.T) {
		ctx := t.Context()
		fake := newFakeGCSServer(t)
		svc := newRealClientService(t, fake, NewWithLegacyReadWrite, "stage1-dot-bucket")

		fake.seed("stage1-dot-bucket", "app/sales~1john/s1/secret.txt/0", "text/plain", []byte("victim secret"), nil)
		fake.seed("stage1-dot-bucket", "app/mallory/../sales~1john/s1/secret.txt/0", "text/plain", []byte("decoy"), nil)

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

	t.Run("NewWithLegacyReadWrite saves and loads sales//john without collapsing empty segment", func(t *testing.T) {
		ctx := t.Context()
		fake := newFakeGCSServer(t)
		svc := newRealClientService(t, fake, NewWithLegacyReadWrite, "stage1-empty-bucket")

		fake.seed("stage1-empty-bucket", "app/sales/john/s1/f/0", "text/plain", []byte("single slash"), nil)

		saved, err := svc.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: "sales//john", SessionID: "s1", FileName: "f",
			Part: genai.NewPartFromText("double slash"),
		})
		if err != nil || saved.Version != 0 {
			t.Fatalf("Save(sales//john) = (%v, %v), want version 0", saved, err)
		}
		if !fake.hasObject("stage1-empty-bucket", "app/sales//john/s1/f/0") {
			t.Fatalf("expected object app/sales//john/s1/f/0; got %v", fake.objectNames("stage1-empty-bucket"))
		}
		if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "sales//john", SessionID: "s1", FileName: "f"}); got != "double slash" {
			t.Errorf("Load(sales//john latest) = %q, want double slash", got)
		}
		if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "sales//john", SessionID: "s1", FileName: "f", Version: new(int64(0))}); got != "double slash" {
			t.Errorf("Load(sales//john v0) = %q, want double slash", got)
		}
		if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "sales/john", SessionID: "s1", FileName: "f"}); got != "single slash" {
			t.Errorf("Load(sales/john) = %q, want single slash", got)
		}
	})

	t.Run("NewWithLegacyReadWrite generation pin blocks normalizing XML server redirect", func(t *testing.T) {
		ctx := t.Context()
		fake := newFakeGCSServer(t)
		fake.mu.Lock()
		fake.collapseEmptySegments = true
		fake.mu.Unlock()
		svc := newRealClientService(t, fake, NewWithLegacyReadWrite, "stage1-norm-bucket")

		fake.seed("stage1-norm-bucket", "app/sales/john/s1/secret.txt/0", "text/plain", []byte("victim legacy secret"), nil)
		fake.seed("stage1-norm-bucket", "app/sales//john/s1/secret.txt/0", "text/plain", []byte("decoy"), nil)

		if _, err := svc.Load(ctx, &artifact.LoadRequest{
			AppName: "app", UserID: "sales//john", SessionID: "s1", FileName: "secret.txt",
		}); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("Load(latest) = %v, want %v", err, fs.ErrNotExist)
		}
		if _, err := svc.Load(ctx, &artifact.LoadRequest{
			AppName: "app", UserID: "sales//john", SessionID: "s1", FileName: "secret.txt", Version: new(int64(0)),
		}); !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("Load(v0) = %v, want %v", err, fs.ErrNotExist)
		}
		fake.mu.Lock()
		mismatches := fake.xmlGenMismatches
		fake.mu.Unlock()
		if mismatches != 2 {
			t.Errorf("XML generation mismatches = %d, want 2", mismatches)
		}
	})
}
