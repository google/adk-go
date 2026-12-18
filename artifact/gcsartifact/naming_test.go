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
	"math"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"cloud.google.com/go/storage"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/api/googleapi"
	"google.golang.org/api/iterator"
	"google.golang.org/api/option"
	"google.golang.org/genai"

	"google.golang.org/adk/artifact"
	"google.golang.org/adk/internal/artifact/tests"
)

// newLayoutService returns a fake-backed service using layout l.
func newLayoutService(l layout) *gcsService {
	svc := newGCSServiceForTesting("bucket")
	svc.layout = l
	return svc
}

var (
	allLayouts  = []layout{layoutEscaped, layoutLegacyRead, layoutLegacyReadWrite}
	layoutNames = map[layout]string{
		layoutEscaped:         "New",
		layoutLegacyRead:      "NewService",
		layoutLegacyReadWrite: "NewWithLegacyReadWrite",
	}
)

// putObject stores data under the exact object name, bypassing the service.
func putObject(t *testing.T, svc *gcsService, name, data string) {
	t.Helper()
	w := svc.bucket.object(name).newWriter(t.Context())
	w.SetContentType("text/plain")
	if _, err := w.Write([]byte(data)); err != nil {
		t.Fatalf("Write(%q) failed: %v", name, err)
	}
	if err := w.Close(); err != nil {
		t.Fatalf("Close(%q) failed: %v", name, err)
	}
}

// storedNames returns the sorted names of every object in the bucket.
func storedNames(svc *gcsService) []string {
	fb := svc.bucket.(*fakeBucket)
	fb.mu.Lock()
	defer fb.mu.Unlock()
	var names []string
	for name, b := range fb.blobs {
		b.mu.Lock()
		if b.exists {
			names = append(names, name)
		}
		b.mu.Unlock()
	}
	slices.Sort(names)
	return names
}

type artifactID struct {
	app, user, session, file string
}

func (id artifactID) save(t *testing.T, svc artifact.Service, data string) int64 {
	t.Helper()
	resp, err := svc.Save(t.Context(), &artifact.SaveRequest{
		AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file,
		Part: genai.NewPartFromText(data),
	})
	if err != nil {
		t.Fatalf("Save(%+v) failed: %v", id, err)
	}
	return resp.Version
}

func (id artifactID) load(t *testing.T, svc artifact.Service, version int64) string {
	t.Helper()
	resp, err := svc.Load(t.Context(), &artifact.LoadRequest{
		AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file, Version: version,
	})
	if err != nil {
		t.Fatalf("Load(%+v, %d) failed: %v", id, version, err)
	}
	return string(resp.Part.InlineData.Data)
}

func (id artifactID) versions(t *testing.T, svc artifact.Service) []int64 {
	t.Helper()
	resp, err := svc.Versions(t.Context(), &artifact.VersionsRequest{
		AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file,
	})
	if err != nil {
		t.Fatalf("Versions(%+v) failed: %v", id, err)
	}
	got := slices.Clone(resp.Versions)
	slices.Sort(got)
	return got
}

func (id artifactID) list(t *testing.T, svc artifact.Service) []string {
	t.Helper()
	resp, err := svc.List(t.Context(), &artifact.ListRequest{AppName: id.app, UserID: id.user, SessionID: id.session})
	if err != nil {
		t.Fatalf("List(%+v) failed: %v", id, err)
	}
	return resp.FileNames
}

func TestNewArtifactService(t *testing.T) {
	tests.TestArtifactService(t, "GCS escaped", func(t *testing.T) (artifact.Service, error) {
		return newLayoutService(layoutEscaped), nil
	})
}

type objectNameVectors struct {
	Escape []struct {
		Raw     string `json:"raw"`
		Escaped string `json:"escaped"`
	} `json:"escape"`
	DecodeReject []string `json:"decode_reject"`
	FieldReject  []struct {
		Field string `json:"field"`
		Value string `json:"value"`
		Note  string `json:"note"`
	} `json:"field_reject"`
	Guard []struct {
		Name           string `json:"name"`
		App            string `json:"app"`
		User           string `json:"user"`
		Session        string `json:"session"`
		File           string `json:"file"`
		LegacyFallback bool   `json:"legacy_fallback"`
		Note           string `json:"note"`
	} `json:"guard"`
}

func loadObjectNameVectors(t *testing.T) objectNameVectors {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("testdata", "object_names.json"))
	if err != nil {
		t.Fatalf("reading testdata/object_names.json failed: %v", err)
	}
	var v objectNameVectors
	if err := json.Unmarshal(data, &v); err != nil {
		t.Fatalf("parsing testdata/object_names.json failed: %v", err)
	}
	if len(v.Escape) == 0 || len(v.DecodeReject) == 0 || len(v.FieldReject) == 0 || len(v.Guard) == 0 {
		t.Fatalf("incomplete test vectors: escape=%d decode_reject=%d field_reject=%d guard=%d",
			len(v.Escape), len(v.DecodeReject), len(v.FieldReject), len(v.Guard))
	}
	return v
}

func checkStage2GuardVector(t *testing.T, app, user, session, file string, wantFallback bool) {
	t.Helper()
	stage2 := newLayoutService(layoutLegacyRead)
	if gotFallback := !stage2.skipLegacyForArtifact(app, user, session, file); gotFallback != wantFallback {
		t.Errorf("legacy fallback = %v, want %v", gotFallback, wantFallback)
	}
	escaped := buildBlobNamePrefix(escapeSegment(app), escapeSegment(user), escapeSegment(session), escapeSegment(file))
	legacy := buildBlobNamePrefix(app, user, session, file)
	wantPrefixes := []string{escaped}
	if legacy != escaped && wantFallback {
		wantPrefixes = append(wantPrefixes, legacy)
	}
	gotWrite, gotRead := stage2.artifactPrefixes(app, user, session, file)
	if gotWrite != escaped {
		t.Errorf("stage 2 write prefix = %q, want %q", gotWrite, escaped)
	}
	if diff := cmp.Diff(wantPrefixes, gotRead); diff != "" {
		t.Errorf("stage 2 artifactPrefixes mismatch (-want +got):\n%s", diff)
	}

	// Verify end-to-end Stage 2 (NewService) behavior and List/Load
	// agreement against a seeded legacy object.
	svc := newLayoutService(layoutLegacyRead)
	legacyObj := legacy + "1"
	putObject(t, svc, legacyObj, "legacy-data")
	id := artifactID{app, user, session, file}

	_, loadLatestErr := svc.Load(t.Context(), &artifact.LoadRequest{
		AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file,
	})
	_, loadV1Err := svc.Load(t.Context(), &artifact.LoadRequest{
		AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file, Version: 1,
	})
	_, verErr := svc.Versions(t.Context(), &artifact.VersionsRequest{
		AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file,
	})
	_, getVerErr := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
		AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file, Version: 1,
	})
	listed := id.list(t, svc)
	inList := slices.Contains(listed, id.file)

	if got := loadLatestErr == nil; got != wantFallback {
		t.Errorf("NewService Load(latest, %+v) found=%v (err=%v), want %v", id, got, loadLatestErr, wantFallback)
	}
	if got := loadV1Err == nil; got != wantFallback {
		t.Errorf("NewService Load(1, %+v) found=%v (err=%v), want %v", id, got, loadV1Err, wantFallback)
	}
	if got := verErr == nil; got != wantFallback {
		t.Errorf("NewService Versions(%+v) found=%v (err=%v), want %v", id, got, verErr, wantFallback)
	}
	if got := getVerErr == nil; got != wantFallback {
		t.Errorf("NewService GetArtifactVersion(1, %+v) found=%v (err=%v), want %v", id, got, getVerErr, wantFallback)
	}
	if inList != wantFallback {
		t.Errorf("NewService List(%+v) = %q (contains %q = %v), want %v", id, listed, id.file, inList, wantFallback)
	}
	if inList != (loadLatestErr == nil) {
		t.Errorf("NewService List/Load disagree for %+v: inList=%v, loadErr=%v", id, inList, loadLatestErr)
	}

	delErr := svc.Delete(t.Context(), &artifact.DeleteRequest{
		AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file, Version: 1,
	})
	if got := delErr == nil; got != wantFallback {
		t.Errorf("NewService Delete(1, %+v) deleted=%v (err=%v), want %v", id, got, delErr, wantFallback)
	}
	if !wantFallback {
		if diff := cmp.Diff([]string{legacyObj}, storedNames(svc)); diff != "" {
			t.Errorf("NewService Delete(1, %+v) modified guarded object (-want +got):\n%s", id, diff)
		}
	}
}

func TestObjectNameVectors(t *testing.T) {
	v := loadObjectNameVectors(t)

	t.Run("escape", func(t *testing.T) {
		for _, tc := range v.Escape {
			got := escapeSegment(tc.Raw)
			if got != tc.Escaped {
				t.Errorf("escapeSegment(%q) = %q, want %q", tc.Raw, got, tc.Escaped)
			}
			if strings.Contains(got, "/") {
				t.Errorf("escapeSegment(%q) = %q, contains /", tc.Raw, got)
			}
			back, ok := unescapeSegment(got)
			if !ok || back != tc.Raw {
				t.Errorf("unescapeSegment(%q) = %q, %v, want %q, true", got, back, ok, tc.Raw)
			}
		}
	})

	t.Run("decode_reject", func(t *testing.T) {
		for _, raw := range v.DecodeReject {
			if got, ok := unescapeSegment(raw); ok || got != "" {
				t.Errorf("unescapeSegment(%q) = %q, %v, want \"\", false", raw, got, ok)
			}
		}
	})

	t.Run("field_reject", func(t *testing.T) {
		valid := artifactID{"app", "u", "s", "f"}
		for _, tc := range v.FieldReject {
			id := valid
			switch tc.Field {
			case "app":
				id.app = tc.Value
			case "user":
				id.user = tc.Value
			case "session":
				id.session = tc.Value
			case "file":
				id.file = tc.Value
			default:
				t.Fatalf("unknown field %q in field_reject", tc.Field)
			}
			for _, l := range allLayouts {
				svc := newLayoutService(l)
				if _, err := svc.Save(t.Context(), &artifact.SaveRequest{AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file, Part: genai.NewPartFromText("x")}); err == nil {
					t.Errorf("%s Save(%s=%q, %s) succeeded, want error", layoutNames[l], tc.Field, tc.Value, tc.Note)
				}
				if _, err := svc.Load(t.Context(), &artifact.LoadRequest{AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file, Version: 1}); err == nil {
					t.Errorf("%s Load(%s=%q, %s) succeeded, want error", layoutNames[l], tc.Field, tc.Value, tc.Note)
				}
				if _, err := svc.Versions(t.Context(), &artifact.VersionsRequest{AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file}); err == nil {
					t.Errorf("%s Versions(%s=%q, %s) succeeded, want error", layoutNames[l], tc.Field, tc.Value, tc.Note)
				}
				if _, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file, Version: 1}); err == nil {
					t.Errorf("%s GetArtifactVersion(%s=%q, %s) succeeded, want error", layoutNames[l], tc.Field, tc.Value, tc.Note)
				}
				if err := svc.Delete(t.Context(), &artifact.DeleteRequest{AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file}); err == nil {
					t.Errorf("%s Delete(%s=%q, %s) succeeded, want error", layoutNames[l], tc.Field, tc.Value, tc.Note)
				}
				if tc.Field != "file" {
					if _, err := svc.List(t.Context(), &artifact.ListRequest{AppName: id.app, UserID: id.user, SessionID: id.session}); err == nil {
						t.Errorf("%s List(%s=%q, %s) succeeded, want error", layoutNames[l], tc.Field, tc.Value, tc.Note)
					}
				}
				if got := storedNames(svc); len(got) != 0 {
					t.Errorf("%s stored objects after rejected calls (%s=%q): %q", layoutNames[l], tc.Field, tc.Value, got)
				}
			}
		}
	})

	t.Run("guard", func(t *testing.T) {
		for _, tc := range v.Guard {
			t.Run(tc.Name, func(t *testing.T) {
				checkStage2GuardVector(t, tc.App, tc.User, tc.Session, tc.File, tc.LegacyFallback)
			})
		}
	})
}

// TestExtraStage2GuardVectors keeps v1-specific guard cases that are not in
// the shared testdata/object_names.json vector file.
func TestExtraStage2GuardVectors(t *testing.T) {
	for _, tc := range []struct {
		name                     string
		app, user, session, file string
		legacyFallback           bool
	}{
		{"tilde-0 in user-scoped user", "app", "sales~0john", "s", "user:f", false},
		{"user-scoped plain file ignores tilde-1 in session", "app", "u", "s~1x", "user:f", true},
		{"user-scoped plain file with tilde user ignores tilde-1 in session", "app", "u~x", "s~1x", "user:f", true},
		{"user-scoped file with slash user and tilde-1 session", "app", "sales/john", "s~1x", "user:f", true},
		{"user-scoped file ignores slash in session when filename has tilde-1", "app", "u", "s/x", "user:a~1b", false},
		{"trailing tilde in user", "app", "john~", "s", "f", true},
		{"plain tilde in user-scoped filename", "app", "u", "s", "user:report~draft.pdf", true},
		{"tilde-2 in user-scoped filename", "app", "u", "s", "user:a~2b", true},
		{"tilde-0 in user-scoped filename", "app", "u", "s", "user:a~0b", false},
		{"double tilde before 1 in filename", "app", "u", "s", "~~1", false},
		{"slash and tilde-0 in same user on user-scoped file", "app", "sales/john~0", "s", "user:f", true},
		{"slash in app with tilde-1 in user", "app/sub", "sales~1john", "s", "f", true},
		{"tilde-1 in user with slash in session", "app", "sales~1john", "s/sub", "f", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			checkStage2GuardVector(t, tc.app, tc.user, tc.session, tc.file, tc.legacyFallback)
		})
	}
}

func TestEscapeSegmentRoundTrip(t *testing.T) {
	for _, tc := range []struct {
		in, want string
	}{
		{"plain", "plain"},
		{"a/b", "a~1b"},
		{"a~b", "a~0b"},
		{"report~draft.pdf", "report~0draft.pdf"},
		{"sales~1john", "sales~01john"},
		{"sales~0john", "sales~00john"},
		{"~1", "~01"},
		{"~01", "~001"},
		{"sales//john", "sales~1~1john"},
		{"/tmp/x", "~1tmp~1x"},
		{"/tmp/report.pdf", "~1tmp~1report.pdf"},
		{"dir/", "dir~1"},
		{"/", "~1"},
		{"a~/b", "a~0~1b"},
		{"user:trips/rome.pdf", "user:trips~1rome.pdf"},
		{"user:~1", "user:~01"},
		{"projects/p/locations/l/reasoningEngines/engine", "projects~1p~1locations~1l~1reasoningEngines~1engine"},
		{"~", "~0"},
		{"", ""},
	} {
		got := escapeSegment(tc.in)
		if got != tc.want {
			t.Errorf("escapeSegment(%q) = %q, want %q", tc.in, got, tc.want)
		}
		back, ok := unescapeSegment(got)
		if !ok || back != tc.in {
			t.Errorf("unescapeSegment(%q) = %q, %v, want %q, true", got, back, ok, tc.in)
		}
	}
}

func TestUnescapeSegment(t *testing.T) {
	for _, tc := range []struct {
		in     string
		want   string
		wantOK bool
	}{
		{"~01", "~1", true},
		{"~10", "/0", true},
		{"a~0~1b", "a~/b", true},
		{"~", "", false},
		{"a~", "", false},
		{"~2", "", false},
		{"~a", "", false},
		{"~~0", "", false},
		{"~~1", "", false},
		{"~0~", "", false},
		{"report~draft", "", false},
		{"user:bad~", "", false},
		{"a~9b", "", false},
	} {
		got, ok := unescapeSegment(tc.in)
		if got != tc.want || ok != tc.wantOK {
			t.Errorf("unescapeSegment(%q) = %q, %v, want %q, %v", tc.in, got, ok, tc.want, tc.wantOK)
		}
	}
}

func TestParseVersion(t *testing.T) {
	for _, tc := range []struct {
		in     string
		want   int64
		wantOK bool
	}{
		{"0", 0, true},
		{"1", 1, true},
		{"42", 42, true},
		{"", 0, false},
		{"01", 0, false},
		{"00", 0, false},
		{"+1", 0, false},
		{"-1", 0, false},
		{"1x", 0, false},
		{" 1", 0, false},
		{"99999999999999999999", 0, false},
	} {
		got, ok := parseVersion(tc.in)
		if got != tc.want || ok != tc.wantOK {
			t.Errorf("parseVersion(%q) = %d, %v, want %d, %v", tc.in, got, ok, tc.want, tc.wantOK)
		}
	}
}

// TestEscapedWritesKeepArtifactsApart saves artifacts whose fields join to the
// same legacy path and checks each keeps its own object under both New and
// NewService.
func TestEscapedWritesKeepArtifactsApart(t *testing.T) {
	ids := []artifactID{
		{"app", "sales/john", "s", "f"},
		{"app", "sales", "john/s", "f"},
		{"app/sales", "john", "s", "f"},
		{"app", "sales~1john", "s", "f"},
	}

	// Prove that the legacy layout collides on the first three IDs.
	legacy := newLayoutService(layoutLegacyReadWrite)
	for i, id := range ids[:3] {
		if got := id.save(t, legacy, "x"); got != int64(i+1) {
			t.Fatalf("NewWithLegacyReadWrite: Save(%+v) = version %d, want %d (the IDs no longer share a path)", id, got, i+1)
		}
	}

	for _, l := range []layout{layoutEscaped, layoutLegacyRead} {
		t.Run(layoutNames[l], func(t *testing.T) {
			svc := newLayoutService(l)
			for _, id := range ids {
				if got := id.save(t, svc, id.app+"|"+id.user+"|"+id.session); got != 1 {
					t.Errorf("Save(%+v) = version %d, want 1", id, got)
				}
			}
			for _, id := range ids {
				if got, want := id.load(t, svc, 0), id.app+"|"+id.user+"|"+id.session; got != want {
					t.Errorf("Load(%+v) = %q, want %q", id, got, want)
				}
				if diff := cmp.Diff([]int64{1}, id.versions(t, svc)); diff != "" {
					t.Errorf("Versions(%+v) mismatch (-want +got):\n%s", id, diff)
				}
			}
			want := []string{
				"app/sales/john~1s/f/1",
				"app/sales~01john/s/f/1",
				"app/sales~1john/s/f/1",
				"app~1sales/john/s/f/1",
			}
			if diff := cmp.Diff(want, storedNames(svc)); diff != "" {
				t.Errorf("object names mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestNewObjectNames(t *testing.T) {
	for _, tc := range []struct {
		id   artifactID
		want string
	}{
		{artifactID{"app", "u", "s", "f"}, "app/u/s/f/1"},
		{artifactID{"app", "u", "s", "user:f"}, "app/u/user/user:f/1"},
		{artifactID{"app", "u", "s", "user:a~b"}, "app/u/user/user:a~0b/1"},
		{artifactID{"app", "/tmp/x", "~01", "a~b"}, "app/~1tmp~1x/~001/a~0b/1"},
		{artifactID{"app", "u", "s", "user:~1"}, "app/u/user/user:~01/1"},
	} {
		for _, l := range []layout{layoutEscaped, layoutLegacyRead} {
			svc := newLayoutService(l)
			tc.id.save(t, svc, "data")
			if diff := cmp.Diff([]string{tc.want}, storedNames(svc)); diff != "" {
				t.Errorf("%s Save(%+v) object names mismatch (-want +got):\n%s", layoutNames[l], tc.id, diff)
			}
			if diff := cmp.Diff([]string{tc.id.file}, tc.id.list(t, svc)); diff != "" {
				t.Errorf("%s List(%+v) mismatch (-want +got):\n%s", layoutNames[l], tc.id, diff)
			}
		}
	}
}

func TestRejectsInvalidNames(t *testing.T) {
	valid := artifactID{"app", "u", "s", "f"}
	type call struct {
		name string
		run  func(svc artifact.Service, id artifactID) error
	}
	calls := []call{
		{"Save", func(svc artifact.Service, id artifactID) error {
			_, err := svc.Save(t.Context(), &artifact.SaveRequest{AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file, Part: genai.NewPartFromText("x")})
			return err
		}},
		{"Load", func(svc artifact.Service, id artifactID) error {
			_, err := svc.Load(t.Context(), &artifact.LoadRequest{AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file, Version: 1})
			return err
		}},
		{"Versions", func(svc artifact.Service, id artifactID) error {
			_, err := svc.Versions(t.Context(), &artifact.VersionsRequest{AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file})
			return err
		}},
		{"GetArtifactVersion", func(svc artifact.Service, id artifactID) error {
			_, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file, Version: 1})
			return err
		}},
		{"Delete", func(svc artifact.Service, id artifactID) error {
			return svc.Delete(t.Context(), &artifact.DeleteRequest{AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file})
		}},
	}
	listCall := call{"List", func(svc artifact.Service, id artifactID) error {
		_, err := svc.List(t.Context(), &artifact.ListRequest{AppName: id.app, UserID: id.user, SessionID: id.session})
		return err
	}}

	for _, tc := range []struct {
		name  string
		field string
		set   func(*artifactID)
	}{
		{"app dot", "AppName", func(id *artifactID) { id.app = "." }},
		{"user dot dot", "UserID", func(id *artifactID) { id.user = ".." }},
		{"session dot dot", "SessionID", func(id *artifactID) { id.session = ".." }},
		{"file dot", "FileName", func(id *artifactID) { id.file = "." }},
		{"file dot dot", "FileName", func(id *artifactID) { id.file = ".." }},
		{"app invalid UTF-8", "AppName", func(id *artifactID) { id.app = "a\xffb" }},
		{"user invalid UTF-8", "UserID", func(id *artifactID) { id.user = "\xed\xa0\x80" }},
		{"session invalid UTF-8", "SessionID", func(id *artifactID) { id.session = "\xc3" }},
		{"file invalid UTF-8", "FileName", func(id *artifactID) { id.file = "f\xfe" }},
		{"bare user prefix", "FileName", func(id *artifactID) { id.file = "user:" }},
		{"empty user", "UserID", func(id *artifactID) { id.user = "" }},
	} {
		id := valid
		tc.set(&id)
		cs := calls
		if tc.field != "FileName" {
			cs = append(slices.Clone(calls), listCall)
		}
		for _, l := range allLayouts {
			for _, c := range cs {
				t.Run(layoutNames[l]+"/"+tc.name+"/"+c.name, func(t *testing.T) {
					svc := newLayoutService(l)
					err := c.run(svc, id)
					if err == nil || !strings.Contains(err.Error(), tc.field) {
						t.Errorf("%s() = %v, want an error naming %s", c.name, err, tc.field)
					}
					if got := storedNames(svc); len(got) != 0 {
						t.Errorf("objects stored after a rejected call: %q", got)
					}
				})
			}
		}
	}

	// Short backslash filename rejected on every layout without storage calls.
	for _, l := range allLayouts {
		for _, c := range calls {
			t.Run(layoutNames[l]+"/file backslash/"+c.name, func(t *testing.T) {
				svc := newLayoutService(l)
				if err := c.run(svc, artifactID{"app", "u", "s", `a\b`}); err == nil {
					t.Errorf("%s(FileName=%q) succeeded, want error", c.name, `a\b`)
				}
				if got := storedNames(svc); len(got) != 0 {
					t.Errorf("objects stored after a rejected call: %q", got)
				}
			})
		}
	}

	// Names that are only unusual stay accepted.
	for _, id := range []artifactID{
		{"app", "...", "s", "f"},
		{"app", "u", ".a", "f"},
		{"app", "u", "s", "user:."},
		{"app", "u", "s", "user:.."},
	} {
		for _, l := range allLayouts {
			svc := newLayoutService(l)
			id.save(t, svc, "data")
			if got := id.load(t, svc, 0); got != "data" {
				t.Errorf("%s Load(%+v) = %q, want %q", layoutNames[l], id, got, "data")
			}
		}
	}
}

// TestSessionNamedUser checks that a session ID "user", whose objects share
// the path of user-scoped files, neither hides nor leaks either kind.
func TestSessionNamedUser(t *testing.T) {
	for _, l := range allLayouts {
		t.Run(layoutNames[l], func(t *testing.T) {
			svc := newLayoutService(l)
			sessionFile := artifactID{"app", "u", "user", "f"}
			userFile := artifactID{"app", "u", "user", "user:f"}
			sessionFile.save(t, svc, "session")
			userFile.save(t, svc, "user")

			if got := sessionFile.load(t, svc, 0); got != "session" {
				t.Errorf("Load(%+v) = %q, want %q", sessionFile, got, "session")
			}
			if got := userFile.load(t, svc, 0); got != "user" {
				t.Errorf("Load(%+v) = %q, want %q", userFile, got, "user")
			}
			if diff := cmp.Diff([]string{"f", "user:f"}, sessionFile.list(t, svc)); diff != "" {
				t.Errorf("List(session user) mismatch (-want +got):\n%s", diff)
			}
			other := artifactID{"app", "u", "other", ""}
			if diff := cmp.Diff([]string{"user:f"}, other.list(t, svc)); diff != "" {
				t.Errorf("List(session other) mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestNewListSkipsOtherNames checks that List under New reports only objects
// named in the escaped layout.
func TestNewListSkipsOtherNames(t *testing.T) {
	svc := newLayoutService(layoutEscaped)
	for _, name := range []string{
		"app/u/s/good/1",
		"app/u/s/a~1b/2",
		"app/u/s/nested/x/1",
		"app/u/s/deeper/2/1",
		"app/u/s/bad~2/1",
		"app/u/s/trailing~/1",
		"app/u/s/leading/01",
		"app/u/s/plus/+1",
		"app/u/s/minus/-1",
		"app/u/s/noversion/x",
		"app/u/s/user:fromsession/1",
		"app/u/s//1",
		"app/u/s/../1",
		"app/u/s/bad\xff/1",
		"app/u/user/user:ok/1",
		"app/u/user/user:deep/x/1",
		"app/u/user/user:bad~/1",
		"app/u/user/user:/1",
	} {
		putObject(t, svc, name, "data")
	}
	// "a~1b" decodes to "a/b", which no request accepts.
	want := []string{"good", "user:ok"}
	if diff := cmp.Diff(want, artifactID{"app", "u", "s", ""}.list(t, svc)); diff != "" {
		t.Errorf("List() mismatch (-want +got):\n%s", diff)
	}
}

func TestVersionsCanonicalOnly(t *testing.T) {
	for _, l := range allLayouts {
		t.Run(layoutNames[l], func(t *testing.T) {
			svc := newLayoutService(l)
			for _, v := range []string{"1", "01", "+2", "-3", "4x", "5"} {
				putObject(t, svc, "app/u/s/f/"+v, v)
			}
			id := artifactID{"app", "u", "s", "f"}
			if diff := cmp.Diff([]int64{1, 5}, id.versions(t, svc)); diff != "" {
				t.Errorf("Versions() mismatch (-want +got):\n%s", diff)
			}
			if got := id.save(t, svc, "new"); got != 6 {
				t.Errorf("Save() = version %d, want 6", got)
			}
		})
	}
}

// TestVersionsSorted checks that Versions returns versions in numeric order
// rather than in the lexicographic order Cloud Storage lists names in.
func TestVersionsSorted(t *testing.T) {
	for _, l := range allLayouts {
		t.Run(layoutNames[l], func(t *testing.T) {
			svc := newLayoutService(l)
			for _, v := range []string{"10", "2", "1"} {
				putObject(t, svc, "app/u/s/f/"+v, v)
			}
			resp, err := svc.Versions(t.Context(), &artifact.VersionsRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f"})
			if err != nil {
				t.Fatalf("Versions() failed: %v", err)
			}
			if diff := cmp.Diff([]int64{1, 2, 10}, resp.Versions); diff != "" {
				t.Errorf("Versions() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestConstructorLayouts checks that each constructor picks its layout.
func TestConstructorLayouts(t *testing.T) {
	opts := []option.ClientOption{option.WithEndpoint("http://localhost:0"), option.WithoutAuthentication()}
	for _, tc := range []struct {
		name string
		new  func(context.Context, string, ...option.ClientOption) (artifact.Service, error)
		want layout
	}{
		{"New", New, layoutEscaped},
		{"NewService", NewService, layoutLegacyRead},
		{"NewWithLegacyReadWrite", NewWithLegacyReadWrite, layoutLegacyReadWrite},
	} {
		svc, err := tc.new(t.Context(), "bucket", opts...)
		if err != nil {
			t.Fatalf("%s() failed: %v", tc.name, err)
		}
		gs := svc.(*gcsService)
		t.Cleanup(func() {
			if err := gs.storageClient.(*gcsClientWrapper).client.Close(); err != nil {
				t.Errorf("%s client.Close() failed: %v", tc.name, err)
			}
		})
		if got := gs.layout; got != tc.want {
			t.Errorf("%s() layout = %v, want %v", tc.name, got, tc.want)
		}
	}
}

// TestVersionsDirectChildrenOnly checks that an object nested below an
// artifact's prefix is not taken for one of its versions.
func TestVersionsDirectChildrenOnly(t *testing.T) {
	for _, l := range allLayouts {
		t.Run(layoutNames[l], func(t *testing.T) {
			svc := newLayoutService(l)
			putObject(t, svc, "app/u/s/f/1", "one")
			putObject(t, svc, "app/u/s/f/x/7", "nested")
			id := artifactID{"app", "u", "s", "f"}

			if diff := cmp.Diff([]int64{1}, id.versions(t, svc)); diff != "" {
				t.Errorf("Versions() mismatch (-want +got):\n%s", diff)
			}
			// The delimiter keeps Cloud Storage from listing every nested
			// object one by one.
			for _, q := range svc.bucket.(*fakeBucket).queries {
				if q.Delimiter != "/" {
					t.Errorf("version listing of %q has delimiter %q, want %q", q.Prefix, q.Delimiter, "/")
				}
			}
			if got := id.load(t, svc, 0); got != "one" {
				t.Errorf("Load(latest) = %q, want %q", got, "one")
			}
			if got := id.save(t, svc, "two"); got != 2 {
				t.Errorf("Save() = version %d, want 2", got)
			}
			if err := svc.Delete(t.Context(), &artifact.DeleteRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f"}); err != nil {
				t.Fatalf("Delete() failed: %v", err)
			}
			if diff := cmp.Diff([]string{"app/u/s/f/x/7"}, storedNames(svc)); diff != "" {
				t.Errorf("objects after Delete() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestDeleteAllPartialFailure checks that one failed deletion does not stop
// the others and that the error says how many versions were left.
func TestDeleteAllPartialFailure(t *testing.T) {
	svc := newLayoutService(layoutEscaped)
	id := artifactID{"app", "u", "s", "f"}
	for range 3 {
		id.save(t, svc, "data")
	}
	svc.bucket.(*fakeBucket).deleteErrs = map[string]error{"app/u/s/f/2": fs.ErrPermission}

	err := svc.Delete(t.Context(), &artifact.DeleteRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f"})
	if !errors.Is(err, fs.ErrPermission) || !strings.Contains(err.Error(), "1 of 3") {
		t.Errorf("Delete() = %v, want an error wrapping %v that names 1 of 3", err, fs.ErrPermission)
	}
	if diff := cmp.Diff([]string{"app/u/s/f/2"}, storedNames(svc)); diff != "" {
		t.Errorf("objects after Delete() mismatch (-want +got):\n%s", diff)
	}
}

// TestNegativeVersion checks that every layout answers a negative version with
// not-found without reading or deleting an object named "<prefix>-1".
func TestNegativeVersion(t *testing.T) {
	for _, l := range allLayouts {
		t.Run(layoutNames[l], func(t *testing.T) {
			svc := newLayoutService(l)
			putObject(t, svc, "app/u/s/f/-1", "odd")
			_, err := svc.Load(t.Context(), &artifact.LoadRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f", Version: -1})
			if !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("Load(-1) = %v, want %v", err, fs.ErrNotExist)
			}
			_, err = svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f", Version: -1})
			if !errors.Is(err, fs.ErrNotExist) {
				t.Errorf("GetArtifactVersion(-1) = %v, want %v", err, fs.ErrNotExist)
			}
			err = svc.Delete(t.Context(), &artifact.DeleteRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f", Version: -1})
			if !errors.Is(err, storage.ErrObjectNotExist) {
				t.Errorf("Delete(-1) = %v, want %v", err, storage.ErrObjectNotExist)
			}
			if diff := cmp.Diff([]string{"app/u/s/f/-1"}, storedNames(svc)); diff != "" {
				t.Errorf("object after Delete(-1) mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestVersionZeroFromZeroBasedADK checks interoperability when a 0-based ADK
// implementation (such as adk-python or ADK Go v2) has written "<prefix>/0":
// Versions reports [0], Load(0) and GetArtifactVersion(0) return version 0 as
// the latest, Save writes version 1, and Delete(0) deletes all versions
// including /0.
func TestVersionZeroFromZeroBasedADK(t *testing.T) {
	for _, l := range allLayouts {
		t.Run(layoutNames[l], func(t *testing.T) {
			svc := newLayoutService(l)
			id := artifactID{"app", "u", "s", "f"}
			putObject(t, svc, "app/u/s/f/0", "v0-data")

			if diff := cmp.Diff([]int64{0}, id.versions(t, svc)); diff != "" {
				t.Errorf("Versions() mismatch (-want +got):\n%s", diff)
			}
			if got := id.load(t, svc, 0); got != "v0-data" {
				t.Errorf("Load(0) = %q, want %q", got, "v0-data")
			}
			verResp, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
				AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file, Version: 0,
			})
			if err != nil {
				t.Fatalf("GetArtifactVersion(0) failed: %v", err)
			}
			if verResp.ArtifactVersion.Version != 0 || verResp.ArtifactVersion.CanonicalURI != "gs://bucket/app/u/s/f/0" {
				t.Errorf("GetArtifactVersion(0) = (version=%d, uri=%q), want (0, %q)", verResp.ArtifactVersion.Version, verResp.ArtifactVersion.CanonicalURI, "gs://bucket/app/u/s/f/0")
			}

			if got := id.save(t, svc, "v1-data"); got != 1 {
				t.Errorf("Save() = version %d, want 1", got)
			}
			if diff := cmp.Diff([]int64{0, 1}, id.versions(t, svc)); diff != "" {
				t.Errorf("Versions() after Save mismatch (-want +got):\n%s", diff)
			}
			if got := id.load(t, svc, 0); got != "v1-data" {
				t.Errorf("Load(0) after Save = %q, want %q", got, "v1-data")
			}

			if err := svc.Delete(t.Context(), &artifact.DeleteRequest{
				AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file, Version: 0,
			}); err != nil {
				t.Fatalf("Delete(0) failed: %v", err)
			}
			if got := storedNames(svc); len(got) != 0 {
				t.Errorf("objects after Delete(0) = %v, want empty", got)
			}

			// Also verify Delete(0) removes /0 when it is the sole version.
			putObject(t, svc, "app/u/s/f/0", "v0-only")
			if err := svc.Delete(t.Context(), &artifact.DeleteRequest{
				AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file, Version: 0,
			}); err != nil {
				t.Fatalf("Delete(0) with only /0 failed: %v", err)
			}
			if got := storedNames(svc); len(got) != 0 {
				t.Errorf("objects after Delete(0) with only /0 = %v, want empty", got)
			}
		})
	}
}

// TestErrorsOmitNames checks that Save and Load errors do not carry the
// filename or object name.
func TestErrorsOmitNames(t *testing.T) {
	const name = "private-file"
	for _, l := range allLayouts {
		svc := newLayoutService(l)
		fb := svc.bucket.(*fakeBucket)
		fb.closeErr = &googleapi.Error{Code: http.StatusPreconditionFailed}
		_, err := svc.Save(t.Context(), &artifact.SaveRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: name, Part: genai.NewPartFromText("x")})
		if err == nil || strings.Contains(err.Error(), name) {
			t.Errorf("%s: Save() = %v, want an error without the filename", layoutNames[l], err)
		}

		cancelled, cancel := context.WithCancel(t.Context())
		cancel()
		svc.sleep = sleepContext
		_, err = svc.Save(cancelled, &artifact.SaveRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: name, Part: genai.NewPartFromText("x")})
		if err == nil || strings.Contains(err.Error(), name) {
			t.Errorf("%s: Save(cancelled) = %v, want an error without the filename", layoutNames[l], err)
		}

		_, err = svc.Load(t.Context(), &artifact.LoadRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: name, Version: 3})
		if err == nil || strings.Contains(err.Error(), name) {
			t.Errorf("%s: Load(missing) = %v, want an error without the filename", layoutNames[l], err)
		}

		fb.closeErr = nil
		putObject(t, svc, "app/u/s/"+name+"/1", "data")
		fb.readerErr = errors.New("boom")
		_, err = svc.Load(t.Context(), &artifact.LoadRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: name, Version: 1})
		if err == nil || strings.Contains(err.Error(), name) {
			t.Errorf("%s: Load(reader error) = %v, want an error without the filename", layoutNames[l], err)
		}
	}
}

// TestFakeHonorsDelimiter pins the fake's listing to GCS semantics, since the
// version tests rely on it.
func TestFakeHonorsDelimiter(t *testing.T) {
	svc := newLayoutService(layoutEscaped)
	for _, name := range []string{"p/1", "p/a/1", "p/a/2", "q/1"} {
		putObject(t, svc, name, "data")
	}
	it := svc.bucket.objects(t.Context(), &storage.Query{Prefix: "p/", Delimiter: "/"})
	var got []string
	for {
		attrs, err := it.next()
		if errors.Is(err, iterator.Done) {
			break
		}
		if err != nil {
			t.Fatalf("next() failed: %v", err)
		}
		got = append(got, attrs.Name+"|"+attrs.Prefix)
	}
	slices.Sort(got)
	if diff := cmp.Diff([]string{"p/1|", "|p/a/"}, got); diff != "" {
		t.Errorf("listing mismatch (-want +got):\n%s", diff)
	}
}

// TestDeleteAllIgnoresAlreadyDeleted checks that Delete(all) treats an object
// already deleted concurrently (storage.ErrObjectNotExist, raw or wrapped) as
// deleted rather than reporting objects left.
func TestDeleteAllIgnoresAlreadyDeleted(t *testing.T) {
	svc := newLayoutService(layoutEscaped)
	id := artifactID{"app", "u", "s", "f"}
	for range 3 {
		id.save(t, svc, "data")
	}
	fb := svc.bucket.(*fakeBucket)
	fb.mu.Lock()
	fb.deleteErrs = map[string]error{
		"app/u/s/f/1": storage.ErrObjectNotExist,
		"app/u/s/f/2": fmt.Errorf("delete: %w", storage.ErrObjectNotExist),
	}
	fb.mu.Unlock()

	if err := svc.Delete(t.Context(), &artifact.DeleteRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f"}); err != nil {
		t.Fatalf("Delete(all) = %v, want nil when objects are already gone", err)
	}
	if diff := cmp.Diff([]string{"app/u/s/f/1", "app/u/s/f/2"}, storedNames(svc)); diff != "" {
		t.Errorf("objects after Delete(all) mismatch (-want +got):\n%s", diff)
	}
}

// TestSaveRejectsVersionOverflow checks that Save returns an error instead of
// overflowing int64 when the latest stored version is math.MaxInt64.
func TestSaveRejectsVersionOverflow(t *testing.T) {
	svc := newLayoutService(layoutEscaped)
	putObject(t, svc, fmt.Sprintf("app/u/s/distinctive.txt/%d", int64(math.MaxInt64)), "max")
	fb := svc.bucket.(*fakeBucket)
	fb.mu.Lock()
	beforeWrites := fb.closeCalls
	fb.mu.Unlock()

	_, err := svc.Save(t.Context(), &artifact.SaveRequest{
		AppName: "app", UserID: "u", SessionID: "s", FileName: "distinctive.txt",
		Part: genai.NewPartFromText("overflow"),
	})
	if err == nil {
		t.Fatal("Save() succeeded at math.MaxInt64, want an error")
	}
	if strings.Contains(err.Error(), "distinctive.txt") {
		t.Errorf("Save() err = %q, must not echo filename", err)
	}
	fb.mu.Lock()
	afterWrites := fb.closeCalls
	fb.mu.Unlock()
	if afterWrites != beforeWrites {
		t.Errorf("Save() performed %d writes at math.MaxInt64, want 0", afterWrites-beforeWrites)
	}
}

// TestLoadReaderNotExistMapsToErrNotExist checks that when an object disappears
// between attrs and newReaderAtGeneration (returning storage.ErrObjectNotExist,
// raw or wrapped), Load reports fs.ErrNotExist rather than an unmapped reader
// error, and that fakeObject.newReaderAtGeneration itself returns
// storage.ErrObjectNotExist on a missing object like the real client.
func TestLoadReaderNotExistMapsToErrNotExist(t *testing.T) {
	t.Run("missing fakeObject.newReaderAtGeneration returns storage.ErrObjectNotExist", func(t *testing.T) {
		svc := newLayoutService(layoutEscaped)
		if _, err := svc.bucket.object("app/u/s/missing/1").newReaderAtGeneration(t.Context(), 1); !errors.Is(err, storage.ErrObjectNotExist) {
			t.Errorf("newReaderAtGeneration(missing) = %v, want %v", err, storage.ErrObjectNotExist)
		}
	})

	for _, tc := range []struct {
		name    string
		err     error
		wantErr error
	}{
		{"raw not exist", storage.ErrObjectNotExist, fs.ErrNotExist},
		{"wrapped not exist", fmt.Errorf("%w: 404", storage.ErrObjectNotExist), fs.ErrNotExist},
		{"permission error preserved", fs.ErrPermission, fs.ErrPermission},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := newLayoutService(layoutEscaped)
			if _, err := svc.Save(t.Context(), saveReq()); err != nil {
				t.Fatalf("Save() failed: %v", err)
			}
			fb := svc.bucket.(*fakeBucket)
			fb.mu.Lock()
			fb.readerErr = tc.err
			fb.mu.Unlock()

			_, err := svc.Load(t.Context(), &artifact.LoadRequest{
				AppName: "app", UserID: "user", SessionID: "session", FileName: "file",
			})
			if !errors.Is(err, tc.wantErr) {
				t.Errorf("Load() = %v, want %v", err, tc.wantErr)
			}
		})
	}
}

// TestLoadPinnedToGeneration checks that fakeObject.newReaderAtGeneration
// honors the pinned generation (requiring gen > 0) and that Load pins its
// content read to the generation returned by attrs, mapping a mismatch to
// fs.ErrNotExist instead of returning a different object's bytes.
func TestLoadPinnedToGeneration(t *testing.T) {
	t.Run("fakeObject honors pinned generation", func(t *testing.T) {
		svc := newLayoutService(layoutEscaped)
		putObject(t, svc, "app/u/s/f/1", "gen1-body")
		obj := svc.bucket.object("app/u/s/f/1")
		attrs, err := obj.attrs(t.Context())
		if err != nil {
			t.Fatalf("attrs() failed: %v", err)
		}
		if attrs.Generation <= 0 {
			t.Fatalf("attrs.Generation = %d, want > 0", attrs.Generation)
		}

		r, err := obj.newReaderAtGeneration(t.Context(), attrs.Generation)
		if err != nil {
			t.Fatalf("newReaderAtGeneration(%d) failed: %v", attrs.Generation, err)
		}
		got, err := io.ReadAll(r)
		_ = r.Close()
		if err != nil || string(got) != "gen1-body" {
			t.Fatalf("read = (%q, %v), want (%q, nil)", got, err, "gen1-body")
		}

		if _, err := obj.newReaderAtGeneration(t.Context(), attrs.Generation+1); !errors.Is(err, storage.ErrObjectNotExist) {
			t.Errorf("newReaderAtGeneration(wrong gen) = %v, want %v", err, storage.ErrObjectNotExist)
		}
		for _, badGen := range []int64{0, -1} {
			if _, err := obj.newReaderAtGeneration(t.Context(), badGen); err == nil || errors.Is(err, storage.ErrObjectNotExist) {
				t.Errorf("newReaderAtGeneration(%d) = %v, want non-NotExist error", badGen, err)
			}
		}
	})

	t.Run("Load fails with fs.ErrNotExist when generation changes after attrs", func(t *testing.T) {
		for _, l := range allLayouts {
			t.Run(layoutNames[l], func(t *testing.T) {
				svc := newLayoutService(l)
				id := artifactID{"app", "u", "s", "f"}
				id.save(t, svc, "original")

				fb := svc.bucket.(*fakeBucket)
				fb.mu.Lock()
				fb.onAttrs = func(name string) {
					// Replace object between attrs and content read so its
					// generation changes.
					putObject(t, svc, name, "replaced-other-object")
				}
				fb.mu.Unlock()

				for _, ver := range []int64{0, 1} {
					if _, err := svc.Load(t.Context(), &artifact.LoadRequest{
						AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file, Version: ver,
					}); !errors.Is(err, fs.ErrNotExist) {
						t.Errorf("Load(%d) after generation change = %v, want %v", ver, err, fs.ErrNotExist)
					}
				}
			})
		}
	})

	t.Run("non-positive generation from attrs fails Load", func(t *testing.T) {
		for _, l := range allLayouts {
			for _, badGen := range []int64{0, -1} {
				t.Run(fmt.Sprintf("%s/gen=%d", layoutNames[l], badGen), func(t *testing.T) {
					svc := newLayoutService(l)
					id := artifactID{"app", "u", "s", "f"}
					id.save(t, svc, "body")

					fb := svc.bucket.(*fakeBucket)
					fb.mu.Lock()
					b := fb.blobs["app/u/s/f/1"]
					fb.mu.Unlock()
					b.mu.Lock()
					b.generation = badGen
					b.mu.Unlock()

					for _, ver := range []int64{0, 1} {
						_, err := svc.Load(t.Context(), &artifact.LoadRequest{
							AppName: id.app, UserID: id.user, SessionID: id.session, FileName: id.file, Version: ver,
						})
						if err == nil || errors.Is(err, fs.ErrNotExist) {
							t.Errorf("Load(%d, generation=%d) = %v, want non-NotExist error", ver, badGen, err)
						}
					}
				})
			}
		}
	})
}
