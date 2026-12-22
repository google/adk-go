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
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"cloud.google.com/go/storage"
	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/artifact"
)

// seedObject writes an object under its literal name, bypassing Save, so tests
// can stage names Save would never produce.
func seedObject(t *testing.T, svc *gcsService, name, text string) {
	t.Helper()
	if err := writeArtifact(t.Context(), svc.bucket.object(name), genai.NewPartFromText(text), nil); err != nil {
		t.Fatalf("seeding %q failed: %v", name, err)
	}
}

// objectExists reports whether the fake bucket holds an object named name.
func objectExists(svc *gcsService, name string) bool {
	fb := svc.bucket.(*fakeBucket)
	fb.mu.Lock()
	b, ok := fb.blobs[name]
	fb.mu.Unlock()
	if !ok {
		return false
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.exists
}

// loadText loads an artifact and returns its content as a string.
func loadText(t *testing.T, svc artifact.Service, req *artifact.LoadRequest) string {
	t.Helper()
	resp, err := svc.Load(t.Context(), req)
	if err != nil {
		t.Fatalf("Load(%+v) failed: %v", req, err)
	}
	if resp.Part.InlineData != nil {
		return string(resp.Part.InlineData.Data)
	}
	return resp.Part.Text
}

func TestEscapeSegment(t *testing.T) {
	for _, tc := range []struct {
		in, want string
	}{
		{"", ""},
		{"travelbot", "travelbot"},
		{"alice@corp.com", "alice@corp.com"},
		{"a~b", "a~0b"},
		{"~01", "~001"},
		{"~1", "~01"},
		{"sales/john", "sales~1john"},
		{"sales//john", "sales~1~1john"},
		{"/tmp/x", "~1tmp~1x"},
		{"~/", "~0~1"},
		{"user:trips/rome.pdf", "user:trips~1rome.pdf"},
		{"projects/p/locations/l/reasoningEngines/1", "projects~1p~1locations~1l~1reasoningEngines~11"},
	} {
		got := escapeSegment(tc.in)
		if got != tc.want {
			t.Errorf("escapeSegment(%q) = %q, want %q", tc.in, got, tc.want)
		}
		if strings.Contains(got, "/") {
			t.Errorf("escapeSegment(%q) = %q, holds a /", tc.in, got)
		}
		back, ok := unescapeSegment(got)
		if !ok || back != tc.in {
			t.Errorf("unescapeSegment(%q) = (%q, %v), want (%q, true)", got, back, ok, tc.in)
		}
	}
}

func TestUnescapeSegment(t *testing.T) {
	for _, tc := range []struct {
		in     string
		want   string
		wantOK bool
	}{
		{in: "plain", want: "plain", wantOK: true},
		{in: "~0", want: "~", wantOK: true},
		{in: "~1", want: "/", wantOK: true},
		// A two-pass decoder that replaced "~0" first would yield "/".
		{in: "~01", want: "~1", wantOK: true},
		{in: "~00", want: "~0", wantOK: true},
		{in: "a~0b~1c", want: "a~b/c", wantOK: true},
		{in: "~"},
		{in: "a~"},
		{in: "a~0~"},
		{in: "~2"},
		{in: "~a"},
		{in: "~~"},
		{in: "sales~2john"},
		{in: "report~draft.pdf"},
	} {
		got, ok := unescapeSegment(tc.in)
		if ok != tc.wantOK || got != tc.want {
			t.Errorf("unescapeSegment(%q) = (%q, %v), want (%q, %v)", tc.in, got, ok, tc.want, tc.wantOK)
		}
	}
}

func TestParseVersion(t *testing.T) {
	for _, tc := range []struct {
		in     string
		want   int64
		wantOK bool
	}{
		{in: "0", want: 0, wantOK: true},
		{in: "7", want: 7, wantOK: true},
		{in: "10", want: 10, wantOK: true},
		{in: "9223372036854775807", want: 9223372036854775807, wantOK: true},
		{in: ""},
		{in: "01"},
		{in: "00"},
		{in: "+1"},
		{in: "-1"},
		{in: " 1"},
		{in: "1x"},
		{in: "x/0"},
		{in: "1/2"},
		{in: "9223372036854775808"},
		{in: "\u0661"}, // ARABIC-INDIC DIGIT ONE
	} {
		got, ok := parseVersion(tc.in)
		if ok != tc.wantOK || got != tc.want {
			t.Errorf("parseVersion(%q) = (%d, %v), want (%d, %v)", tc.in, got, ok, tc.want, tc.wantOK)
		}
	}
}

// TestDistinctOwnersGetDistinctObjects stores one file for each of the owners
// whose fields, joined with "/", used to give the same object name, and checks
// that each now lands on its own five-segment object.
func TestDistinctOwnersGetDistinctObjects(t *testing.T) {
	type owner struct{ app, user, session, file string }
	owners := []struct {
		owner
		wantName string
	}{
		{owner{"travelbot/sales", "john", "s1", "itinerary.pdf"}, "travelbot~1sales/john/s1/itinerary.pdf/0"},
		{owner{"travelbot", "sales/john", "s1", "itinerary.pdf"}, "travelbot/sales~1john/s1/itinerary.pdf/0"},
		{owner{"travelbot", "sales", "john/s1", "itinerary.pdf"}, "travelbot/sales/john~1s1/itinerary.pdf/0"},
		{owner{"travelbot", "sales", "john", "s1/itinerary.pdf"}, "travelbot/sales/john/s1~1itinerary.pdf/0"},
	}
	seen := map[string]bool{}
	for _, o := range owners {
		got := buildBlobName(o.app, o.user, o.session, o.file, 0)
		if got != o.wantName {
			t.Errorf("buildBlobName(%q, %q, %q, %q, 0) = %q, want %q", o.app, o.user, o.session, o.file, got, o.wantName)
		}
		if n := strings.Count(got, "/"); n != 4 {
			t.Errorf("buildBlobName(%+v) = %q has %d slashes, want 4", o.owner, got, n)
		}
		if seen[got] {
			t.Errorf("buildBlobName(%+v) = %q, shared with another owner", o.owner, got)
		}
		seen[got] = true
	}

	// The first three owners save and read through the service; the fourth
	// cannot, because artifact requests still reject a "/" in a filename.
	svc := newGCSServiceForTesting("bucket")
	for i, o := range owners[:3] {
		if _, err := svc.Save(t.Context(), &artifact.SaveRequest{
			AppName: o.app, UserID: o.user, SessionID: o.session, FileName: o.file,
			Part: genai.NewPartFromText(o.wantName),
		}); err != nil {
			t.Fatalf("Save(owner %d) failed: %v", i, err)
		}
	}
	for i, o := range owners[:3] {
		got := loadText(t, svc, &artifact.LoadRequest{AppName: o.app, UserID: o.user, SessionID: o.session, FileName: o.file})
		if got != o.wantName {
			t.Errorf("owner %d loaded %q, want its own content %q", i, got, o.wantName)
		}
		versions, err := svc.Versions(t.Context(), &artifact.VersionsRequest{AppName: o.app, UserID: o.user, SessionID: o.session, FileName: o.file})
		if err != nil {
			t.Fatalf("Versions(owner %d) failed: %v", i, err)
		}
		if diff := cmp.Diff([]int64{0}, versions.Versions); diff != "" {
			t.Errorf("Versions(owner %d) mismatch (-want +got):\n%s", i, diff)
		}
		if !objectExists(svc, o.wantName) {
			t.Errorf("owner %d: object %q does not exist", i, o.wantName)
		}
	}
	if _, err := svc.Save(t.Context(), &artifact.SaveRequest{
		AppName: owners[3].app, UserID: owners[3].user, SessionID: owners[3].session, FileName: owners[3].file,
		Part: genai.NewPartFromText("x"),
	}); err == nil {
		t.Error("Save(filename with /) succeeded, want an error")
	}
}

// TestRoundTripUnusualNames saves, lists, loads and deletes artifacts whose
// fields hold "~", repeated or leading "/", and escape-like text.
func TestRoundTripUnusualNames(t *testing.T) {
	for _, tc := range []struct {
		name                     string
		app, user, session, file string
		wantObject               string
	}{
		{"tilde digits", "app", "~01", "s", "~01", "app/~001/s/~001/0"},
		{"tilde in file", "app", "u", "s", "a~b", "app/u/s/a~0b/0"},
		{"double slash user", "app", "sales//john", "s", "f", "app/sales~1~1john/s/f/0"},
		{"leading slash session", "app", "u", "/tmp/x", "f", "app/u/~1tmp~1x/f/0"},
		{"user scoped tilde", "a/b", "u", "s", "user:~1", "a~1b/u/user/user:~01/0"},
		{"escaped looking user", "app", "sales~1john", "s", "f", "app/sales~01john/s/f/0"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := newGCSServiceForTesting("bucket")
			if _, err := svc.Save(t.Context(), &artifact.SaveRequest{
				AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file,
				Part: genai.NewPartFromText("data"),
			}); err != nil {
				t.Fatalf("Save() failed: %v", err)
			}
			if !objectExists(svc, tc.wantObject) {
				t.Errorf("object %q does not exist", tc.wantObject)
			}
			list, err := svc.List(t.Context(), &artifact.ListRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session})
			if err != nil {
				t.Fatalf("List() failed: %v", err)
			}
			if diff := cmp.Diff([]string{tc.file}, list.FileNames); diff != "" {
				t.Errorf("List() mismatch (-want +got):\n%s", diff)
			}
			if got := loadText(t, svc, &artifact.LoadRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file}); got != "data" {
				t.Errorf("Load() = %q, want %q", got, "data")
			}
			if err := svc.Delete(t.Context(), &artifact.DeleteRequest{AppName: tc.app, UserID: tc.user, SessionID: tc.session, FileName: tc.file}); err != nil {
				t.Fatalf("Delete() failed: %v", err)
			}
			if objectExists(svc, tc.wantObject) {
				t.Errorf("object %q still exists after Delete", tc.wantObject)
			}
		})
	}
}

// nameFields are the four fields that name an artifact.
type nameFields struct{ app, user, session, file string }

// nameOps calls every artifact.Service method with the given fields.
var nameOps = []struct {
	name     string
	usesFile bool
	call     func(t *testing.T, svc artifact.Service, f nameFields) error
}{
	{"Save", true, func(t *testing.T, svc artifact.Service, f nameFields) error {
		_, err := svc.Save(t.Context(), &artifact.SaveRequest{AppName: f.app, UserID: f.user, SessionID: f.session, FileName: f.file, Part: genai.NewPartFromText("x")})
		return err
	}},
	{"Load", true, func(t *testing.T, svc artifact.Service, f nameFields) error {
		_, err := svc.Load(t.Context(), &artifact.LoadRequest{AppName: f.app, UserID: f.user, SessionID: f.session, FileName: f.file})
		return err
	}},
	{"Load version", true, func(t *testing.T, svc artifact.Service, f nameFields) error {
		_, err := svc.Load(t.Context(), &artifact.LoadRequest{AppName: f.app, UserID: f.user, SessionID: f.session, FileName: f.file, Version: new(int64(0))})
		return err
	}},
	{"Delete", true, func(t *testing.T, svc artifact.Service, f nameFields) error {
		return svc.Delete(t.Context(), &artifact.DeleteRequest{AppName: f.app, UserID: f.user, SessionID: f.session, FileName: f.file})
	}},
	{"Delete version", true, func(t *testing.T, svc artifact.Service, f nameFields) error {
		return svc.Delete(t.Context(), &artifact.DeleteRequest{AppName: f.app, UserID: f.user, SessionID: f.session, FileName: f.file, Version: new(int64(0))})
	}},
	{"Versions", true, func(t *testing.T, svc artifact.Service, f nameFields) error {
		_, err := svc.Versions(t.Context(), &artifact.VersionsRequest{AppName: f.app, UserID: f.user, SessionID: f.session, FileName: f.file})
		return err
	}},
	{"GetArtifactVersion", true, func(t *testing.T, svc artifact.Service, f nameFields) error {
		_, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{AppName: f.app, UserID: f.user, SessionID: f.session, FileName: f.file})
		return err
	}},
	{"GetArtifactVersion version", true, func(t *testing.T, svc artifact.Service, f nameFields) error {
		_, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{AppName: f.app, UserID: f.user, SessionID: f.session, FileName: f.file, Version: new(int64(0))})
		return err
	}},
	{"List", false, func(t *testing.T, svc artifact.Service, f nameFields) error {
		_, err := svc.List(t.Context(), &artifact.ListRequest{AppName: f.app, UserID: f.user, SessionID: f.session})
		return err
	}},
}

// TestNameValidation checks that every operation rejects field values that
// have no unambiguous object name, before making any storage call.
func TestNameValidation(t *testing.T) {
	valid := nameFields{"app", "user", "session", "file"}
	cases := []struct {
		name string
		edit func(*nameFields)
	}{
		{"empty app", func(f *nameFields) { f.app = "" }},
		{"dot app", func(f *nameFields) { f.app = "." }},
		{"dot dot app", func(f *nameFields) { f.app = ".." }},
		{"invalid UTF-8 app", func(f *nameFields) { f.app = "a\xffb" }},
		{"empty user", func(f *nameFields) { f.user = "" }},
		{"dot user", func(f *nameFields) { f.user = "." }},
		{"dot dot user", func(f *nameFields) { f.user = ".." }},
		{"invalid UTF-8 user", func(f *nameFields) { f.user = "\xc3" }},
		{"empty session", func(f *nameFields) { f.session = "" }},
		{"dot session", func(f *nameFields) { f.session = "." }},
		{"dot dot session", func(f *nameFields) { f.session = ".." }},
		{"invalid UTF-8 session", func(f *nameFields) { f.session = "\xed\xa0\x80" }},
		{"empty file", func(f *nameFields) { f.file = "" }},
		{"dot file", func(f *nameFields) { f.file = "." }},
		{"dot dot file", func(f *nameFields) { f.file = ".." }},
		{"invalid UTF-8 file", func(f *nameFields) { f.file = "f\xff" }},
		{"bare user prefix file", func(f *nameFields) { f.file = "user:" }},
		{"dot session on user file", func(f *nameFields) { f.session, f.file = ".", "user:f" }},
	}
	for _, op := range nameOps {
		for _, tc := range cases {
			f := valid
			tc.edit(&f)
			if !op.usesFile && f.file != valid.file {
				continue
			}
			t.Run(op.name+"/"+tc.name, func(t *testing.T) {
				svc := newGCSServiceForTesting("bucket")
				if err := op.call(t, svc, f); err == nil {
					t.Fatal("got nil error, want a validation error")
				}
				fb := svc.bucket.(*fakeBucket)
				fb.mu.Lock()
				defer fb.mu.Unlock()
				if fb.listCalls != 0 || len(fb.blobs) != 0 {
					t.Errorf("storage was called: %d listings, %d object handles", fb.listCalls, len(fb.blobs))
				}
			})
		}
	}
}

// TestSessionNamedUser checks that a session whose ID is "user" shares no
// file with the user-scoped files of the same user.
func TestSessionNamedUser(t *testing.T) {
	svc := newGCSServiceForTesting("bucket")
	for _, file := range []string{"f", "user:f"} {
		if _, err := svc.Save(t.Context(), &artifact.SaveRequest{
			AppName: "app", UserID: "u", SessionID: "user", FileName: file, Part: genai.NewPartFromText(file),
		}); err != nil {
			t.Fatalf("Save(%q) failed: %v", file, err)
		}
	}
	for _, file := range []string{"f", "user:f"} {
		if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "u", SessionID: "user", FileName: file}); got != file {
			t.Errorf("Load(%q) = %q, want %q", file, got, file)
		}
	}
	for _, tc := range []struct {
		session string
		want    []string
	}{
		{"user", []string{"f", "user:f"}},
		{"other", []string{"user:f"}},
	} {
		list, err := svc.List(t.Context(), &artifact.ListRequest{AppName: "app", UserID: "u", SessionID: tc.session})
		if err != nil {
			t.Fatalf("List(%q) failed: %v", tc.session, err)
		}
		if diff := cmp.Diff(tc.want, list.FileNames); diff != "" {
			t.Errorf("List(%q) mismatch (-want +got):\n%s", tc.session, diff)
		}
	}
}

// TestListSkipsObjectsNotNamedBySave checks that List returns only objects
// named the way Save names them.
func TestListSkipsObjectsNotNamedBySave(t *testing.T) {
	svc := newGCSServiceForTesting("bucket")
	for _, name := range []string{
		"app/u/s/plain/0",
		"app/u/s/a~0b/3",
		"app/u/s/a~1b/0",
		"app/u/s/bad~2escape/0",
		"app/u/s/trailing~/0",
		"app/u/s/nested/f/0",
		"app/u/s/deep/1/0",
		"app/u/s/leading-zero/01",
		"app/u/s/plus/+1",
		"app/u/s/minus/-1",
		"app/u/s/word/latest",
		"app/u/s/user:private/0",
		"app/u/s/user~0x/0",
		"app/u/user/user:prefs/0",
		"app/u/user/user:bad~/0",
		"app/u/user/user:deep/x/0",
		"app/u/s2/other/0",
		"app/u/s//0",
		"app/u/s/./0",
		"app/u/s/../0",
		"app/u/s/bad\xffutf8/0",
		"app/u/user/user:/0",
	} {
		seedObject(t, svc, name, name)
	}
	list, err := svc.List(t.Context(), &artifact.ListRequest{AppName: "app", UserID: "u", SessionID: "s"})
	if err != nil {
		t.Fatalf("List() failed: %v", err)
	}
	// "app/u/s/a~1b/0" decodes to "a/b", a filename no request accepts.
	want := []string{"a~b", "plain", "user:prefs", "user~x"}
	if diff := cmp.Diff(want, list.FileNames); diff != "" {
		t.Errorf("List() mismatch (-want +got):\n%s", diff)
	}
}

// TestVersionsCountsOnlyDirectChildren checks that objects nested below an
// artifact's prefix, or with a version that is not canonical, are not counted
// as its versions by Versions, Save, latest Load or Delete.
func TestVersionsCountsOnlyDirectChildren(t *testing.T) {
	svc := newGCSServiceForTesting("bucket")
	foreign := []string{
		"app/u/s/f/x/0",
		"app/u/s/f/9/9",
		"app/u/s/f/01",
		"app/u/s/f/+1",
		"app/u/s/f/-1",
	}
	for _, name := range append([]string{"app/u/s/f/0", "app/u/s/f/2"}, foreign...) {
		seedObject(t, svc, name, name)
	}
	req := &artifact.VersionsRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f"}

	versions, err := svc.Versions(t.Context(), req)
	if err != nil {
		t.Fatalf("Versions() failed: %v", err)
	}
	if diff := cmp.Diff([]int64{0, 2}, versions.Versions); diff != "" {
		t.Errorf("Versions() mismatch (-want +got):\n%s", diff)
	}
	if got := loadText(t, svc, &artifact.LoadRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f"}); got != "app/u/s/f/2" {
		t.Errorf("Load(latest) = %q, want app/u/s/f/2", got)
	}
	saved, err := svc.Save(t.Context(), &artifact.SaveRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f", Part: genai.NewPartFromText("v3")})
	if err != nil {
		t.Fatalf("Save() failed: %v", err)
	}
	if saved.Version != 3 {
		t.Errorf("Save() version = %d, want 3", saved.Version)
	}
	if err := svc.Delete(t.Context(), &artifact.DeleteRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f"}); err != nil {
		t.Fatalf("Delete() failed: %v", err)
	}
	for _, name := range []string{"app/u/s/f/0", "app/u/s/f/2", "app/u/s/f/3"} {
		if objectExists(svc, name) {
			t.Errorf("Delete() left version %q", name)
		}
	}
	for _, name := range foreign {
		if !objectExists(svc, name) {
			t.Errorf("Delete() removed %q, which is not a version of the artifact", name)
		}
	}
}

// TestDeleteAllReportsObjectsLeft checks that deleting every version keeps
// going after one delete fails and reports how many were left, without naming
// any object.
func TestDeleteAllReportsObjectsLeft(t *testing.T) {
	svc := newGCSServiceForTesting("bucket")
	for range 3 {
		if _, err := svc.Save(t.Context(), saveReq()); err != nil {
			t.Fatalf("Save() failed: %v", err)
		}
	}
	injected := errors.New("injected failure")
	fb := svc.bucket.(*fakeBucket)
	fb.mu.Lock()
	fb.deleteErrs = map[string]error{buildBlobName("app", "user", "session", "file", 1): injected}
	fb.mu.Unlock()

	err := svc.Delete(t.Context(), &artifact.DeleteRequest{AppName: "app", UserID: "user", SessionID: "session", FileName: "file"})
	if !errors.Is(err, injected) {
		t.Fatalf("Delete() = %v, want it to wrap the delete failure", err)
	}
	if !strings.Contains(err.Error(), "1 of 3") {
		t.Errorf("Delete() = %q, want it to report 1 of 3 objects left", err)
	}
	if strings.Contains(err.Error(), "app/user") {
		t.Errorf("Delete() = %q, names an object", err)
	}
	versions, err := svc.Versions(t.Context(), &artifact.VersionsRequest{AppName: "app", UserID: "user", SessionID: "session", FileName: "file"})
	if err != nil {
		t.Fatalf("Versions() failed: %v", err)
	}
	if diff := cmp.Diff([]int64{1}, versions.Versions); diff != "" {
		t.Errorf("versions left mismatch (-want +got):\n%s", diff)
	}
}

// TestVersionsSorted checks that Versions returns versions in ascending order
// whatever order the listing returns them in.
func TestVersionsSorted(t *testing.T) {
	svc := newGCSServiceForTesting("bucket")
	for _, v := range []string{"10", "2", "0", "7", "3", "11"} {
		seedObject(t, svc, "app/u/s/f/"+v, v)
	}
	versions, err := svc.Versions(t.Context(), &artifact.VersionsRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f"})
	if err != nil {
		t.Fatalf("Versions() failed: %v", err)
	}
	if diff := cmp.Diff([]int64{0, 2, 3, 7, 10, 11}, versions.Versions); diff != "" {
		t.Errorf("Versions() mismatch (-want +got):\n%s", diff)
	}
}

// TestNegativeVersionMakesNoStorageCall checks that a negative version is not
// found without touching the object it would name, which is not a version.
func TestNegativeVersionMakesNoStorageCall(t *testing.T) {
	svc := newGCSServiceForTesting("bucket")
	seedObject(t, svc, "app/u/s/f/-1", "not a version")
	v := new(int64(-1))
	if _, err := svc.Load(t.Context(), &artifact.LoadRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f", Version: v}); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("Load(-1) = %v, want %v", err, fs.ErrNotExist)
	}
	if _, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f", Version: v}); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("GetArtifactVersion(-1) = %v, want %v", err, fs.ErrNotExist)
	}
	if err := svc.Delete(t.Context(), &artifact.DeleteRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f", Version: v}); !errors.Is(err, storage.ErrObjectNotExist) {
		t.Errorf("Delete(-1) = %v, want %v", err, storage.ErrObjectNotExist)
	}
	if !objectExists(svc, "app/u/s/f/-1") {
		t.Error("Delete(-1) removed an object that is not a version")
	}
}

// TestObjectNameVectors runs the shared, language-neutral test vectors in
// testdata/object_names.json covering segment escaping, decoding rejections,
// field validation and the stage 2 tilde guard.
func TestObjectNameVectors(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("testdata", "object_names.json"))
	if err != nil {
		t.Fatalf("reading test vectors failed: %v", err)
	}
	var vectors struct {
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
	if err := json.Unmarshal(raw, &vectors); err != nil {
		t.Fatalf("parsing test vectors failed: %v", err)
	}
	if len(vectors.Escape) == 0 || len(vectors.DecodeReject) == 0 || len(vectors.FieldReject) == 0 || len(vectors.Guard) == 0 {
		t.Fatalf("incomplete test vectors: escape=%d decode_reject=%d field_reject=%d guard=%d",
			len(vectors.Escape), len(vectors.DecodeReject), len(vectors.FieldReject), len(vectors.Guard))
	}

	t.Run("escape", func(t *testing.T) {
		for _, tc := range vectors.Escape {
			got := escapeSegment(tc.Raw)
			if got != tc.Escaped {
				t.Errorf("escapeSegment(%q) = %q, want %q", tc.Raw, got, tc.Escaped)
			}
			if strings.Contains(got, "/") {
				t.Errorf("escapeSegment(%q) = %q, contains /", tc.Raw, got)
			}
			back, ok := unescapeSegment(got)
			if !ok || back != tc.Raw {
				t.Errorf("unescapeSegment(%q) = (%q, %v), want (%q, true)", got, back, ok, tc.Raw)
			}
		}
	})

	t.Run("decode_reject", func(t *testing.T) {
		for _, in := range vectors.DecodeReject {
			if got, ok := unescapeSegment(in); ok || got != "" {
				t.Errorf("unescapeSegment(%q) = (%q, %v), want (\"\", false)", in, got, ok)
			}
		}
	})

	t.Run("field_reject", func(t *testing.T) {
		valid := nameFields{"app", "user", "session", "file"}
		for _, tc := range vectors.FieldReject {
			f := valid
			switch tc.Field {
			case "app":
				f.app = tc.Value
			case "user":
				f.user = tc.Value
			case "session":
				f.session = tc.Value
			case "file":
				f.file = tc.Value
			default:
				t.Fatalf("unknown field %q in field_reject", tc.Field)
			}
			for _, op := range nameOps {
				if !op.usesFile && tc.Field == "file" {
					continue
				}
				svc := newGCSServiceForTesting("bucket")
				if err := op.call(t, svc, f); err == nil {
					t.Errorf("%s(%s=%q): got nil error, want rejection", op.name, tc.Field, tc.Value)
				}
				fb := svc.bucket.(*fakeBucket)
				fb.mu.Lock()
				calls, objs := fb.listCalls, len(fb.blobs)
				fb.mu.Unlock()
				if calls != 0 || objs != 0 {
					t.Errorf("%s(%s=%q): storage was called (%d listings, %d handles)", op.name, tc.Field, tc.Value, calls, objs)
				}
			}
		}
	})

	t.Run("guard", func(t *testing.T) {
		stage2 := newLayoutServiceForTesting(layoutLegacyRead)
		for _, tc := range vectors.Guard {
			t.Run(tc.Name, func(t *testing.T) {
				gotFallback := !stage2.skipLegacyForArtifact(tc.App, tc.User, tc.Session, tc.File)
				if gotFallback != tc.LegacyFallback {
					t.Errorf("legacy fallback = %v, want %v", gotFallback, tc.LegacyFallback)
				}
				escaped := buildBlobNamePrefix(escapeSegment, tc.App, tc.User, tc.Session, tc.File)
				legacy := buildBlobNamePrefix(keepSegment, tc.App, tc.User, tc.Session, tc.File)
				want := []string{escaped}
				if legacy != escaped && tc.LegacyFallback {
					want = append(want, legacy)
				}
				if diff := cmp.Diff(want, stage2.artifactPrefixes(tc.App, tc.User, tc.Session, tc.File)); diff != "" {
					t.Errorf("stage 2 artifactPrefixes mismatch (-want +got):\n%s", diff)
				}
			})
		}
	})
}

// TestDeleteAllIgnoresAlreadyDeleted checks that Delete(all) treats an object
// already deleted concurrently (storage.ErrObjectNotExist, raw or wrapped) as
// deleted rather than reporting objects left.
func TestDeleteAllIgnoresAlreadyDeleted(t *testing.T) {
	svc := newGCSServiceForTesting("bucket")
	for range 3 {
		if _, err := svc.Save(t.Context(), saveReq()); err != nil {
			t.Fatalf("Save() failed: %v", err)
		}
	}
	fb := svc.bucket.(*fakeBucket)
	fb.mu.Lock()
	fb.deleteErrs = map[string]error{
		buildBlobName("app", "user", "session", "file", 0): storage.ErrObjectNotExist,
		buildBlobName("app", "user", "session", "file", 1): fmt.Errorf("delete: %w", storage.ErrObjectNotExist),
	}
	fb.mu.Unlock()

	if err := svc.Delete(t.Context(), &artifact.DeleteRequest{AppName: "app", UserID: "user", SessionID: "session", FileName: "file"}); err != nil {
		t.Fatalf("Delete(all) = %v, want nil when objects are already gone", err)
	}
	if objectExists(svc, buildBlobName("app", "user", "session", "file", 2)) {
		t.Error("Delete(all) left version 2")
	}
}

// TestSaveRejectsVersionOverflow checks that Save returns an error instead of
// overflowing int64 when the latest stored version is math.MaxInt64.
func TestSaveRejectsVersionOverflow(t *testing.T) {
	svc := newGCSServiceForTesting("bucket")
	seedObject(t, svc, fmt.Sprintf("app/u/s/distinctive.txt/%d", int64(math.MaxInt64)), "max")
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
	if !strings.Contains(err.Error(), "maximum version number") {
		t.Errorf("Save() err = %q, want it to name the maximum version number shape", err)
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
// or is replaced (generation mismatch) between attrs and newReaderAt (returning
// storage.ErrObjectNotExist, raw or wrapped), Load reports fs.ErrNotExist
// rather than an unmapped reader error, and that fakeObject.newReaderAt honors
// the pinned positive generation like the real client.
func TestLoadReaderNotExistMapsToErrNotExist(t *testing.T) {
	t.Run("missing fakeObject.newReaderAt returns storage.ErrObjectNotExist", func(t *testing.T) {
		svc := newGCSServiceForTesting("bucket")
		if _, err := svc.bucket.object("app/u/s/missing/0").newReaderAt(t.Context(), 1); !errors.Is(err, storage.ErrObjectNotExist) {
			t.Errorf("newReaderAt(missing) = %v, want %v", err, storage.ErrObjectNotExist)
		}
	})

	t.Run("fakeObject.newReaderAt checks generation", func(t *testing.T) {
		svc := newGCSServiceForTesting("bucket")
		seedObject(t, svc, "app/u/s/f/0", "v0")
		obj := svc.bucket.object("app/u/s/f/0")
		attrs, err := obj.attrs(t.Context())
		if err != nil {
			t.Fatalf("attrs() failed: %v", err)
		}
		if attrs.Generation <= 0 {
			t.Fatalf("attrs.Generation = %d, want > 0", attrs.Generation)
		}
		if _, err := obj.newReaderAt(t.Context(), attrs.Generation+1); !errors.Is(err, storage.ErrObjectNotExist) {
			t.Errorf("newReaderAt(wrong gen) = %v, want %v", err, storage.ErrObjectNotExist)
		}
		for _, badGen := range []int64{0, -1} {
			err := func() error {
				_, err := obj.newReaderAt(t.Context(), badGen)
				return err
			}()
			if err == nil || errors.Is(err, storage.ErrObjectNotExist) {
				t.Errorf("newReaderAt(%d) = %v, want non-NotExist error", badGen, err)
			}
		}
	})

	t.Run("object replaced between attrs and read returns fs.ErrNotExist", func(t *testing.T) {
		svc := newGCSServiceForTesting("bucket")
		if _, err := svc.Save(t.Context(), saveReq()); err != nil {
			t.Fatalf("Save() failed: %v", err)
		}
		fb := svc.bucket.(*fakeBucket)
		fb.mu.Lock()
		fb.afterAttrs = func(name string) {
			seedObject(t, svc, name, "replaced content")
		}
		fb.mu.Unlock()

		_, err := svc.Load(t.Context(), &artifact.LoadRequest{
			AppName: "app", UserID: "user", SessionID: "session", FileName: "file",
		})
		if !errors.Is(err, fs.ErrNotExist) {
			t.Errorf("Load(replaced) = %v, want %v", err, fs.ErrNotExist)
		}
	})

	t.Run("non-positive generation from attrs fails Load", func(t *testing.T) {
		svc := newGCSServiceForTesting("bucket")
		if _, err := svc.Save(t.Context(), saveReq()); err != nil {
			t.Fatalf("Save() failed: %v", err)
		}
		name := buildBlobName("app", "user", "session", "file", 0)
		fb := svc.bucket.(*fakeBucket)
		fb.mu.Lock()
		b := fb.blobs[name]
		fb.mu.Unlock()
		b.mu.Lock()
		b.generation = 0
		b.mu.Unlock()

		_, err := svc.Load(t.Context(), &artifact.LoadRequest{
			AppName: "app", UserID: "user", SessionID: "session", FileName: "file",
		})
		if err == nil || errors.Is(err, fs.ErrNotExist) {
			t.Errorf("Load(generation=0) = %v, want non-NotExist error", err)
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
			svc := newGCSServiceForTesting("bucket")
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
