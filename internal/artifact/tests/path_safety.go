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

package tests

import (
	"errors"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/artifact"
)

// testArtifactService_PathSafety checks that unsafe app, user and session IDs
// are refused with artifact.ErrInputValidation, and that a refused call leaves
// the stored artifacts as they were.
func testArtifactService_PathSafety(t *testing.T, srv artifact.Service) {
	ctx := t.Context()

	for _, tc := range []struct {
		name string
		call func() error
		want string
	}{
		{
			name: "list with a reserved segment in the app name",
			call: func() error {
				_, err := srv.List(ctx, &artifact.ListRequest{AppName: "victim/users", UserID: "u", SessionID: "s"})
				return err
			},
			want: "app_name must not contain reserved path segments.",
		},
		{
			name: "list with a drive-qualified user ID",
			call: func() error {
				_, err := srv.List(ctx, &artifact.ListRequest{AppName: "app", UserID: "C:/absolute", SessionID: "s"})
				return err
			},
			want: "user_id must not be drive-qualified.",
		},
		{
			name: "save with a reserved segment in the session ID",
			call: func() error {
				_, err := srv.Save(ctx, &artifact.SaveRequest{
					AppName: "app", UserID: "u", SessionID: "victim/versions", FileName: "f.txt",
					Part: genai.NewPartFromText("data"),
				})
				return err
			},
			want: "session_id must not contain reserved path segments.",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.call()
			if !errors.Is(err, artifact.ErrInputValidation) {
				t.Fatalf("error = %v, want artifact.ErrInputValidation", err)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Errorf("error = %q, want it to contain %q", err.Error(), tc.want)
			}
		})
	}

	t.Run("refused calls leave storage unchanged", func(t *testing.T) {
		if _, err := srv.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: "u", SessionID: "s", FileName: "safe.txt",
			Part: genai.NewPartFromBytes([]byte("v1"), "text/plain"),
		}); err != nil {
			t.Fatalf("Save(safe.txt) failed: %v", err)
		}
		if _, err := srv.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: "u/sessions/s", SessionID: "s", FileName: "safe.txt",
			Part: genai.NewPartFromBytes([]byte("v2"), "text/plain"),
		}); !errors.Is(err, artifact.ErrInputValidation) {
			t.Errorf("Save(unsafe user ID) error = %v, want artifact.ErrInputValidation", err)
		}
		if err := srv.Delete(ctx, &artifact.DeleteRequest{
			AppName: "app", UserID: "u", SessionID: "../s", FileName: "safe.txt",
		}); !errors.Is(err, artifact.ErrInputValidation) {
			t.Errorf("Delete(unsafe session ID) error = %v, want artifact.ErrInputValidation", err)
		}

		loaded, err := srv.Load(ctx, &artifact.LoadRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "safe.txt"})
		if err != nil {
			t.Fatalf("Load(safe.txt) failed: %v", err)
		}
		if got := string(loaded.Part.InlineData.Data); got != "v1" {
			t.Errorf("Load(safe.txt) data = %q, want %q", got, "v1")
		}
		versions, err := srv.Versions(ctx, &artifact.VersionsRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "safe.txt"})
		if err != nil {
			t.Fatalf("Versions(safe.txt) failed: %v", err)
		}
		if diff := cmp.Diff([]int64{0}, versions.Versions); diff != "" {
			t.Errorf("Versions(safe.txt) mismatch (-want +got):\n%s", diff)
		}
	})
}
