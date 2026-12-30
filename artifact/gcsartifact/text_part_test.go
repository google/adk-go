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
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/artifact"
)

// TestTextPartRoundTrip checks that only a part saved as text comes back as
// text, and that the metadata key which marks it stays internal. adk-python's
// GcsArtifactService uses the same key, "adkIsText".
func TestTextPartRoundTrip(t *testing.T) {
	for _, tc := range []struct {
		name       string
		part       *genai.Part
		custom     map[string]any
		wantCustom map[string]any
	}{
		{"text", genai.NewPartFromText("hello, wörld"), nil, map[string]any{}},
		{"text with custom metadata", genai.NewPartFromText("hello"), map[string]any{"k": "v"}, map[string]any{"k": "v"}},
		{"text file saved as bytes", genai.NewPartFromBytes([]byte("hello"), "text/plain"), nil, map[string]any{}},
		{"reserved key is ignored", genai.NewPartFromBytes([]byte("hello"), "text/plain"), map[string]any{"adkIsText": "true"}, map[string]any{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			svc := newGCSServiceForTesting("text-part")
			if _, err := svc.Save(t.Context(), &artifact.SaveRequest{
				AppName: "app", UserID: "user", SessionID: "session", FileName: "notes.txt",
				Part: tc.part, CustomMetadata: tc.custom,
			}); err != nil {
				t.Fatalf("Save() error = %v", err)
			}
			loaded, err := svc.Load(t.Context(), &artifact.LoadRequest{
				AppName: "app", UserID: "user", SessionID: "session", FileName: "notes.txt",
			})
			if err != nil {
				t.Fatalf("Load() error = %v", err)
			}
			if diff := cmp.Diff(tc.part, loaded.Part); diff != "" {
				t.Errorf("Load() part mismatch (-want +got):\n%s", diff)
			}
			version, err := svc.GetArtifactVersion(t.Context(), &artifact.GetArtifactVersionRequest{
				AppName: "app", UserID: "user", SessionID: "session", FileName: "notes.txt",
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
