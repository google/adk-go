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

package artifact_test

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/artifact"
)

func TestInMemoryService_VersionsAscendingOrder(t *testing.T) {
	srv := artifact.InMemoryService()
	for range 4 {
		if _, err := srv.Save(t.Context(), &artifact.SaveRequest{
			AppName: "app", UserID: "u", SessionID: "s", FileName: "f.txt", Part: genai.NewPartFromText("data"),
		}); err != nil {
			t.Fatalf("Save() failed: %v", err)
		}
	}

	resp, err := srv.Versions(t.Context(), &artifact.VersionsRequest{
		AppName: "app", UserID: "u", SessionID: "s", FileName: "f.txt",
	})
	if err != nil {
		t.Fatalf("Versions() failed: %v", err)
	}
	if diff := cmp.Diff([]int64{0, 1, 2, 3}, resp.Versions); diff != "" {
		t.Errorf("Versions() mismatch (-want +got):\n%s", diff)
	}
}
