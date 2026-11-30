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
	"context"
	"errors"
	"fmt"
	"io/fs"
	"log"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/artifact"
)

// Saving the rewind marker as the newest version of an artifact removes it.
// The in-memory service then loads the artifact as not found, while the
// versions saved before the marker still load.
func ExampleNewRewindTombstone() {
	ctx := context.Background()
	svc := artifact.InMemoryService()

	for _, part := range []*genai.Part{genai.NewPartFromText("draft"), artifact.NewRewindTombstone()} {
		if _, err := svc.Save(ctx, &artifact.SaveRequest{
			AppName: "app", UserID: "alice", SessionID: "s1", FileName: "report.txt", Part: part,
		}); err != nil {
			log.Fatal(err)
		}
	}

	_, err := svc.Load(ctx, &artifact.LoadRequest{
		AppName: "app", UserID: "alice", SessionID: "s1", FileName: "report.txt",
	})
	fmt.Println("latest not found:", errors.Is(err, fs.ErrNotExist))

	first, err := svc.Load(ctx, &artifact.LoadRequest{
		AppName: "app", UserID: "alice", SessionID: "s1", FileName: "report.txt", Version: new(int64(0)),
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("version 0:", first.Part.Text)
	fmt.Println("marker:", artifact.IsRewindTombstone(artifact.NewRewindTombstone()))
	// Output:
	// latest not found: true
	// version 0: draft
	// marker: true
}
