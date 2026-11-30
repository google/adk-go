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

	"google.golang.org/adk/v2/artifact"
)

func ExampleValidatePathSegment() {
	for _, id := range []string{"alice", "team/alice", "../escape", "C:temp", "team/users/alice"} {
		fmt.Printf("%q: %v\n", id, artifact.ValidatePathSegment(id, "user_id"))
	}
	// Output:
	// "alice": <nil>
	// "team/alice": <nil>
	// "../escape": user_id must not contain traversal segments.
	// "C:temp": user_id must not be drive-qualified.
	// "team/users/alice": user_id must not contain reserved path segments.
}

// The services check every request before they touch storage. errors.Is with
// ErrInputValidation tells a request the caller must fix from an artifact
// that does not exist.
func ExampleErrInputValidation() {
	ctx := context.Background()
	svc := artifact.InMemoryService()

	for _, sessionID := range []string{"../s2", "s1"} {
		_, err := svc.Load(ctx, &artifact.LoadRequest{
			AppName: "app", UserID: "alice", SessionID: sessionID, FileName: "report.txt",
		})
		switch {
		case errors.Is(err, artifact.ErrInputValidation):
			fmt.Printf("session %q: invalid input: %v\n", sessionID, err)
		case errors.Is(err, fs.ErrNotExist):
			fmt.Printf("session %q: not found\n", sessionID)
		}
	}
	// Output:
	// session "../s2": invalid input: request validation failed: session_id must not contain traversal segments.
	// session "s1": not found
}
