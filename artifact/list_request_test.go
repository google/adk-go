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

package artifact

import (
	"testing"
)

// TestListRequest_Validate_EmptySessionID checks that an empty SessionID asks
// for user-scoped names only, while a request that also lacks another field
// still names SessionID among the missing fields.
func TestListRequest_Validate_EmptySessionID(t *testing.T) {
	testCases := []ValidatorTestCase{
		{
			name:    "empty SessionID lists user-scoped names",
			req:     &ListRequest{AppName: "MyApp", UserID: "user-123"},
			wantErr: false,
		},
		{
			name:       "empty SessionID and missing AppName",
			req:        &ListRequest{UserID: "user-123"},
			wantErr:    true,
			wantErrMsg: "invalid list request: missing required fields: AppName, SessionID",
		},
	}
	executeValidatorTestCases(t, "ListRequest", testCases)
}
