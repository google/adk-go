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
	"errors"
	"testing"

	"google.golang.org/genai"
)

func TestValidatePathSegment(t *testing.T) {
	testCases := []struct {
		name      string
		value     string
		fieldName string
		// want is the exact error text; empty means value is valid.
		want string
	}{
		{name: "plain", value: "app1", fieldName: "app_name"},
		{name: "slash allowed", value: "group/user123", fieldName: "user_id"},
		{name: "resource name", value: "projects/123/locations/us-central1/reasoningEngines/456", fieldName: "session_id"},
		{name: "backslash allowed", value: "back\\slash", fieldName: "user_id"},
		{name: "bare users", value: "users", fieldName: "user_id"},
		{name: "bare apps", value: "apps", fieldName: "app_name"},
		{name: "bare sessions", value: "sessions", fieldName: "session_id"},
		{name: "bare artifacts", value: "artifacts", fieldName: "app_name"},
		{name: "bare versions", value: "versions", fieldName: "user_id"},
		{name: "dot segment inside a path", value: "a/.", fieldName: "user_id"},
		{name: "dots inside a segment", value: "a..b/c", fieldName: "user_id"},
		{name: "colon after two letters", value: "ab:1", fieldName: "user_id"},
		{name: "colon after a digit", value: "1:a", fieldName: "user_id"},
		{name: "colon after an underscore", value: "_:x", fieldName: "user_id"},
		{name: "session named user", value: "user", fieldName: "session_id"},
		{name: "session under user", value: "user/x", fieldName: "session_id"},
		{name: "folded word without a slash", value: "seßions", fieldName: "user_id"},
		{name: "dotted capital I does not fold to i", value: "x/versİons", fieldName: "user_id"},
		{name: "empty", value: "", fieldName: "user_id", want: "user_id must not be empty."},
		{name: "null byte", value: "null\x00byte", fieldName: "app_name", want: "app_name must not contain null bytes."},
		{name: "null byte before leading slash", value: "/\x00", fieldName: "app_name", want: "app_name must not contain null bytes."},
		{name: "leading slash", value: "/leading/slash", fieldName: "app_name", want: "app_name must not be an absolute path or start with a slash."},
		{name: "leading backslash", value: "\\x", fieldName: "user_id", want: "user_id must not be an absolute path or start with a slash."},
		{name: "leading slash before traversal", value: "/..", fieldName: "app_name", want: "app_name must not be an absolute path or start with a slash."},
		{name: "drive letter", value: "C:x", fieldName: "user_id", want: "user_id must not be drive-qualified."},
		{name: "lower-case drive letter", value: "z:\\abs", fieldName: "session_id", want: "session_id must not be drive-qualified."},
		{name: "drive before traversal", value: "C:/..", fieldName: "app_name", want: "app_name must not be drive-qualified."},
		{name: "bare drive", value: "C:", fieldName: "user_id", want: "user_id must not be drive-qualified."},
		{name: "drive letter a", value: "a:1", fieldName: "user_id", want: "user_id must not be drive-qualified."},
		{name: "drive letter A", value: "A:1", fieldName: "user_id", want: "user_id must not be drive-qualified."},
		{name: "drive letter Z", value: "Z:1", fieldName: "user_id", want: "user_id must not be drive-qualified."},
		{name: "dot", value: ".", fieldName: "user_id", want: "user_id must not contain traversal segments."},
		{name: "dot dot", value: "..", fieldName: "user_id", want: "user_id must not contain traversal segments."},
		{name: "leading traversal", value: "../../etc", fieldName: "session_id", want: "session_id must not contain traversal segments."},
		{name: "trailing traversal", value: "a/..", fieldName: "user_id", want: "user_id must not contain traversal segments."},
		{name: "traversal between backslashes", value: "mixed/..\\separators", fieldName: "user_id", want: "user_id must not contain traversal segments."},
		{name: "traversal before reserved", value: "../apps", fieldName: "app_name", want: "app_name must not contain traversal segments."},
		{name: "reserved apps", value: "victim/apps", fieldName: "session_id", want: "session_id must not contain reserved path segments."},
		{name: "reserved upper case", value: "a/APPS/b", fieldName: "user_id", want: "user_id must not contain reserved path segments."},
		{name: "reserved users", value: "victim/users", fieldName: "app_name", want: "app_name must not contain reserved path segments."},
		{name: "reserved sessions", value: "victim/sessions/1", fieldName: "user_id", want: "user_id must not contain reserved path segments."},
		{name: "reserved artifacts", value: "victim/artifacts", fieldName: "session_id", want: "session_id must not contain reserved path segments."},
		{name: "reserved versions", value: "victim/versions", fieldName: "session_id", want: "session_id must not contain reserved path segments."},
		{name: "reserved between backslashes", value: "back\\users\\x", fieldName: "user_id", want: "user_id must not contain reserved path segments."},
		{name: "long s folds to s", value: "a/ſessions", fieldName: "user_id", want: "user_id must not contain reserved path segments."},
		{name: "sharp s folds to ss", value: "x/seßions", fieldName: "user_id", want: "user_id must not contain reserved path segments."},
		{name: "long s in users", value: "a/uſers", fieldName: "user_id", want: "user_id must not contain reserved path segments."},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			err := ValidatePathSegment(tc.value, tc.fieldName)
			if tc.want == "" {
				if err != nil {
					t.Fatalf("ValidatePathSegment() = %v, want nil", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("ValidatePathSegment() = nil, want %q", tc.want)
			}
			if !errors.Is(err, ErrInputValidation) {
				t.Errorf("errors.Is(%v, ErrInputValidation) = false, want true", err)
			}
			if err.Error() != tc.want {
				t.Errorf("ValidatePathSegment() error = %q, want %q", err.Error(), tc.want)
			}
		})
	}
}

// TestRequestValidate_PathSafetyAndSentinel checks that every Validate error
// wraps ErrInputValidation with its exact text, and that the app name, user ID
// and session ID are path-checked in that order.
func TestRequestValidate_PathSafetyAndSentinel(t *testing.T) {
	textPart := genai.NewPartFromText("data")
	testCases := []struct {
		name string
		req  Validator
		// want is the exact error text; empty means the request is valid.
		want string
	}{
		// Request errors wrap the sentinel with their exact text.
		{
			name: "save missing fields",
			req:  &SaveRequest{AppName: "app"},
			want: "invalid save request: missing required fields: UserID, SessionID, FileName, Part",
		},
		{
			name: "save unsupported part",
			req:  &SaveRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f", Part: genai.NewPartFromFunctionCall("fn", nil)},
			want: "invalid save request: Part.InlineData or Part.Text has to be set",
		},
		{
			name: "save reference part",
			req:  &SaveRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "f", Part: genai.NewPartFromURI("artifact://apps/app/users/u/sessions/s/artifacts/g/versions/1", "")},
			want: "invalid save request: Part.InlineData or Part.Text has to be set",
		},
		{
			name: "save file name with slash",
			req:  &SaveRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "a/b.txt", Part: textPart},
			want: "invalid name: filename cannot contain path separators",
		},
		{
			name: "load file name with backslash",
			req:  &LoadRequest{AppName: "app", UserID: "u", SessionID: "s", FileName: "a\\b.txt"},
			want: "invalid name: filename cannot contain path separators",
		},
		{
			name: "load missing fields",
			req:  &LoadRequest{},
			want: "invalid load request: missing required fields: AppName, UserID, SessionID, FileName",
		},
		{
			name: "delete missing fields",
			req:  &DeleteRequest{AppName: "app", FileName: "f"},
			want: "invalid delete request: missing required fields: UserID, SessionID",
		},
		{
			name: "list missing fields",
			req:  &ListRequest{},
			want: "invalid list request: missing required fields: AppName, UserID, SessionID",
		},
		{
			name: "versions missing fields",
			req:  &VersionsRequest{UserID: "u"},
			want: "invalid versions request: missing required fields: AppName, SessionID, FileName",
		},
		{
			name: "get artifact version missing fields",
			req:  &GetArtifactVersionRequest{AppName: "app", UserID: "u", SessionID: "s"},
			want: "invalid get artifact version request: missing required fields: FileName",
		},
		// Path checks run on the app name, user ID and session ID in that order.
		{
			name: "save app name checked first",
			req:  &SaveRequest{AppName: "/bad", UserID: "../bad", SessionID: "victim/apps", FileName: "f.txt", Part: textPart},
			want: "app_name must not be an absolute path or start with a slash.",
		},
		{
			name: "load user ID checked before session ID",
			req:  &LoadRequest{AppName: "ok", UserID: "C:/bad", SessionID: "../bad", FileName: "f.txt"},
			want: "user_id must not be drive-qualified.",
		},
		{
			name: "delete session ID checked",
			req:  &DeleteRequest{AppName: "ok", UserID: "ok", SessionID: "victim/versions", FileName: "f.txt"},
			want: "session_id must not contain reserved path segments.",
		},
		{
			name: "versions null byte in user ID",
			req:  &VersionsRequest{AppName: "ok", UserID: "u\x00", SessionID: "s", FileName: "f.txt"},
			want: "user_id must not contain null bytes.",
		},
		{
			name: "get artifact version traversal in session ID",
			req:  &GetArtifactVersionRequest{AppName: "ok", UserID: "u", SessionID: "..", FileName: "f.txt"},
			want: "session_id must not contain traversal segments.",
		},
		// List path-checks the session ID too.
		{
			name: "list traversal in session ID",
			req:  &ListRequest{AppName: "app", UserID: "u", SessionID: "../s"},
			want: "session_id must not contain traversal segments.",
		},
		{
			name: "list reserved segment in app name",
			req:  &ListRequest{AppName: "victim/users", UserID: "u", SessionID: "s"},
			want: "app_name must not contain reserved path segments.",
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.req.Validate()
			if tc.want == "" {
				if err != nil {
					t.Fatalf("Validate() = %v, want nil", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("Validate() = nil, want %q", tc.want)
			}
			if !errors.Is(err, ErrInputValidation) {
				t.Errorf("errors.Is(%v, ErrInputValidation) = false, want true", err)
			}
			if err.Error() != tc.want {
				t.Errorf("Validate() error = %q, want %q", err.Error(), tc.want)
			}
		})
	}
}
