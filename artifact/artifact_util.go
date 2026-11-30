// Copyright 2025 Google LLC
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
	"fmt"
	"reflect"
	"regexp"
	"strconv"
	"strings"

	"google.golang.org/genai"
)

// artifactURIScheme is the URI scheme used to reference one artifact from
// another.
const artifactURIScheme = "artifact://"

// parsedArtifactURI is the result of parsing an artifact reference URI. It is
// unexported: the artifact package is the only consumer today, and a v2 module
// treats an exported name as a permanent commitment, so it can be exported later
// if a caller outside the package appears.
type parsedArtifactURI struct {
	AppName string
	UserID  string
	// SessionID is empty for a user-scoped artifact reference.
	SessionID string
	FileName  string
	Version   int64
}

// The artifact layout uses "/" as a delimiter, so a segment must not contain
// one. adk-python allows slashes inside a segment via a reserved-segment
// lookahead that its language's regex supports; Go's regexp does not, so the
// segments here match [^/]+ and are intentionally stricter than adk-python. An
// app/user/session ID that itself contains "/" (accepted elsewhere, e.g. the
// canonical-URI encoding) therefore cannot be named in a reference URI.
var (
	sessionScopedArtifactURIRE = regexp.MustCompile(
		`^artifact://apps/([^/]+)/users/([^/]+)/sessions/([^/]+)/artifacts/(.+)/versions/([0-9]+)$`,
	)
	userScopedArtifactURIRE = regexp.MustCompile(
		`^artifact://apps/([^/]+)/users/([^/]+)/artifacts/(.+)/versions/([0-9]+)$`,
	)
)

// parseArtifactURI parses an artifact reference URI of the form
// "artifact://apps/{app}/users/{user}/sessions/{session}/artifacts/{file}/versions/{version}"
// or its user-scoped variant (without the sessions segment), where {version} is
// a non-negative integer. It reports whether uri was a well-formed artifact URI.
func parseArtifactURI(uri string) (parsedArtifactURI, bool) {
	if !strings.HasPrefix(uri, artifactURIScheme) {
		return parsedArtifactURI{}, false
	}

	if m := sessionScopedArtifactURIRE.FindStringSubmatch(uri); m != nil {
		version, err := strconv.ParseInt(m[5], 10, 64)
		if err != nil {
			return parsedArtifactURI{}, false
		}
		return parsedArtifactURI{
			AppName:   m[1],
			UserID:    m[2],
			SessionID: m[3],
			FileName:  m[4],
			Version:   version,
		}, true
	}

	if m := userScopedArtifactURIRE.FindStringSubmatch(uri); m != nil {
		version, err := strconv.ParseInt(m[4], 10, 64)
		if err != nil {
			return parsedArtifactURI{}, false
		}
		return parsedArtifactURI{
			AppName:  m[1],
			UserID:   m[2],
			FileName: m[3],
			Version:  version,
		}, true
	}

	return parsedArtifactURI{}, false
}

// buildArtifactURI constructs an artifact reference URI. If sessionID is empty,
// a user-scoped URI is constructed instead of a session-scoped one.
//
// The app, user, and session segments are not escaped, so a value containing
// "/" cannot be represented in a reference URI for the reason above. The file
// name is matched by "(.+)", and the "/versions/{version}" suffix is anchored
// at the end of the string, so a file name containing "/" round-trips through
// parseArtifactURI even though SaveRequest.Validate rejects a path separator in
// a file name. A name containing a newline does not round-trip, because "."
// does not match "\n", although validateFileName accepts such a name.
func buildArtifactURI(appName, userID, sessionID, fileName string, version int64) string {
	if sessionID == "" {
		return fmt.Sprintf("artifact://apps/%s/users/%s/artifacts/%s/versions/%d", appName, userID, fileName, version)
	}
	return fmt.Sprintf("artifact://apps/%s/users/%s/sessions/%s/artifacts/%s/versions/%d", appName, userID, sessionID, fileName, version)
}

// IsRewindTombstone reports whether part is the rewind marker: the part that
// [NewRewindTombstone] returns, which removes an artifact when it is saved as
// the artifact's newest version. It returns true exactly when part is
// non-nil, part.InlineData is non-nil with MIMEType ==
// "application/octet-stream", len(Data) == 0 (nil or empty slice),
// DisplayName == "", and every other field of genai.Part and genai.Blob is
// zero. An empty part of that media type that a caller saves is therefore a
// marker too.
//
// [InMemoryService] loads a version that holds the marker as not found, and
// earlier versions still load. The Cloud Storage service loads it as an empty
// part.
func IsRewindTombstone(part *genai.Part) bool {
	if part == nil || part.InlineData == nil {
		return false
	}
	blob := *part.InlineData
	if blob.MIMEType != rewindTombstoneMIMEType || len(blob.Data) != 0 {
		return false
	}
	// Data may be nil or empty: clonePart keeps an empty slice non-nil.
	blob.MIMEType, blob.Data = "", nil
	rest := *part
	rest.InlineData = nil
	return reflect.ValueOf(blob).IsZero() && reflect.ValueOf(rest).IsZero()
}

// rewindTombstoneMIMEType is the media type of the rewind marker.
const rewindTombstoneMIMEType = "application/octet-stream"

// NewRewindTombstone returns a new rewind marker: an empty inline-data part of
// type "application/octet-stream" that removes an artifact when it is saved as
// the artifact's newest version. The part is safe for the caller to store or
// modify. It returns a fresh part on each call that passes
// SaveRequest.Validate and that IsRewindTombstone accepts.
func NewRewindTombstone() *genai.Part {
	return &genai.Part{InlineData: &genai.Blob{MIMEType: rewindTombstoneMIMEType}}
}

// isArtifactRef reports whether part is an artifact reference, i.e. its
// FileData.FileURI starts with the "artifact://" scheme.
func isArtifactRef(part *genai.Part) bool {
	return part != nil && part.FileData != nil && strings.HasPrefix(part.FileData.FileURI, artifactURIScheme)
}

// validateArtifactReferenceScope ensures an artifact reference cannot escape the
// caller's app/user/session scope: parsed must belong to the same app and user
// as appName/userID, and if parsed is session-scoped, its session must match
// sessionID.
func validateArtifactReferenceScope(appName, userID, sessionID string, parsed parsedArtifactURI) error {
	if parsed.AppName != appName || parsed.UserID != userID {
		return fmt.Errorf("artifact reference must stay within the same app and user scope")
	}
	if parsed.SessionID != "" && parsed.SessionID != sessionID {
		return fmt.Errorf("session-scoped artifact reference must stay within the same session scope")
	}
	return nil
}
