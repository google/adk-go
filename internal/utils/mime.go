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

package utils

import "strings"

// IsGeminiInlineMIMEType reports whether Gemini accepts the normalized MIME
// type as inline data, as adk-python's _is_inline_mime_type_supported does.
func IsGeminiInlineMIMEType(mimeType string) bool {
	switch mimeType {
	case "image/svg", "image/svg+xml", "image/xml":
		return false
	case "application/pdf":
		return true
	}
	return strings.HasPrefix(mimeType, "image/") || strings.HasPrefix(mimeType, "audio/") || strings.HasPrefix(mimeType, "video/")
}

// IsTextLikeMIMEType reports whether the normalized MIME type is one
// adk-python decodes as text.
func IsTextLikeMIMEType(mimeType string) bool {
	if strings.HasPrefix(mimeType, "text/") {
		return true
	}
	switch mimeType {
	case "application/csv", "application/json", "application/svg+xml", "application/xml",
		"image/svg", "image/svg+xml", "image/xml":
		return true
	}
	return false
}
