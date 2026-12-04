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

import (
	"reflect"

	"google.golang.org/genai"
)

// IsTextPart reports whether p becomes a text part when it is converted for a
// peer: it carries text, or it carries no content field at all. genai cannot
// tell Part{Text: ""} from an empty Part, so both count; a field that only
// qualifies content (Thought, ThoughtSignature, PartMetadata, VideoMetadata,
// MediaResolution) does not make a part content.
//
// p must be non-nil. IsTextPart only reads *p, so it is safe for concurrent
// use.
func IsTextPart(p *genai.Part) bool {
	return p.Text != "" || isContentless(p)
}

// isContentless reports whether p has no content field set. It names the
// fields that only qualify content, so that a content field genai adds later
// counts as content.
func isContentless(p *genai.Part) bool {
	c := *p
	c.Thought, c.ThoughtSignature, c.PartMetadata = false, nil, nil
	c.VideoMetadata, c.MediaResolution = nil, nil
	return reflect.ValueOf(c).IsZero()
}
