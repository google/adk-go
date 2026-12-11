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

package fileuriinternal

import (
	"context"

	"google.golang.org/genai"
)

// noWarnKey marks a context whose denials skip [Warn].
type noWarnKey struct{}

// CheckContent returns content, or a copy of it with each part replaced by
// check(ctx, part) where that returned a different part. content itself is
// never modified, and a nil content is returned as is. Callers pass a
// fileuri.Policy's CheckPart, which this package cannot import.
//
// It is for servers other than A2A: denials it reports skip [Warn], which logs
// through the a2a-go logger and, with no A2A logger in the context, through
// slog's default one, a process-wide sink library code must not write to.
func CheckContent(ctx context.Context, content *genai.Content, check func(context.Context, *genai.Part) *genai.Part) *genai.Content {
	if content == nil {
		return nil
	}
	ctx = context.WithValue(ctx, noWarnKey{}, true)
	var parts []*genai.Part
	for i, part := range content.Parts {
		checked := check(ctx, part)
		if checked == part && parts == nil {
			continue
		}
		if parts == nil {
			parts = make([]*genai.Part, i, len(content.Parts))
			copy(parts, content.Parts[:i])
		}
		parts = append(parts, checked)
	}
	if parts == nil {
		return content
	}
	c := *content
	c.Parts = parts
	return &c
}
