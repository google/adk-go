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

package toolinternal

import (
	"context"
	"slices"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
)

type lastContentKey struct{}

// WithLastContent returns ctx with the last content of req. The flow calls it
// before the tools process req, because a tool that appends a content would
// otherwise hide the function responses from the tools after it.
func WithLastContent(ctx agent.InvocationContext, req *model.LLMRequest) agent.InvocationContext {
	if len(req.Contents) == 0 {
		return ctx
	}
	return ctx.WithContext(context.WithValue(ctx, lastContentKey{}, req.Contents[len(req.Contents)-1]))
}

// FunctionResponses returns the responses of the tool called name that the
// model has not seen yet. They are in the last content of req, apart from the
// contents that tools appended since [WithLastContent]. When a tool has
// replaced that content, they are looked up in the last one.
func FunctionResponses(ctx context.Context, req *model.LLMRequest, name string) []*genai.FunctionResponse {
	if len(req.Contents) == 0 {
		return nil
	}
	content := req.Contents[len(req.Contents)-1]
	if last, ok := ctx.Value(lastContentKey{}).(*genai.Content); ok && slices.Contains(req.Contents, last) {
		content = last
	}
	return slices.DeleteFunc(utils.FunctionResponses(content), func(response *genai.FunctionResponse) bool {
		return response.Name != name
	})
}
