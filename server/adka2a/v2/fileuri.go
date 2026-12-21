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

package adka2a

import (
	"context"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/log"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/fileuriinternal"
	"google.golang.org/adk/v2/server/fileuri"
)

func init() {
	fileuriinternal.Warn = func(ctx context.Context, scheme string) {
		log.Warn(ctx, "A2A file URI denied by policy", "uri_scheme", scheme)
	}
}

// ToGenAIPartWithPolicy converts part like [ToGenAIPart], with policy (nil for
// the default) deciding which file URIs reach the model, as
// [fileuri.Policy.CheckPart] does. A custom [A2APartConverter] can call it for
// the parts it does not convert itself.
func ToGenAIPartWithPolicy(ctx context.Context, part *a2a.Part, policy *fileuri.Policy) (*genai.Part, error) {
	parts, err := toGenAIPartsUnchecked([]*a2a.Part{part})
	if err != nil {
		return nil, err
	}
	return policy.CheckPart(ctx, parts[0]), nil
}
