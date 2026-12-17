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

package skilltool

import (
	"errors"

	"google.golang.org/adk/v2/internal/telemetry/metrics"
	"google.golang.org/adk/v2/tool/skilltoolset/skill"
)

const errTypeInvalidArguments = "INVALID_ARGUMENTS"

// wrapSkillError annotates known skill sentinel errors with low-cardinality
// error.type codes while preserving the original error message and unwrap chain.
// Unlike adk-python (which wraps all fetch exceptions in REGISTRY_ERROR and
// validates frontmatter eagerly), Go maps its skill.Err* sentinels and leaves
// non-sentinel backend errors unwrapped so metrics.ErrorType reports their
// underlying type.
func wrapSkillError(err error) error {
	switch {
	case errors.Is(err, skill.ErrSkillNotFound):
		return metrics.WithErrorType(err, "SKILL_NOT_FOUND")
	case errors.Is(err, skill.ErrResourceNotFound):
		return metrics.WithErrorType(err, "RESOURCE_NOT_FOUND")
	case errors.Is(err, skill.ErrInvalidResourcePath):
		return metrics.WithErrorType(err, "INVALID_RESOURCE_PATH")
	case errors.Is(err, skill.ErrInvalidSkillName):
		return metrics.WithErrorType(err, "INVALID_SKILL_NAME")
	case errors.Is(err, skill.ErrInvalidFrontmatter):
		return metrics.WithErrorType(err, "INVALID_FRONTMATTER")
	default:
		return err
	}
}
