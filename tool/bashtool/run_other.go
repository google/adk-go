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

//go:build !unix

package bashtool

import "context"

const textPosixOnly = "ExecuteBashTool is only supported on POSIX systems."

// execute answers every approved call with the POSIX-only error and starts
// nothing: the tool runs commands on unix systems only.
func (t *bashTool) execute(context.Context, []string) (map[string]any, error) {
	return errorResult(textPosixOnly), nil
}
