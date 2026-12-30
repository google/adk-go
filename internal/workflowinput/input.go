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

// Package workflowinput lets nodes request schema validation during child
// dispatch without adding a method to the public workflow.Node interface.
package workflowinput

// ByScheduler is embedded by nodes whose Run expects the scheduler to
// apply their input schema. Embed it through a private alias to keep the
// marker out of the node's public API.
type ByScheduler struct{}

func (ByScheduler) needsValidatedInput() {}

// RequiresValidation identifies nodes that rely on the scheduler to
// validate their input before Run.
type RequiresValidation interface {
	needsValidatedInput()
}
