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

// Package app defines application containers for ADK agents and workflows.
//
// An [App] bundles a validated application name, a single execution root
// (an [agent.Agent] or a [workflow.Node]), and optional application-wide
// plugins and runtime configuration.
//
// [New] validates a [Config] once and returns an immutable *App, so one App
// can be shared. [ValidateName] applies the naming rule on its own, for code
// that checks a name before it builds an App.
package app
