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

package model

// ServiceTier selects the serving capacity tier for a Gemini Interactions API
// model call.
//
// The zero value ("") leaves the serving tier unset so the backend applies its
// default tier. Named constants identify known tiers, and any non-empty string
// is accepted so tiers introduced by the backend before ADK defines a constant
// still work; unknown values are rejected by the backend. ServiceTier values
// are immutable strings and safe for concurrent use.
type ServiceTier string

const (
	// ServiceTierFlex requests best-effort capacity at a lower cost with no
	// latency guarantee.
	ServiceTierFlex ServiceTier = "flex"

	// ServiceTierStandard requests the default serving tier.
	ServiceTierStandard ServiceTier = "standard"

	// ServiceTierPriority requests reserved capacity for latency-sensitive calls.
	ServiceTierPriority ServiceTier = "priority"

	// ServiceTierDeferred queues the request to run on off-peak capacity and
	// waits for completion. The backend answers a deferred request with an
	// interaction ID rather than a result, so it cannot be combined with
	// agent.StreamingModeSSE.
	ServiceTierDeferred ServiceTier = "deferred"
)
