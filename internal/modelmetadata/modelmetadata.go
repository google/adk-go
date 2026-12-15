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

// Package modelmetadata holds the LLMResponse.CustomMetadata keys that ADK's
// models write and other ADK packages read, and the prefix of custom metadata
// keys that ADK keeps to itself.
package modelmetadata

// AnthropicCacheCreationInputTokens holds the int64 count of tokens an
// Anthropic response wrote to the prompt cache, when greater than zero.
const AnthropicCacheCreationInputTokens = "anthropic_cache_creation_input_tokens"

// InternalMetadataPrefix is the prefix of event custom metadata keys that only
// ADK code writes, such as the stamps and restored-event marker of
// exp/toolcallintegrity. Outward-facing serializers leave these keys out.
const InternalMetadataPrefix = "__adk_internal_"
