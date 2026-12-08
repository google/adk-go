// Copyright 2025 Google LLC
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

package llminternal

// ContinuationPrompt is the text of the user turn a model appends when a
// request ends on a model turn, so the model keeps producing output instead of
// returning an empty response or rejecting the request. It matches
// adk-python's BaseLlm._maybe_append_user_content (models/base_llm.py).
const ContinuationPrompt = "Continue processing previous requests as instructed. Exit or provide a summary if no more outputs are needed."
