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

package llmagent_test

import (
	"errors"
	"fmt"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
)

// New refuses a GenerateContentConfig that sets Tools, SystemInstruction or
// HTTPOptions.BaseURL, because each has its own place: Config.Tools,
// Config.Instruction, and the model or its client. Other fields, such as
// Temperature, are accepted.
func ExampleNew_generateContentConfig() {
	configs := []*genai.GenerateContentConfig{
		{Tools: []*genai.Tool{{GoogleSearch: &genai.GoogleSearch{}}}},
		{SystemInstruction: genai.NewContentFromText("Be brief.", genai.RoleUser)},
		{HTTPOptions: &genai.HTTPOptions{BaseURL: "https://proxy.example.com"}},
		{Temperature: genai.Ptr[float32](0.2)},
	}
	for _, cfg := range configs {
		_, err := llmagent.New(llmagent.Config{Name: "assistant", GenerateContentConfig: cfg})
		fmt.Println(errors.Is(err, agent.ErrInvalidAgentConfig), err)
	}
	// Output:
	// true invalid agent configuration: all tools must be set via llmagent.Config.Tools, not via llmagent.Config.GenerateContentConfig.Tools
	// true invalid agent configuration: system instruction must be set via llmagent.Config.Instruction, not via llmagent.Config.GenerateContentConfig.SystemInstruction
	// true invalid agent configuration: base URL is a transport setting and must be set on the model or its client, not via llmagent.Config.GenerateContentConfig.HTTPOptions.BaseURL
	// false <nil>
}
