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

// Package main shows a plugin that keeps sensitive values out of the session
// store while the model and tools still see them for the current invocation.
package main

import (
	"context"
	"fmt"
	"log"
	"os"
	"regexp"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/cmd/launcher/full"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

/*
Example user queries:

	My employee ID is E-1001 and my SSN is 123-45-6789. Please verify me.
	What did I tell you my SSN was?
*/
func main() {
	ctx := context.Background()

	apiKey := os.Getenv("GOOGLE_API_KEY")
	if apiKey == "" {
		log.Fatal("GOOGLE_API_KEY is not set")
	}
	m, err := gemini.NewModel(ctx, "gemini-3.5-flash", &genai.ClientConfig{APIKey: apiKey})
	if err != nil {
		log.Fatalf("Failed to create model: %v", err)
	}

	a, err := newAgent(m)
	if err != nil {
		log.Fatalf("Failed to create agent: %v", err)
	}
	redact, err := newRedactionPlugin(ssnPattern)
	if err != nil {
		log.Fatalf("Failed to create plugin: %v", err)
	}

	config := &launcher.Config{
		AgentLoader:  agent.NewSingleLoader(a),
		PluginConfig: runner.PluginConfig{Plugins: []*plugin.Plugin{redact}},
	}
	l := full.NewLauncher()
	if err := l.Execute(ctx, config, os.Args[1:]); err != nil {
		log.Fatalf("Run failed: %v\n\n%s", err, l.CommandLineSyntax())
	}
}

// ssnPattern matches US Social Security numbers written as 123-45-6789.
var ssnPattern = regexp.MustCompile(`\b\d{3}-\d{2}-\d{4}\b`)

type verifyArgs struct {
	EmployeeID string `json:"employee_id" jsonschema:"The employee ID, such as E-1001."`
	SSN        string `json:"ssn" jsonschema:"The employee's Social Security number, as 123-45-6789."`
}

type verifyResult struct {
	Verified bool   `json:"verified"`
	Name     string `json:"name,omitempty"`
}

// employees stands in for an HR system.
var employees = map[string]struct{ name, ssn string }{
	"E-1001": {name: "Ada Lovelace", ssn: "123-45-6789"},
}

func newAgent(m model.LLM) (agent.Agent, error) {
	verify, err := functiontool.New(functiontool.Config{
		Name:        "verify_employee",
		Description: "Check that an employee ID and Social Security number belong to the same employee.",
	}, func(_ agent.Context, args verifyArgs) (verifyResult, error) {
		e, ok := employees[args.EmployeeID]
		if !ok || e.ssn != args.SSN {
			return verifyResult{}, nil
		}
		return verifyResult{Verified: true, Name: e.name}, nil
	})
	if err != nil {
		return nil, fmt.Errorf("verify_employee: %w", err)
	}
	return llmagent.New(llmagent.Config{
		Name:        "it_support",
		Model:       m,
		Description: "IT support agent that verifies employees before helping them.",
		Instruction: "You are an IT support agent. Before helping, verify the employee with verify_employee using the ID and SSN they give you.",
		Tools:       []tool.Tool{verify},
	})
}
