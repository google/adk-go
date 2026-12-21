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

// Package main provides an example of an agent whose tools are generated from
// three OpenAPI specs: a one-operation weather API, an authenticated pet store,
// and the public random.dog API.
package main

import (
	"bytes"
	"context"
	_ "embed"
	"errors"
	"log"
	"net"
	"net/http"
	"os"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/cmd/launcher/full"
	"google.golang.org/adk/v2/exp/openapitoolset"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/tool"
)

var (
	//go:embed specs/weather.yaml
	weatherSpec []byte
	//go:embed specs/petstore.yaml
	petstoreSpec []byte
	//go:embed specs/randomdog.yaml
	randomDogSpec []byte
)

// demoAPIKey is the key the local pet store backend accepts.
const demoAPIKey = "demo-key"

// randomDogURL is the public API the random dog toolset calls.
const randomDogURL = "https://random.dog"

/*
	  Example user queries:

		What's the weather in Paris in metric units?
		Which cats are for sale?
		Order pet 2 to 1 Main St, Springfield.
		Is the pet store up?
		Show me a random dog video.
*/
func main() {
	ctx := context.Background()

	m, err := gemini.NewModel(ctx, "gemini-flash-latest", &genai.ClientConfig{
		APIKey: os.Getenv("GOOGLE_API_KEY"),
	})
	if err != nil {
		log.Fatalf("Failed to create model: %v", err)
	}

	// The weather and pet store APIs are served locally; random.dog is the
	// real public API.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		log.Fatalf("Failed to listen: %v", err)
	}
	go func() { _ = http.Serve(ln, newBackend(demoAPIKey)) }()

	a, err := newAgent(m, "http://"+ln.Addr().String(), randomDogURL, demoAPIKey)
	if err != nil {
		log.Fatalf("Failed to create agent: %v", err)
	}

	config := &launcher.Config{
		AgentLoader: agent.NewSingleLoader(a),
	}

	l := full.NewLauncher()
	if err = l.Execute(ctx, config, os.Args[1:]); err != nil {
		log.Fatalf("Run failed: %v\n\n%s", err, l.CommandLineSyntax())
	}
}

// newAgent builds an agent with one toolset per spec. The weather and pet
// store tools send their requests to baseURL, a local backend, and the random
// dog tool to dogURL. The pet store tools send apiKey in the X-API-Key header.
func newAgent(m model.LLM, baseURL, dogURL, apiKey string) (agent.Agent, error) {
	// One client serves every toolset, so they share its connections. It
	// follows up to 10 redirects; the limit is needed because net/http
	// applies its own only when CheckRedirect is nil, and the toolset
	// requires one. A redirect to another host also receives the pet store's
	// X-API-Key, since Go strips only Authorization and Cookie headers on a
	// redirect; return http.ErrUseLastResponse instead to refuse redirects,
	// as adk-python does.
	client := &http.Client{
		Timeout: time.Minute,
		CheckRedirect: func(_ *http.Request, via []*http.Request) error {
			if len(via) >= 10 {
				return errors.New("stopped after 10 redirects")
			}
			return nil
		},
	}
	weather, err := openapitoolset.New(openapitoolset.Config{
		HTTPClient:     client,
		Spec:           withBaseURL(weatherSpec, baseURL),
		ToolNamePrefix: "weather",
	})
	if err != nil {
		return nil, err
	}
	petstore, err := openapitoolset.New(openapitoolset.Config{
		HTTPClient:     client,
		Spec:           withBaseURL(petstoreSpec, baseURL),
		ToolNamePrefix: "petstore",
		HeaderProvider: func(agent.ReadonlyContext) (map[string]string, error) {
			return map[string]string{"X-API-Key": apiKey}, nil
		},
	})
	if err != nil {
		return nil, err
	}
	randomDog, err := openapitoolset.New(openapitoolset.Config{
		HTTPClient:     client,
		Spec:           withBaseURL(randomDogSpec, dogURL),
		ToolNamePrefix: "randomdog",
	})
	if err != nil {
		return nil, err
	}
	return llmagent.New(llmagent.Config{
		Name:        "openapi_agent",
		Model:       m,
		Description: "Answers weather questions, helps buy pets, and shows random dogs.",
		Instruction: "Use the weather tools for weather questions and the petstore tools to find and order pets." +
			" Use the randomdog tools when asked for a random dog picture or video, and reply with its URL." +
			" Ask for a shipping address before placing an order.",
		Toolsets: []tool.Toolset{weather, petstore, randomDog},
	})
}

// withBaseURL fills the spec's server URL placeholder.
func withBaseURL(spec []byte, baseURL string) []byte {
	return bytes.ReplaceAll(spec, []byte("{{BASE_URL}}"), []byte(baseURL))
}
