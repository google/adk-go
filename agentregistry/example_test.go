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

package agentregistry_test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/agentregistry"
	"google.golang.org/adk/v2/tool"
)

// ExampleNew connects to the registry. Leave Config.HTTPClient nil to use
// Application Default Credentials.
func ExampleNew() {
	ctx := context.Background()
	client, err := agentregistry.New(ctx, agentregistry.Config{
		ProjectID:  "my-project",
		Location:   "global",
		HTTPClient: httpClient,
	})
	if err != nil {
		log.Fatal(err)
	}
	a, err := client.GetAgent(ctx, "projects/my-project/locations/global/agents/weather")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(a.DisplayName)
	// Output: weather_agent
}

// ExampleClient_AllAgents lists every registered A2A agent, one page at a time.
func ExampleClient_AllAgents() {
	ctx := context.Background()
	// httpClient serves this example from memory; omit HTTPClient to use ADC.
	client, err := agentregistry.New(ctx, agentregistry.Config{ProjectID: "my-project", Location: "global", HTTPClient: httpClient})
	if err != nil {
		log.Fatal(err)
	}

	for a, err := range client.AllAgents(ctx, agentregistry.WithPageSize(50)) {
		if err != nil {
			// A failed page fetch ends the iteration after this one error.
			log.Fatal(err)
		}
		fmt.Println(a.DisplayName, a.Name)
	}
	// Output:
	// weather_agent projects/my-project/locations/global/agents/weather
	// billing_agent projects/my-project/locations/global/agents/billing
}

// ExampleClient_RemoteAgent attaches a registered A2A agent as a sub-agent.
func ExampleClient_RemoteAgent() {
	ctx := context.Background()
	// httpClient serves this example from memory; omit HTTPClient to use ADC.
	client, err := agentregistry.New(ctx, agentregistry.Config{ProjectID: "my-project", Location: "global", HTTPClient: httpClient})
	if err != nil {
		log.Fatal(err)
	}

	// A2A traffic is not authenticated automatically; use WithA2AHTTPClient
	// to supply credentials.
	remote, err := client.RemoteAgent(ctx,
		"projects/my-project/locations/global/agents/weather",
		agentregistry.WithA2AHeaders(map[string]string{"X-Tenant-Id": "acme"}),
	)
	if err != nil {
		log.Fatal(err)
	}

	// Set Model as well before llmagent.New.
	_ = llmagent.Config{
		Name:      "coordinator",
		SubAgents: []agent.Agent{remote},
	}
	fmt.Println(remote.Name(), "-", remote.Description())
	// Output: weather_agent - Reports the weather.
}

// ExampleClient_MCPToolset binds a registered MCP server to an agent. The
// toolset connects to the server on first use.
func ExampleClient_MCPToolset() {
	ctx := context.Background()
	// httpClient serves this example from memory; omit HTTPClient to use ADC.
	client, err := agentregistry.New(ctx, agentregistry.Config{ProjectID: "my-project", Location: "global", HTTPClient: httpClient})
	if err != nil {
		log.Fatal(err)
	}

	toolset, err := client.MCPToolset(ctx,
		"projects/my-project/locations/global/mcpServers/search",
		agentregistry.WithMCPHeaders(map[string]string{"X-Tenant-Id": "acme"}),
	)
	if err != nil {
		log.Fatal(err)
	}
	defer func() { _ = toolset.(io.Closer).Close() }()

	// Set Model as well before llmagent.New.
	_ = llmagent.Config{
		Name:     "assistant",
		Toolsets: []tool.Toolset{toolset},
	}
	fmt.Println("toolset ready")
	// Output: toolset ready
}

// ExampleAPIError tests a registry failure for its HTTP status.
func ExampleAPIError() {
	ctx := context.Background()
	// httpClient serves this example from memory; omit HTTPClient to use ADC.
	client, err := agentregistry.New(ctx, agentregistry.Config{ProjectID: "my-project", Location: "global", HTTPClient: httpClient})
	if err != nil {
		log.Fatal(err)
	}

	_, err = client.GetAgent(ctx, "projects/my-project/locations/global/agents/missing")
	if apiErr, ok := errors.AsType[*agentregistry.APIError](err); ok {
		fmt.Println("registry returned status", apiErr.StatusCode)
	} else if err != nil {
		log.Fatal(err)
	}
	// Output: registry returned status 404
}
