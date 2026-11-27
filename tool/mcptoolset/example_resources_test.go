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

package mcptoolset_test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log"

	"github.com/modelcontextprotocol/go-sdk/mcp"

	"google.golang.org/adk/v2/tool/mcptoolset"
)

// The toolset returned by New implements ResourceToolset for direct discovery
// and reading of MCP server resources in Go code or custom tools.
func ExampleResourceToolset() {
	ctx := context.Background()

	server := mcp.NewServer(&mcp.Implementation{Name: "config_server", Version: "1"}, &mcp.ServerOptions{HasResources: true})
	server.AddResource(&mcp.Resource{
		Name:        "quotas.json",
		URI:         "config://quotas",
		MIMEType:    "application/json",
		Description: "Default service quotas",
	}, func(_ context.Context, _ *mcp.ReadResourceRequest) (*mcp.ReadResourceResult, error) {
		return &mcp.ReadResourceResult{
			Contents: []*mcp.ResourceContents{{
				URI:      "config://quotas",
				MIMEType: "application/json",
				Text:     `{"rpm": 600}`,
			}},
		}, nil
	})

	clientTransport, serverTransport := mcp.NewInMemoryTransports()
	serverSession, err := server.Connect(ctx, serverTransport, nil)
	if err != nil {
		log.Fatal(err)
	}
	defer func() {
		if err := serverSession.Close(); err != nil {
			log.Print(err)
		}
	}()

	ts, err := mcptoolset.New(mcptoolset.Config{Transport: clientTransport})
	if err != nil {
		log.Fatal(err)
	}
	defer func() {
		if err := ts.(io.Closer).Close(); err != nil {
			log.Print(err)
		}
	}()

	resources := ts.(mcptoolset.ResourceToolset)
	names, err := resources.ListResources(ctx)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("names:", names)

	info, err := resources.GetResourceInfo(ctx, "quotas.json")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("info: uri=%s mime=%s\n", info.URI, info.MIMEType)

	contents, err := resources.ReadResource(ctx, "quotas.json")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("content:", contents[0].Text)

	_, err = resources.ReadResource(ctx, "missing.json")
	fmt.Println("missing is ErrResourceNotFound:", errors.Is(err, mcptoolset.ErrResourceNotFound))

	// Output:
	// names: [quotas.json]
	// info: uri=config://quotas mime=application/json
	// content: {"rpm": 600}
	// missing is ErrResourceNotFound: true
}
