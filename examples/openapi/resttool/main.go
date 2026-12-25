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

// Package main provides an example of an agent whose tools are made with
// openapitoolset.NewRESTAPITool, one OpenAPI operation at a time and without a
// spec around them. Each tool calls its own server: exchange rates come from
// one, invoices from another that requires an API key.
package main

import (
	"context"
	_ "embed"
	"encoding/json"
	"fmt"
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

// createInvoiceOperation is an OpenAPI Operation object stored as JSON, as
// one might cut it out of a larger spec.
//
//go:embed operations/create_invoice.json
var createInvoiceOperation []byte

// demoAPIKey is the key the local billing backend accepts.
const demoAPIKey = "demo-key"

/*
	  Example user queries:

		How many euros and yen is one US dollar?
		Bill Acme Corp 100 USD in euros.
*/
func main() {
	ctx := context.Background()

	m, err := gemini.NewModel(ctx, "gemini-flash-latest", &genai.ClientConfig{
		APIKey: os.Getenv("GOOGLE_API_KEY"),
	})
	if err != nil {
		log.Fatalf("Failed to create model: %v", err)
	}

	// The two APIs run on separate local ports, standing in for two hosts.
	ratesURL := serve(newRatesBackend())
	billingURL := serve(newBillingBackend(demoAPIKey))

	a, err := newAgent(m, ratesURL, billingURL, demoAPIKey)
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

// serve starts h on a free local port and returns its base URL.
func serve(h http.Handler) string {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		log.Fatalf("Failed to listen: %v", err)
	}
	go func() { _ = http.Serve(ln, h) }()
	return "http://" + ln.Addr().String()
}

// newAgent builds an agent with two tools, each made from one OpenAPI
// operation. The exchange rate tool sends its requests to ratesURL and the
// invoice tool to billingURL, with apiKey in the X-API-Key header.
func newAgent(m model.LLM, ratesURL, billingURL, apiKey string) (agent.Agent, error) {
	rates, invoices, err := newTools(ratesURL, billingURL, apiKey)
	if err != nil {
		return nil, err
	}
	return llmagent.New(llmagent.Config{
		Name:        "billing_agent",
		Model:       m,
		Description: "Converts currencies and creates invoices.",
		Instruction: "Use get_exchange_rate to convert between currencies and create_invoice to bill a customer." +
			" When asked to bill in a currency other than the one given, convert the amount first.",
		Tools: []tool.Tool{rates, invoices},
	})
}

// newTools makes the exchange rate and invoice tools.
func newTools(ratesURL, billingURL, apiKey string) (rates, invoices *openapitoolset.RESTAPITool, err error) {
	// The tools share one client and its connections. It refuses redirects,
	// as adk-python does; NewRESTAPITool requires CheckRedirect to be set.
	client := &http.Client{
		Timeout: time.Minute,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}

	// The operation can be written as a Go map in the shape of the OpenAPI
	// Operation object. Its parameters become the tool's arguments: the path
	// parameter fills {base}, and symbols is sent as one comma-separated
	// query value because explode is false.
	rates, err = openapitoolset.NewRESTAPITool(openapitoolset.RESTAPIToolConfig{
		Name:        "get_exchange_rate",
		Description: "Returns how much one unit of a base currency is worth in other currencies.",
		Endpoint: openapitoolset.Endpoint{
			BaseURL: ratesURL,
			Path:    "/rates/{base}",
			Method:  http.MethodGet,
		},
		Operation: map[string]any{
			"operationId": "getExchangeRate",
			"parameters": []any{
				map[string]any{
					"name":        "base",
					"in":          "path",
					"required":    true,
					"description": `ISO 4217 code of the currency to convert from, for example "USD".`,
					"schema":      map[string]any{"type": "string"},
				},
				map[string]any{
					"name":        "symbols",
					"in":          "query",
					"description": "ISO 4217 codes of the currencies to convert to. All known currencies when omitted.",
					"explode":     false,
					"schema": map[string]any{
						"type":  "array",
						"items": map[string]any{"type": "string"},
					},
				},
			},
		},
		HTTPClient: client,
	})
	if err != nil {
		return nil, nil, fmt.Errorf("get_exchange_rate: %w", err)
	}

	// Or it can be decoded from JSON. The properties of its JSON request
	// body become the tool's arguments, and the tool sends them back as the
	// body. The operation's security requirement, if it had one, would be
	// ignored, so the key is added by the HeaderProvider.
	var op map[string]any
	if err := json.Unmarshal(createInvoiceOperation, &op); err != nil {
		return nil, nil, fmt.Errorf("create_invoice operation: %w", err)
	}
	invoices, err = openapitoolset.NewRESTAPITool(openapitoolset.RESTAPIToolConfig{
		Name:        "create_invoice",
		Description: "Creates an invoice for a customer and returns it.",
		Endpoint: openapitoolset.Endpoint{
			BaseURL: billingURL,
			Path:    "/invoices",
			Method:  http.MethodPost,
		},
		Operation:  op,
		HTTPClient: client,
		HeaderProvider: func(agent.ReadonlyContext) (map[string]string, error) {
			return map[string]string{"X-API-Key": apiKey}, nil
		},
	})
	if err != nil {
		return nil, nil, fmt.Errorf("create_invoice: %w", err)
	}
	return rates, invoices, nil
}
