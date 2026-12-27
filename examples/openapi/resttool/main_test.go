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

package main

import (
	"encoding/json"
	"maps"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
)

// These tests run the example agent end to end: a scripted model issues the
// tool calls, the tools made with NewRESTAPITool send real HTTP requests to
// the two in-memory backends, and the responses come back to the model.

func call(name string, args map[string]any) *genai.Content {
	return genai.NewContentFromFunctionCall(name, args, genai.RoleModel)
}

func text(s string) *genai.Content {
	return genai.NewContentFromText(s, genai.RoleModel)
}

// run is one agent run: the backends it called, the model (for its
// requests), and the function responses in the order they were produced.
type run struct {
	rates   *ratesBackend
	billing *billingBackend
	model   *testutil.MockModel
	results []*genai.FunctionResponse
}

// runAgent runs the example agent for one user message against fresh
// backends, with the model replaying responses. The agent sends apiKey to the
// billing backend, which accepts only demoAPIKey.
func runAgent(t *testing.T, apiKey, prompt string, responses ...*genai.Content) run {
	t.Helper()
	rates := newRatesBackend()
	ratesSrv := httptest.NewServer(rates)
	t.Cleanup(ratesSrv.Close)
	billing := newBillingBackend(demoAPIKey)
	billingSrv := httptest.NewServer(billing)
	t.Cleanup(billingSrv.Close)

	m := &testutil.MockModel{Responses: responses}
	a, err := newAgent(m, ratesSrv.URL, billingSrv.URL, apiKey)
	if err != nil {
		t.Fatalf("newAgent() error = %v", err)
	}
	r := testutil.NewTestAgentRunner(t, a)
	events, err := testutil.CollectEvents(r.Run(t, "session", prompt))
	if err != nil {
		t.Fatalf("Run(%q) error = %v", prompt, err)
	}
	if len(m.Responses) != 0 {
		t.Fatalf("model has %d unused responses; it was called %d times", len(m.Responses), len(m.Requests))
	}
	var results []*genai.FunctionResponse
	for _, e := range events {
		if e.Content == nil {
			continue
		}
		for _, p := range e.Content.Parts {
			if p.FunctionResponse != nil {
				results = append(results, p.FunctionResponse)
			}
		}
	}
	return run{rates: rates, billing: billing, model: m, results: results}
}

func declarations(req *model.LLMRequest) map[string]*genai.FunctionDeclaration {
	out := map[string]*genai.FunctionDeclaration{}
	for _, t := range req.Config.Tools {
		for _, d := range t.FunctionDeclarations {
			out[d.Name] = d
		}
	}
	return out
}

// schemaOf returns a declaration's parameter schema as decoded JSON, so tests
// do not depend on the Go type the tool builds it with.
func schemaOf(t *testing.T, d *genai.FunctionDeclaration) map[string]any {
	t.Helper()
	b, err := json.Marshal(d.ParametersJsonSchema)
	if err != nil {
		t.Fatalf("marshal schema of %s: %v", d.Name, err)
	}
	var s map[string]any
	if err := json.Unmarshal(b, &s); err != nil {
		t.Fatalf("unmarshal schema of %s: %v", d.Name, err)
	}
	return s
}

// TestDeclarations checks the declarations made from the two operations: the
// Go map with a path and an array query parameter, and the JSON operation
// whose request body properties become arguments.
func TestDeclarations(t *testing.T) {
	got := runAgent(t, demoAPIKey, "hi", text("Hello!"))
	decls := declarations(got.model.Requests[0])
	if diff := cmp.Diff([]string{"create_invoice", "get_exchange_rate"}, slices.Sorted(maps.Keys(decls))); diff != "" {
		t.Fatalf("declared tools mismatch (-want +got):\n%s", diff)
	}

	tests := []struct {
		name  string
		title string
		props map[string]string // argument name to its type
		req   []any
	}{
		{
			name:  "get_exchange_rate",
			title: "getExchangeRate_Arguments",
			props: map[string]string{"base": "string", "symbols": "array"},
			req:   []any{"base"},
		},
		{
			name:  "create_invoice",
			title: "createInvoice_Arguments",
			props: map[string]string{"customer": "string", "amount": "number", "currency": "string"},
			req:   []any{"amount", "currency", "customer"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			s := schemaOf(t, decls[tc.name])
			if s["title"] != tc.title {
				t.Errorf("title = %v, want %q, named after the operationId", s["title"], tc.title)
			}
			props := map[string]string{}
			for k, v := range s["properties"].(map[string]any) {
				props[k], _ = v.(map[string]any)["type"].(string)
			}
			if diff := cmp.Diff(tc.props, props); diff != "" {
				t.Errorf("argument types mismatch (-want +got):\n%s", diff)
			}
			req, _ := s["required"].([]any)
			slices.SortFunc(req, func(a, b any) int { return strings.Compare(a.(string), b.(string)) })
			if diff := cmp.Diff(tc.req, req); diff != "" {
				t.Errorf("required mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestConvertAndBill converts an amount and bills it, and checks that each
// tool sent its request to its own server: the rates request without a key,
// the invoice with the key and the arguments as a JSON body.
func TestConvertAndBill(t *testing.T) {
	got := runAgent(t, demoAPIKey, "Bill Acme Corp 100 USD in euros.",
		call("get_exchange_rate", map[string]any{"base": "USD", "symbols": []any{"EUR", "GBP"}}),
		call("create_invoice", map[string]any{"customer": "Acme Corp", "amount": 92, "currency": "EUR"}),
		text("Invoice 1 for 92 EUR is open."),
	)

	rateReqs := got.rates.Requests()
	if len(rateReqs) != 1 {
		t.Fatalf("rates backend got %d requests, want 1: %+v", len(rateReqs), rateReqs)
	}
	r := rateReqs[0]
	if r.Method != "GET" || r.Path != "/rates/USD" {
		t.Errorf("rates request = %s %s, want GET /rates/USD", r.Method, r.Path)
	}
	// explode: false sends the array as one comma-separated value.
	if diff := cmp.Diff(map[string][]string{"symbols": {"EUR,GBP"}}, r.Query); diff != "" {
		t.Errorf("rates query mismatch (-want +got):\n%s", diff)
	}
	if r.APIKey != "" {
		t.Errorf("rates request sent X-API-Key %q, want none", r.APIKey)
	}

	billReqs := got.billing.Requests()
	if len(billReqs) != 1 {
		t.Fatalf("billing backend got %d requests, want 1: %+v", len(billReqs), billReqs)
	}
	b := billReqs[0]
	if b.Method != "POST" || b.Path != "/invoices" || b.APIKey != demoAPIKey {
		t.Errorf("billing request = %s %s with key %q, want POST /invoices with %q", b.Method, b.Path, b.APIKey, demoAPIKey)
	}
	var body map[string]any
	if err := json.Unmarshal(b.Body, &body); err != nil {
		t.Fatalf("billing request body is not JSON: %v", err)
	}
	if diff := cmp.Diff(map[string]any{"customer": "Acme Corp", "amount": float64(92), "currency": "EUR"}, body); diff != "" {
		t.Errorf("invoice body mismatch (-want +got):\n%s", diff)
	}

	if len(got.results) != 2 {
		t.Fatalf("got %d function responses, want 2", len(got.results))
	}
	wantRates := map[string]any{"base": "USD", "rates": map[string]any{"EUR": 0.92, "GBP": 0.79}}
	if diff := cmp.Diff(wantRates, got.results[0].Response); diff != "" {
		t.Errorf("get_exchange_rate response mismatch (-want +got):\n%s", diff)
	}
	wantInvoice := map[string]any{"id": float64(1), "customer": "Acme Corp", "amount": float64(92), "currency": "EUR", "status": "open"}
	if diff := cmp.Diff(wantInvoice, got.results[1].Response); diff != "" {
		t.Errorf("create_invoice response mismatch (-want +got):\n%s", diff)
	}
}

// TestHTTPErrorsReachModel checks that an HTTP error status comes back to the
// model as an error it can read, rather than ending the run: a 404 for an
// unknown currency, and a 401 when the agent holds the wrong key.
func TestHTTPErrorsReachModel(t *testing.T) {
	tests := []struct {
		name   string
		apiKey string
		call   *genai.Content
		want   []string
	}{
		{
			name:   "unknown currency",
			apiKey: demoAPIKey,
			call:   call("get_exchange_rate", map[string]any{"base": "XYZ"}),
			want:   []string{"Status Code: 404", "unknown currency XYZ"},
		},
		{
			name:   "wrong API key",
			apiKey: "wrong-key",
			call:   call("create_invoice", map[string]any{"customer": "Acme Corp", "amount": 1, "currency": "USD"}),
			want:   []string{"Status Code: 401"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := runAgent(t, tc.apiKey, "go", tc.call, text("That failed."))
			if len(got.results) != 1 {
				t.Fatalf("got %d function responses, want 1", len(got.results))
			}
			e, _ := got.results[0].Response["error"].(string)
			for _, w := range tc.want {
				if !strings.Contains(e, w) {
					t.Errorf("response = %v, want an error containing %q", got.results[0].Response, w)
				}
			}
		})
	}
}
