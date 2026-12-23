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
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
)

// recordedRequest is one request a backend received, kept so tests can check
// what the tools sent on the wire.
type recordedRequest struct {
	Method string
	Path   string
	Query  map[string][]string
	APIKey string
	Body   []byte
}

// recorder keeps the requests a backend received.
type recorder struct {
	mu       sync.Mutex
	requests []recordedRequest
}

// record reads r's body, keeps a copy of the request, and puts the body back
// for the handler.
func (rec *recorder) record(r *http.Request) {
	body, _ := io.ReadAll(r.Body)
	r.Body = io.NopCloser(bytes.NewReader(body))
	rec.mu.Lock()
	defer rec.mu.Unlock()
	rec.requests = append(rec.requests, recordedRequest{
		Method: r.Method,
		Path:   r.URL.Path,
		Query:  r.URL.Query(),
		APIKey: r.Header.Get("X-API-Key"),
		Body:   body,
	})
}

// Requests returns the requests received so far.
func (rec *recorder) Requests() []recordedRequest {
	rec.mu.Lock()
	defer rec.mu.Unlock()
	return append([]recordedRequest(nil), rec.requests...)
}

// ratesBackend serves fixed exchange rates at GET /rates/{base}.
type ratesBackend struct {
	recorder
	mux   *http.ServeMux
	rates map[string]map[string]float64
}

func newRatesBackend() *ratesBackend {
	b := &ratesBackend{
		mux: http.NewServeMux(),
		rates: map[string]map[string]float64{
			"USD": {"EUR": 0.92, "GBP": 0.79, "JPY": 150},
			"EUR": {"USD": 1.09, "GBP": 0.86, "JPY": 163},
		},
	}
	b.mux.HandleFunc("GET /rates/{base}", b.getRates)
	return b
}

func (b *ratesBackend) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	b.record(r)
	b.mux.ServeHTTP(w, r)
}

func (b *ratesBackend) getRates(w http.ResponseWriter, r *http.Request) {
	base := strings.ToUpper(r.PathValue("base"))
	all, ok := b.rates[base]
	if !ok {
		http.Error(w, fmt.Sprintf("unknown currency %s", base), http.StatusNotFound)
		return
	}
	rates := all
	if s := r.URL.Query().Get("symbols"); s != "" {
		rates = map[string]float64{}
		for sym := range strings.SplitSeq(s, ",") {
			sym = strings.ToUpper(strings.TrimSpace(sym))
			if v, ok := all[sym]; ok {
				rates[sym] = v
			}
		}
	}
	writeJSON(w, http.StatusOK, map[string]any{"base": base, "rates": rates})
}

type invoice struct {
	ID       int     `json:"id"`
	Customer string  `json:"customer"`
	Amount   float64 `json:"amount"`
	Currency string  `json:"currency"`
	Status   string  `json:"status"`
}

// billingBackend creates invoices at POST /invoices for callers that send
// its API key in the X-API-Key header.
type billingBackend struct {
	recorder
	apiKey string
	mux    *http.ServeMux

	mu       sync.Mutex
	invoices []invoice
}

func newBillingBackend(apiKey string) *billingBackend {
	b := &billingBackend{apiKey: apiKey, mux: http.NewServeMux()}
	b.mux.HandleFunc("POST /invoices", b.createInvoice)
	return b
}

func (b *billingBackend) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	b.record(r)
	if r.Header.Get("X-API-Key") != b.apiKey {
		http.Error(w, "missing or invalid API key", http.StatusUnauthorized)
		return
	}
	b.mux.ServeHTTP(w, r)
}

func (b *billingBackend) createInvoice(w http.ResponseWriter, r *http.Request) {
	var in invoice
	if err := json.NewDecoder(r.Body).Decode(&in); err != nil {
		http.Error(w, "invalid JSON body", http.StatusBadRequest)
		return
	}
	if in.Customer == "" || in.Amount <= 0 || len(in.Currency) != 3 {
		http.Error(w, "customer, a positive amount and a 3-letter currency are required", http.StatusBadRequest)
		return
	}
	b.mu.Lock()
	in.ID = len(b.invoices) + 1
	in.Currency = strings.ToUpper(in.Currency)
	in.Status = "open"
	b.invoices = append(b.invoices, in)
	b.mu.Unlock()
	writeJSON(w, http.StatusCreated, in)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
