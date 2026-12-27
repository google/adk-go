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
	"slices"
	"strconv"
	"strings"
	"sync"
)

type pet struct {
	ID    int      `json:"id"`
	Name  string   `json:"name"`
	Tags  []string `json:"tags"`
	Price float64  `json:"price"`
}

type address struct {
	Street     string `json:"street"`
	City       string `json:"city"`
	PostalCode string `json:"postalCode,omitempty"`
}

type order struct {
	ID       int      `json:"id"`
	PetID    int      `json:"petId"`
	Quantity int      `json:"quantity"`
	ShipTo   *address `json:"shipTo"`
	Status   string   `json:"status"`
}

// recordedRequest is one request the backend received, kept so tests can
// check what the tools sent on the wire.
type recordedRequest struct {
	Method string
	Path   string
	Query  map[string][]string
	APIKey string
	Body   []byte
}

// backend serves both specs in memory: the weather API without
// authentication and the pet store behind an X-API-Key header.
type backend struct {
	apiKey string
	mux    *http.ServeMux

	mu       sync.Mutex
	pets     []pet
	orders   []order
	requests []recordedRequest
}

func newBackend(apiKey string) *backend {
	b := &backend{
		apiKey: apiKey,
		mux:    http.NewServeMux(),
		pets: []pet{
			{ID: 1, Name: "Rex", Tags: []string{"dog"}, Price: 120},
			{ID: 2, Name: "Tom", Tags: []string{"cat", "friendly"}, Price: 80},
			{ID: 3, Name: "Grumpy", Tags: []string{"cat"}, Price: 60},
		},
	}
	b.mux.HandleFunc("GET /current", b.currentWeather)
	b.mux.HandleFunc("GET /health", b.health)
	b.mux.HandleFunc("GET /woof.json", b.randomDog)
	b.mux.HandleFunc("GET /pets", b.authenticated(b.listPets))
	b.mux.HandleFunc("GET /pets/{petId}", b.authenticated(b.getPet))
	b.mux.HandleFunc("POST /orders", b.authenticated(b.placeOrder))
	return b
}

func (b *backend) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	r.Body = io.NopCloser(bytes.NewReader(body))
	b.mu.Lock()
	b.requests = append(b.requests, recordedRequest{
		Method: r.Method,
		Path:   r.URL.Path,
		Query:  r.URL.Query(),
		APIKey: r.Header.Get("X-API-Key"),
		Body:   body,
	})
	b.mu.Unlock()
	b.mux.ServeHTTP(w, r)
}

// Requests returns the requests received so far.
func (b *backend) Requests() []recordedRequest {
	b.mu.Lock()
	defer b.mu.Unlock()
	return slices.Clone(b.requests)
}

func (b *backend) authenticated(h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-API-Key") != b.apiKey {
			http.Error(w, `{"message":"invalid API key"}`, http.StatusUnauthorized)
			return
		}
		h(w, r)
	}
}

func (b *backend) currentWeather(w http.ResponseWriter, r *http.Request) {
	city := r.URL.Query().Get("city")
	if city == "" {
		http.Error(w, `{"message":"city is required"}`, http.StatusBadRequest)
		return
	}
	units := r.URL.Query().Get("units")
	temp := 18.0
	if units == "imperial" {
		temp = 64.4
	} else {
		units = "metric"
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"city":        city,
		"temperature": temp,
		"units":       units,
		"conditions":  "partly cloudy",
	})
}

func (b *backend) health(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/plain")
	_, _ = w.Write([]byte("ok"))
}

// randomDog stands in for https://random.dog/woof.json in tests. It honors
// include and filter as comma-separated extension lists, as the real API does.
func (b *backend) randomDog(w http.ResponseWriter, r *http.Request) {
	files := []string{"dog.jpg", "dog.png", "dog.mp4", "dog.webm"}
	include := splitList(r.URL.Query().Get("include"))
	exclude := splitList(r.URL.Query().Get("filter"))
	for _, f := range files {
		ext := f[strings.LastIndex(f, ".")+1:]
		if (len(include) == 0 || slices.Contains(include, ext)) && !slices.Contains(exclude, ext) {
			writeJSON(w, http.StatusOK, map[string]any{"url": "https://random.dog/" + f, "fileSizeBytes": 1024})
			return
		}
	}
	http.Error(w, `{"message":"no dog matches"}`, http.StatusNotFound)
}

func splitList(s string) []string {
	if s == "" {
		return nil
	}
	return strings.Split(s, ",")
}

func (b *backend) listPets(w http.ResponseWriter, r *http.Request) {
	tags := r.URL.Query()["tags"]
	limit, err := strconv.Atoi(r.URL.Query().Get("maxResults"))
	if err != nil || limit < 1 {
		http.Error(w, `{"message":"maxResults must be a positive integer"}`, http.StatusBadRequest)
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	out := []pet{}
	for _, p := range b.pets {
		if len(out) == limit {
			break
		}
		if !slices.ContainsFunc(tags, func(t string) bool { return !slices.Contains(p.Tags, t) }) {
			out = append(out, p)
		}
	}
	writeJSON(w, http.StatusOK, out)
}

func (b *backend) getPet(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.Atoi(r.PathValue("petId"))
	if err != nil {
		http.Error(w, `{"message":"petId must be an integer"}`, http.StatusBadRequest)
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	i := slices.IndexFunc(b.pets, func(p pet) bool { return p.ID == id })
	if i < 0 {
		http.Error(w, fmt.Sprintf(`{"message":"pet %d not found"}`, id), http.StatusNotFound)
		return
	}
	writeJSON(w, http.StatusOK, b.pets[i])
}

func (b *backend) placeOrder(w http.ResponseWriter, r *http.Request) {
	var o order
	if err := json.NewDecoder(r.Body).Decode(&o); err != nil {
		http.Error(w, `{"message":"invalid order"}`, http.StatusBadRequest)
		return
	}
	if o.Quantity < 1 || o.ShipTo == nil || o.ShipTo.Street == "" || o.ShipTo.City == "" {
		http.Error(w, `{"message":"quantity and shipTo.street and shipTo.city are required"}`, http.StatusBadRequest)
		return
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	if !slices.ContainsFunc(b.pets, func(p pet) bool { return p.ID == o.PetID }) {
		http.Error(w, fmt.Sprintf(`{"message":"pet %d not found"}`, o.PetID), http.StatusNotFound)
		return
	}
	o.ID = len(b.orders) + 1
	o.Status = "placed"
	b.orders = append(b.orders, o)
	writeJSON(w, http.StatusCreated, o)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
