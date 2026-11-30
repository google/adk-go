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

package ragretrievaltool

import (
	"context"
	"errors"
	"fmt"
	"os"

	"google.golang.org/genai"
)

// ErrInvalidConfig is wrapped by the error New returns for an invalid Config.
var ErrInvalidConfig = errors.New("ragretrievaltool: invalid configuration")

// Config configures a Tool. The zero value is valid: New(Config{}) returns a
// tool with no name, an empty store, the Vertex AI REST client and
// os.Getenv.
//
// RAGCorpora, RAGResources, SimilarityTopK and VectorDistanceThreshold make up
// the RAG store the tool searches. None is required, and corpora and
// resources may be given together. RAGResources must hold no nil element.
// VectorDistanceThreshold may be any float, NaN and the infinities included;
// the tool stores it as given and the service decides. An empty RAGCorpora, an
// empty RAGResources and an empty RAGFileIDs of a resource are each stored as
// nil. New copies all four fields, so later changes to the Config, its slices
// or the values they point to do not reach the tool.
type Config struct {
	// Name is the tool name. Any string is accepted, "" included.
	Name string
	// Description describes the tool to a model. It may be empty.
	Description string
	// RAGCorpora are the resource names of the corpora to search, for example
	// "projects/my-project/locations/us-central1/ragCorpora/123".
	RAGCorpora []string
	// RAGResources are the corpora, optionally narrowed to files, to search.
	RAGResources []*genai.VertexRAGStoreRAGResource
	// SimilarityTopK is the number of contexts to retrieve. Nil leaves it to
	// the service.
	SimilarityTopK *int32
	// VectorDistanceThreshold returns only contexts whose vector distance is
	// smaller than the threshold. Nil means no threshold.
	VectorDistanceThreshold *float64
	// NewClient returns the Retriever for one call. Nil means the Vertex AI
	// REST client. project and location may be empty (unspecified).
	//
	// It must return a non-nil Retriever or an error, and must be safe for
	// concurrent use.
	//
	// The default client reads an empty location as "global", and an empty
	// project as the project of Application Default Credentials, failing when
	// they name none.
	NewClient func(ctx context.Context, project, location string) (Retriever, error)
	// Getenv reads environment variables such as GOOGLE_CLOUD_PROJECT and
	// GOOGLE_CLOUD_LOCATION. Nil means os.Getenv. It must be safe for
	// concurrent use.
	Getenv func(key string) string
}

// New returns a Tool for cfg. It contacts no service and reads no
// environment.
//
// Its only failure is a nil element in cfg.RAGResources: it then returns a nil
// tool and an error wrapping ErrInvalidConfig that names the index of the
// first nil element. New is safe for concurrent use.
func New(cfg Config) (*Tool, error) {
	for i, r := range cfg.RAGResources {
		if r == nil {
			return nil, fmt.Errorf("%w: RAGResources[%d] is nil", ErrInvalidConfig, i)
		}
	}
	return &Tool{
		name:        cfg.Name,
		description: cfg.Description,
		store: *cloneStore(&genai.VertexRAGStore{
			RAGCorpora:              cfg.RAGCorpora,
			RAGResources:            cfg.RAGResources,
			SimilarityTopK:          cfg.SimilarityTopK,
			VectorDistanceThreshold: cfg.VectorDistanceThreshold,
		}),
		newClient: cfg.NewClient,
		getenv:    cfg.Getenv,
	}, nil
}

// Tool is a Vertex AI RAG retrieval tool. The zero value is a valid tool equal
// in behavior to New(Config{}).
//
// A Tool is immutable, so it is safe for concurrent use whenever the
// NewClient and Getenv functions of its Config are. A nil *Tool is outside the
// contract of every method.
type Tool struct {
	name        string
	description string
	store       genai.VertexRAGStore
	newClient   func(ctx context.Context, project, location string) (Retriever, error)
	getenv      func(string) string
}

// Name returns the configured name, "" for a zero Tool.
func (t *Tool) Name() string { return t.name }

// Description returns the configured description, "" for a zero Tool.
func (t *Tool) Description() string { return t.description }

// IsLongRunning returns false.
func (t *Tool) IsLongRunning() bool { return false }

// Store returns a fresh deep copy of the configured store: the corpora, the
// resources, the top-k and the threshold as given to New, and nothing else.
// Changing the result does not change the tool. A tool configured without
// store fields, and a zero Tool, return an empty non-nil store. Slices are nil
// or non-empty, never empty and non-nil.
func (t *Tool) Store() *genai.VertexRAGStore { return cloneStore(&t.store) }

func (t *Tool) clientFactory() func(ctx context.Context, project, location string) (Retriever, error) {
	if t.newClient != nil {
		return t.newClient
	}
	return defaultClient
}

func (t *Tool) getenvFunc() func(string) string {
	if t.getenv != nil {
		return t.getenv
	}
	return os.Getenv
}

// Retriever is a client of the RAG service for one project and location, used
// for one call and then closed.
//
// A Retriever is used by one call only, so it needs no locking.
type Retriever interface {
	// RetrieveContexts sends one RetrieveContexts request. req.Store holds only
	// corpora, resources and threshold. It returns the text of every context in
	// the response in response order, "" for a context without text, and a nil or
	// empty slice when the response has no contexts. On error it returns nil and
	// the error. It may keep req. ctx bounds the call.
	RetrieveContexts(ctx context.Context, req RetrieveRequest) ([]string, error)
	// Close releases the client.
	Close() error
}

// RetrieveRequest is what one call to the service asks.
//
// Every value put in it is a fresh copy, so a Retriever may keep or change it
// without changing the tool.
type RetrieveRequest struct {
	// Store is the store to search, never nil. It holds the corpora, the
	// resources and the threshold, and never SimilarityTopK.
	Store *genai.VertexRAGStore
	// Query is the text of the query.
	Query string
	// SimilarityTopK is the number of contexts to retrieve; nil leaves it to
	// the service.
	SimilarityTopK *int32
}

// cloneStore returns a deep copy of the four store fields the tool sets. A
// slice with no elements becomes nil.
func cloneStore(s *genai.VertexRAGStore) *genai.VertexRAGStore {
	c := &genai.VertexRAGStore{
		RAGCorpora:              cloneStrings(s.RAGCorpora),
		SimilarityTopK:          clonePtr(s.SimilarityTopK),
		VectorDistanceThreshold: clonePtr(s.VectorDistanceThreshold),
	}
	if len(s.RAGResources) > 0 {
		c.RAGResources = make([]*genai.VertexRAGStoreRAGResource, len(s.RAGResources))
		for i, r := range s.RAGResources {
			c.RAGResources[i] = &genai.VertexRAGStoreRAGResource{
				RAGCorpus:  r.RAGCorpus,
				RAGFileIDs: cloneStrings(r.RAGFileIDs),
			}
		}
	}
	return c
}

func cloneStrings(s []string) []string {
	if len(s) == 0 {
		return nil
	}
	return append([]string(nil), s...)
}

func clonePtr[T any](p *T) *T {
	if p == nil {
		return nil
	}
	v := *p
	return &v
}
