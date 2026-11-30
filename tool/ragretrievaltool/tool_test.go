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

package ragretrievaltool_test

import (
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/ragretrievaltool"
)

const corpus = "projects/p/locations/l/ragCorpora/c"

var _ tool.Tool = (*ragretrievaltool.Tool)(nil)

func mustNew(t *testing.T, cfg ragretrievaltool.Config) *ragretrievaltool.Tool {
	t.Helper()
	tl, err := ragretrievaltool.New(cfg)
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	return tl
}

func TestNew_OptionalAndCombinedStore(t *testing.T) {
	tests := []struct {
		name      string
		cfg       ragretrievaltool.Config
		wantName  string
		wantDesc  string
		wantStore *genai.VertexRAGStore
	}{
		{
			name:      "empty store",
			cfg:       ragretrievaltool.Config{Name: "rag", Description: "Retrieves docs."},
			wantName:  "rag",
			wantDesc:  "Retrieves docs.",
			wantStore: &genai.VertexRAGStore{},
		},
		{
			name:      "empty name and description",
			cfg:       ragretrievaltool.Config{RAGCorpora: []string{corpus}},
			wantName:  "",
			wantStore: &genai.VertexRAGStore{RAGCorpora: []string{corpus}},
		},
		{
			name: "corpora and resources together",
			cfg: ragretrievaltool.Config{
				Name:                    "rag",
				RAGCorpora:              []string{"c1"},
				RAGResources:            []*genai.VertexRAGStoreRAGResource{{RAGCorpus: "c2", RAGFileIDs: []string{"f1"}}},
				SimilarityTopK:          new(int32(5)),
				VectorDistanceThreshold: new(0.25),
			},
			wantName: "rag",
			wantStore: &genai.VertexRAGStore{
				RAGCorpora:              []string{"c1"},
				RAGResources:            []*genai.VertexRAGStoreRAGResource{{RAGCorpus: "c2", RAGFileIDs: []string{"f1"}}},
				SimilarityTopK:          new(int32(5)),
				VectorDistanceThreshold: new(0.25),
			},
		},
		{
			name:      "empty corpora stored as nil",
			cfg:       ragretrievaltool.Config{Name: "r", RAGCorpora: []string{}},
			wantName:  "r",
			wantStore: &genai.VertexRAGStore{},
		},
		{
			name:      "empty resources stored as nil",
			cfg:       ragretrievaltool.Config{Name: "r", RAGResources: []*genai.VertexRAGStoreRAGResource{}},
			wantName:  "r",
			wantStore: &genai.VertexRAGStore{},
		},
		{
			name:      "empty file IDs stored as nil",
			cfg:       ragretrievaltool.Config{Name: "r", RAGResources: []*genai.VertexRAGStoreRAGResource{{RAGCorpus: "c", RAGFileIDs: []string{}}}},
			wantName:  "r",
			wantStore: &genai.VertexRAGStore{RAGResources: []*genai.VertexRAGStoreRAGResource{{RAGCorpus: "c"}}},
		},
		{
			name:      "infinite threshold",
			cfg:       ragretrievaltool.Config{Name: "r", VectorDistanceThreshold: new(math.Inf(1))},
			wantName:  "r",
			wantStore: &genai.VertexRAGStore{VectorDistanceThreshold: new(math.Inf(1))},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tl, err := ragretrievaltool.New(tt.cfg)
			if err != nil {
				t.Fatalf("New() error = %v, want nil", err)
			}
			if got := tl.Name(); got != tt.wantName {
				t.Errorf("Name() = %q, want %q", got, tt.wantName)
			}
			if got := tl.Description(); got != tt.wantDesc {
				t.Errorf("Description() = %q, want %q", got, tt.wantDesc)
			}
			if tl.IsLongRunning() {
				t.Error("IsLongRunning() = true, want false")
			}
			// cmp.Diff distinguishes a nil slice from an empty non-nil slice.
			if diff := cmp.Diff(tt.wantStore, tl.Store()); diff != "" {
				t.Errorf("Store() mismatch (-want +got):\n%s", diff)
			}
		})
	}

	t.Run("NaN threshold", func(t *testing.T) {
		tl, err := ragretrievaltool.New(ragretrievaltool.Config{Name: "r", VectorDistanceThreshold: new(math.NaN())})
		if err != nil {
			t.Fatalf("New() error = %v, want nil", err)
		}
		if got := tl.Store().VectorDistanceThreshold; got == nil || !math.IsNaN(*got) {
			t.Errorf("Store().VectorDistanceThreshold = %v, want NaN", got)
		}
	})
}

func TestNew_Validation(t *testing.T) {
	tl, err := ragretrievaltool.New(ragretrievaltool.Config{
		Name:         "rag",
		RAGResources: []*genai.VertexRAGStoreRAGResource{{RAGCorpus: "c"}, nil},
	})
	if tl != nil {
		t.Errorf("New() tool = %v, want nil", tl)
	}
	if !errors.Is(err, ragretrievaltool.ErrInvalidConfig) {
		t.Fatalf("New() error = %v, want one wrapping ErrInvalidConfig", err)
	}
	if !strings.Contains(err.Error(), "RAGResources[1]") {
		t.Errorf("New() error = %q, want it to name RAGResources[1]", err)
	}
}

func TestNewAndStore_DeepCopy(t *testing.T) {
	cfg := ragretrievaltool.Config{
		Name:                    "rag",
		RAGCorpora:              []string{"c1"},
		RAGResources:            []*genai.VertexRAGStoreRAGResource{{RAGCorpus: "c2", RAGFileIDs: []string{"f1"}}},
		SimilarityTopK:          new(int32(5)),
		VectorDistanceThreshold: new(0.4),
	}
	tl := mustNew(t, cfg)

	cfg.RAGCorpora[0] = "bad"
	cfg.RAGResources[0].RAGCorpus = "bad"
	cfg.RAGResources[0].RAGFileIDs[0] = "bad"
	*cfg.SimilarityTopK = 99
	*cfg.VectorDistanceThreshold = 0.9
	want := &genai.VertexRAGStore{
		RAGCorpora:              []string{"c1"},
		RAGResources:            []*genai.VertexRAGStoreRAGResource{{RAGCorpus: "c2", RAGFileIDs: []string{"f1"}}},
		SimilarityTopK:          new(int32(5)),
		VectorDistanceThreshold: new(0.4),
	}
	first := tl.Store()
	if diff := cmp.Diff(want, first); diff != "" {
		t.Fatalf("Store() mismatch (-want +got):\n%s", diff)
	}
	first.RAGCorpora[0] = "bad"
	first.RAGResources[0].RAGCorpus = "bad"
	first.RAGResources[0].RAGFileIDs[0] = "bad"
	*first.SimilarityTopK = 99
	*first.VectorDistanceThreshold = 0.9

	if diff := cmp.Diff(want, tl.Store()); diff != "" {
		t.Errorf("Store() after mutations mismatch (-want +got):\n%s", diff)
	}
}

func TestZeroTool_BehavesAsEmptyConfig(t *testing.T) {
	var z ragretrievaltool.Tool

	if z.Name() != "" || z.Description() != "" || z.IsLongRunning() {
		t.Errorf("zero Tool queries = (%q, %q, %v), want (\"\", \"\", false)", z.Name(), z.Description(), z.IsLongRunning())
	}
	if diff := cmp.Diff(&genai.VertexRAGStore{}, z.Store()); diff != "" {
		t.Errorf("Store() mismatch (-want +got):\n%s", diff)
	}
}
