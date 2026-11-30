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
	"net/http"

	aiplatform "cloud.google.com/go/aiplatform/apiv1beta1"
	"cloud.google.com/go/aiplatform/apiv1beta1/aiplatformpb"
	"cloud.google.com/go/auth"
	"cloud.google.com/go/auth/credentials"
	"google.golang.org/api/option"
	htransport "google.golang.org/api/transport/http"

	aiplatformutil "google.golang.org/adk/v2/util/aiplatform"
)

// defaultLocation is the location used when a call names none.
const defaultLocation = "global"

// defaultClient is the Retriever factory a Tool uses when Config.NewClient is
// nil.
func defaultClient(ctx context.Context, project, location string) (Retriever, error) {
	return newRESTRetriever(ctx, project, location)
}

// newRESTRetriever returns a Retriever that calls the v1beta1
// VertexRagService over REST with Application Default Credentials and the
// Vertex AI scopes. Service and token requests go through a connection pool of
// the Retriever's own, which its Close shuts, and the context of a call bounds
// both. An empty location is "global"; an empty project is the project of the
// credentials, and an error when they name none. opts apply after the regional
// endpoint, so an option.WithEndpoint among them replaces it; they must not
// contain option.WithHTTPClient.
func newRESTRetriever(ctx context.Context, project, location string, opts ...option.ClientOption) (Retriever, error) {
	return newRESTRetrieverWithCredentials(ctx, project, location, credentials.DetectDefault, opts...)
}

// newRESTRetrieverWithCredentials is newRESTRetriever with credentials loaded
// by loadCreds using the Retriever's own base transport and Vertex AI scopes.
func newRESTRetrieverWithCredentials(ctx context.Context, project, location string, loadCreds func(*credentials.DetectOptions) (*auth.Credentials, error), opts ...option.ClientOption) (Retriever, error) {
	base := &http.Transport{Proxy: http.ProxyFromEnvironment}
	if t, ok := http.DefaultTransport.(*http.Transport); ok {
		base = t.Clone()
	}
	creds, err := loadCreds(&credentials.DetectOptions{
		Scopes: aiplatform.DefaultAuthScopes(),
		Client: &http.Client{Transport: base},
	})
	if err != nil {
		return nil, fmt.Errorf("find application default credentials: %w", err)
	}
	return newRESTRetrieverWithBase(ctx, project, location, base, creds, opts...)
}

// newRESTRetrieverWithBase is newRESTRetriever with requests authenticated by
// creds and then sent through base. Close shuts the idle connections of base
// when it has a CloseIdleConnections method.
func newRESTRetrieverWithBase(ctx context.Context, project, location string, base http.RoundTripper, creds *auth.Credentials, opts ...option.ClientOption) (Retriever, error) {
	if location == "" {
		location = defaultLocation
	}
	if project == "" {
		credsProject, err := creds.ProjectID(ctx)
		if err != nil {
			return nil, fmt.Errorf("resolve project of application default credentials: %w", err)
		}
		if credsProject == "" {
			return nil, errors.New("could not resolve project using application default credentials")
		}
		project = credsProject
	}
	clientOpts := append([]option.ClientOption{
		option.WithEndpoint("https://" + aiplatformutil.HostURL(location)),
		option.WithAuthCredentials(creds),
	}, opts...)
	// The generated REST client's Close does not close its connections, and
	// the authenticating round trippers do not forward CloseIdleConnections,
	// so the Retriever builds the transport around a base it keeps.
	authed, err := htransport.NewTransport(ctx, base, clientOpts...)
	if err != nil {
		return nil, fmt.Errorf("create VertexRagClient transport: %w", err)
	}
	client, err := aiplatform.NewVertexRagRESTClient(ctx, append(clientOpts, option.WithHTTPClient(&http.Client{Transport: authed}))...)
	if err != nil {
		return nil, fmt.Errorf("create VertexRagClient: %w", err)
	}
	return &restRetriever{client: client, base: base, parent: "projects/" + project + "/locations/" + location}, nil
}

// restRetriever converts a RetrieveRequest to the v1beta1 wire request. The
// store carries corpora, resources and threshold, and the query carries the
// top-k.
type restRetriever struct {
	client *aiplatform.VertexRagClient
	base   http.RoundTripper
	parent string
}

func (r *restRetriever) RetrieveContexts(ctx context.Context, req RetrieveRequest) ([]string, error) {
	store := &aiplatformpb.RetrieveContextsRequest_VertexRagStore{}
	if req.Store != nil {
		store.RagCorpora = req.Store.RAGCorpora
		store.VectorDistanceThreshold = req.Store.VectorDistanceThreshold
		for _, res := range req.Store.RAGResources {
			store.RagResources = append(store.RagResources, &aiplatformpb.RetrieveContextsRequest_VertexRagStore_RagResource{
				RagCorpus:  res.RAGCorpus,
				RagFileIds: res.RAGFileIDs,
			})
		}
	}
	query := &aiplatformpb.RagQuery{Query: &aiplatformpb.RagQuery_Text{Text: req.Query}}
	if req.SimilarityTopK != nil {
		query.SimilarityTopK = *req.SimilarityTopK
	}
	resp, err := r.client.RetrieveContexts(ctx, &aiplatformpb.RetrieveContextsRequest{
		Parent:     r.parent,
		DataSource: &aiplatformpb.RetrieveContextsRequest_VertexRagStore_{VertexRagStore: store},
		Query:      query,
	})
	if err != nil {
		return nil, err
	}
	contexts := resp.GetContexts().GetContexts()
	texts := make([]string, len(contexts))
	for i, c := range contexts {
		texts[i] = c.GetText()
	}
	return texts, nil
}

func (r *restRetriever) Close() error {
	err := r.client.Close()
	if c, ok := r.base.(interface{ CloseIdleConnections() }); ok {
		c.CloseIdleConnections()
	}
	return err
}
