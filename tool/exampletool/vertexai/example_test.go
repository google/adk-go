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

package vertexai_test

import (
	"context"
	"fmt"
	"io"
	"log"
	"net"

	"cloud.google.com/go/aiplatform/apiv1beta1/aiplatformpb"
	"google.golang.org/api/option"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/test/bufconn"

	"google.golang.org/adk/v2/tool/exampletool/vertexai"
)

// fakeExampleStore is an in-process Example Store that answers every search
// with one stored example.
type fakeExampleStore struct {
	aiplatformpb.UnimplementedExampleStoreServiceServer
}

func (fakeExampleStore) SearchExamples(context.Context, *aiplatformpb.SearchExamplesRequest) (*aiplatformpb.SearchExamplesResponse, error) {
	return &aiplatformpb.SearchExamplesResponse{
		Results: []*aiplatformpb.SearchExamplesResponse_SimilarExample{{
			SimilarityScore: 0.9,
			Example: &aiplatformpb.Example{
				ExampleType: &aiplatformpb.Example_StoredContentsExample{
					StoredContentsExample: &aiplatformpb.StoredContentsExample{
						SearchKey: "Where is order 4417?",
						ContentsExample: &aiplatformpb.ContentsExample{
							ExpectedContents: []*aiplatformpb.ContentsExample_ExpectedContent{{
								Content: &aiplatformpb.Content{
									Role: "model",
									Parts: []*aiplatformpb.Part{{
										Data: &aiplatformpb.Part_Text{Text: "Order 4417 ships on Friday."},
									}},
								},
							}},
						},
					},
				},
			},
		}},
	}, nil
}

// Without client options, NewProvider reaches the store's regional endpoint
// with Application Default Credentials. This example passes
// option.WithGRPCConn instead, so the provider queries an in-process fake
// store, as a test would.
func ExampleNewProvider() {
	listener := bufconn.Listen(1024 * 1024)
	srv := grpc.NewServer()
	aiplatformpb.RegisterExampleStoreServiceServer(srv, fakeExampleStore{})
	go func() {
		if err := srv.Serve(listener); err != nil {
			log.Print(err)
		}
	}()
	defer srv.Stop()

	conn, err := grpc.NewClient("passthrough:///example-store",
		grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) {
			return listener.DialContext(ctx)
		}),
		grpc.WithTransportCredentials(insecure.NewCredentials()),
	)
	if err != nil {
		log.Fatal(err)
	}

	ctx := context.Background()
	provider, err := vertexai.NewProvider(ctx, &vertexai.ProviderConfig{
		ExampleStoreName: "projects/my-project/locations/us-central1/exampleStores/support",
	}, option.WithGRPCConn(conn))
	if err != nil {
		log.Fatal(err)
	}
	// Closing the provider also closes conn.
	defer func() {
		if err := provider.(io.Closer).Close(); err != nil {
			log.Print(err)
		}
	}()

	examples, err := provider.Examples(ctx, "Where is my order?")
	if err != nil {
		log.Fatal(err)
	}
	for _, ex := range examples {
		fmt.Println("input:", ex.Input.Parts[0].Text)
		for _, out := range ex.Output {
			fmt.Printf("output (%s): %s\n", out.Role, out.Parts[0].Text)
		}
	}
	// Output:
	// input: Where is order 4417?
	// output (model): Order 4417 ships on Friday.
}
