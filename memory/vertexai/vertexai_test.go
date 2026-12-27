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

package vertexai

import (
	"context"
	"errors"
	"fmt"
	"net"
	"strings"
	"testing"
	"time"

	aiplatform "cloud.google.com/go/aiplatform/apiv1beta1"
	"cloud.google.com/go/aiplatform/apiv1beta1/aiplatformpb"
	longrunningpb "cloud.google.com/go/longrunning/autogen/longrunningpb"
	"google.golang.org/api/option"
	"google.golang.org/genai"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/test/bufconn"
	"google.golang.org/protobuf/types/known/timestamppb"

	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/session"
	vertexaiutil "google.golang.org/adk/v2/util/vertexai"
)

type fakeMemoryBank struct {
	aiplatformpb.UnimplementedMemoryBankServiceServer
	response   *aiplatformpb.RetrieveMemoriesResponse
	lastGenReq *aiplatformpb.GenerateMemoriesRequest
}

func (f *fakeMemoryBank) RetrieveMemories(context.Context, *aiplatformpb.RetrieveMemoriesRequest) (*aiplatformpb.RetrieveMemoriesResponse, error) {
	return f.response, nil
}

func (f *fakeMemoryBank) GenerateMemories(_ context.Context, req *aiplatformpb.GenerateMemoriesRequest) (*longrunningpb.Operation, error) {
	f.lastGenReq = req
	return &longrunningpb.Operation{Name: "projects/p/locations/us-central1/operations/1", Done: true}, nil
}

func TestSearchMemoryEntryMetadata(t *testing.T) {
	updateTime := time.Date(2026, 3, 4, 5, 6, 7, 123456789, time.UTC)
	epoch := time.Unix(0, 0).UTC()
	tests := []struct {
		name          string
		fact          string
		updateTime    *timestamppb.Timestamp
		wantTimestamp time.Time
	}{
		{"with_update_time", "likes tea", timestamppb.New(updateTime), updateTime},
		{"without_update_time", "likes coffee", nil, time.Time{}},
		{"with_unix_epoch", "likes cocoa", timestamppb.New(epoch), epoch},
	}
	response := &aiplatformpb.RetrieveMemoriesResponse{}
	for _, tt := range tests {
		response.RetrievedMemories = append(response.RetrievedMemories, &aiplatformpb.RetrieveMemoriesResponse_RetrievedMemory{
			Memory: &aiplatformpb.Memory{Fact: tt.fact, UpdateTime: tt.updateTime},
		})
	}

	listener := bufconn.Listen(1 << 20)
	server := grpc.NewServer()
	aiplatformpb.RegisterMemoryBankServiceServer(server, &fakeMemoryBank{response: response})
	go func() { _ = server.Serve(listener) }()
	t.Cleanup(server.Stop)

	conn, err := grpc.NewClient("passthrough:///bufnet",
		grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) { return listener.DialContext(ctx) }),
		grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatalf("grpc.NewClient: %v", err)
	}
	t.Cleanup(func() { _ = conn.Close() })

	client, err := aiplatform.NewMemoryBankClient(t.Context(), option.WithGRPCConn(conn))
	if err != nil {
		t.Fatalf("aiplatform.NewMemoryBankClient: %v", err)
	}
	var service memory.Service = &vertexAIService{client: &vertexAIClient{
		client: client,
		parent: "projects/p/locations/us-central1/reasoningEngines/123",
	}}
	got, err := service.SearchMemory(t.Context(), &memory.SearchRequest{AppName: "app", UserID: "user", Query: "drinks"})
	if err != nil {
		t.Fatalf("SearchMemory: %v", err)
	}
	if len(got.Memories) != len(tests) {
		t.Fatalf("SearchMemory returned %d memories, want %d", len(got.Memories), len(tests))
	}
	for i, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			entry := got.Memories[i]
			if entry.Author != "user" {
				t.Errorf("Author = %q, want %q", entry.Author, "user")
			}
			if !entry.Timestamp.Equal(tt.wantTimestamp) {
				t.Errorf("Timestamp = %s, want %s", entry.Timestamp.Format(time.RFC3339Nano), tt.wantTimestamp.Format(time.RFC3339Nano))
			}
			if c := entry.Content; c == nil || c.Role != genai.RoleUser || len(c.Parts) != 1 || c.Parts[0] == nil || c.Parts[0].Text != tt.fact {
				t.Error("Content should contain the retrieved fact in one user-role text part")
			}
		})
	}
}

func newTestMemoryService(t *testing.T, bank *fakeMemoryBank, stateKey string) memory.Service {
	t.Helper()
	listener := bufconn.Listen(1 << 20)
	server := grpc.NewServer()
	aiplatformpb.RegisterMemoryBankServiceServer(server, bank)
	go func() { _ = server.Serve(listener) }()
	t.Cleanup(server.Stop)

	conn, err := grpc.NewClient("passthrough:///bufnet",
		grpc.WithContextDialer(func(ctx context.Context, _ string) (net.Conn, error) { return listener.DialContext(ctx) }),
		grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		t.Fatalf("grpc.NewClient: %v", err)
	}
	t.Cleanup(func() { _ = conn.Close() })

	client, err := aiplatform.NewMemoryBankClient(t.Context(), option.WithGRPCConn(conn))
	if err != nil {
		t.Fatalf("aiplatform.NewMemoryBankClient: %v", err)
	}
	return &vertexAIService{
		client: &vertexAIClient{
			client: client,
			agentEngineData: &vertexaiutil.AgentEngineData{
				ProjectID:       "p",
				Location:        "us-central1",
				ReasoningEngine: "123",
			},
			parent: "projects/p/locations/us-central1/reasoningEngines/123",
		},
		stateKeySessionLastUpdateTime: stateKey,
	}
}

func TestNilGuards(t *testing.T) {
	t.Parallel()

	t.Run("NewService nil config returns error", func(t *testing.T) {
		t.Parallel()
		if _, err := NewService(t.Context(), nil); err == nil {
			t.Fatal("NewService(nil) error = nil, want error")
		}
	})

	t.Run("AddSessionToMemory nil session returns error", func(t *testing.T) {
		t.Parallel()
		svc := newTestMemoryService(t, &fakeMemoryBank{}, "")
		if err := svc.AddSessionToMemory(t.Context(), nil); err == nil {
			t.Fatal("AddSessionToMemory(nil) error = nil, want error")
		}
	})

	t.Run("SearchMemory nil request returns error", func(t *testing.T) {
		t.Parallel()
		svc := newTestMemoryService(t, &fakeMemoryBank{}, "")
		if _, err := svc.SearchMemory(t.Context(), nil); err == nil {
			t.Fatal("SearchMemory(nil) error = nil, want error")
		}
	})

	// Protobuf decoding allocates an empty RetrieveMemoriesResponse and normalizes
	// nil repeated entries to {Memory: nil}, so {Memory: nil} exercises the reachable
	// nil-memory guard while r == nil and m == nil in searchMemory remain defensive.
	t.Run("SearchMemory skips nil retrieved memory entries", func(t *testing.T) {
		t.Parallel()
		bank := &fakeMemoryBank{
			response: &aiplatformpb.RetrieveMemoriesResponse{
				RetrievedMemories: []*aiplatformpb.RetrieveMemoriesResponse_RetrievedMemory{
					nil,
					{Memory: nil},
					{Memory: &aiplatformpb.Memory{Fact: "valid fact"}},
				},
			},
		}
		svc := newTestMemoryService(t, bank, "")
		got, err := svc.SearchMemory(t.Context(), &memory.SearchRequest{AppName: "app", UserID: "user", Query: "q"})
		if err != nil {
			t.Fatalf("SearchMemory() error = %v", err)
		}
		if len(got.Memories) != 1 || got.Memories[0].Content.Parts[0].Text != "valid fact" {
			t.Fatalf("SearchMemory() = %+v, want 1 memory with 'valid fact'", got.Memories)
		}
	})

	t.Run("SearchMemory nil response returns empty memories", func(t *testing.T) {
		t.Parallel()
		svc := newTestMemoryService(t, &fakeMemoryBank{response: nil}, "")
		got, err := svc.SearchMemory(t.Context(), &memory.SearchRequest{AppName: "app", UserID: "user", Query: "q"})
		if err != nil {
			t.Fatalf("SearchMemory() error = %v", err)
		}
		if len(got.Memories) != 0 {
			t.Fatalf("SearchMemory() = %+v, want empty memories", got.Memories)
		}
	})
}

func TestAddSessionToMemory_LastUpdateTimeTypes(t *testing.T) {
	t.Parallel()

	wantTime := time.Date(2026, 3, 4, 5, 6, 7, 123456789, time.UTC)
	const stateKey = "last_update"

	tests := []struct {
		name      string
		val       any
		wantErr   bool
		wantStart time.Time
	}{
		{
			name:      "time.Time value",
			val:       wantTime,
			wantStart: wantTime,
		},
		{
			name:      "RFC3339Nano string from persisted session state",
			val:       wantTime.Format(time.RFC3339Nano),
			wantStart: wantTime,
		},
		{
			name:      "whole-second RFC3339 string",
			val:       "2026-03-04T05:06:07Z",
			wantStart: time.Date(2026, 3, 4, 5, 6, 7, 0, time.UTC),
		},
		{
			name:      "RFC3339Nano string with numeric offset",
			val:       "2026-03-04T10:36:07.123456789+05:30",
			wantStart: wantTime,
		},
		{
			name:    "invalid timestamp string returns error",
			val:     "not-a-timestamp",
			wantErr: true,
		},
		{
			name:    "unsupported type returns error",
			val:     12345,
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			bank := &fakeMemoryBank{}
			svc := newTestMemoryService(t, bank, stateKey)
			inMem := session.InMemoryService()
			created, err := inMem.Create(t.Context(), &session.CreateRequest{
				AppName: "app",
				UserID:  "user1",
				State:   map[string]any{stateKey: tc.val},
			})
			if err != nil {
				t.Fatalf("Create() error = %v", err)
			}

			err = svc.AddSessionToMemory(t.Context(), created.Session)
			if tc.wantErr {
				if err == nil {
					t.Fatal("AddSessionToMemory() error = nil, want error")
				}
				return
			}
			if err != nil {
				t.Fatalf("AddSessionToMemory() error = %v", err)
			}
			gotStart := bank.lastGenReq.GetVertexSessionSource().GetStartTime().AsTime()
			if !gotStart.Equal(tc.wantStart) {
				t.Errorf("StartTime = %v, want %v", gotStart, tc.wantStart)
			}
		})
	}
}

func TestAddSessionToMemory_TimestampErrorsOmitState(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name  string
		value any
	}{
		{name: "malformed", value: "session-state-marker"},
		{name: "out-of-range month", value: "2026-13-04T05:06:07Z"},
		{name: "unsupported type", value: 987654321},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			bank := &fakeMemoryBank{}
			svc := newTestMemoryService(t, bank, "last_update")
			created, err := session.InMemoryService().Create(t.Context(), &session.CreateRequest{
				AppName: "app",
				UserID:  "user",
				State:   map[string]any{"last_update": tc.value},
			})
			if err != nil {
				t.Fatalf("Create() error = %v", err)
			}
			err = svc.AddSessionToMemory(t.Context(), created.Session)
			if err == nil {
				t.Fatal("AddSessionToMemory() error = nil, want error")
			}
			if strings.Contains(err.Error(), fmt.Sprint(tc.value)) {
				t.Error("error leaks session state value")
			}
			if bank.lastGenReq != nil {
				t.Error("invalid timestamp reached GenerateMemories")
			}
		})
	}
}

func TestUnsupportedMethods(t *testing.T) {
	svc := newTestMemoryService(t, &fakeMemoryBank{}, "")
	if err := svc.AddEventsToMemory(t.Context(), &memory.AddEventsRequest{}); !errors.Is(err, memory.ErrAddEventsUnsupported) {
		t.Errorf("AddEventsToMemory() error = %v, want ErrAddEventsUnsupported", err)
	}
	if err := svc.AddMemory(t.Context(), &memory.AddMemoryRequest{}); !errors.Is(err, memory.ErrAddMemoryUnsupported) {
		t.Errorf("AddMemory() error = %v, want ErrAddMemoryUnsupported", err)
	}
	if err := svc.DeleteMemory(t.Context(), &memory.DeleteRequest{}); !errors.Is(err, memory.ErrDeleteUnsupported) {
		t.Errorf("DeleteMemory() error = %v, want ErrDeleteUnsupported", err)
	}
}
