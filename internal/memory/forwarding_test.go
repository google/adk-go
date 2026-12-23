// Copyright 2025 Google LLC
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

package memory_test

import (
	"errors"
	"testing"

	memoryinternal "google.golang.org/adk/v2/internal/memory"
	"google.golang.org/adk/v2/memory"
)

func TestForwardingService_UnsupportedMethods(t *testing.T) {
	svc := memoryinternal.NewForwardingService(&memoryinternal.Memory{Service: memory.InMemoryService()})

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
