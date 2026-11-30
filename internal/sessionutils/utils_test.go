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

package sessionutils_test

import (
	"reflect"
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/internal/sessionutils"
)

// TestCloneValue_DeepCopiesNestedValues fails if a map or slice at any depth
// is shared with the original.
func TestCloneValue_DeepCopiesNestedValues(t *testing.T) {
	orig := map[string]any{"items": []any{map[string]any{"id": 1}}}

	got := sessionutils.CloneValue(orig)
	orig["items"].([]any)[0].(map[string]any)["id"] = 2
	orig["extra"] = true

	want := map[string]any{"items": []any{map[string]any{"id": 1}}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("CloneValue() changed with the original (-want +got):\n%s", diff)
	}
}

// TestCloneValue_SelfReferenceRefersToTheCopy fails if a map that holds itself
// is copied without end, or if the copy refers back to the original.
func TestCloneValue_SelfReferenceRefersToTheCopy(t *testing.T) {
	orig := map[string]any{}
	orig["self"] = orig

	got := sessionutils.CloneValue(orig)

	inner, ok := got["self"].(map[string]any)
	if !ok {
		t.Fatalf(`got["self"] = %T, want map[string]any`, got["self"])
	}
	if reflect.ValueOf(inner).Pointer() != reflect.ValueOf(got).Pointer() {
		t.Error(`got["self"] is not the copy itself`)
	}
	if reflect.ValueOf(inner).Pointer() == reflect.ValueOf(orig).Pointer() {
		t.Error(`got["self"] is the original map`)
	}
}

// TestCloneValue_SharedSliceIsCopiedOnce fails if two references to one slice
// come back as two unrelated copies, or as the original slice.
func TestCloneValue_SharedSliceIsCopiedOnce(t *testing.T) {
	shared := []any{"a"}
	orig := map[string]any{"x": shared, "y": shared}

	got := sessionutils.CloneValue(orig)
	got["x"].([]any)[0] = "b"

	if y := got["y"].([]any)[0]; y != "b" {
		t.Errorf(`got["y"][0] = %v, want "b": the copies of one slice must stay one slice`, y)
	}
	if shared[0] != "a" {
		t.Errorf("original slice changed to %v", shared[0])
	}
}

type record struct {
	Tags  []string
	count int
}

// TestCloneValue_KeepsUnexportedFieldsAndNils fails if an unexported struct
// field is lost, if an exported slice field is shared, or if a nil map, slice
// or interface comes back non-nil.
func TestCloneValue_KeepsUnexportedFieldsAndNils(t *testing.T) {
	orig := &record{Tags: []string{"t"}, count: 3}

	got := sessionutils.CloneValue(orig)
	orig.Tags[0] = "changed"

	if got.count != 3 || got.Tags[0] != "t" {
		t.Errorf("CloneValue(&record) = %+v, want {Tags:[t] count:3}", *got)
	}
	if m := sessionutils.CloneValue(map[string]any(nil)); m != nil {
		t.Errorf("CloneValue(nil map) = %#v, want nil", m)
	}
	if s := sessionutils.CloneValue([]any(nil)); s != nil {
		t.Errorf("CloneValue(nil slice) = %#v, want nil", s)
	}
	if v := sessionutils.CloneValue[any](nil); v != nil {
		t.Errorf("CloneValue[any](nil) = %#v, want nil", v)
	}
}
