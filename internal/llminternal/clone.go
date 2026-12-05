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

package llminternal

import (
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"time"
)

// clone copies src's data containers, with time.Time values copied by value.
// Inside an empty interface, values with unexported fields are preserved as an
// independent json.RawMessage instead of retaining references to private state.
// Other concrete types are preserved. Functions, channels, and unsafe pointers
// are retained as-is. Values that cannot be copied or exceed the reflection
// recursion limit return an error.
func clone[M any](src M) (M, error) {
	return cloneAtDepth(src, 0, snapshotOpaqueValues)
}

type opaqueCopyPolicy uint8

const (
	snapshotOpaqueValues opaqueCopyPolicy = iota
	preserveOpaqueValues
)

func cloneAtDepth[M any](src M, depth int, policy opaqueCopyPolicy) (M, error) {
	var dst M
	// Agent requests copy more deeply than adk-python to isolate callback edits
	// to nested configuration and history payloads.
	if err := policy.deepCopy(reflect.ValueOf(&src).Elem(), reflect.ValueOf(&dst).Elem(), depth); err != nil {
		var zero M
		return zero, err
	}
	return dst, nil
}

// maxCloneDepth counts reflection steps, including pointers and interfaces,
// to bound recursion through cyclic or excessively nested payloads.
const maxCloneDepth = 1024

var (
	errCloneDepth      = errors.New("maximum clone depth exceeded")
	errCloneUnexported = errors.New("cannot clone unexported field")
)

// cloneJSONError hides customer content while preserving the underlying error.
type cloneJSONError struct{ err error }

func (e *cloneJSONError) Error() string {
	return "clone JSON value: serialization failed"
}

func (e *cloneJSONError) Unwrap() error { return e.err }

func (policy opaqueCopyPolicy) deepCopy(src, dst reflect.Value, depth int) error {
	if depth > maxCloneDepth {
		return fmt.Errorf("%w: limit %d (cyclic or excessively nested value)", errCloneDepth, maxCloneDepth)
	}
	switch src.Kind() {
	case reflect.Struct:
		t := src.Type()
		if t == reflect.TypeFor[time.Time]() {
			// time.Time's API supports value copying, including its location data.
			dst.Set(src)
			return nil
		}
		if err := checkStructCopy(t); err != nil {
			return err
		}
		dst.Set(src)
		for i := range src.NumField() {
			field := dst.Field(i)
			if !assignedKind(field.Kind()) || depth == maxCloneDepth {
				if err := policy.deepCopy(src.Field(i), field, depth+1); err != nil {
					return err
				}
			}
		}
	case reflect.Interface:
		if src.IsNil() {
			return nil
		}
		valueCopy := reflect.New(src.Elem().Type()).Elem()
		if err := policy.deepCopy(src.Elem(), valueCopy, depth+1); err != nil {
			if !errors.Is(err, errCloneUnexported) {
				return err
			}
			if policy == preserveOpaqueValues {
				// Analytics relies on the original Go type to redact history values.
				dst.Set(src)
				return nil
			}
			if src.Type().NumMethod() != 0 {
				return err
			}
			// JSON preserves opaque payloads (including custom marshalers) without
			// exposing private state or rounding numbers through float64.
			raw, err := json.Marshal(src.Interface())
			if err != nil {
				return &cloneJSONError{err: err}
			}
			valueCopy = reflect.ValueOf(json.RawMessage(raw))
		}
		dst.Set(valueCopy)
	case reflect.Array, reflect.Slice:
		if src.Kind() == reflect.Slice {
			if src.IsNil() {
				return nil
			}
			dst.Set(reflect.MakeSlice(src.Type(), src.Len(), src.Cap()))
		}
		if assignedKind(src.Type().Elem().Kind()) && depth < maxCloneDepth {
			reflect.Copy(dst, src)
			return nil
		}
		for i := range src.Len() {
			if err := policy.deepCopy(src.Index(i), dst.Index(i), depth+1); err != nil {
				return err
			}
		}
	case reflect.Map:
		if src.IsNil() {
			return nil
		}
		t := src.Type()
		m := reflect.MakeMapWithSize(t, src.Len())
		key, val := reflect.New(t.Key()).Elem(), reflect.New(t.Elem()).Elem()
		atLimit := depth == maxCloneDepth
		deepKey := !assignedKind(t.Key().Kind()) || atLimit
		deepVal := !assignedKind(t.Elem().Kind()) || atLimit
		for it := src.MapRange(); it.Next(); {
			if deepKey {
				key.SetZero()
				if err := policy.deepCopy(it.Key(), key, depth+1); err != nil {
					return err
				}
			} else {
				key.SetIterKey(it)
			}
			if !key.Comparable() {
				return fmt.Errorf("cloned map key of type %v is not comparable", t.Key())
			}
			if deepVal {
				val.SetZero()
				if err := policy.deepCopy(it.Value(), val, depth+1); err != nil {
					return err
				}
			} else {
				val.SetIterValue(it)
			}
			m.SetMapIndex(key, val)
		}
		dst.Set(m)
	case reflect.Pointer:
		if src.IsNil() {
			return nil
		}
		newPtr := reflect.New(src.Elem().Type())
		if err := policy.deepCopy(src.Elem(), newPtr.Elem(), depth+1); err != nil {
			return err
		}
		dst.Set(newPtr)
	default:
		dst.Set(src)
	}
	return nil
}

// checkStructCopy checks fields stored inline before Set can read private state.
func checkStructCopy(t reflect.Type) error {
	for t.Kind() == reflect.Array && t.Len() > 0 {
		t = t.Elem()
	}
	if t.Kind() != reflect.Struct || t == reflect.TypeFor[time.Time]() {
		return nil
	}
	for field := range t.Fields() {
		if !field.IsExported() {
			return fmt.Errorf("%w %q in type %v", errCloneUnexported, field.Name, t)
		}
		if err := checkStructCopy(field.Type); err != nil {
			return err
		}
	}
	return nil
}

// assignedKind reports whether deepCopy copies values of kind k by assignment.
func assignedKind(k reflect.Kind) bool {
	switch k {
	case reflect.Struct, reflect.Slice, reflect.Map, reflect.Pointer, reflect.Interface, reflect.Array:
		return false
	}
	return true
}
