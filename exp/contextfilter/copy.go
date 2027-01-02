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

package contextfilter

import (
	"cmp"
	"errors"
	"reflect"
	"slices"

	"google.golang.org/genai"
)

var errUncopyableContent = errors.New("content contains a value that cannot be safely copied")

type copyVisit struct {
	typ reflect.Type
	ptr uintptr
	len int
	cap int
}

type copyState struct {
	seen   map[copyVisit]reflect.Value
	maps   map[uintptr]reflect.Type
	ranges []copyRange
}

type copyRange struct{ start, end uintptr }

func (s *copyState) reserve(start, size uintptr) {
	if size != 0 {
		s.ranges = append(s.ranges, copyRange{start: start, end: start + size})
	}
}

// copyContents isolates the filter from the request and rejects values whose
// relationships cannot be preserved without sharing memory with the request.
func copyContents(contents []*genai.Content) ([]*genai.Content, error) {
	state := &copyState{seen: make(map[copyVisit]reflect.Value), maps: make(map[uintptr]reflect.Type)}
	v, err := copyValue(reflect.ValueOf(contents), state)
	if err != nil {
		return nil, err
	}
	slices.SortFunc(state.ranges, func(a, b copyRange) int {
		return cmp.Compare(a.start, b.start)
	})
	for i := 1; i < len(state.ranges); i++ {
		if state.ranges[i].start < state.ranges[i-1].end {
			return nil, errUncopyableContent
		}
	}
	return v.Interface().([]*genai.Content), nil
}

func copyValue(v reflect.Value, state *copyState) (reflect.Value, error) {
	switch v.Kind() {
	case reflect.Interface:
		if v.IsNil() {
			return v, nil
		}
		x, err := copyValue(v.Elem(), state)
		if err != nil {
			return reflect.Value{}, err
		}
		out := reflect.New(v.Type()).Elem()
		out.Set(x)
		return out, nil
	case reflect.Pointer, reflect.Map, reflect.Slice:
		if v.IsNil() {
			return v, nil
		}
		key := copyVisit{typ: v.Type()}
		key.ptr = uintptr(v.UnsafePointer())
		if v.Kind() == reflect.Slice {
			key.len = v.Len()
			key.cap = v.Cap()
		}
		if out, ok := state.seen[key]; ok {
			return out, nil
		}
		switch v.Kind() {
		case reflect.Pointer:
			state.reserve(key.ptr, v.Type().Elem().Size())
			out := reflect.New(v.Type().Elem())
			if out.Type() != v.Type() {
				out = out.Convert(v.Type())
			}
			state.seen[key] = out
			x, err := copyValue(v.Elem(), state)
			if err != nil {
				return reflect.Value{}, err
			}
			out.Elem().Set(x)
			return out, nil
		case reflect.Slice:
			size := v.Type().Elem().Size()
			state.reserve(key.ptr, size*uintptr(v.Cap()))
			out := reflect.MakeSlice(v.Type(), v.Len(), v.Cap())
			state.seen[key] = out
			full := v.Slice(0, v.Cap())
			fullOut := out.Slice(0, out.Cap())
			for i := range full.Len() {
				x, err := copyValue(full.Index(i), state)
				if err != nil {
					return reflect.Value{}, err
				}
				fullOut.Index(i).Set(x)
			}
			return out, nil
		default:
			if t, ok := state.maps[key.ptr]; ok && t != v.Type() {
				return reflect.Value{}, errUncopyableContent
			}
			state.maps[key.ptr] = v.Type()
			out := reflect.MakeMapWithSize(v.Type(), v.Len())
			state.seen[key] = out
			for iter := v.MapRange(); iter.Next(); {
				if containsReference(iter.Key().Type()) {
					return reflect.Value{}, errUncopyableContent
				}
				x, err := copyValue(iter.Value(), state)
				if err != nil {
					return reflect.Value{}, err
				}
				out.SetMapIndex(iter.Key(), x)
			}
			return out, nil
		}
	case reflect.Struct:
		out := reflect.New(v.Type()).Elem()
		out.Set(v)
		for i := range v.NumField() {
			if !v.Type().Field(i).IsExported() {
				if containsReference(v.Field(i).Type()) && !v.Field(i).IsZero() {
					return reflect.Value{}, errUncopyableContent
				}
				continue
			}
			x, err := copyValue(v.Field(i), state)
			if err != nil {
				return reflect.Value{}, err
			}
			out.Field(i).Set(x)
		}
		return out, nil
	case reflect.Array:
		out := reflect.New(v.Type()).Elem()
		for i := range v.Len() {
			x, err := copyValue(v.Index(i), state)
			if err != nil {
				return reflect.Value{}, err
			}
			out.Index(i).Set(x)
		}
		return out, nil
	case reflect.Chan, reflect.Func, reflect.UnsafePointer:
		if !v.IsNil() {
			return reflect.Value{}, errUncopyableContent
		}
		return v, nil
	default:
		return v, nil
	}
}

func containsReference(t reflect.Type) bool {
	switch t.Kind() {
	case reflect.Pointer, reflect.Map, reflect.Slice, reflect.Interface, reflect.Chan, reflect.Func, reflect.UnsafePointer:
		return true
	case reflect.Array:
		return containsReference(t.Elem())
	case reflect.Struct:
		for f := range t.Fields() {
			if containsReference(f.Type) {
				return true
			}
		}
	}
	return false
}
