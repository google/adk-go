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

package converters

import "fmt"

// AppendConverted appends the result of one part converter call, converted, to
// dst and returns the extended slice with a nil error. The elements of
// converted keep their order; a nil or empty converted adds nothing.
//
// When converted holds a nil element, it returns nil and an error naming the
// index of the first one in converted: "part converter returned a nil part at
// index <j>". The caller adds the index of the source part. Neither argument is
// modified.
func AppendConverted[T any](dst, converted []*T) ([]*T, error) {
	for j, part := range converted {
		if part == nil {
			return nil, fmt.Errorf("part converter returned a nil part at index %d", j)
		}
	}
	return append(dst, converted...), nil
}

// Single turns the result of a conversion that yields at most one part into
// the slice result of a part converter: (nil, err) when err is not nil, with
// err unchanged; (nil, nil) when part is nil, so that a part the conversion
// left out contributes no element; otherwise a slice holding only part.
func Single[T any](part *T, err error) ([]*T, error) {
	if err != nil {
		return nil, err
	}
	if part == nil {
		return nil, nil
	}
	return []*T{part}, nil
}
