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

package skill

import (
	"context"
	"unicode/utf8"
)

// Resource is the content of a reference or an asset: text or binary.
//
// The kind is the one the resource was built with, by [TextResource] or
// [BinaryResource]; it never depends on the content, so a binary resource whose
// bytes are valid UTF-8 stays binary. Its zero value is an empty text resource.
// It is immutable; all methods are safe for concurrent use.
type Resource struct {
	content string
	binary  bool
}

// TextResource returns a text resource with content s.
func TextResource(s string) Resource {
	return Resource{content: s}
}

// BinaryResource returns a binary resource with a copy of b as its content;
// later changes to b do not show in the resource. A nil or empty b gives an
// empty binary resource.
func BinaryResource(b []byte) Resource {
	return Resource{content: string(b), binary: true}
}

// IsBinary reports whether r was built as a binary resource. It reports the
// stored kind and never inspects the content.
func (r Resource) IsBinary() bool {
	return r.binary
}

// Text returns the content of r as a string, for either kind.
func (r Resource) Text() string {
	return r.content
}

// Bytes returns a fresh copy of the content of r, for either kind. The caller
// may modify the returned slice.
func (r Resource) Bytes() []byte {
	return []byte(r.content)
}

// ResourceReader is implemented by a Source that knows whether each
// resource is text or binary. [ReadResource] uses it when a Source implements
// it.
//
// Implementations must be safe for concurrent use.
type ResourceReader interface {
	// ReadResource returns the resource at resourcePath of the skill name,
	// with its kind. It returns the same sentinel errors as Source.LoadResource.
	ReadResource(ctx context.Context, name, resourcePath string) (Resource, error)
}

// ReadResource reads the resource at resourcePath of the skill name from src
// and reports its kind. src must not be nil.
//
// If src implements [ResourceReader], ReadResource returns the result and the
// error of its ReadResource method unchanged, with no size limit.
//
// Otherwise it reads the stream of src.LoadResource, closes it, and returns a
// text resource when the bytes are valid UTF-8 and a binary resource when they
// are not. An error of LoadResource is returned as it came, so errors.Is
// matches the sentinel errors of this package. A failed read returns an error
// that wraps the read error, and a stream longer than 10 MiB returns an error
// that says the resource exceeds the limit.
func ReadResource(ctx context.Context, src Source, name, resourcePath string) (Resource, error) {
	if reader, ok := src.(ResourceReader); ok {
		return reader.ReadResource(ctx, name, resourcePath)
	}
	stream, err := src.LoadResource(ctx, name, resourcePath)
	if err != nil {
		return Resource{}, err
	}
	data, err := readCapped(stream)
	_ = stream.Close()
	if err != nil {
		return Resource{}, err
	}
	if !utf8.Valid(data) {
		return BinaryResource(data), nil
	}
	return TextResource(string(data)), nil
}
