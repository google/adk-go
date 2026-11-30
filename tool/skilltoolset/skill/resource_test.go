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

package skill_test

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"strings"
	"sync"
	"testing"

	"google.golang.org/adk/v2/tool/skilltoolset/skill"
)

func TestResource_KindsAndImmutability(t *testing.T) {
	tests := []struct {
		name       string
		res        skill.Resource
		wantBinary bool
		wantText   string
	}{
		{name: "zero value", res: skill.Resource{}, wantBinary: false, wantText: ""},
		{name: "text", res: skill.TextResource("hello"), wantBinary: false, wantText: "hello"},
		{name: "empty text", res: skill.TextResource(""), wantBinary: false, wantText: ""},
		{name: "nil binary", res: skill.BinaryResource(nil), wantBinary: true, wantText: ""},
		{name: "empty binary", res: skill.BinaryResource([]byte{}), wantBinary: true, wantText: ""},
		{name: "binary that is valid UTF-8", res: skill.BinaryResource([]byte("valid utf-8")), wantBinary: true, wantText: "valid utf-8"},
		{name: "binary that is not UTF-8", res: skill.BinaryResource([]byte{0xff, 0xfe}), wantBinary: true, wantText: "\xff\xfe"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := tc.res.IsBinary(); got != tc.wantBinary {
				t.Errorf("IsBinary() = %v, want %v", got, tc.wantBinary)
			}
			if got := tc.res.Text(); got != tc.wantText {
				t.Errorf("Text() = %q, want %q", got, tc.wantText)
			}
			if got := tc.res.Bytes(); !bytes.Equal(got, []byte(tc.wantText)) {
				t.Errorf("Bytes() = %q, want %q", got, tc.wantText)
			}
		})
	}

	t.Run("BinaryResource copies its input and Bytes copies its output", func(t *testing.T) {
		in := []byte("valid utf-8")
		r := skill.BinaryResource(in)
		in[0] = 'X'
		out := r.Bytes()
		out[0] = 'Z'
		if got := r.Bytes(); string(got) != "valid utf-8" {
			t.Errorf("Bytes() after changing the input and an earlier output = %q, want %q", got, "valid utf-8")
		}
		if !r.IsBinary() {
			t.Error("IsBinary() = false, want true")
		}
	})
}

// resSource is a Source that only streams bytes: it does not implement
// skill.ResourceReader. It records whether the stream it returned was closed.
type resSource struct {
	content []byte
	loadErr error
	readErr error

	mu     sync.Mutex
	closed bool
}

func (s *resSource) ListFrontmatters(context.Context) ([]*skill.Frontmatter, error) { return nil, nil }

func (s *resSource) ListResources(context.Context, string, string) ([]string, error) {
	return nil, nil
}

func (s *resSource) LoadFrontmatter(context.Context, string) (*skill.Frontmatter, error) {
	return nil, skill.ErrSkillNotFound
}

func (s *resSource) LoadInstructions(context.Context, string) (string, error) {
	return "", skill.ErrSkillNotFound
}

func (s *resSource) LoadResource(context.Context, string, string) (io.ReadCloser, error) {
	if s.loadErr != nil {
		return nil, s.loadErr
	}
	var r io.Reader = bytes.NewReader(s.content)
	if s.readErr != nil {
		r = io.MultiReader(r, resErrReader{s.readErr})
	}
	return &resStream{Reader: r, src: s}, nil
}

func (s *resSource) wasClosed() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.closed
}

type resStream struct {
	io.Reader
	src *resSource
}

func (r *resStream) Close() error {
	r.src.mu.Lock()
	defer r.src.mu.Unlock()
	r.src.closed = true
	return nil
}

type resErrReader struct{ err error }

func (r resErrReader) Read([]byte) (int, error) { return 0, r.err }

// resTypedSource is a resSource that also implements skill.ResourceReader.
type resTypedSource struct {
	resSource
	resource skill.Resource
}

func (s *resTypedSource) ReadResource(context.Context, string, string) (skill.Resource, error) {
	return s.resource, nil
}

func TestReadResource_UntypedSourceFallbackAndCap(t *testing.T) {
	const limit = 10 * 1024 * 1024
	readErr := errors.New("disk failure")

	successes := []struct {
		name       string
		content    []byte
		wantBinary bool
	}{
		{name: "valid UTF-8 is text", content: []byte("hello"), wantBinary: false},
		{name: "invalid UTF-8 is binary", content: []byte{0xff, 0xfe}, wantBinary: true},
		{name: "empty stream is text", content: []byte{}, wantBinary: false},
		{name: "exactly the limit", content: make([]byte, limit), wantBinary: false},
	}
	for _, tc := range successes {
		t.Run(tc.name, func(t *testing.T) {
			src := &resSource{content: tc.content}
			res, err := skill.ReadResource(t.Context(), src, "s", "assets/x")
			if err != nil {
				t.Fatalf("ReadResource() error = %v", err)
			}
			if res.IsBinary() != tc.wantBinary {
				t.Errorf("IsBinary() = %v, want %v", res.IsBinary(), tc.wantBinary)
			}
			if !bytes.Equal(res.Bytes(), tc.content) {
				t.Errorf("Bytes() differ from the stream: got %d bytes, want %d", len(res.Bytes()), len(tc.content))
			}
			if !src.wasClosed() {
				t.Error("the stream was not closed")
			}
		})
	}

	t.Run("one byte over the limit", func(t *testing.T) {
		src := &resSource{content: make([]byte, limit+1)}
		_, err := skill.ReadResource(t.Context(), src, "s", "assets/x")
		if err == nil || !strings.Contains(err.Error(), "exceeds 10485760 bytes limit") {
			t.Errorf("ReadResource() error = %v, want one containing %q", err, "exceeds 10485760 bytes limit")
		}
		if !src.wasClosed() {
			t.Error("the stream was not closed")
		}
	})

	t.Run("read failure", func(t *testing.T) {
		src := &resSource{content: []byte("partial"), readErr: readErr}
		_, err := skill.ReadResource(t.Context(), src, "s", "assets/x")
		if !errors.Is(err, readErr) {
			t.Errorf("ReadResource() error = %v, want errors.Is %v", err, readErr)
		}
		if !src.wasClosed() {
			t.Error("the stream was not closed")
		}
	})

	t.Run("LoadResource error is returned as it came", func(t *testing.T) {
		loadErr := fmt.Errorf("%w: %q", skill.ErrResourceNotFound, "assets/x")
		src := &resSource{loadErr: loadErr}
		_, err := skill.ReadResource(t.Context(), src, "s", "assets/x")
		if err != loadErr {
			t.Errorf("ReadResource() error = %v, want %v unchanged", err, loadErr)
		}
	})

	t.Run("a ResourceReader decides the kind and has no limit", func(t *testing.T) {
		big := make([]byte, limit+1)
		src := &resTypedSource{
			resSource: resSource{content: []byte("ignored stream")},
			resource:  skill.BinaryResource(big),
		}
		res, err := skill.ReadResource(t.Context(), src, "s", "assets/x")
		if err != nil {
			t.Fatalf("ReadResource() error = %v", err)
		}
		if !res.IsBinary() {
			t.Error("IsBinary() = false, want true")
		}
		if got := len(res.Bytes()); got != limit+1 {
			t.Errorf("len(Bytes()) = %d, want %d", got, limit+1)
		}
	})
}

// resStreamOnly hides the ResourceReader of the Source it embeds, so that
// only its byte stream is visible.
type resStreamOnly struct{ skill.Source }

func resFromSkills(t *testing.T, name string, res skill.Resources) skill.Source {
	t.Helper()
	src, err := skill.NewSourceFromSkills(skill.Skill{
		Frontmatter: skill.Frontmatter{Name: name, Description: "d"},
		Resources:   res,
	})
	if err != nil {
		t.Fatalf("NewSourceFromSkills(%q) error = %v", name, err)
	}
	return src
}

func resCheckBinary(t *testing.T, src skill.Source, name, resourcePath, want string) {
	t.Helper()
	res, err := skill.ReadResource(t.Context(), src, name, resourcePath)
	if err != nil {
		t.Fatalf("ReadResource(%q, %q) error = %v", name, resourcePath, err)
	}
	if !res.IsBinary() {
		t.Errorf("ReadResource(%q, %q).IsBinary() = false, want true", name, resourcePath)
	}
	if got := string(res.Bytes()); got != want {
		t.Errorf("ReadResource(%q, %q).Bytes() = %q, want %q", name, resourcePath, got, want)
	}
}

func TestResourceReader_ForwardedThroughMergedAndFrontmatterPreload(t *testing.T) {
	src1 := resFromSkills(t, "skill1", skill.Resources{
		References: map[string]skill.Resource{"a.md": skill.TextResource("a")},
	})
	src2 := resFromSkills(t, "skill2", skill.Resources{
		Assets: map[string]skill.Resource{"data.bin": skill.BinaryResource([]byte("utf8-binary"))},
	})
	// The second source also holds a skill1; the merged source must not reach it.
	shadowed := resFromSkills(t, "skill1", skill.Resources{
		References: map[string]skill.Resource{"only-in-shadowed.md": skill.TextResource("x")},
	})

	t.Run("merged", func(t *testing.T) {
		resCheckBinary(t, skill.NewMergedSource(src1, src2), "skill2", "assets/data.bin", "utf8-binary")
	})

	t.Run("frontmatter preload", func(t *testing.T) {
		preload, _, err := skill.WithFrontmatterPreloadSource(t.Context(), src2)
		if err != nil {
			t.Fatalf("WithFrontmatterPreloadSource() error = %v", err)
		}
		resCheckBinary(t, preload, "skill2", "assets/data.bin", "utf8-binary")
	})

	t.Run("frontmatter preload over merged", func(t *testing.T) {
		preload, _, err := skill.WithFrontmatterPreloadSource(t.Context(), skill.NewMergedSource(src1, src2))
		if err != nil {
			t.Fatalf("WithFrontmatterPreloadSource() error = %v", err)
		}
		resCheckBinary(t, preload, "skill2", "assets/data.bin", "utf8-binary")
	})

	t.Run("merged errors", func(t *testing.T) {
		merged := skill.NewMergedSource(src1, shadowed)
		if _, err := skill.ReadResource(t.Context(), merged, "skill1", "references/only-in-shadowed.md"); !errors.Is(err, skill.ErrResourceNotFound) {
			t.Errorf("ReadResource(skill1 missing in first source) error = %v, want %v", err, skill.ErrResourceNotFound)
		}
		if _, err := skill.ReadResource(t.Context(), merged, "unknown", "references/a.md"); !errors.Is(err, skill.ErrSkillNotFound) {
			t.Errorf("ReadResource(unknown skill) error = %v, want %v", err, skill.ErrSkillNotFound)
		}
	})

	t.Run("complete preload keeps the kind", func(t *testing.T) {
		base := resFromSkills(t, "skill1", skill.Resources{
			Assets: map[string]skill.Resource{"image.png": skill.BinaryResource([]byte("fake image content"))},
		})
		preload, _, err := skill.WithCompletePreloadSource(t.Context(), base)
		if err != nil {
			t.Fatalf("WithCompletePreloadSource() error = %v", err)
		}
		resCheckBinary(t, preload, "skill1", "assets/image.png", "fake image content")

		rc, err := preload.LoadResource(t.Context(), "skill1", "assets/image.png")
		if err != nil {
			t.Fatalf("LoadResource() error = %v", err)
		}
		got, err := io.ReadAll(rc)
		if err != nil {
			t.Fatalf("reading LoadResource(): %v", err)
		}
		if err := rc.Close(); err != nil {
			t.Errorf("closing LoadResource(): %v", err)
		}
		if string(got) != "fake image content" {
			t.Errorf("LoadResource() content = %q, want %q", got, "fake image content")
		}
	})

	t.Run("complete preload errors", func(t *testing.T) {
		preload, _, err := skill.WithCompletePreloadSource(t.Context(), src1)
		if err != nil {
			t.Fatalf("WithCompletePreloadSource() error = %v", err)
		}
		if _, err := skill.ReadResource(t.Context(), preload, "skill1", "references/missing.md"); !errors.Is(err, skill.ErrResourceNotFound) {
			t.Errorf("ReadResource(missing resource) error = %v, want %v", err, skill.ErrResourceNotFound)
		}
		if _, err := skill.ReadResource(t.Context(), preload, "unknown", "references/a.md"); !errors.Is(err, skill.ErrSkillNotFound) {
			t.Errorf("ReadResource(unknown skill) error = %v, want %v", err, skill.ErrSkillNotFound)
		}
	})

	t.Run("complete preload over a stream-only base keeps the limit", func(t *testing.T) {
		base := resFromSkills(t, "skill1", skill.Resources{
			Assets: map[string]skill.Resource{"big.bin": skill.TextResource(string(make([]byte, 10*1024*1024+1)))},
		})
		if _, _, err := skill.WithCompletePreloadSource(t.Context(), resStreamOnly{base}); err == nil {
			t.Error("WithCompletePreloadSource() error = nil, want an error for a resource over the limit")
		}
	})
}
