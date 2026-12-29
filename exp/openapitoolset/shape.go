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

package openapitoolset

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/url"
	"regexp"
	"slices"
	"strings"

	"go.yaml.in/yaml/v4"
)

// componentRef matches the decoded fragment of a $ref that names a whole
// component, the only local target a spec may refer to; see limits.go. The
// sections are those kin-openapi's Components holds as typed fields: it keeps
// any other, OpenAPI 3.1's pathItems included, as untyped extension data.
var componentRef = regexp.MustCompile(`^/components/(schemas|parameters|headers|requestBodies|responses|securitySchemes|examples|links|callbacks)/[^/]+$`)

// checkRef returns an error wrapping errRefTarget when ref is a local
// reference that does not name a whole component. Other references are left
// to the loader, which refuses those to another document. The fragment is
// matched as kin-openapi reads it: url.Parse percent-decodes it before it is
// split on "/", so "X%2Fexample" is two path segments, not one name.
func checkRef(ref string) error {
	if !strings.HasPrefix(ref, "#") {
		return nil
	}
	if u, err := url.Parse(ref); err != nil || !componentRef.MatchString(u.Fragment) {
		return fmt.Errorf("%w: %q", errRefTarget, ref)
	}
	return nil
}

// isRefKey reports whether key names a $ref as a decoder may read it: the
// legacy encoding/json kin-openapi uses when built with Go 1.26 matches
// object keys to its Ref field without regard to case.
func isRefKey(key string) bool {
	return strings.EqualFold(key, "$ref")
}

// checkShape checks data before kin-openapi decodes it, against what the
// loader would otherwise spend time and memory on: how deeply it nests, where
// its $refs point, and, for YAML, what its aliases expand to. A document with
// no top-level "openapi" key, such as a Swagger 2.0 spec, is refused here as
// the version check after loading would refuse it, so that it cannot reach
// the loader without its $refs checked; its $refs, which Swagger writes as
// #/definitions/..., are then not reported. Data that does not parse is left
// for the loader to report.
func checkShape(data []byte, lim *specLimits) error {
	var sh shape
	if json.Valid(data) {
		if err := sh.checkJSON(data); err != nil {
			return err
		}
	} else {
		var root yaml.Node
		if err := yaml.Unmarshal(data, &root); err != nil {
			return nil
		}
		// The aliases are measured first: the walk below follows them, and
		// is bounded by what they may add.
		c := aliasCounter{budget: &lim.aliases, sizes: map[*yaml.Node]amount{}, open: map[*yaml.Node]bool{}}
		if err := c.walk(&root); err != nil {
			return err
		}
		if err := sh.checkYAML(&root); err != nil {
			return err
		}
	}
	if !sh.hasVersion {
		return fmt.Errorf("%w: openapi version %q", errUnsupportedVersion, "")
	}
	return sh.refErr
}

// shape is what checking a document found: whether it has a top-level
// "openapi" key, and the error for its first $ref that does not name a whole
// component.
type shape struct {
	hasVersion bool
	refErr     error
}

func (sh *shape) ref(s string) {
	if sh.refErr == nil {
		sh.refErr = checkRef(s)
	}
}

// checkJSON streams the tokens of data, which is valid JSON, without building
// the document, and returns errSpecTooDeep for one nested deeper than
// maxDepth.
func (sh *shape) checkJSON(data []byte) error {
	type frame struct{ object, keyNext bool }
	var stack []frame
	// valueDone notes that a value was read: in an object, a key comes next.
	valueDone := func() {
		if n := len(stack); n > 0 && stack[n-1].object {
			stack[n-1].keyNext = true
		}
	}
	refNext := false
	dec := json.NewDecoder(bytes.NewReader(data))
	// Numbers stay text: json.Valid accepts 1e400, which a float64 cannot
	// hold, and a Token error there would end the scan early.
	dec.UseNumber()
	for {
		tok, err := dec.Token()
		if err == io.EOF {
			return nil
		}
		if err != nil {
			// data is valid JSON, so this does not happen; refuse rather
			// than leave the rest unchecked.
			return fmt.Errorf("openapitoolset: checking the spec: %w", err)
		}
		d, isDelim := tok.(json.Delim)
		switch n := len(stack); {
		case isDelim && (d == '}' || d == ']'):
			stack = stack[:n-1]
			valueDone()
		case n > 0 && stack[n-1].keyNext:
			key, _ := tok.(string)
			refNext = isRefKey(key)
			if n == 1 && stack[0].object && tok == "openapi" {
				sh.hasVersion = true
			}
			stack[n-1].keyNext = false
		case isDelim:
			if stack = append(stack, frame{object: d == '{', keyNext: d == '{'}); len(stack) > maxDepth {
				return errSpecTooDeep
			}
			refNext = false
		default:
			if s, ok := tok.(string); ok && refNext {
				sh.ref(s)
			}
			refNext = false
			valueDone()
		}
	}
}

// checkYAML walks the document at root, aliases followed, and returns
// errSpecTooDeep for one nested deeper than maxDepth.
func (sh *shape) checkYAML(root *yaml.Node) error {
	doc := root
	if doc.Kind == yaml.DocumentNode && len(doc.Content) == 1 {
		doc = doc.Content[0]
	}
	if doc.Kind == yaml.MappingNode {
		for i := 0; i+1 < len(doc.Content); i += 2 {
			if doc.Content[i].Value == "openapi" {
				sh.hasVersion = true
			}
		}
	}
	return (&yamlShape{shape: sh, open: map[*yaml.Node]bool{}}).walk(root, 0)
}

// yamlShape walks a YAML node tree as the decoder would expand it, aliases
// followed.
type yamlShape struct {
	shape *shape
	// open holds the anchors being walked, so that an anchor whose value
	// aliases itself, which the decoder rejects, does not recurse forever.
	open map[*yaml.Node]bool
}

// walk checks the tree at n, depth levels deep.
func (w *yamlShape) walk(n *yaml.Node, depth int) error {
	switch n.Kind {
	case yaml.AliasNode:
		if n.Alias == nil || w.open[n.Alias] {
			return nil
		}
		w.open[n.Alias] = true
		defer delete(w.open, n.Alias)
		return w.walk(n.Alias, depth)
	case yaml.MappingNode, yaml.SequenceNode:
		if depth++; depth > maxDepth {
			return errSpecTooDeep
		}
	}
	for i, child := range n.Content {
		if n.Kind == yaml.MappingNode && i%2 == 1 && slices.ContainsFunc(texts(n.Content[i-1]), isRefKey) {
			for _, s := range texts(child) {
				w.shape.ref(s)
			}
		}
		if err := w.walk(child, depth); err != nil {
			return err
		}
	}
	return nil
}

// texts returns every string kin-openapi may read from n as a mapping key or
// a $ref value, so that a key is taken for "$ref" and a value checked as a
// $ref whichever of them kin-openapi uses:
//
//   - n's own text. For an alias that is its anchor's name, which kin-openapi
//     uses as the key when the alias stands for a mapping or a sequence, so
//     {*$ref : ...} with "&$ref {a: b}" is a $ref.
//   - For an alias of a scalar, or a scalar, the scalar's text, as the decoder
//     reads an alias.
//   - For a !!binary scalar, its text base64-decoded, as the decoder reads it
//     into a string: "!!binary I2...", which checkRef would not take for a
//     local reference, can decode to "#/...".
func texts(n *yaml.Node) []string {
	out := []string{n.Value}
	for n.Kind == yaml.AliasNode && n.Alias != nil {
		n = n.Alias
	}
	if n.Kind != yaml.ScalarNode {
		return out
	}
	out = append(out, n.Value)
	if n.ShortTag() == "!!binary" {
		if b, err := base64.StdEncoding.DecodeString(strings.Join(strings.Fields(n.Value), "")); err == nil {
			out = append(out, string(b))
		}
	}
	return out
}
