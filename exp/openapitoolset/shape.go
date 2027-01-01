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
	"reflect"
	"slices"
	"strings"

	"github.com/getkin/kin-openapi/openapi3"
	"go.yaml.in/yaml/v4"
)

// The Go types of the document kin-openapi decodes a spec into. A $ref is
// followed by walking the decoded document to its target, so the type at each
// step says whether the target is typed data the loader shares or untyped data
// it decodes anew for every reference; see limits.go.
var (
	documentType   = reflect.TypeFor[openapi3.T]()
	pathsType      = reflect.TypeFor[openapi3.Paths]()
	responsesType  = reflect.TypeFor[openapi3.Responses]()
	callbackType   = reflect.TypeFor[openapi3.Callback]()
	boolSchemaType = reflect.TypeFor[openapi3.BoolSchema]()
	// The maplike collections and the $ref wrappers hold their values behind
	// pointers to these.
	pathItemPtrType    = reflect.TypeFor[*openapi3.PathItem]()
	responseRefPtrType = reflect.TypeFor[*openapi3.ResponseRef]()
	schemaRefPtrType   = reflect.TypeFor[*openapi3.SchemaRef]()
)

// typedChild returns the Go type kin-openapi decodes the value under key of a
// value of type t into, or nil when that value is untyped data: an any, a
// collection of them, an extension or any other key the struct does not
// declare. It follows kin-openapi's own walk of a reference target
// (openapi3's drillIntoField): declared yaml fields, the maplike collections,
// the struct a type embeds, and the Value of a $ref wrapper.
func typedChild(t reflect.Type, key string) reflect.Type {
	if t == nil {
		return nil
	}
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	switch t.Kind() {
	case reflect.Struct:
		switch t {
		// Paths, Responses and Callback keep their entries in an unexported
		// map, which kin-openapi reads for any key.
		case pathsType, callbackType:
			return pathItemPtrType
		case responsesType:
			return responseRefPtrType
		// A boolean schema is decoded into a SchemaRef.
		case boolSchemaType:
			return typedChild(schemaRefPtrType, key)
		}
		for f := range t.Fields() {
			tag := f.Tag.Get("yaml")
			if tag == "-" || !f.IsExported() {
				continue
			}
			if name, _, _ := strings.Cut(tag, ","); name != "" && name == key {
				return f.Type
			}
		}
		// Header embeds Parameter and is decoded as one.
		for f := range t.Fields() {
			if f.Anonymous {
				if ft := typedChild(f.Type, key); ft != nil {
					return ft
				}
			}
		}
		// The $ref wrappers declare no fields of their own: kin-openapi digs
		// into the Value of the value they point at.
		if f, ok := t.FieldByName("Value"); ok && f.IsExported() {
			return typedChild(f.Type, key)
		}
		return nil
	case reflect.Map, reflect.Slice, reflect.Array:
		if isUntyped(t.Elem()) {
			return nil
		}
		return t.Elem()
	}
	return nil
}

// isUntyped reports whether values of type t are untyped data, which
// kin-openapi decodes anew for every reference that lands on them: an any, or
// a collection of them such as map[string]any or []any.
func isUntyped(t reflect.Type) bool {
	for t != nil && t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	if t == nil {
		return true
	}
	switch t.Kind() {
	case reflect.Interface:
		return true
	case reflect.Map, reflect.Slice, reflect.Array:
		return isUntyped(t.Elem())
	}
	return false
}

// elemType returns the Go type of the elements of a slice or array of type t,
// or nil when the elements are untyped data.
func elemType(t reflect.Type) reflect.Type {
	if t == nil {
		return nil
	}
	for t.Kind() == reflect.Pointer {
		t = t.Elem()
	}
	if t.Kind() != reflect.Slice && t.Kind() != reflect.Array {
		return nil
	}
	if isUntyped(t.Elem()) {
		return nil
	}
	return t.Elem()
}

// refTargetType returns the Go type kin-openapi decodes the target of a local
// $ref into, or nil when the target is untyped data or the fragment is not a
// JSON pointer. The fragment is walked as kin-openapi walks it: url.Parse has
// already percent-decoded it, so "X%2Fexample" is two path segments and not
// one name, and each segment has its ~1 and ~0 unescaped.
func refTargetType(fragment string) reflect.Type {
	if fragment == "" {
		fragment = "/"
	}
	if !strings.HasPrefix(fragment, "/") {
		return nil
	}
	t := documentType
	for part := range strings.SplitSeq(fragment[1:], "/") {
		part = strings.ReplaceAll(strings.ReplaceAll(part, "~1", "/"), "~0", "~")
		if t = typedChild(t, part); t == nil {
			return nil
		}
	}
	if isUntyped(t) {
		return nil
	}
	return t
}

// checkRef returns an error wrapping errRefTarget when ref is a local
// reference whose target is untyped data. Other references are left to the
// loader, which refuses those to another document and those that point at
// nothing.
func checkRef(ref string) error {
	if !strings.HasPrefix(ref, "#") {
		return nil
	}
	if u, err := url.Parse(ref); err != nil || refTargetType(u.Fragment) == nil {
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

// isMergeKey reports whether key is a YAML merge key rather than an ordinary
// member. Only a plain << merges; quoted, it is a member named "<<", which the
// JSON path keeps as an ordinary key. The test is kin-openapi's own, so that a
// mapping this walk calls ordinary is one the decoder does too.
func isMergeKey(key *yaml.Node) bool {
	if key.Tag == "!!merge" {
		return true
	}
	return key.Value == "<<" && key.Style == 0 && (key.Tag == "" || key.Tag == "!!str")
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
// "openapi" key, and the error for its first $ref that ends in untyped data.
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
// maxDepth. The type of each object and array is tracked so that only the
// $refs kin-openapi follows are checked: one written inside untyped data,
// such as an extension or an example, is never resolved.
func (sh *shape) checkJSON(data []byte) error {
	type frame struct {
		object, keyNext bool
		// typ is the Go type of this object or array, or nil when it is
		// untyped data.
		typ reflect.Type
		// child is the Go type of the next value of an object.
		child reflect.Type
	}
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
			stack[n-1].child = typedChild(stack[n-1].typ, key)
			stack[n-1].keyNext = false
		case isDelim:
			var typ reflect.Type
			switch {
			case n == 0:
				typ = documentType
			case stack[n-1].object:
				typ = stack[n-1].child
			default:
				typ = elemType(stack[n-1].typ)
			}
			if stack = append(stack, frame{object: d == '{', keyNext: d == '{', typ: typ}); len(stack) > maxDepth {
				return errSpecTooDeep
			}
			refNext = false
		default:
			if s, ok := tok.(string); ok && refNext && n > 0 && stack[n-1].typ != nil {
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
	return (&yamlShape{shape: sh, open: map[*yaml.Node]bool{}}).walk(root, 0, documentType)
}

// yamlShape walks a YAML node tree as the decoder would expand it, aliases
// followed.
type yamlShape struct {
	shape *shape
	// open holds the anchors being walked, so that an anchor whose value
	// aliases itself, which the decoder rejects, does not recurse forever.
	open map[*yaml.Node]bool
}

// walk checks the tree at n, depth levels deep, with typ the Go type the
// decoder holds it in (nil for untyped data). A $ref is checked only at a
// typed position: one inside untyped data is never resolved.
func (w *yamlShape) walk(n *yaml.Node, depth int, typ reflect.Type) error {
	switch n.Kind {
	case yaml.AliasNode:
		if n.Alias == nil || w.open[n.Alias] {
			return nil
		}
		w.open[n.Alias] = true
		defer delete(w.open, n.Alias)
		return w.walk(n.Alias, depth, typ)
	case yaml.DocumentNode:
		for _, child := range n.Content {
			if err := w.walk(child, depth, typ); err != nil {
				return err
			}
		}
		return nil
	case yaml.MappingNode, yaml.SequenceNode:
		if depth++; depth > maxDepth {
			return errSpecTooDeep
		}
	}
	if n.Kind == yaml.SequenceNode {
		elem := elemType(typ)
		for _, child := range n.Content {
			if err := w.walk(child, depth, elem); err != nil {
				return err
			}
		}
		return nil
	}
	if n.Kind != yaml.MappingNode {
		return nil
	}
	for i := 0; i+1 < len(n.Content); i += 2 {
		key, val := n.Content[i], n.Content[i+1]
		// A key is not a value of the mapping's type: an alias to a mapping
		// only names the key, and kin-openapi never reads inside it.
		if err := w.walk(key, depth, nil); err != nil {
			return err
		}
		if isMergeKey(key) {
			// The keys of a merged mapping are the keys of this mapping, so
			// they take its type.
			if err := w.walkMerge(val, depth, typ); err != nil {
				return err
			}
			continue
		}
		keyTexts := texts(key)
		if typ != nil && slices.ContainsFunc(keyTexts, isRefKey) {
			for _, s := range texts(val) {
				w.shape.ref(s)
			}
		}
		var child reflect.Type
		for _, k := range keyTexts {
			if child = typedChild(typ, k); child != nil {
				break
			}
		}
		if err := w.walk(val, depth, child); err != nil {
			return err
		}
	}
	return nil
}

// walkMerge walks the mapping, or sequence of mappings, that a merge key
// merges into its parent, with the parent's type.
func (w *yamlShape) walkMerge(n *yaml.Node, depth int, typ reflect.Type) error {
	if n.Kind == yaml.AliasNode {
		if n.Alias == nil || w.open[n.Alias] {
			return nil
		}
		w.open[n.Alias] = true
		defer delete(w.open, n.Alias)
		return w.walkMerge(n.Alias, depth, typ)
	}
	switch n.Kind {
	case yaml.MappingNode:
		return w.walk(n, depth, typ)
	case yaml.SequenceNode:
		for _, child := range n.Content {
			if err := w.walkMerge(child, depth, typ); err != nil {
				return err
			}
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
