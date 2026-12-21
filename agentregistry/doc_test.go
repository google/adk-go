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

package agentregistry_test

import (
	"go/ast"
	"go/build"
	"go/doc"
	"go/doc/comment"
	"go/parser"
	"go/token"
	"slices"
	"testing"
)

const importPath = "google.golang.org/adk/v2/agentregistry"

// docExempt lists exported functions and methods that need neither a doc link
// in the package overview nor an Example, each with the reason.
var docExempt = map[string]string{
	"APIError.Error": "implements error; the overview links APIError itself",
}

// TestDocCoverage fails when an exported function or method is neither linked
// from the package overview nor the target of a runnable Example, and when any
// Example in the package's test files has no output comment, so go test runs
// every Example.
func TestDocCoverage(t *testing.T) {
	bp, err := build.Default.ImportDir(".", 0)
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	parse := func(names []string) []*ast.File {
		var files []*ast.File
		for _, name := range names {
			f, err := parser.ParseFile(fset, name, nil, parser.ParseComments)
			if err != nil {
				t.Fatal(err)
			}
			files = append(files, f)
		}
		return files
	}
	srcFiles := parse(bp.GoFiles)
	testFiles := parse(slices.Concat(bp.TestGoFiles, bp.XTestGoFiles))
	// PreserveAST keeps testFiles intact for doc.Examples below.
	pkg, err := doc.NewFromFiles(fset, slices.Concat(srcFiles, testFiles), importPath, doc.PreserveAST)
	if err != nil {
		t.Fatal(err)
	}

	linked := map[string]bool{}
	walkText := func(texts []comment.Text) {
		for _, x := range texts {
			if l, ok := x.(*comment.DocLink); ok && (l.ImportPath == "" || l.ImportPath == importPath) {
				linked[qualified(l.Recv, l.Name)] = true
			}
		}
	}
	var walkBlocks func([]comment.Block)
	walkBlocks = func(blocks []comment.Block) {
		for _, b := range blocks {
			switch b := b.(type) {
			case *comment.Paragraph:
				walkText(b.Text)
			case *comment.List:
				for _, item := range b.Items {
					walkBlocks(item.Content)
				}
			}
		}
	}
	walkBlocks(pkg.Parser().Parse(pkg.Doc).Content)

	runs := func(ex *doc.Example) bool { return ex.Output != "" || ex.EmptyOutput }
	unused := map[string]bool{}
	for key := range docExempt {
		unused[key] = true
	}
	check := func(key string, examples []*doc.Example) {
		if _, ok := docExempt[key]; ok {
			delete(unused, key)
			return
		}
		if !linked[key] && !slices.ContainsFunc(examples, runs) {
			t.Errorf("%s is neither linked from the package overview nor shown by a runnable Example: link it as [%s] in doc.go, add an Example with an output comment, or list it in docExempt with a reason", key, key)
		}
	}
	for _, f := range pkg.Funcs {
		check(f.Name, f.Examples)
	}
	for _, typ := range pkg.Types {
		for _, f := range typ.Funcs {
			check(f.Name, f.Examples)
		}
		for _, m := range typ.Methods {
			check(qualified(typ.Name, m.Name), m.Examples)
		}
	}
	// doc.Examples lists every Example, including ones go/doc cannot attach to
	// a func, type or method.
	for _, ex := range doc.Examples(testFiles...) {
		if !runs(ex) {
			t.Errorf("Example%s has no output comment, so go test never runs it", ex.Name)
		}
	}
	for key := range unused {
		t.Errorf("docExempt lists %s, which is not an exported function or method", key)
	}
}

func qualified(recv, name string) string {
	if recv == "" {
		return name
	}
	return recv + "." + name
}
