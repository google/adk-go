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

package agentanalytics_test

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/build"
	"go/parser"
	"go/printer"
	"go/token"
	"go/types"
	"iter"
	"maps"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"reflect"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
	"unsafe"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/adk/plugin/agentanalytics"
)

const agentAnalyticsPkgPath = "google.golang.org/adk/plugin/agentanalytics"

func TestStructLiterals_ExternalKeyedComparableAndJSON(t *testing.T) {
	retryA := agentanalytics.RetryConfig{
		MaxRetries:   3,
		InitialDelay: 100 * time.Millisecond,
		MaxDelay:     10 * time.Second,
		Multiplier:   2.0,
	}
	retryB := agentanalytics.RetryConfig{
		MaxRetries:   3,
		InitialDelay: 100 * time.Millisecond,
		MaxDelay:     10 * time.Second,
		Multiplier:   2.0,
	}
	retryC := agentanalytics.RetryConfig{
		MaxRetries:   4,
		InitialDelay: 100 * time.Millisecond,
		MaxDelay:     10 * time.Second,
		Multiplier:   2.0,
	}
	if retryA != retryB {
		t.Fatalf("equal RetryConfig values compared unequal: %#v != %#v", retryA, retryB)
	}
	if retryA == retryC {
		t.Fatalf("distinct RetryConfig values compared equal: %#v == %#v", retryA, retryC)
	}

	dropsA := agentanalytics.DropStats{
		QueueFullDrops:        1,
		AppendFailureDrops:    2,
		RowErrorDrops:         5,
		FormatterFailureDrops: 3,
		ShutdownDrops:         4,
		TotalDrops:            12,
	}
	dropsB := agentanalytics.DropStats{
		QueueFullDrops:        1,
		AppendFailureDrops:    2,
		RowErrorDrops:         5,
		FormatterFailureDrops: 3,
		ShutdownDrops:         4,
		TotalDrops:            12,
	}
	dropsC := agentanalytics.DropStats{
		QueueFullDrops:        1,
		AppendFailureDrops:    2,
		RowErrorDrops:         5,
		FormatterFailureDrops: 3,
		ShutdownDrops:         4,
		TotalDrops:            13,
	}
	if dropsA != dropsB {
		t.Fatalf("equal DropStats values compared unequal: %#v != %#v", dropsA, dropsB)
	}
	if dropsA == dropsC {
		t.Fatalf("distinct DropStats values compared equal: %#v == %#v", dropsA, dropsC)
	}

	gotJSON, err := json.Marshal(dropsA)
	if err != nil {
		t.Fatalf("json.Marshal(DropStats) failed: %v", err)
	}
	const wantJSON = `{"queue_full_drops":1,"append_failure_drops":2,"row_error_drops":5,"formatter_failure_drops":3,"shutdown_drops":4,"total_drops":12}`
	if string(gotJSON) != wantJSON {
		t.Fatalf("json.Marshal(DropStats) = %s, want %s", gotJSON, wantJSON)
	}
	var roundTripDrops agentanalytics.DropStats
	if err := json.Unmarshal(gotJSON, &roundTripDrops); err != nil {
		t.Fatalf("json.Unmarshal(DropStats) failed: %v", err)
	}
	if roundTripDrops != dropsA {
		t.Fatalf("json.Unmarshal(DropStats) = %#v, want %#v", roundTripDrops, dropsA)
	}

	uploadReqA := agentanalytics.GCSUploadRequest{
		Path:        "prefix/2026-11-07/obj.txt",
		Data:        []byte("payload"),
		ContentType: "text/plain; charset=utf-8",
	}
	uploadReqB := agentanalytics.GCSUploadRequest{
		Path:        "prefix/2026-11-07/obj.txt",
		Data:        []byte("payload"),
		ContentType: "text/plain; charset=utf-8",
	}
	uploadReqC := agentanalytics.GCSUploadRequest{
		Path:        "prefix/2026-11-07/obj.txt",
		Data:        []byte("other"),
		ContentType: "text/plain; charset=utf-8",
	}
	if uploadReqA.Path != "prefix/2026-11-07/obj.txt" || !bytes.Equal(uploadReqA.Data, []byte("payload")) || uploadReqA.ContentType != "text/plain; charset=utf-8" {
		t.Fatalf("unexpected GCSUploadRequest fields: %#v", uploadReqA)
	}

	viewA := agentanalytics.ViewDefinition{
		Name:      "v_llm_request",
		EventType: agentanalytics.EventLLMRequest,
		Query:     "SELECT 1",
	}
	viewB := agentanalytics.ViewDefinition{
		Name:      "v_llm_request",
		EventType: agentanalytics.EventLLMRequest,
		Query:     "SELECT 1",
	}
	viewC := agentanalytics.ViewDefinition{
		Name:      "v_llm_response",
		EventType: agentanalytics.EventLLMResponse,
		Query:     "SELECT 1",
	}
	if viewA != viewB {
		t.Fatalf("equal ViewDefinition values compared unequal: %#v != %#v", viewA, viewB)
	}
	if viewA == viewC {
		t.Fatalf("distinct ViewDefinition values compared equal: %#v == %#v", viewA, viewC)
	}

	verdictA := agentanalytics.ToolResultVerdict{
		Decision:     agentanalytics.ToolResultError,
		ErrorMessage: "classified failure",
	}
	verdictB := agentanalytics.ToolResultVerdict{
		Decision:     agentanalytics.ToolResultError,
		ErrorMessage: "classified failure",
	}
	verdictC := agentanalytics.ToolResultVerdict{
		Decision:     agentanalytics.ToolResultOK,
		ErrorMessage: "classified failure",
	}
	if verdictA != verdictB {
		t.Fatalf("equal ToolResultVerdict values compared unequal: %#v != %#v", verdictA, verdictB)
	}
	if verdictA == verdictC {
		t.Fatalf("distinct ToolResultVerdict values compared equal: %#v == %#v", verdictA, verdictC)
	}

	// Pin cmp.Equal without options on the five exported value structs. Blank
	// `_ struct{}` guards are ignored by go-cmp, whereas adding a named
	// unexported field to any of these structs would make cmp.Equal panic for
	// external callers.
	t.Run("CmpEqual", func(t *testing.T) {
		if !cmp.Equal(retryA, retryB) {
			t.Errorf("cmp.Equal(retryA, retryB) = false, want true")
		}
		if cmp.Equal(retryA, retryC) {
			t.Errorf("cmp.Equal(retryA, retryC) = true, want false")
		}
		if !cmp.Equal(dropsA, dropsB) {
			t.Errorf("cmp.Equal(dropsA, dropsB) = false, want true")
		}
		if cmp.Equal(dropsA, dropsC) {
			t.Errorf("cmp.Equal(dropsA, dropsC) = true, want false")
		}
		if !cmp.Equal(viewA, viewB) {
			t.Errorf("cmp.Equal(viewA, viewB) = false, want true")
		}
		if cmp.Equal(viewA, viewC) {
			t.Errorf("cmp.Equal(viewA, viewC) = true, want false")
		}
		if !cmp.Equal(uploadReqA, uploadReqB) {
			t.Errorf("cmp.Equal(uploadReqA, uploadReqB) = false, want true")
		}
		if cmp.Equal(uploadReqA, uploadReqC) {
			t.Errorf("cmp.Equal(uploadReqA, uploadReqC) = true, want false")
		}
		if !cmp.Equal(verdictA, verdictB) {
			t.Errorf("cmp.Equal(verdictA, verdictB) = false, want true")
		}
		if cmp.Equal(verdictA, verdictC) {
			t.Errorf("cmp.Equal(verdictA, verdictC) = true, want false")
		}
	})

	cfg := agentanalytics.Config{
		Enabled:        false,
		ProjectID:      "test-project",
		DatasetID:      "test_dataset",
		TableName:      "agent_events",
		RetryConfig:    retryA,
		ViewPrefix:     "v",
		CustomTags:     map[string]any{"env": "test"},
		EventAllowlist: []string{agentanalytics.EventLLMRequest},
	}
	defs, err := cfg.ViewDefinitions()
	if err != nil {
		t.Fatalf("Config.ViewDefinitions() failed: %v", err)
	}
	if len(defs) == 0 {
		t.Fatal("Config.ViewDefinitions() returned no views")
	}

	if agentanalytics.SchemaVersion == "" {
		t.Fatal("SchemaVersion must not be empty")
	}
	if len(agentanalytics.EventsSchema()) == 0 {
		t.Fatal("EventsSchema() returned empty schema")
	}
	defaultCfg := agentanalytics.DefaultConfig()
	if !defaultCfg.Enabled {
		t.Fatal("DefaultConfig().Enabled = false, want true")
	}

	p, err := agentanalytics.NewBigQueryAgentAnalyticsPluginWithConfig(context.Background(), cfg)
	if err != nil {
		t.Fatalf("NewBigQueryAgentAnalyticsPluginWithConfig(disabled) failed: %v", err)
	}
	bqp, ok := agentanalytics.AsBigQueryAgentAnalyticsPlugin(p)
	if !ok || bqp == nil {
		t.Fatal("AsBigQueryAgentAnalyticsPlugin returned false for plugin constructed by package")
	}
	if got := bqp.DropStats(); got != (agentanalytics.DropStats{}) {
		t.Fatalf("disabled plugin DropStats() = %#v, want zero", got)
	}
	if err := p.Close(); err != nil {
		t.Fatalf("disabled plugin Close() failed: %v", err)
	}
}

// guardedStruct is a struct whose first field, `_ struct{}`, keeps code in
// other packages from writing positional (unkeyed) literals of it, so that
// adding a field cannot break such code. name is the exported identifier in
// package agentanalytics (recorded explicitly rather than via rt.Name() so an
// exported alias over an unexported struct still probes the exported name).
type guardedStruct struct {
	name string
	typ  reflect.Type
}

// guardedStructs returns the package's guarded structs with their explicit
// exported identifiers.
func guardedStructs() []guardedStruct {
	return []guardedStruct{
		{name: "RetryConfig", typ: reflect.TypeFor[agentanalytics.RetryConfig]()},
		{name: "ToolResultVerdict", typ: reflect.TypeFor[agentanalytics.ToolResultVerdict]()},
		{name: "DropStats", typ: reflect.TypeFor[agentanalytics.DropStats]()},
		{name: "GCSUploadRequest", typ: reflect.TypeFor[agentanalytics.GCSUploadRequest]()},
		{name: "ViewDefinition", typ: reflect.TypeFor[agentanalytics.ViewDefinition]()},
		{name: "Config", typ: reflect.TypeFor[agentanalytics.Config]()},
	}
}

// checkGuardLayout returns an error unless field 0 of gs is the unexported
// blank `_ struct{}` guard of gs's own package at byte offset 0 tagged with
// `json:"-"` and gs has at least one exported field after it. Additional
// unexported fields after field 0 are permitted here for non-value structs such
// as Config (which already carries function and interface fields); the plain
// value structs (RetryConfig, DropStats, GCSUploadRequest, and ViewDefinition)
// are pinned separately with cmp.Equal so named unexported fields cannot break
// caller comparisons.
func checkGuardLayout(gs guardedStruct) error {
	rt := gs.typ
	if rt.NumField() == 0 {
		return fmt.Errorf("%s has no fields, want `_ struct{} `json:\"-\"`` guard at field 0", gs.name)
	}
	guard := rt.Field(0)
	if guard.Name != "_" || guard.Anonymous || guard.IsExported() || guard.PkgPath != rt.PkgPath() || guard.Type != reflect.TypeFor[struct{}]() || guard.Offset != 0 || guard.Tag.Get("json") != "-" {
		return fmt.Errorf("%s field 0 = {Name:%q PkgPath:%q Type:%v Offset:%d Anonymous:%v JSONTag:%q}, want unexported `_ struct{}` of %q at offset 0 with `json:\"-\"`",
			gs.name, guard.Name, guard.PkgPath, guard.Type, guard.Offset, guard.Anonymous, guard.Tag.Get("json"), rt.PkgPath())
	}
	for i := 1; i < rt.NumField(); i++ {
		if rt.Field(i).IsExported() {
			return nil
		}
	}
	return fmt.Errorf("%s has no exported fields after the guard", gs.name)
}

func checkGuardStructName(gs guardedStruct) error {
	if gs.typ.PkgPath() != agentAnalyticsPkgPath || gs.typ.Name() != gs.name {
		return fmt.Errorf("guardedStructs entry %q has reflect type %q.%q, want %q.%q",
			gs.name, gs.typ.PkgPath(), gs.typ.Name(), agentAnalyticsPkgPath, gs.name)
	}
	return nil
}

func TestStructLiterals_ExternalPositionalRejected(t *testing.T) {
	structs := guardedStructs()
	for _, gs := range structs {
		t.Run(gs.name+"_GuardLayout", func(t *testing.T) {
			if err := checkGuardStructName(gs); err != nil {
				t.Fatal(err)
			}
			if err := checkGuardLayout(gs); err != nil {
				t.Error(err)
			}
		})
	}
	t.Run("TypoNameRejectedInProcess", func(t *testing.T) {
		typo := guardedStruct{name: "DropStatz", typ: reflect.TypeFor[agentanalytics.DropStats]()}
		if err := checkGuardStructName(typo); err == nil {
			t.Fatal("checkGuardStructName(DropStatz) = nil, want mismatch error")
		}
	})

	// Type-check against the struct types compiled into this test binary via
	// reflect so in-memory edits (including `go test -overlay`) are checked
	// hermetic in-process without shelling out to `go list`.
	probePkg, err := probePackage(structs)
	if err != nil {
		t.Fatalf("probePackage() failed: %v", err)
	}
	for _, gs := range structs {
		t.Run(gs.name+"_ExternalLiterals", func(t *testing.T) {
			for _, problem := range checkExternalPositional(probePkg, gs) {
				t.Error(problem)
			}
		})
	}
}

type exportedStructContract struct {
	name       string
	typ        reflect.Type
	comparable bool
}

// allExportedStructs enumerates every exported struct type in package
// agentanalytics together with its pinned comparability contract.
// TestExportedStructs_ExhaustiveGuardAndComparability verifies via go/ast that
// this registry matches every exported struct declared in non-test package
// source files.
func allExportedStructs() []exportedStructContract {
	return []exportedStructContract{
		{name: "BigQueryAgentAnalyticsPlugin", typ: reflect.TypeFor[agentanalytics.BigQueryAgentAnalyticsPlugin](), comparable: true},
		{name: "Config", typ: reflect.TypeFor[agentanalytics.Config](), comparable: false},
		{name: "DropStats", typ: reflect.TypeFor[agentanalytics.DropStats](), comparable: true},
		{name: "GCSUploadRequest", typ: reflect.TypeFor[agentanalytics.GCSUploadRequest](), comparable: false},
		{name: "RetryConfig", typ: reflect.TypeFor[agentanalytics.RetryConfig](), comparable: true},
		{name: "ToolResultVerdict", typ: reflect.TypeFor[agentanalytics.ToolResultVerdict](), comparable: true},
		{name: "ViewDefinition", typ: reflect.TypeFor[agentanalytics.ViewDefinition](), comparable: true},
	}
}

const localPkgPlaceholder = "<local>"

type exportedStructAST struct {
	name            string
	targetName      string
	targetTypeArgs  []string
	isAnonAlias     bool
	isGenericTarget bool
	hasUnexported   bool
}

func activeBuildContext() build.Context {
	var settings []debug.BuildSetting
	if info, ok := debug.ReadBuildInfo(); ok {
		settings = info.Settings
	}
	return buildContextFromSettings(build.Default, settings)
}

func buildContextFromSettings(base build.Context, settings []debug.BuildSetting) build.Context {
	ctx := base
	ctx.BuildTags = slices.Clone(base.BuildTags)
	addTag := func(tag string) {
		if tag != "" && !slices.Contains(ctx.BuildTags, tag) {
			ctx.BuildTags = append(ctx.BuildTags, tag)
		}
	}
	for _, s := range settings {
		switch s.Key {
		case "-tags":
			for _, tag := range strings.FieldsFunc(s.Value, func(r rune) bool {
				return r == ',' || r == ' ' || r == '\t'
			}) {
				addTag(tag)
			}
		case "-race":
			if s.Value == "true" {
				addTag("race")
			}
		case "-msan":
			if s.Value == "true" {
				addTag("msan")
			}
		case "-asan":
			if s.Value == "true" {
				addTag("asan")
			}
		case "CGO_ENABLED":
			switch s.Value {
			case "1":
				ctx.CgoEnabled = true
			case "0":
				ctx.CgoEnabled = false
			}
		}
	}
	return ctx
}

func parsePackageNonTestFiles(dir, pkgName string) ([]*ast.File, error) {
	return parsePackageNonTestFilesWithContext(dir, pkgName, activeBuildContext())
}

func parsePackageNonTestFilesWithContext(dir, pkgName string, ctx build.Context) ([]*ast.File, error) {
	pkg, err := ctx.ImportDir(dir, 0)
	if err != nil {
		return nil, fmt.Errorf("importing %s with go/build: %w", dir, err)
	}
	if pkg.Name != pkgName {
		return nil, fmt.Errorf("package in %s is %q, want %q", dir, pkg.Name, pkgName)
	}
	goFiles := slices.Concat(pkg.GoFiles, pkg.CgoFiles)
	if len(goFiles) == 0 {
		return nil, fmt.Errorf("found no active non-test .go files in %s", dir)
	}
	slices.Sort(goFiles)
	fset := token.NewFileSet()
	files := make([]*ast.File, 0, len(goFiles))
	for _, name := range goFiles {
		f, err := parser.ParseFile(fset, filepath.Join(dir, name), nil, 0)
		if err != nil {
			return nil, fmt.Errorf("parsing %s: %w", name, err)
		}
		if f.Name.Name != pkgName {
			return nil, fmt.Errorf("%s declares package %q, want %q", name, f.Name.Name, pkgName)
		}
		files = append(files, f)
	}
	return files, nil
}

// predeclaredNonStructTypes lists Go's predeclared non-struct universe type
// names so AST discovery can verify exported types defined over them are not
// structs while failing closed on unresolved external selector types.
var predeclaredNonStructTypes = map[string]bool{
	"any":        true,
	"bool":       true,
	"byte":       true,
	"comparable": true,
	"complex64":  true,
	"complex128": true,
	"error":      true,
	"float32":    true,
	"float64":    true,
	"int":        true,
	"int8":       true,
	"int16":      true,
	"int32":      true,
	"int64":      true,
	"rune":       true,
	"string":     true,
	"uint":       true,
	"uint8":      true,
	"uint16":     true,
	"uint32":     true,
	"uint64":     true,
	"uintptr":    true,
}

type exportedTypeResolution int

const (
	resolvedUnresolved exportedTypeResolution = iota
	resolvedLocalStruct
	resolvedKnownNonStruct
)

func formatASTExpr(expr ast.Expr) string {
	var buf bytes.Buffer
	if err := printer.Fprint(&buf, token.NewFileSet(), expr); err != nil {
		return fmt.Sprintf("%T", expr)
	}
	return buf.String()
}

type typeSpecInfo struct {
	spec    *ast.TypeSpec
	imports map[string]string
}

func fileImportMap(f *ast.File) map[string]string {
	imports := make(map[string]string, len(f.Imports))
	for _, imp := range f.Imports {
		importPath, err := strconv.Unquote(imp.Path.Value)
		if err != nil {
			continue
		}
		var localName string
		if imp.Name != nil {
			localName = imp.Name.Name
		} else {
			localName = defaultImportName(importPath)
		}
		if localName != "" && localName != "_" && localName != "." {
			imports[localName] = importPath
		}
	}
	return imports
}

func defaultImportName(importPath string) string {
	base := path.Base(importPath)
	if len(base) >= 2 && base[0] == 'v' {
		allDigits := true
		for i := 1; i < len(base); i++ {
			if base[i] < '0' || base[i] > '9' {
				allDigits = false
				break
			}
		}
		if allDigits {
			parent := path.Base(path.Dir(importPath))
			if parent != "." && parent != "/" {
				return parent
			}
		}
	}
	return base
}

func typeParamNames(params *ast.FieldList) []string {
	if params == nil {
		return nil
	}
	var names []string
	for _, f := range params.List {
		for _, n := range f.Names {
			names = append(names, n.Name)
		}
	}
	return names
}

func formatReflectTypeArg(expr ast.Expr, typeSpecs map[string]typeSpecInfo, imports, paramSubst map[string]string, seen map[string]bool) (string, bool) {
	for {
		p, ok := expr.(*ast.ParenExpr)
		if !ok {
			break
		}
		expr = p.X
	}
	switch e := expr.(type) {
	case *ast.Ident:
		if sub, ok := paramSubst[e.Name]; ok {
			return sub, true
		}
		switch e.Name {
		case "byte":
			return "uint8", true
		case "rune":
			return "int32", true
		case "any":
			return "interface {}", true
		}
		if predeclaredNonStructTypes[e.Name] {
			return e.Name, true
		}
		info, exists := typeSpecs[e.Name]
		if !exists {
			return "", false
		}
		if info.spec.Assign.IsValid() {
			if seen[e.Name] {
				return "", false
			}
			nextSeen := maps.Clone(seen)
			nextSeen[e.Name] = true
			return formatReflectTypeArg(info.spec.Type, typeSpecs, info.imports, nil, nextSeen)
		}
		return localPkgPlaceholder + "." + e.Name, true
	case *ast.SelectorExpr:
		pkgIdent, ok := e.X.(*ast.Ident)
		if !ok {
			return "", false
		}
		importPath, ok := imports[pkgIdent.Name]
		if !ok {
			return "", false
		}
		return importPath + "." + e.Sel.Name, true
	case *ast.StarExpr:
		elem, ok := formatReflectTypeArg(e.X, typeSpecs, imports, paramSubst, seen)
		if !ok {
			return "", false
		}
		return "*" + elem, true
	case *ast.ArrayType:
		elem, ok := formatReflectTypeArg(e.Elt, typeSpecs, imports, paramSubst, seen)
		if !ok {
			return "", false
		}
		if e.Len == nil {
			return "[]" + elem, true
		}
		if lit, ok := e.Len.(*ast.BasicLit); ok {
			return "[" + lit.Value + "]" + elem, true
		}
		return "", false
	case *ast.MapType:
		k, ok := formatReflectTypeArg(e.Key, typeSpecs, imports, paramSubst, seen)
		if !ok {
			return "", false
		}
		v, ok := formatReflectTypeArg(e.Value, typeSpecs, imports, paramSubst, seen)
		if !ok {
			return "", false
		}
		return "map[" + k + "]" + v, true
	case *ast.IndexExpr, *ast.IndexListExpr:
		var targetExpr ast.Expr
		var argExprs []ast.Expr
		switch ix := e.(type) {
		case *ast.IndexExpr:
			targetExpr = ix.X
			argExprs = []ast.Expr{ix.Index}
		case *ast.IndexListExpr:
			targetExpr = ix.X
			argExprs = ix.Indices
		}
		formattedArgs := make([]string, len(argExprs))
		for i, a := range argExprs {
			fa, ok := formatReflectTypeArg(a, typeSpecs, imports, paramSubst, seen)
			if !ok {
				return "", false
			}
			formattedArgs[i] = fa
		}
		if id, ok := targetExpr.(*ast.Ident); ok {
			info, exists := typeSpecs[id.Name]
			if !exists {
				return "", false
			}
			if info.spec.Assign.IsValid() {
				if seen[id.Name] {
					return "", false
				}
				params := typeParamNames(info.spec.TypeParams)
				if len(params) != len(formattedArgs) {
					return "", false
				}
				nextSubst := make(map[string]string, len(params))
				for i, p := range params {
					nextSubst[p] = formattedArgs[i]
				}
				nextSeen := maps.Clone(seen)
				nextSeen[id.Name] = true
				return formatReflectTypeArg(info.spec.Type, typeSpecs, info.imports, nextSubst, nextSeen)
			}
			return localPkgPlaceholder + "." + id.Name + "[" + strings.Join(formattedArgs, ",") + "]", true
		}
		if sel, ok := targetExpr.(*ast.SelectorExpr); ok {
			base, ok := formatReflectTypeArg(sel, typeSpecs, imports, paramSubst, seen)
			if !ok {
				return "", false
			}
			return base + "[" + strings.Join(formattedArgs, ",") + "]", true
		}
		return "", false
	default:
		return "", false
	}
}

func resolveAliasTarget(ts *ast.TypeSpec, imports map[string]string, typeSpecs map[string]typeSpecInfo) (targetName string, targetTypeArgs []string, isAnonAlias, isGenericTarget bool) {
	// Keep uninstantiated exported generic declarations (both defined structs
	// and generic aliases) failing closed rather than accepting any single
	// instantiation.
	if ts.TypeParams != nil && ts.TypeParams.NumFields() > 0 {
		return ts.Name.Name, nil, false, false
	}
	cur := ts
	curImports := imports
	var curSubst map[string]string
	var curArgs []string
	seen := map[string]bool{ts.Name.Name: true}
	for cur.Assign.IsValid() {
		expr := cur.Type
		for {
			p, ok := expr.(*ast.ParenExpr)
			if !ok {
				break
			}
			expr = p.X
		}
		if _, ok := expr.(*ast.StructType); ok {
			return "", nil, true, false
		}
		var id *ast.Ident
		var argExprs []ast.Expr
		switch e := expr.(type) {
		case *ast.Ident:
			id = e
		case *ast.IndexExpr:
			id, _ = e.X.(*ast.Ident)
			argExprs = []ast.Expr{e.Index}
		case *ast.IndexListExpr:
			id, _ = e.X.(*ast.Ident)
			argExprs = e.Indices
		}
		if id == nil || seen[id.Name] {
			break
		}
		next, exists := typeSpecs[id.Name]
		if !exists {
			break
		}
		var nextArgs []string
		if len(argExprs) > 0 {
			formatted := make([]string, len(argExprs))
			allResolved := true
			for i, a := range argExprs {
				fa, ok := formatReflectTypeArg(a, typeSpecs, curImports, curSubst, map[string]bool{})
				if !ok {
					allResolved = false
					break
				}
				formatted[i] = fa
			}
			if allResolved {
				nextArgs = formatted
			}
		}
		var nextSubst map[string]string
		if next.spec.Assign.IsValid() && len(nextArgs) > 0 {
			params := typeParamNames(next.spec.TypeParams)
			if len(params) == len(nextArgs) {
				nextSubst = make(map[string]string, len(params))
				for i, p := range params {
					nextSubst[p] = nextArgs[i]
				}
			}
		}
		seen[id.Name] = true
		cur = next.spec
		curImports = next.imports
		curSubst = nextSubst
		curArgs = nextArgs
	}
	if cur.TypeParams != nil && cur.TypeParams.NumFields() > 0 {
		return cur.Name.Name, curArgs, false, true
	}
	return cur.Name.Name, nil, false, false
}

func validateExportedStructEntry(c exportedStructContract, astInfo exportedStructAST) error {
	return validateExportedStructEntryInPkg(c, astInfo, agentAnalyticsPkgPath)
}

func validateExportedStructEntryInPkg(c exportedStructContract, astInfo exportedStructAST, wantPkgPath string) error {
	if c.typ == nil || c.typ.Kind() != reflect.Struct {
		return fmt.Errorf("entry %q has reflect type %v, want struct", c.name, c.typ)
	}
	if astInfo.isAnonAlias {
		if c.typ.PkgPath() != "" || c.typ.Name() != "" {
			return fmt.Errorf("entry %q has reflect type %q.%q, want anonymous struct alias",
				c.name, c.typ.PkgPath(), c.typ.Name())
		}
		return nil
	}
	wantName := astInfo.targetName
	if astInfo.isGenericTarget {
		if len(astInfo.targetTypeArgs) == 0 {
			return fmt.Errorf("entry %q targets generic struct %q with unresolved type arguments",
				c.name, astInfo.targetName)
		}
		resolvedArgs := make([]string, len(astInfo.targetTypeArgs))
		for i, arg := range astInfo.targetTypeArgs {
			resolvedArgs[i] = strings.ReplaceAll(arg, localPkgPlaceholder, wantPkgPath)
		}
		wantName = astInfo.targetName + "[" + strings.Join(resolvedArgs, ",") + "]"
	}
	if c.typ.PkgPath() != wantPkgPath || c.typ.Name() != wantName {
		return fmt.Errorf("entry %q has reflect type %q.%q, want struct %q.%q",
			c.name, c.typ.PkgPath(), c.typ.Name(), wantPkgPath, wantName)
	}
	return nil
}

func discoverExportedStructs(files []*ast.File, allowedExternalNonStructs map[string]string) ([]exportedStructAST, []error) {
	typeSpecs := make(map[string]*ast.TypeSpec)
	typeSpecInfos := make(map[string]typeSpecInfo)
	var exportedNames []string
	var errs []error
	for _, f := range files {
		imports := fileImportMap(f)
		for _, decl := range f.Decls {
			gd, ok := decl.(*ast.GenDecl)
			if !ok || gd.Tok != token.TYPE {
				continue
			}
			for _, spec := range gd.Specs {
				ts, ok := spec.(*ast.TypeSpec)
				if !ok {
					continue
				}
				if ts.Name.Name == "_" {
					continue
				}
				if _, dup := typeSpecs[ts.Name.Name]; dup {
					errs = append(errs, fmt.Errorf("duplicate type declaration %s across active package files", ts.Name.Name))
					continue
				}
				typeSpecs[ts.Name.Name] = ts
				typeSpecInfos[ts.Name.Name] = typeSpecInfo{spec: ts, imports: imports}
				if ast.IsExported(ts.Name.Name) {
					exportedNames = append(exportedNames, ts.Name.Name)
				}
			}
		}
	}
	slices.Sort(exportedNames)
	exportedNames = slices.Compact(exportedNames)

	var out []exportedStructAST
	for _, name := range exportedNames {
		info := typeSpecInfos[name]
		ts := info.spec
		kind, st, detail := resolveExportedType(ts.Type, typeSpecs, map[string]bool{name: true})
		switch kind {
		case resolvedLocalStruct:
			targetName, targetTypeArgs, isAnonAlias, isGenericTarget := resolveAliasTarget(ts, info.imports, typeSpecInfos)
			out = append(out, exportedStructAST{
				name:            name,
				targetName:      targetName,
				targetTypeArgs:  targetTypeArgs,
				isAnonAlias:     isAnonAlias,
				isGenericTarget: isGenericTarget,
				hasUnexported:   structHasUnexportedField(st),
			})
		case resolvedKnownNonStruct:
			continue
		default:
			if wantExpr, ok := allowedExternalNonStructs[name]; ok {
				if wantExpr == detail {
					continue
				}
				errs = append(errs, fmt.Errorf("exported type %s underlying external type changed to %s, want allowlisted %s", name, detail, wantExpr))
				continue
			}
			errs = append(errs, fmt.Errorf("exported type %s has unresolved underlying type %s; cannot verify via AST whether it is a struct (add %q: %q to allowedExternalNonStructTypes only if verified non-struct)", name, detail, name, detail))
		}
	}
	return out, errs
}

func resolveExportedType(expr ast.Expr, typeSpecs map[string]*ast.TypeSpec, seen map[string]bool) (exportedTypeResolution, *ast.StructType, string) {
	for {
		switch e := expr.(type) {
		case *ast.ParenExpr:
			expr = e.X
		case *ast.StructType:
			return resolvedLocalStruct, e, ""
		case *ast.InterfaceType, *ast.FuncType, *ast.ArrayType, *ast.MapType, *ast.ChanType, *ast.StarExpr:
			return resolvedKnownNonStruct, nil, ""
		case *ast.IndexExpr:
			if id, ok := e.X.(*ast.Ident); ok {
				if target, exists := typeSpecs[id.Name]; exists {
					if seen[id.Name] {
						return resolvedUnresolved, nil, "cycle(" + id.Name + ")"
					}
					seen[id.Name] = true
					expr = target.Type
					continue
				}
			}
			return resolvedUnresolved, nil, formatASTExpr(e)
		case *ast.IndexListExpr:
			if id, ok := e.X.(*ast.Ident); ok {
				if target, exists := typeSpecs[id.Name]; exists {
					if seen[id.Name] {
						return resolvedUnresolved, nil, "cycle(" + id.Name + ")"
					}
					seen[id.Name] = true
					expr = target.Type
					continue
				}
			}
			return resolvedUnresolved, nil, formatASTExpr(e)
		case *ast.Ident:
			if seen[e.Name] {
				return resolvedUnresolved, nil, "cycle(" + e.Name + ")"
			}
			if target, ok := typeSpecs[e.Name]; ok {
				seen[e.Name] = true
				expr = target.Type
				continue
			}
			if predeclaredNonStructTypes[e.Name] {
				return resolvedKnownNonStruct, nil, ""
			}
			return resolvedUnresolved, nil, e.Name
		case *ast.SelectorExpr:
			return resolvedUnresolved, nil, formatASTExpr(e)
		default:
			return resolvedUnresolved, nil, formatASTExpr(expr)
		}
	}
}

func structHasUnexportedField(st *ast.StructType) bool {
	if st == nil || st.Fields == nil {
		return false
	}
	for _, field := range st.Fields.List {
		if len(field.Names) > 0 {
			for _, name := range field.Names {
				if !ast.IsExported(name.Name) {
					return true
				}
			}
			continue
		}
		if name, ok := embeddedFieldName(field.Type); ok && !ast.IsExported(name) {
			return true
		}
	}
	return false
}

func embeddedFieldName(expr ast.Expr) (string, bool) {
	for {
		switch e := expr.(type) {
		case *ast.ParenExpr:
			expr = e.X
		case *ast.StarExpr:
			expr = e.X
		case *ast.IndexExpr:
			expr = e.X
		case *ast.IndexListExpr:
			expr = e.X
		case *ast.Ident:
			return e.Name, true
		case *ast.SelectorExpr:
			return e.Sel.Name, true
		default:
			return "", false
		}
	}
}

// allowedExternalNonStructTypes maps exported type names in package
// agentanalytics to the exact external type expression verified not to be a
// struct (empty today). Changing an allowlisted type's underlying selector
// fails the test until re-verified.
var allowedExternalNonStructTypes = map[string]string{}

func TestExportedStructs_ExhaustiveGuardAndComparability(t *testing.T) {
	files, err := parsePackageNonTestFiles(".", "agentanalytics")
	if err != nil {
		t.Fatalf("parsePackageNonTestFiles() failed: %v", err)
	}
	discovered, unresolvedErrs := discoverExportedStructs(files, allowedExternalNonStructTypes)
	for _, uerr := range unresolvedErrs {
		t.Error(uerr)
	}
	if len(discovered) == 0 {
		t.Fatal("discoverExportedStructs() found 0 exported structs")
	}

	var discoveredNames []string
	discoveredByName := make(map[string]exportedStructAST, len(discovered))
	for _, es := range discovered {
		discoveredNames = append(discoveredNames, es.name)
		discoveredByName[es.name] = es
		if !es.hasUnexported {
			t.Errorf("exported struct %s has no unexported field; add an unexported field (e.g. `_ struct{} `json:\"-\"``) to prevent external positional literals", es.name)
		}
	}

	contracts := allExportedStructs()
	var registeredNames []string
	allForProbe := make([]guardedStruct, 0, len(contracts))
	for _, c := range contracts {
		registeredNames = append(registeredNames, c.name)
		allForProbe = append(allForProbe, guardedStruct{name: c.name, typ: c.typ})
	}
	slices.Sort(registeredNames)
	if diff := cmp.Diff(registeredNames, discoveredNames); diff != "" {
		t.Fatalf("AST-discovered exported structs mismatch allExportedStructs() (-registered +discovered):\n%s", diff)
	}

	// Ensure every struct in guardedStructs() is also covered by allExportedStructs().
	registeredSet := make(map[string]bool, len(contracts))
	for _, c := range contracts {
		registeredSet[c.name] = true
	}
	for _, gs := range guardedStructs() {
		if !registeredSet[gs.name] {
			t.Errorf("guardedStructs() entry %s missing from allExportedStructs()", gs.name)
		}
	}

	probePkg, err := probePackage(allForProbe)
	if err != nil {
		t.Fatalf("probePackage(allExportedStructs) failed: %v", err)
	}

	for _, c := range contracts {
		t.Run(c.name, func(t *testing.T) {
			if err := validateExportedStructEntry(c, discoveredByName[c.name]); err != nil {
				t.Fatal(err)
			}
			hasUnexported := false
			var positional []string
			for sf := range c.typ.Fields() {
				if sf.IsExported() {
					positional = append(positional, "z."+sf.Name)
				} else {
					hasUnexported = true
				}
			}
			if !hasUnexported {
				t.Errorf("%s has no unexported field via reflection", c.name)
			}
			if got := c.typ.Comparable(); got != c.comparable {
				t.Errorf("%s reflect.Type.Comparable() = %v, want %v", c.name, got, c.comparable)
			}
			if errs := typecheckLiteral(probePkg, c.name, nil); len(errs) != 0 {
				t.Errorf("empty literal %s{} failed external type-check: %v", c.name, errs)
			}
			if len(positional) > 0 {
				if errs := typecheckLiteral(probePkg, c.name, positional); len(errs) == 0 {
					t.Errorf("positional literal of %s compiled without error, want rejection", c.name)
				}
			}
		})
	}

	t.Run("ASTDiscoveryCases", func(t *testing.T) {
		const fixtureSrc = `package agentanalytics

type hidden struct{}

type unexportedUnguarded struct {
	X int
}

type ExportedUnguarded struct {
	X int
	Y string
}

type ExportedEmpty struct{}

type ExportedBlankGuard struct {
	_ struct{} ` + "`json:\"-\"`" + `
	X int
}

type ExportedNamedUnexported struct {
	X     int
	state int
}

type ExportedEmbeddedUnexported struct {
	*hidden
	X int
}

type ExportedEmbedsOnlyExported struct {
	ExportedBlankGuard
	Extra int
}

type ExportedAliasUnguarded = unexportedUnguarded

type ExportedDefinedUnguarded unexportedUnguarded

type ExportedInterface interface {
	Do()
}

type ExportedFunc func() error

type ExportedInt int

type ExportedSlice []string

type ExportedMap map[string]int

type ExportedPtr *hidden
`
		fset := token.NewFileSet()
		f, err := parser.ParseFile(fset, "fixture.go", fixtureSrc, 0)
		if err != nil {
			t.Fatalf("parser.ParseFile(fixture.go): %v", err)
		}
		got, unresolvedErrs := discoverExportedStructs([]*ast.File{f}, nil)
		if len(unresolvedErrs) != 0 {
			t.Fatalf("discoverExportedStructs(fixture) returned unexpected unresolved errors: %v", unresolvedErrs)
		}
		want := []exportedStructAST{
			{name: "ExportedAliasUnguarded", targetName: "unexportedUnguarded", hasUnexported: false},
			{name: "ExportedBlankGuard", targetName: "ExportedBlankGuard", hasUnexported: true},
			{name: "ExportedDefinedUnguarded", targetName: "ExportedDefinedUnguarded", hasUnexported: false},
			{name: "ExportedEmbeddedUnexported", targetName: "ExportedEmbeddedUnexported", hasUnexported: true},
			{name: "ExportedEmbedsOnlyExported", targetName: "ExportedEmbedsOnlyExported", hasUnexported: false},
			{name: "ExportedEmpty", targetName: "ExportedEmpty", hasUnexported: false},
			{name: "ExportedNamedUnexported", targetName: "ExportedNamedUnexported", hasUnexported: true},
			{name: "ExportedUnguarded", targetName: "ExportedUnguarded", hasUnexported: false},
		}
		if diff := cmp.Diff(want, got, cmp.AllowUnexported(exportedStructAST{})); diff != "" {
			t.Fatalf("discoverExportedStructs(fixture) mismatch (-want +got):\n%s", diff)
		}
	})

	t.Run("TypeAliasSupport", func(t *testing.T) {
		const aliasSrc = `package agentanalytics

type hidden struct {
	_ struct{} ` + "`json:\"-\"`" + `
	X int
}

type DropStats struct {
	_     struct{} ` + "`json:\"-\"`" + `
	Total int
}

type DeliveryStats = DropStats

type ChainedStats = DeliveryStats

type DefinedFromStruct DropStats

type ExportedHiddenAlias = hidden

type AnonAlias = struct {
	_ struct{} ` + "`json:\"-\"`" + `
	X int
}
`
		fset := token.NewFileSet()
		f, err := parser.ParseFile(fset, "alias_cases.go", aliasSrc, 0)
		if err != nil {
			t.Fatalf("parser.ParseFile(alias_cases.go): %v", err)
		}
		got, unresolvedErrs := discoverExportedStructs([]*ast.File{f}, nil)
		if len(unresolvedErrs) != 0 {
			t.Fatalf("discoverExportedStructs(alias_cases) returned unexpected errors: %v", unresolvedErrs)
		}
		want := []exportedStructAST{
			{name: "AnonAlias", targetName: "", isAnonAlias: true, hasUnexported: true},
			{name: "ChainedStats", targetName: "DropStats", hasUnexported: true},
			{name: "DefinedFromStruct", targetName: "DefinedFromStruct", hasUnexported: true},
			{name: "DeliveryStats", targetName: "DropStats", hasUnexported: true},
			{name: "DropStats", targetName: "DropStats", hasUnexported: true},
			{name: "ExportedHiddenAlias", targetName: "hidden", hasUnexported: true},
		}
		if diff := cmp.Diff(want, got, cmp.AllowUnexported(exportedStructAST{})); diff != "" {
			t.Fatalf("discoverExportedStructs(alias_cases) mismatch (-want +got):\n%s", diff)
		}

		byName := make(map[string]exportedStructAST, len(got))
		for _, es := range got {
			byName[es.name] = es
		}

		// Alias entry validates against its resolved target name.
		if err := validateExportedStructEntry(
			exportedStructContract{name: "DeliveryStats", typ: reflect.TypeFor[agentanalytics.DropStats](), comparable: true},
			byName["DeliveryStats"],
		); err != nil {
			t.Errorf("validateExportedStructEntry(DeliveryStats -> DropStats) = %v, want nil", err)
		}
		// Non-alias entry with mismatched reflect type still fails.
		if err := validateExportedStructEntry(
			exportedStructContract{name: "Config", typ: reflect.TypeFor[agentanalytics.DropStats](), comparable: false},
			exportedStructAST{name: "Config", targetName: "Config", hasUnexported: true},
		); err == nil {
			t.Error("validateExportedStructEntry(Config with DropStats) = nil, want mismatch error")
		}
		// Anonymous struct alias entry validates empty PkgPath and Name.
		type syntheticAnon = struct {
			_ struct{} `json:"-"`
			X int
		}
		if err := validateExportedStructEntry(
			exportedStructContract{name: "AnonAlias", typ: reflect.TypeFor[syntheticAnon](), comparable: true},
			byName["AnonAlias"],
		); err != nil {
			t.Errorf("validateExportedStructEntry(AnonAlias) = %v, want nil", err)
		}
		if err := validateExportedStructEntry(
			exportedStructContract{name: "AnonAlias", typ: reflect.TypeFor[agentanalytics.DropStats](), comparable: true},
			byName["AnonAlias"],
		); err == nil {
			t.Error("validateExportedStructEntry(AnonAlias with named DropStats) = nil, want error")
		}

		// probePackage supports an alias registered alongside (and alphabetically
		// before) its target without overwriting the target's probe.
		aliasEntry := guardedStruct{name: "DeliveryStats", typ: reflect.TypeFor[agentanalytics.DropStats]()}
		targetEntry := guardedStruct{name: "DropStats", typ: reflect.TypeFor[agentanalytics.DropStats]()}
		anonEntry := guardedStruct{name: "AnonAlias", typ: reflect.TypeFor[syntheticAnon]()}
		pkg, err := probePackage([]guardedStruct{aliasEntry, targetEntry, anonEntry})
		if err != nil {
			t.Fatalf("probePackage(alias + target + anon) failed: %v", err)
		}
		for _, gs := range []guardedStruct{aliasEntry, targetEntry, anonEntry} {
			if errs := typecheckLiteral(pkg, gs.name, nil); len(errs) != 0 {
				t.Errorf("empty literal %s{} failed external type-check: %v", gs.name, errs)
			}
			if problems := checkExternalPositional(pkg, gs); len(problems) != 0 {
				t.Errorf("checkExternalPositional(%s) reported problems: %v", gs.name, problems)
			}
		}

		// Instantiated generic struct aliases resolve through IndexExpr and
		// IndexListExpr with exact type-argument matching, while non-alias
		// exported generic structs and uninstantiated generic aliases continue
		// to fail closed.
		const genericAliasSrc = `package agentanalytics

import "time"

type deliveryStats[T any] struct {
	_     struct{} ` + "`json:\"-\"`" + `
	Total T
}

type pairStats[A, B any] struct {
	_     struct{} ` + "`json:\"-\"`" + `
	First A
	Other B
}

type unguardedGeneric[T any] struct {
	Total T
}

type genericAlias[T any] = deliveryStats[T]

type genericAnon[T any] = struct {
	_ struct{} ` + "`json:\"-\"`" + `
	V T
}

type DropStats struct {
	_     struct{} ` + "`json:\"-\"`" + `
	Total int
}

type ignoredParam[T any] = DropStats

type ExportedGenericStruct[T any] struct {
	_ struct{} ` + "`json:\"-\"`" + `
	V T
}

type ExportedGenericAlias[T any] = deliveryStats[T]

type myInt = int64

type DeliveryStats = deliveryStats[int64]

type StringDeliveryStats = deliveryStats[string]

type LocalArgDeliveryStats = deliveryStats[DropStats]

type DurationDeliveryStats = deliveryStats[time.Duration]

type CompoundArgDeliveryStats = pairStats[*DropStats, map[string][]byte]

type AliasedArgDeliveryStats = pairStats[myInt, deliveryStats[rune]]

type ChainedDeliveryStats = DeliveryStats

type PairStats = pairStats[int64, string]

type ViaGenericAlias = genericAlias[int64]

type AnonGenericAlias = genericAnon[int64]

type NonGenericViaGenericAlias = ignoredParam[int64]

type DefinedFromGeneric deliveryStats[int64]

type UnguardedGenericAlias = unguardedGeneric[int64]
`
		gf, err := parser.ParseFile(fset, "generic_alias_cases.go", genericAliasSrc, 0)
		if err != nil {
			t.Fatalf("parser.ParseFile(generic_alias_cases.go): %v", err)
		}
		gotGeneric, genericErrs := discoverExportedStructs([]*ast.File{gf}, nil)
		if len(genericErrs) != 0 {
			t.Fatalf("discoverExportedStructs(generic_alias_cases) returned unexpected errors: %v", genericErrs)
		}
		wantGeneric := []exportedStructAST{
			{name: "AliasedArgDeliveryStats", targetName: "pairStats", targetTypeArgs: []string{"int64", localPkgPlaceholder + ".deliveryStats[int32]"}, isGenericTarget: true, hasUnexported: true},
			{name: "AnonGenericAlias", targetName: "", isAnonAlias: true, hasUnexported: true},
			{name: "ChainedDeliveryStats", targetName: "deliveryStats", targetTypeArgs: []string{"int64"}, isGenericTarget: true, hasUnexported: true},
			{name: "CompoundArgDeliveryStats", targetName: "pairStats", targetTypeArgs: []string{"*" + localPkgPlaceholder + ".DropStats", "map[string][]uint8"}, isGenericTarget: true, hasUnexported: true},
			{name: "DefinedFromGeneric", targetName: "DefinedFromGeneric", hasUnexported: true},
			{name: "DeliveryStats", targetName: "deliveryStats", targetTypeArgs: []string{"int64"}, isGenericTarget: true, hasUnexported: true},
			{name: "DropStats", targetName: "DropStats", hasUnexported: true},
			{name: "DurationDeliveryStats", targetName: "deliveryStats", targetTypeArgs: []string{"time.Duration"}, isGenericTarget: true, hasUnexported: true},
			{name: "ExportedGenericAlias", targetName: "ExportedGenericAlias", hasUnexported: true},
			{name: "ExportedGenericStruct", targetName: "ExportedGenericStruct", hasUnexported: true},
			{name: "LocalArgDeliveryStats", targetName: "deliveryStats", targetTypeArgs: []string{localPkgPlaceholder + ".DropStats"}, isGenericTarget: true, hasUnexported: true},
			{name: "NonGenericViaGenericAlias", targetName: "DropStats", hasUnexported: true},
			{name: "PairStats", targetName: "pairStats", targetTypeArgs: []string{"int64", "string"}, isGenericTarget: true, hasUnexported: true},
			{name: "StringDeliveryStats", targetName: "deliveryStats", targetTypeArgs: []string{"string"}, isGenericTarget: true, hasUnexported: true},
			{name: "UnguardedGenericAlias", targetName: "unguardedGeneric", targetTypeArgs: []string{"int64"}, isGenericTarget: true, hasUnexported: false},
			{name: "ViaGenericAlias", targetName: "deliveryStats", targetTypeArgs: []string{"int64"}, isGenericTarget: true, hasUnexported: true},
		}
		if diff := cmp.Diff(wantGeneric, gotGeneric, cmp.AllowUnexported(exportedStructAST{})); diff != "" {
			t.Fatalf("discoverExportedStructs(generic_alias_cases) mismatch (-want +got):\n%s", diff)
		}

		genericByName := make(map[string]exportedStructAST, len(gotGeneric))
		for _, es := range gotGeneric {
			genericByName[es.name] = es
		}

		testPkgPath := reflect.TypeFor[syntheticDeliveryStatsAlias]().PkgPath()
		genericValidationCases := []struct {
			name        string
			contract    exportedStructContract
			astInfo     exportedStructAST
			wantPkgPath string
			wantErr     bool
		}{
			{
				name:        "single-param generic alias accepted",
				contract:    exportedStructContract{name: "DeliveryStats", typ: reflect.TypeFor[syntheticDeliveryStatsAlias](), comparable: true},
				astInfo:     exportedStructAST{name: "DeliveryStats", targetName: "syntheticGenericStats", targetTypeArgs: []string{"int64"}, isGenericTarget: true, hasUnexported: true},
				wantPkgPath: testPkgPath,
			},
			{
				name:        "multi-param generic alias accepted",
				contract:    exportedStructContract{name: "PairStats", typ: reflect.TypeFor[syntheticPairStatsAlias](), comparable: true},
				astInfo:     exportedStructAST{name: "PairStats", targetName: "syntheticPairStats", targetTypeArgs: []string{"int64", "string"}, isGenericTarget: true, hasUnexported: true},
				wantPkgPath: testPkgPath,
			},
			{
				name:        "local named type argument generic alias accepted",
				contract:    exportedStructContract{name: "LocalArgStats", typ: reflect.TypeFor[syntheticLocalArgStatsAlias](), comparable: true},
				astInfo:     exportedStructAST{name: "LocalArgStats", targetName: "syntheticGenericStats", targetTypeArgs: []string{localPkgPlaceholder + ".syntheticUnexportedGuarded"}, isGenericTarget: true, hasUnexported: true},
				wantPkgPath: testPkgPath,
			},
			{
				name:        "cross-instantiation swap rejected",
				contract:    exportedStructContract{name: "StringDeliveryStats", typ: reflect.TypeFor[syntheticDeliveryStatsAlias](), comparable: true},
				astInfo:     exportedStructAST{name: "StringDeliveryStats", targetName: "syntheticGenericStats", targetTypeArgs: []string{"string"}, isGenericTarget: true, hasUnexported: true},
				wantPkgPath: testPkgPath,
				wantErr:     true,
			},
			{
				name:        "non-alias exported generic struct fails closed",
				contract:    exportedStructContract{name: "ExportedGenericStruct", typ: reflect.TypeFor[syntheticExportedGeneric[int64]](), comparable: true},
				astInfo:     genericByName["ExportedGenericStruct"],
				wantPkgPath: testPkgPath,
				wantErr:     true,
			},
			{
				name:        "uninstantiated exported generic alias fails closed",
				contract:    exportedStructContract{name: "ExportedGenericAlias", typ: reflect.TypeFor[syntheticDeliveryStatsAlias](), comparable: true},
				astInfo:     genericByName["ExportedGenericAlias"],
				wantPkgPath: testPkgPath,
				wantErr:     true,
			},
			{
				name:        "unresolved generic type arguments fail closed",
				contract:    exportedStructContract{name: "DeliveryStats", typ: reflect.TypeFor[syntheticDeliveryStatsAlias](), comparable: true},
				astInfo:     exportedStructAST{name: "DeliveryStats", targetName: "syntheticGenericStats", isGenericTarget: true, hasUnexported: true},
				wantPkgPath: testPkgPath,
				wantErr:     true,
			},
			{
				name:        "wrong generic base name rejected",
				contract:    exportedStructContract{name: "DeliveryStats", typ: reflect.TypeFor[syntheticPairStatsAlias](), comparable: true},
				astInfo:     exportedStructAST{name: "DeliveryStats", targetName: "syntheticGenericStats", targetTypeArgs: []string{"int64"}, isGenericTarget: true, hasUnexported: true},
				wantPkgPath: testPkgPath,
				wantErr:     true,
			},
			{
				name:        "wrong package path rejected",
				contract:    exportedStructContract{name: "DeliveryStats", typ: reflect.TypeFor[syntheticDeliveryStatsAlias](), comparable: true},
				astInfo:     exportedStructAST{name: "DeliveryStats", targetName: "syntheticGenericStats", targetTypeArgs: []string{"int64"}, isGenericTarget: true, hasUnexported: true},
				wantPkgPath: agentAnalyticsPkgPath,
				wantErr:     true,
			},
			{
				name:        "non-generic struct rejected for generic target",
				contract:    exportedStructContract{name: "DeliveryStats", typ: reflect.TypeFor[agentanalytics.DropStats](), comparable: true},
				astInfo:     exportedStructAST{name: "DeliveryStats", targetName: "DropStats", targetTypeArgs: []string{"int64"}, isGenericTarget: true, hasUnexported: true},
				wantPkgPath: agentAnalyticsPkgPath,
				wantErr:     true,
			},
			{
				name:        "generic struct rejected for non-generic target",
				contract:    exportedStructContract{name: "DeliveryStats", typ: reflect.TypeFor[syntheticDeliveryStatsAlias](), comparable: true},
				astInfo:     exportedStructAST{name: "DeliveryStats", targetName: "syntheticGenericStats", isGenericTarget: false, hasUnexported: true},
				wantPkgPath: testPkgPath,
				wantErr:     true,
			},
		}
		for _, tc := range genericValidationCases {
			err := validateExportedStructEntryInPkg(tc.contract, tc.astInfo, tc.wantPkgPath)
			if (err != nil) != tc.wantErr {
				t.Errorf("%s: validateExportedStructEntryInPkg() error = %v, wantErr %v", tc.name, err, tc.wantErr)
			}
		}

		genericPrimary := guardedStruct{name: "DeliveryStats", typ: reflect.TypeFor[syntheticDeliveryStatsAlias]()}
		genericChained := guardedStruct{name: "ChainedDeliveryStats", typ: reflect.TypeFor[syntheticDeliveryStatsAlias]()}
		genericString := guardedStruct{name: "StringDeliveryStats", typ: reflect.TypeFor[syntheticStringStatsAlias]()}
		genericPair := guardedStruct{name: "PairStats", typ: reflect.TypeFor[syntheticPairStatsAlias]()}
		genericProbePkg, err := probePackage([]guardedStruct{genericPrimary, genericChained, genericString, genericPair})
		if err != nil {
			t.Fatalf("probePackage(generic aliases) failed: %v", err)
		}
		for _, gs := range []guardedStruct{genericPrimary, genericChained, genericString, genericPair} {
			if errs := typecheckLiteral(genericProbePkg, gs.name, nil); len(errs) != 0 {
				t.Errorf("empty literal %s{} failed external type-check: %v", gs.name, errs)
			}
			if problems := checkExternalPositional(genericProbePkg, gs); len(problems) != 0 {
				t.Errorf("checkExternalPositional(%s) reported problems: %v", gs.name, problems)
			}
		}
	})

	t.Run("BuildConstraintAwareDiscovery", func(t *testing.T) {
		t.Run("IgnoresBuildTagIgnoreMainGenerator", func(t *testing.T) {
			dir := t.TempDir()
			active := `package agentanalytics

type ActiveGuarded struct {
	_ struct{} ` + "`json:\"-\"`" + `
	X int
}
`
			generator := `//go:build ignore

package main

func main() {}
`
			if err := os.WriteFile(filepath.Join(dir, "active.go"), []byte(active), 0o600); err != nil {
				t.Fatalf("writing active.go: %v", err)
			}
			if err := os.WriteFile(filepath.Join(dir, "gen.go"), []byte(generator), 0o600); err != nil {
				t.Fatalf("writing gen.go: %v", err)
			}
			parsed, err := parsePackageNonTestFiles(dir, "agentanalytics")
			if err != nil {
				t.Fatalf("parsePackageNonTestFiles() failed: %v", err)
			}
			got, errs := discoverExportedStructs(parsed, nil)
			if len(errs) != 0 {
				t.Fatalf("discoverExportedStructs() returned errors: %v", errs)
			}
			want := []exportedStructAST{
				{name: "ActiveGuarded", targetName: "ActiveGuarded", hasUnexported: true},
			}
			if diff := cmp.Diff(want, got, cmp.AllowUnexported(exportedStructAST{})); diff != "" {
				t.Fatalf("discoverExportedStructs() mismatch (-want +got):\n%s", diff)
			}
		})

		t.Run("InactivePlatformFileCannotHideActiveUnguardedStruct", func(t *testing.T) {
			dir := t.TempDir()
			active := `package agentanalytics

type PlatformType struct {
	X int
}
`
			inactive := `//go:build never_matches_this_constraint

package agentanalytics

type PlatformType int
`
			underscoreIgnored := `package agentanalytics

type UnderscoreIgnored struct {
	X int
}
`
			if err := os.WriteFile(filepath.Join(dir, "a_active.go"), []byte(active), 0o600); err != nil {
				t.Fatalf("writing a_active.go: %v", err)
			}
			if err := os.WriteFile(filepath.Join(dir, "z_inactive.go"), []byte(inactive), 0o600); err != nil {
				t.Fatalf("writing z_inactive.go: %v", err)
			}
			if err := os.WriteFile(filepath.Join(dir, "_ignored.go"), []byte(underscoreIgnored), 0o600); err != nil {
				t.Fatalf("writing _ignored.go: %v", err)
			}
			parsed, err := parsePackageNonTestFiles(dir, "agentanalytics")
			if err != nil {
				t.Fatalf("parsePackageNonTestFiles() failed: %v", err)
			}
			got, errs := discoverExportedStructs(parsed, nil)
			if len(errs) != 0 {
				t.Fatalf("discoverExportedStructs() returned errors: %v", errs)
			}
			want := []exportedStructAST{
				{name: "PlatformType", targetName: "PlatformType", hasUnexported: false},
			}
			if diff := cmp.Diff(want, got, cmp.AllowUnexported(exportedStructAST{})); diff != "" {
				t.Fatalf("discoverExportedStructs() mismatch (-want +got):\n%s", diff)
			}
		})

		t.Run("DuplicateActiveTypeSpecFailsClosed", func(t *testing.T) {
			fset := token.NewFileSet()
			f1, err := parser.ParseFile(fset, "f1.go", "package agentanalytics\ntype Dup struct { _ struct{}\n X int }\n", 0)
			if err != nil {
				t.Fatalf("parsing f1.go: %v", err)
			}
			f2, err := parser.ParseFile(fset, "f2.go", "package agentanalytics\ntype Dup int\n", 0)
			if err != nil {
				t.Fatalf("parsing f2.go: %v", err)
			}
			_, errs := discoverExportedStructs([]*ast.File{f1, f2}, nil)
			if len(errs) == 0 || !strings.Contains(errs[0].Error(), "duplicate type declaration Dup") {
				t.Fatalf("discoverExportedStructs(duplicate) errs = %v, want duplicate type declaration error", errs)
			}
		})

		t.Run("AllowsRepeatedBlankTypeDeclarations", func(t *testing.T) {
			fset := token.NewFileSet()
			f1, err := parser.ParseFile(fset, "f1.go", `package agentanalytics

type assertComparable[T comparable] struct{}

type GuardedA struct {
	_ struct{} `+"`json:\"-\"`"+`
	X int
}

type _ = assertComparable[GuardedA]
type _ = assertComparable[int]
`, 0)
			if err != nil {
				t.Fatalf("parsing f1.go: %v", err)
			}
			f2, err := parser.ParseFile(fset, "f2.go", `package agentanalytics

type GuardedB struct {
	_ struct{} `+"`json:\"-\"`"+`
	Y string
}

type _ = assertComparable[GuardedB]
`, 0)
			if err != nil {
				t.Fatalf("parsing f2.go: %v", err)
			}
			got, errs := discoverExportedStructs([]*ast.File{f1, f2}, nil)
			if len(errs) != 0 {
				t.Fatalf("discoverExportedStructs(repeated blank types) returned unexpected errors: %v", errs)
			}
			want := []exportedStructAST{
				{name: "GuardedA", targetName: "GuardedA", hasUnexported: true},
				{name: "GuardedB", targetName: "GuardedB", hasUnexported: true},
			}
			if diff := cmp.Diff(want, got, cmp.AllowUnexported(exportedStructAST{})); diff != "" {
				t.Fatalf("discoverExportedStructs(repeated blank types) mismatch (-want +got):\n%s", diff)
			}
		})

		t.Run("RespectsActiveBuildSettings", func(t *testing.T) {
			dir := t.TempDir()
			files := map[string]string{
				"base.go": `package agentanalytics

type BaseGuarded struct {
	_ struct{} ` + "`json:\"-\"`" + `
	X int
}
`,
				"race_only.go": `//go:build race

package agentanalytics

type RaceOnlyUnguarded struct {
	X int
}
`,
				"tagged_only.go": `//go:build custom_guard_tag

package agentanalytics

type TaggedOnlyUnguarded struct {
	X int
}
`,
				"msan_only.go": `//go:build msan

package agentanalytics

type MsanOnlyUnguarded struct {
	X int
}
`,
				"asan_only.go": `//go:build asan

package agentanalytics

type AsanOnlyUnguarded struct {
	X int
}
`,
				"cgo_only.go": `//go:build cgo

package agentanalytics

type CgoOnlyUnguarded struct {
	X int
}
`,
				"nocgo_only.go": `//go:build !cgo

package agentanalytics

type NoCgoOnlyUnguarded struct {
	X int
}
`,
			}
			for name, src := range files {
				if err := os.WriteFile(filepath.Join(dir, name), []byte(src), 0o600); err != nil {
					t.Fatalf("writing %s: %v", name, err)
				}
			}

			baseCtx := build.Default
			baseCtx.BuildTags = nil
			baseCtx.CgoEnabled = true

			cases := []struct {
				name      string
				baseCgo   bool
				settings  []debug.BuildSetting
				wantNames []string
			}{
				{
					name:      "race enabled discovers race-tagged file",
					baseCgo:   true,
					settings:  []debug.BuildSetting{{Key: "-race", Value: "true"}},
					wantNames: []string{"BaseGuarded", "CgoOnlyUnguarded", "RaceOnlyUnguarded"},
				},
				{
					name:      "race false skips race-tagged file",
					baseCgo:   true,
					settings:  []debug.BuildSetting{{Key: "-race", Value: "false"}},
					wantNames: []string{"BaseGuarded", "CgoOnlyUnguarded"},
				},
				{
					name:      "custom -tags discovers tagged file",
					baseCgo:   true,
					settings:  []debug.BuildSetting{{Key: "-tags", Value: "custom_guard_tag,other_tag"}},
					wantNames: []string{"BaseGuarded", "CgoOnlyUnguarded", "TaggedOnlyUnguarded"},
				},
				{
					name:      "msan enabled discovers msan-tagged file",
					baseCgo:   true,
					settings:  []debug.BuildSetting{{Key: "-msan", Value: "true"}},
					wantNames: []string{"BaseGuarded", "CgoOnlyUnguarded", "MsanOnlyUnguarded"},
				},
				{
					name:      "asan enabled discovers asan-tagged file",
					baseCgo:   true,
					settings:  []debug.BuildSetting{{Key: "-asan", Value: "true"}},
					wantNames: []string{"AsanOnlyUnguarded", "BaseGuarded", "CgoOnlyUnguarded"},
				},
				{
					name:      "CGO_ENABLED=0 selects !cgo file instead of cgo file",
					baseCgo:   true,
					settings:  []debug.BuildSetting{{Key: "CGO_ENABLED", Value: "0"}},
					wantNames: []string{"BaseGuarded", "NoCgoOnlyUnguarded"},
				},
				{
					name:      "CGO_ENABLED=1 selects cgo file when base has cgo disabled",
					baseCgo:   false,
					settings:  []debug.BuildSetting{{Key: "CGO_ENABLED", Value: "1"}},
					wantNames: []string{"BaseGuarded", "CgoOnlyUnguarded"},
				},
			}
			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					base := baseCtx
					base.CgoEnabled = tc.baseCgo
					ctx := buildContextFromSettings(base, tc.settings)
					parsed, err := parsePackageNonTestFilesWithContext(dir, "agentanalytics", ctx)
					if err != nil {
						t.Fatalf("parsePackageNonTestFilesWithContext() failed: %v", err)
					}
					got, errs := discoverExportedStructs(parsed, nil)
					if len(errs) != 0 {
						t.Fatalf("discoverExportedStructs() returned errors: %v", errs)
					}
					gotNames := make([]string, 0, len(got))
					for _, es := range got {
						gotNames = append(gotNames, es.name)
					}
					if diff := cmp.Diff(tc.wantNames, gotNames); diff != "" {
						t.Fatalf("discovered structs mismatch (-want +got):\n%s", diff)
					}
				})
			}
		})

		t.Run("MatchesRunningBinaryRaceTag", func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "base.go"), []byte("package agentanalytics\ntype Base struct { _ struct{}\n X int }\n"), 0o600); err != nil {
				t.Fatalf("writing base.go: %v", err)
			}
			if err := os.WriteFile(filepath.Join(dir, "race_only.go"), []byte("//go:build race\n\npackage agentanalytics\ntype RaceOnly struct { X int }\n"), 0o600); err != nil {
				t.Fatalf("writing race_only.go: %v", err)
			}
			parsed, err := parsePackageNonTestFiles(dir, "agentanalytics")
			if err != nil {
				t.Fatalf("parsePackageNonTestFiles() failed: %v", err)
			}
			got, errs := discoverExportedStructs(parsed, nil)
			if len(errs) != 0 {
				t.Fatalf("discoverExportedStructs() returned errors: %v", errs)
			}
			gotNames := make([]string, 0, len(got))
			for _, es := range got {
				gotNames = append(gotNames, es.name)
			}

			wantNames := []string{"Base"}
			if raceDetectorEnabled {
				wantNames = []string{"Base", "RaceOnly"}
			}
			if diff := cmp.Diff(wantNames, gotNames); diff != "" {
				t.Fatalf("parsePackageNonTestFiles() with raceDetectorEnabled=%v mismatch (-want +got):\n%s", raceDetectorEnabled, diff)
			}
		})
	})

	t.Run("ASTDiscoveryFailsClosedOnUnresolvedExternalTypes", func(t *testing.T) {
		const extFixtureSrc = `package agentanalytics

type ExportedFieldSchema bq.FieldSchema

type ExportedFieldSchemaAlias = bq.FieldSchema

type localExt = bq.FieldSchema

type ExportedViaLocalExt localExt

type ExportedGenericExt = pkg.Generic[int]

type AllowedExternalDuration = time.Duration

type ChangedExternalType = bq.FieldSchema
`
		fset := token.NewFileSet()
		f, err := parser.ParseFile(fset, "ext_fixture.go", extFixtureSrc, 0)
		if err != nil {
			t.Fatalf("parser.ParseFile(ext_fixture.go): %v", err)
		}
		gotStructs, gotErrs := discoverExportedStructs([]*ast.File{f}, map[string]string{
			"AllowedExternalDuration": "time.Duration",
			"ChangedExternalType":     "time.Duration",
		})
		if len(gotStructs) != 0 {
			t.Errorf("discoverExportedStructs(ext_fixture) structs = %v, want empty", gotStructs)
		}
		var errMsgs []string
		for _, e := range gotErrs {
			errMsgs = append(errMsgs, e.Error())
		}
		joined := strings.Join(errMsgs, "\n")
		for _, wantSub := range []string{
			"exported type ExportedFieldSchema has unresolved underlying type bq.FieldSchema",
			"exported type ExportedFieldSchemaAlias has unresolved underlying type bq.FieldSchema",
			"exported type ExportedViaLocalExt has unresolved underlying type bq.FieldSchema",
			"exported type ExportedGenericExt has unresolved underlying type pkg.Generic[int]",
			"exported type ChangedExternalType underlying external type changed to bq.FieldSchema, want allowlisted time.Duration",
		} {
			if !strings.Contains(joined, wantSub) {
				t.Errorf("unresolved errors = %q, want substring %q", joined, wantSub)
			}
		}
		if len(gotErrs) != 5 {
			t.Errorf("got %d unresolved errors, want 5 (AllowedExternalDuration should match allowlist): %v", len(gotErrs), gotErrs)
		}
	})
}

func TestRetryConfig_ValidationErrorIncludesAllExportedFields(t *testing.T) {
	cfg := agentanalytics.Config{
		Enabled:   true,
		ProjectID: "test-project",
		RetryConfig: agentanalytics.RetryConfig{
			MaxRetries:   -1,
			InitialDelay: 100 * time.Millisecond,
			MaxDelay:     10 * time.Second,
			Multiplier:   2.0,
		},
	}
	_, err := agentanalytics.NewBigQueryAgentAnalyticsPluginWithConfig(context.Background(), cfg)
	if err == nil {
		t.Fatal("NewBigQueryAgentAnalyticsPluginWithConfig with negative MaxRetries = nil, want error")
	}
	msg := err.Error()
	if strings.Contains(msg, "_:") || strings.Contains(msg, "struct {}") {
		t.Fatalf("RetryConfig validation error leaked guard field: %q", msg)
	}
	for _, name := range []string{"MaxRetries", "InitialDelay", "MaxDelay", "Multiplier"} {
		if !strings.Contains(msg, name+":") {
			t.Errorf("RetryConfig validation error %q does not include validated field %q", msg, name)
		}
	}
}

func TestGuardedStructs_JSONTagAndReflectionEncoderOmitsGuard(t *testing.T) {
	// Mirror reflection encoders (such as Agent Engine streaming's ConvertSnake)
	// that iterate all struct fields including unexported ones and only skip
	// fields carrying `json:"-"`.
	reflectEncodeKeys := func(v any) ([]string, error) {
		rt := reflect.TypeOf(v)
		var keys []string
		for sf := range rt.Fields() {
			if sf.Tag.Get("json") == "-" {
				continue
			}
			if !sf.IsExported() {
				return nil, fmt.Errorf("%s includes unexported field %q without `json:\"-\"`", rt.Name(), sf.Name)
			}
			keys = append(keys, sf.Name)
		}
		return keys, nil
	}

	for _, gs := range guardedStructs() {
		t.Run(gs.name+"_ReflectEncoderSkipsGuard", func(t *testing.T) {
			if got := gs.typ.Field(0).Tag.Get("json"); got != "-" {
				t.Fatalf("%s field 0 json tag = %q, want %q", gs.name, got, "-")
			}
			v := reflect.Zero(gs.typ).Interface()
			keys, err := reflectEncodeKeys(v)
			if err != nil {
				t.Fatal(err)
			}
			for _, k := range keys {
				if k == "_" {
					t.Fatalf("%s reflection encoder emitted %q key", gs.name, k)
				}
			}
		})
	}

	// Verify encoding/json marshaling produces no "_" key and decodes cleanly
	// with DisallowUnknownFields into structs matching the exported fields.
	retry := agentanalytics.RetryConfig{
		MaxRetries:   3,
		InitialDelay: 100 * time.Millisecond,
		MaxDelay:     10 * time.Second,
		Multiplier:   2.0,
	}
	drops := agentanalytics.DropStats{
		QueueFullDrops:        1,
		AppendFailureDrops:    2,
		RowErrorDrops:         3,
		FormatterFailureDrops: 4,
		ShutdownDrops:         5,
		TotalDrops:            11,
	}
	upload := agentanalytics.GCSUploadRequest{
		Path:        "prefix/obj.txt",
		Data:        []byte("payload"),
		ContentType: "text/plain",
	}
	view := agentanalytics.ViewDefinition{
		Name:      "v_llm_request",
		EventType: agentanalytics.EventLLMRequest,
		Query:     "SELECT 1",
	}
	verdict := agentanalytics.ToolResultVerdict{
		Decision:     agentanalytics.ToolResultError,
		ErrorMessage: "classified failure",
	}

	for _, tc := range []struct {
		name     string
		val      any
		dst      any
		wantJSON string
		wantKeys []string
	}{
		{
			name:     "RetryConfig",
			val:      retry,
			dst:      &agentanalytics.RetryConfig{},
			wantJSON: `{"MaxRetries":3,"InitialDelay":100000000,"MaxDelay":10000000000,"Multiplier":2}`,
			wantKeys: []string{"MaxRetries", "InitialDelay", "MaxDelay", "Multiplier"},
		},
		{
			name:     "ToolResultVerdict",
			val:      verdict,
			dst:      &agentanalytics.ToolResultVerdict{},
			wantJSON: `{"Decision":2,"ErrorMessage":"classified failure"}`,
			wantKeys: []string{"Decision", "ErrorMessage"},
		},
		{
			name:     "DropStats",
			val:      drops,
			dst:      &agentanalytics.DropStats{},
			wantJSON: `{"queue_full_drops":1,"append_failure_drops":2,"row_error_drops":3,"formatter_failure_drops":4,"shutdown_drops":5,"total_drops":11}`,
			wantKeys: []string{"queue_full_drops", "append_failure_drops", "row_error_drops", "formatter_failure_drops", "shutdown_drops", "total_drops"},
		},
		{
			name:     "GCSUploadRequest",
			val:      upload,
			dst:      &agentanalytics.GCSUploadRequest{},
			wantJSON: `{"Path":"prefix/obj.txt","Data":"cGF5bG9hZA==","ContentType":"text/plain"}`,
			wantKeys: []string{"Path", "Data", "ContentType"},
		},
		{
			name:     "ViewDefinition",
			val:      view,
			dst:      &agentanalytics.ViewDefinition{},
			wantJSON: `{"Name":"v_llm_request","EventType":"LLM_REQUEST","Query":"SELECT 1"}`,
			wantKeys: []string{"Name", "EventType", "Query"},
		},
	} {
		t.Run(tc.name+"_StrictJSON", func(t *testing.T) {
			raw, err := json.Marshal(tc.val)
			if err != nil {
				t.Fatalf("json.Marshal(%s) failed: %v", tc.name, err)
			}
			if string(raw) != tc.wantJSON {
				t.Fatalf("json.Marshal(%s) = %s, want %s", tc.name, raw, tc.wantJSON)
			}
			var m map[string]any
			if err := json.Unmarshal(raw, &m); err != nil {
				t.Fatalf("json.Unmarshal(%s to map) failed: %v", tc.name, err)
			}
			if _, hasGuard := m["_"]; hasGuard {
				t.Fatalf("json.Marshal(%s) emitted %q key in %s", tc.name, "_", raw)
			}
			if len(m) != len(tc.wantKeys) {
				t.Fatalf("json.Marshal(%s) key count = %d (%v), want %d (%v)", tc.name, len(m), m, len(tc.wantKeys), tc.wantKeys)
			}
			for _, key := range tc.wantKeys {
				v, ok := m[key]
				if !ok || reflect.ValueOf(v).IsZero() {
					t.Fatalf("json.Marshal(%s) missing or zero key %q in %s", tc.name, key, raw)
				}
			}
			dec := json.NewDecoder(bytes.NewReader(raw))
			dec.DisallowUnknownFields()
			if err := dec.Decode(tc.dst); err != nil {
				t.Fatalf("strict json.Decode(%s) failed: %v (payload %s)", tc.name, err, raw)
			}
			got := reflect.ValueOf(tc.dst).Elem().Interface()
			if diff := cmp.Diff(tc.val, got); diff != "" {
				t.Fatalf("strict json round-trip %s mismatch (-want +got):\n%s", tc.name, diff)
			}
		})
	}
}

// basicKinds maps the kinds of the predeclared boolean, numeric and string
// types to their go/types counterparts.
var basicKinds = map[reflect.Kind]types.BasicKind{
	reflect.Bool:       types.Bool,
	reflect.Int:        types.Int,
	reflect.Int8:       types.Int8,
	reflect.Int16:      types.Int16,
	reflect.Int32:      types.Int32,
	reflect.Int64:      types.Int64,
	reflect.Uint:       types.Uint,
	reflect.Uint8:      types.Uint8,
	reflect.Uint16:     types.Uint16,
	reflect.Uint32:     types.Uint32,
	reflect.Uint64:     types.Uint64,
	reflect.Uintptr:    types.Uintptr,
	reflect.Float32:    types.Float32,
	reflect.Float64:    types.Float64,
	reflect.Complex64:  types.Complex64,
	reflect.Complex128: types.Complex128,
	reflect.String:     types.String,
}

// probeTypes converts the reflected types of guarded structs to go/types for
// the literal probes. The structs themselves are converted field by field.
// Every other named type becomes an opaque stand-in: the probes only pass its
// values around through field selectors, which needs nothing but its
// identity, so whatever it holds inside never has to be converted.
type probeTypes struct {
	pkg *types.Package // stands in for agentanalytics
	// local holds the import paths of the guarded structs, whose unexported
	// fields belong to pkg.
	local map[string]bool
	pkgs  map[string]*types.Package
	named map[reflect.Type]*types.Named
}

// probePackage returns a go/types package with the import path of
// agentanalytics that declares each struct under its name. When multiple
// entries share the same reflect.Type (such as a registered exported type
// alias alongside its target), the canonical name becomes *types.Named and
// secondary entries become go/types aliases to it without overwriting the
// target's declaration.
func probePackage(structs []guardedStruct) (*types.Package, error) {
	c := probeTypes{
		pkg:   types.NewPackage(agentAnalyticsPkgPath, "agentanalytics"),
		local: make(map[string]bool),
		pkgs:  make(map[string]*types.Package),
		named: make(map[reflect.Type]*types.Named),
	}
	type pendingType struct {
		name  string
		typ   reflect.Type
		named *types.Named
	}
	recordLocal := func(rt reflect.Type) {
		if rt.PkgPath() != "" {
			c.local[rt.PkgPath()] = true
			return
		}
		if rt.Kind() == reflect.Struct {
			for sf := range rt.Fields() {
				if !sf.IsExported() && sf.PkgPath != "" {
					c.local[sf.PkgPath] = true
				}
			}
		}
	}

	seenNames := make(map[string]bool, len(structs))
	for _, gs := range structs {
		if seenNames[gs.name] {
			return nil, fmt.Errorf("duplicate struct name %q", gs.name)
		}
		seenNames[gs.name] = true
		recordLocal(gs.typ)
	}

	var toPopulate []pendingType
	var aliases []guardedStruct
	declared := make(map[string]bool, len(structs))

	// Declare canonical named structs first (where gs.name matches rt.Name())
	// so registered aliases cannot claim the canonical *types.Named slot.
	for _, gs := range structs {
		if gs.name != gs.typ.Name() {
			continue
		}
		if _, exists := c.named[gs.typ]; exists {
			continue
		}
		tn := types.NewTypeName(token.NoPos, c.pkg, gs.name, nil)
		named := types.NewNamed(tn, nil, nil)
		c.named[gs.typ] = named
		c.pkg.Scope().Insert(tn)
		toPopulate = append(toPopulate, pendingType{name: gs.name, typ: gs.typ, named: named})
		declared[gs.name] = true
	}

	// Declare remaining entries: secondary names for an already-declared
	// reflect.Type become go/types aliases; standalone entries (such as an
	// exported alias over an unexported or anonymous struct) become *types.Named.
	for _, gs := range structs {
		if declared[gs.name] {
			continue
		}
		if _, exists := c.named[gs.typ]; exists {
			aliases = append(aliases, gs)
			declared[gs.name] = true
			continue
		}
		tn := types.NewTypeName(token.NoPos, c.pkg, gs.name, nil)
		named := types.NewNamed(tn, nil, nil)
		c.named[gs.typ] = named
		c.pkg.Scope().Insert(tn)
		toPopulate = append(toPopulate, pendingType{name: gs.name, typ: gs.typ, named: named})
		declared[gs.name] = true
	}

	for _, pt := range toPopulate {
		under, err := c.underlying(pt.typ)
		if err != nil {
			return nil, fmt.Errorf("converting %s: %w", pt.name, err)
		}
		pt.named.SetUnderlying(under)
	}
	for _, gs := range aliases {
		tn := types.NewTypeName(token.NoPos, c.pkg, gs.name, nil)
		_ = types.NewAlias(tn, c.named[gs.typ])
		c.pkg.Scope().Insert(tn)
	}
	c.pkg.MarkComplete()
	return c.pkg, nil
}

// pkgFor returns the package that declares the names of the package with the
// given import path.
func (c *probeTypes) pkgFor(pkgPath string) *types.Package {
	if pkgPath == "" || c.local[pkgPath] {
		return c.pkg
	}
	if p, ok := c.pkgs[pkgPath]; ok {
		return p
	}
	p := types.NewPackage(pkgPath, path.Base(pkgPath))
	c.pkgs[pkgPath] = p
	return p
}

func (c *probeTypes) typ(rt reflect.Type) (types.Type, error) {
	if n, ok := c.named[rt]; ok {
		return n, nil
	}
	switch {
	case rt == reflect.TypeFor[error]():
		return types.Universe.Lookup("error").Type(), nil
	case rt == reflect.TypeFor[unsafe.Pointer]():
		return types.Typ[types.UnsafePointer], nil
	case rt.Name() != "" && rt.PkgPath() != "":
		tn := types.NewTypeName(token.NoPos, c.pkgFor(rt.PkgPath()), rt.Name(), nil)
		n := types.NewNamed(tn, types.NewStruct(nil, nil), nil)
		c.named[rt] = n
		return n, nil
	}
	return c.underlying(rt)
}

// underlying converts a predeclared or unnamed type, or the fields of a
// guarded struct.
func (c *probeTypes) underlying(rt reflect.Type) (types.Type, error) {
	if kind, ok := basicKinds[rt.Kind()]; ok {
		return types.Typ[kind], nil
	}
	switch rt.Kind() {
	case reflect.Pointer:
		elem, err := c.typ(rt.Elem())
		if err != nil {
			return nil, err
		}
		return types.NewPointer(elem), nil
	case reflect.Slice:
		elem, err := c.typ(rt.Elem())
		if err != nil {
			return nil, err
		}
		return types.NewSlice(elem), nil
	case reflect.Array:
		elem, err := c.typ(rt.Elem())
		if err != nil {
			return nil, err
		}
		return types.NewArray(elem, int64(rt.Len())), nil
	case reflect.Chan:
		elem, err := c.typ(rt.Elem())
		if err != nil {
			return nil, err
		}
		dir := types.SendRecv
		switch rt.ChanDir() {
		case reflect.SendDir:
			dir = types.SendOnly
		case reflect.RecvDir:
			dir = types.RecvOnly
		}
		return types.NewChan(dir, elem), nil
	case reflect.Map:
		key, err := c.typ(rt.Key())
		if err != nil {
			return nil, err
		}
		elem, err := c.typ(rt.Elem())
		if err != nil {
			return nil, err
		}
		return types.NewMap(key, elem), nil
	case reflect.Func:
		return c.signature(rt)
	case reflect.Interface:
		var methods []*types.Func
		for m := range rt.Methods() {
			sig, err := c.signature(m.Type)
			if err != nil {
				return nil, err
			}
			methods = append(methods, types.NewFunc(token.NoPos, c.pkgFor(m.PkgPath), m.Name, sig))
		}
		return types.NewInterfaceType(methods, nil).Complete(), nil
	case reflect.Struct:
		fields := make([]*types.Var, 0, rt.NumField())
		for sf := range rt.Fields() {
			ft, err := c.typ(sf.Type)
			if err != nil {
				return nil, fmt.Errorf("field %s: %w", sf.Name, err)
			}
			fields = append(fields, types.NewField(token.NoPos, c.pkgFor(sf.PkgPath), sf.Name, ft, sf.Anonymous))
		}
		return types.NewStruct(fields, nil), nil
	}
	return nil, fmt.Errorf("unsupported kind %v of %v", rt.Kind(), rt)
}

func (c *probeTypes) signature(rt reflect.Type) (*types.Signature, error) {
	params, err := c.tuple(rt.Ins())
	if err != nil {
		return nil, err
	}
	results, err := c.tuple(rt.Outs())
	if err != nil {
		return nil, err
	}
	return types.NewSignatureType(nil, nil, nil, params, results, rt.IsVariadic()), nil
}

func (c *probeTypes) tuple(rts iter.Seq[reflect.Type]) (*types.Tuple, error) {
	var vars []*types.Var
	for rt := range rts {
		t, err := c.typ(rt)
		if err != nil {
			return nil, err
		}
		vars = append(vars, types.NewParam(token.NoPos, c.pkg, "", t))
	}
	return types.NewTuple(vars...), nil
}

// checkExternalPositional type-checks literals of gs written in another
// package against pkg, and returns an error for each that does not come out
// the way the guard intends:
//   - a keyed literal of all the exported fields compiles with no type errors;
//   - a positional literal of the exported fields fails type-checking;
//   - the same positional literal with struct{}{} in the guard's place also
//     fails type-checking.
//
// Any go/types error on the positional literals counts as a rejection so the
// check does not depend on toolchain-specific diagnostic wording. The values
// are selectors on a zero value of gs, so each has the exact type of its
// field, whatever that type is.
func checkExternalPositional(pkg *types.Package, gs guardedStruct) []error {
	var keyed, positional []string
	for sf := range gs.typ.Fields() {
		if sf.IsExported() {
			keyed = append(keyed, sf.Name+": z."+sf.Name)
			positional = append(positional, "z."+sf.Name)
		}
	}
	var problems []error
	if errs := typecheckLiteral(pkg, gs.name, keyed); len(errs) != 0 {
		problems = append(problems, fmt.Errorf("keyed literal of %s: got errors %v, want none", gs.name, errs))
	}
	if errs := typecheckLiteral(pkg, gs.name, positional); len(errs) == 0 {
		problems = append(problems, fmt.Errorf("positional literal of %s compiled without error, want rejection", gs.name))
	}
	padded := append([]string{"struct{}{}"}, positional...)
	if errs := typecheckLiteral(pkg, gs.name, padded); len(errs) == 0 {
		problems = append(problems, fmt.Errorf("positional literal of %s with struct{}{} for the guard compiled without error, want rejection", gs.name))
	}
	return problems
}

// typecheckLiteral type-checks a file of another package that declares z, a
// zero value of the struct called name in pkg, and a literal of that struct
// with the given elements, and returns the errors.
func typecheckLiteral(pkg *types.Package, name string, elems []string) []error {
	src := fmt.Sprintf(`package external

import %q

var z agentanalytics.%s

var _ = agentanalytics.%s{%s}
`,
		pkg.Path(), name, name, strings.Join(elems, ", "))
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "external.go", src, 0)
	if err != nil {
		return []error{fmt.Errorf("parsing %q: %w", src, err)}
	}
	var errs []error
	conf := types.Config{
		Importer: probeImporter{pkg},
		Error:    func(err error) { errs = append(errs, err) },
	}
	_, _ = conf.Check("external", fset, []*ast.File{file}, nil)
	return errs
}

// probeImporter resolves the import of agentanalytics to the probe package.
type probeImporter struct{ pkg *types.Package }

func (i probeImporter) Import(importPath string) (*types.Package, error) {
	if importPath != i.pkg.Path() {
		return nil, fmt.Errorf("unexpected import %q", importPath)
	}
	return i.pkg, nil
}

// unguardedFields returns a struct type with the exported fields of rt, in
// order, and no other field. None of them is embedded: reflect.StructOf cannot
// build every embedded field, and embedding does not change the layout.
func unguardedFields(rt reflect.Type) reflect.Type {
	var fields []reflect.StructField
	for sf := range rt.Fields() {
		if sf.IsExported() {
			sf.Anonymous = false
			fields = append(fields, sf)
		}
	}
	return reflect.StructOf(fields)
}

// syntheticGuardedStruct has the guard and fields of kinds that none of the
// guarded structs has yet. It goes through the same layout check and literal
// probes as they do, which shows that adding fields like these to one of them
// leaves those checks working.
type syntheticGuardedStruct struct {
	_ struct{} `json:"-"`
	*bytes.Buffer
	Client   *http.Client
	Done     chan struct{}
	Ready    <-chan struct{}
	Errs     chan<- error
	Since    time.Time
	Backoffs [3]time.Duration
	Dims     [2]int
	OnEvent  func(...string)
	Closer   interface{ Close() error }
	Ptr      unsafe.Pointer
}

// syntheticGuardedWithPrivateCache verifies that adding unexported fields
// after the field-0 `_ struct{}` guard on a Config-like struct keeps keyed
// construction working and positional literals rejected (note that named
// unexported fields would make cmp.Equal panic on plain value structs).
type syntheticGuardedWithPrivateCache struct {
	_     struct{} `json:"-"`
	Name  string
	cache map[string]int
	Count int
	note  *http.Client
}

type syntheticUnexportedGuarded struct {
	_     struct{} `json:"-"`
	Value string
}

// SyntheticGuardedAlias exports the exact identifier imported by the external
// literal probe over unexported syntheticUnexportedGuarded.
type SyntheticGuardedAlias = syntheticUnexportedGuarded

type syntheticGenericStats[T any] struct {
	_     struct{} `json:"-"`
	Total T
}

type syntheticExportedGeneric[T any] struct {
	_ struct{} `json:"-"`
	V T
}

type syntheticPairStats[A, B any] struct {
	_     struct{} `json:"-"`
	First A
	Other B
}

type (
	syntheticDeliveryStatsAlias = syntheticGenericStats[int64]
	syntheticStringStatsAlias   = syntheticGenericStats[string]
	syntheticLocalArgStatsAlias = syntheticGenericStats[syntheticUnexportedGuarded]
	syntheticPairStatsAlias     = syntheticPairStats[int64, string]
)

type syntheticNamedPrivateFirst struct {
	cache int
	Name  string
}

type syntheticMissingJSONTag struct {
	_    struct{}
	Name string
}

func TestStructLiterals_SyntheticGuardedStruct(t *testing.T) {
	var zeroPrivate syntheticGuardedWithPrivateCache
	var zeroNamedFirst syntheticNamedPrivateFirst
	if zeroPrivate.cache != nil || zeroPrivate.note != nil || zeroNamedFirst.cache != 0 {
		t.Fatalf("unexpected non-zero synthetic private fields: %#v / %#v", zeroPrivate, zeroNamedFirst)
	}

	gs := guardedStruct{name: "SyntheticGuarded", typ: reflect.TypeFor[syntheticGuardedStruct]()}
	if err := checkGuardLayout(gs); err != nil {
		t.Error(err)
	}
	pkg, err := probePackage([]guardedStruct{gs})
	if err != nil {
		t.Fatalf("probePackage(%s) failed: %v", gs.name, err)
	}
	for _, problem := range checkExternalPositional(pkg, gs) {
		t.Error(problem)
	}

	// Verify structurally (without depending on types.TypeString formatting)
	// that the conversion keeps the name, embedding, and type of each field,
	// including array lengths, channel directions, and variadic parameters.
	converted := pkg.Scope().Lookup(gs.name).Type()
	st, ok := converted.Underlying().(*types.Struct)
	if !ok {
		t.Fatalf("%s converted to %v, want a struct", gs.name, converted)
	}
	if st.NumFields() != gs.typ.NumField() {
		t.Fatalf("converted struct has %d fields, want %d", st.NumFields(), gs.typ.NumField())
	}
	for i := range st.NumFields() {
		f, sf := st.Field(i), gs.typ.Field(i)
		if f.Name() != sf.Name || f.Embedded() != sf.Anonymous {
			t.Errorf("field %d = {Name:%q Embedded:%v}, want {Name:%q Embedded:%v}", i, f.Name(), f.Embedded(), sf.Name, sf.Anonymous)
		}
	}
	isNamed := func(t types.Type, pkgPath, name string) bool {
		n, ok := t.(*types.Named)
		return ok && n.Obj().Pkg() != nil && n.Obj().Pkg().Path() == pkgPath && n.Obj().Name() == name
	}
	isEmptyStruct := func(t types.Type) bool {
		s, ok := t.(*types.Struct)
		return ok && s.NumFields() == 0
	}
	errorType := types.Universe.Lookup("error").Type()
	fieldChecks := []struct {
		name string
		ok   func(types.Type) bool
	}{
		{"_", isEmptyStruct},
		{"Buffer", func(t types.Type) bool {
			p, ok := t.(*types.Pointer)
			return ok && isNamed(p.Elem(), "bytes", "Buffer")
		}},
		{"Client", func(t types.Type) bool {
			p, ok := t.(*types.Pointer)
			return ok && isNamed(p.Elem(), "net/http", "Client")
		}},
		{"Done", func(t types.Type) bool {
			ch, ok := t.(*types.Chan)
			return ok && ch.Dir() == types.SendRecv && isEmptyStruct(ch.Elem())
		}},
		{"Ready", func(t types.Type) bool {
			ch, ok := t.(*types.Chan)
			return ok && ch.Dir() == types.RecvOnly && isEmptyStruct(ch.Elem())
		}},
		{"Errs", func(t types.Type) bool {
			ch, ok := t.(*types.Chan)
			return ok && ch.Dir() == types.SendOnly && ch.Elem() == errorType
		}},
		{"Since", func(t types.Type) bool { return isNamed(t, "time", "Time") }},
		{"Backoffs", func(t types.Type) bool {
			a, ok := t.(*types.Array)
			return ok && a.Len() == 3 && isNamed(a.Elem(), "time", "Duration")
		}},
		{"Dims", func(t types.Type) bool {
			a, ok := t.(*types.Array)
			return ok && a.Len() == 2 && a.Elem() == types.Typ[types.Int]
		}},
		{"OnEvent", func(t types.Type) bool {
			sig, ok := t.(*types.Signature)
			if !ok || !sig.Variadic() || sig.Params().Len() != 1 || sig.Results().Len() != 0 {
				return false
			}
			sl, ok := sig.Params().At(0).Type().(*types.Slice)
			return ok && sl.Elem() == types.Typ[types.String]
		}},
		{"Closer", func(t types.Type) bool {
			iface, ok := t.(*types.Interface)
			if !ok || iface.NumMethods() != 1 || iface.Method(0).Name() != "Close" {
				return false
			}
			sig, ok := iface.Method(0).Type().(*types.Signature)
			return ok && sig.Params().Len() == 0 && sig.Results().Len() == 1 && sig.Results().At(0).Type() == errorType
		}},
		{"Ptr", func(t types.Type) bool { return t == types.Typ[types.UnsafePointer] }},
	}
	if len(fieldChecks) != st.NumFields() {
		t.Fatalf("fieldChecks has %d entries, want %d", len(fieldChecks), st.NumFields())
	}
	for i, want := range fieldChecks {
		f := st.Field(i)
		if f.Name() != want.name || !want.ok(f.Type()) {
			t.Errorf("field %d (%s) converted to %T (%v), did not match structural check for %s", i, f.Name(), f.Type(), f.Type(), want.name)
		}
	}

	// An exported alias over an unexported struct type works both when
	// guardedStruct records the explicit exported identifier rather than
	// rt.Name() and when go/types imports a real source-checked type alias.
	aliasGS := guardedStruct{name: "SyntheticGuardedAlias", typ: reflect.TypeFor[SyntheticGuardedAlias]()}
	testPkgPath := reflect.TypeFor[syntheticGuardedStruct]().PkgPath()
	if aliasGS.typ.PkgPath() != testPkgPath || aliasGS.typ.Name() != "syntheticUnexportedGuarded" {
		t.Errorf("reflect.TypeFor[SyntheticGuardedAlias] = %q.%q, want %q.%q",
			aliasGS.typ.PkgPath(), aliasGS.typ.Name(), testPkgPath, "syntheticUnexportedGuarded")
	}
	if err := checkGuardStructName(aliasGS); err == nil {
		t.Errorf("checkGuardStructName(%s) = nil, want mismatch error for alias over unexported target", aliasGS.name)
	}
	if err := checkGuardLayout(aliasGS); err != nil {
		t.Errorf("checkGuardLayout(%s) = %v, want nil", aliasGS.name, err)
	}
	aliasPkg, err := probePackage([]guardedStruct{aliasGS})
	if err != nil {
		t.Fatalf("probePackage(%s) failed: %v", aliasGS.name, err)
	}
	if problems := checkExternalPositional(aliasPkg, aliasGS); len(problems) != 0 {
		t.Errorf("checkExternalPositional(%s) reported problems: %v", aliasGS.name, problems)
	}
	aliasFset := token.NewFileSet()
	aliasFile, err := parser.ParseFile(aliasFset, "alias_fixture.go", `package agentanalytics

type syntheticUnexportedGuarded struct {
	_     struct{} `+"`json:\"-\"`"+`
	Value string
}

type SyntheticGuardedAlias = syntheticUnexportedGuarded
`, 0)
	if err != nil {
		t.Fatalf("parsing alias_fixture.go: %v", err)
	}
	realAliasPkg, err := (&types.Config{}).Check(agentAnalyticsPkgPath, aliasFset, []*ast.File{aliasFile}, nil)
	if err != nil {
		t.Fatalf("type-checking alias_fixture.go: %v", err)
	}
	if problems := checkExternalPositional(realAliasPkg, aliasGS); len(problems) != 0 {
		t.Errorf("checkExternalPositional(%s against source-checked alias package) reported problems: %v", aliasGS.name, problems)
	}

	// On a Config-like struct that is not compared with plain cmp.Equal,
	// unexported fields after field 0 remain compatible with both the layout
	// check and the external literal probes.
	withPrivate := guardedStruct{name: "SyntheticGuardedWithPrivateCache", typ: reflect.TypeFor[syntheticGuardedWithPrivateCache]()}
	if err := checkGuardLayout(withPrivate); err != nil {
		t.Errorf("checkGuardLayout(%s) = %v, want nil", withPrivate.name, err)
	}
	withPrivatePkg, err := probePackage([]guardedStruct{withPrivate})
	if err != nil {
		t.Fatalf("probePackage(%s) failed: %v", withPrivate.name, err)
	}
	if problems := checkExternalPositional(withPrivatePkg, withPrivate); len(problems) != 0 {
		t.Errorf("checkExternalPositional(%s) reported problems: %v", withPrivate.name, problems)
	}

	// An unguarded struct fails both checkGuardLayout and checkExternalPositional
	// (its unpadded positional literal compiles without error).
	unguarded := guardedStruct{name: "SyntheticUnguarded", typ: unguardedFields(gs.typ)}
	if err := checkGuardLayout(unguarded); err == nil {
		t.Errorf("checkGuardLayout(%s) = nil, want an error", unguarded.name)
	}
	unguardedPkg, err := probePackage([]guardedStruct{unguarded})
	if err != nil {
		t.Fatalf("probePackage(%s) failed: %v", unguarded.name, err)
	}
	if problems := checkExternalPositional(unguardedPkg, unguarded); len(problems) != 1 {
		t.Errorf("checkExternalPositional(%s) reported %d problems, want 1 (unpadded positional literal): %v", unguarded.name, len(problems), problems)
	}

	// A struct whose first field is a named unexported field rather than `_`
	// fails checkGuardLayout.
	namedFirst := guardedStruct{name: "SyntheticNamedPrivateFirst", typ: reflect.TypeFor[syntheticNamedPrivateFirst]()}
	if err := checkGuardLayout(namedFirst); err == nil {
		t.Errorf("checkGuardLayout(%s) = nil, want an error", namedFirst.name)
	}

	// A guard field missing the `json:"-"` tag fails checkGuardLayout.
	missingTag := guardedStruct{name: "SyntheticMissingJSONTag", typ: reflect.TypeFor[syntheticMissingJSONTag]()}
	if err := checkGuardLayout(missingTag); err == nil {
		t.Errorf("checkGuardLayout(%s) = nil, want an error", missingTag.name)
	}
}
