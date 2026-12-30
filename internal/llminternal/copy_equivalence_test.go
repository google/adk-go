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

package llminternal

import (
	"fmt"
	"net/http"
	"reflect"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/model"
)

// timeValueType is time.Time, named here rather than taken from deepCopy's
// timeType, so that the harness does not depend on the code it checks.
var timeValueType = reflect.TypeFor[time.Time]()

// referenceClone and referenceDeepCopy are the allocate-per-value reflective
// copy that deepCopy and copyContent replace, kept as the oracle for the
// equivalence tests below. Like deepCopy, it copies a time.Time by value;
// TestCloneTime checks that rule on its own.
func referenceClone[M any](src M) M {
	val := reflect.ValueOf(src)
	if val.Kind() == reflect.Pointer && val.IsNil() {
		var zero M
		return zero
	}
	srcIsPointer := val.Kind() == reflect.Pointer
	if srcIsPointer {
		val = val.Elem()
	}
	newVal := reflect.New(val.Type()).Elem()
	referenceDeepCopy(val, newVal)
	if srcIsPointer {
		return newVal.Addr().Interface().(M)
	}
	return newVal.Interface().(M)
}

func referenceDeepCopy(src, dst reflect.Value) {
	switch src.Kind() {
	case reflect.Struct:
		t := src.Type()
		if t == timeValueType {
			dst.Set(src)
			return
		}
		for i := range src.NumField() {
			if !t.Field(i).IsExported() {
				panic(fmt.Sprintf("deepCopy: unexported field %q in type %q", t.Field(i).Name, t.Name()))
			}
			fieldCopy := reflect.New(src.Field(i).Type()).Elem()
			referenceDeepCopy(src.Field(i), fieldCopy)
			dst.Field(i).Set(fieldCopy)
		}
	case reflect.Slice:
		if src.IsNil() {
			return
		}
		dst.Set(reflect.MakeSlice(src.Type(), src.Len(), src.Cap()))
		for i := range src.Len() {
			elemCopy := reflect.New(src.Index(i).Type()).Elem()
			referenceDeepCopy(src.Index(i), elemCopy)
			dst.Index(i).Set(elemCopy)
		}
	case reflect.Map:
		if src.IsNil() {
			return
		}
		dst.Set(reflect.MakeMap(src.Type()))
		for _, key := range src.MapKeys() {
			keyCopy := reflect.New(key.Type()).Elem()
			referenceDeepCopy(key, keyCopy)
			valCopy := reflect.New(src.MapIndex(key).Type()).Elem()
			referenceDeepCopy(src.MapIndex(key), valCopy)
			dst.SetMapIndex(keyCopy, valCopy)
		}
	case reflect.Pointer:
		if src.IsNil() {
			return
		}
		newPtr := reflect.New(src.Elem().Type())
		referenceDeepCopy(src.Elem(), newPtr.Elem())
		dst.Set(newPtr)
	default:
		dst.Set(src)
	}
}

// filler sets every field reachable from a value to a non-zero value:
// pointers point to filled values, slices get two filled elements and spare
// capacity, maps get two entries, interfaces hold a map (so sharing is
// observable), funcs are non-nil and a time.Time gets a distinct instant in a
// fixed zone. Each recursive type is entered at most twice on a path. Struct
// fields holding pointers, slices or maps to values the copy panics on are
// left nil and recorded in skipped.
type filler struct {
	n       int
	stack   map[reflect.Type]int
	filled  map[string]bool // "Type.Field" for every struct field set
	skipped map[string]bool // "Type.Field" left nil because the copy rejects it
}

func newFiller() *filler {
	return &filler{stack: map[reflect.Type]int{}, filled: map[string]bool{}, skipped: map[string]bool{}}
}

func (f *filler) next() int { f.n++; return f.n }

// fill sets v, which must be settable and zero. It reports false if v was
// left zero.
func (f *filler) fill(v reflect.Value) bool {
	t := v.Type()
	switch t.Kind() {
	case reflect.Bool:
		v.SetBool(true)
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		v.SetInt(int64(f.next()%100 + 1))
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		v.SetUint(uint64(f.next()%100 + 1))
	case reflect.Float32, reflect.Float64:
		v.SetFloat(float64(f.next()) + 0.5)
	case reflect.String:
		v.SetString(fmt.Sprintf("s%d-żółw-✓", f.next()))
	case reflect.Interface:
		if t.NumMethod() != 0 {
			return false
		}
		v.Set(reflect.ValueOf(map[string]any{"k": []any{fmt.Sprint(f.next()), 1.5}}))
	case reflect.Func:
		v.Set(reflect.MakeFunc(t, func(args []reflect.Value) []reflect.Value {
			out := make([]reflect.Value, t.NumOut())
			for i := range out {
				out[i] = reflect.Zero(t.Out(i))
			}
			return out
		}))
	case reflect.Pointer, reflect.Slice, reflect.Map:
		elem := t.Elem()
		if f.stack[elem] >= 2 || copyPanics(elem) || (t.Kind() == reflect.Map && copyPanics(t.Key())) {
			return false
		}
		f.stack[elem]++
		defer func() { f.stack[elem]-- }()
		switch t.Kind() {
		case reflect.Pointer:
			p := reflect.New(elem)
			f.fill(p.Elem())
			v.Set(p)
		case reflect.Slice:
			s := reflect.MakeSlice(t, 2, 3)
			f.fill(s.Index(0))
			f.fill(s.Index(1))
			v.Set(s)
		case reflect.Map:
			m := reflect.MakeMap(t)
			for range 2 {
				k, e := reflect.New(t.Key()).Elem(), reflect.New(elem).Elem()
				f.fill(k)
				f.fill(e)
				m.SetMapIndex(k, e)
			}
			v.Set(m)
		}
	case reflect.Struct:
		if t == timeValueType {
			zone := time.FixedZone("filler", 3600)
			v.Set(reflect.ValueOf(time.Date(2026, time.November, 1, 0, 0, f.next(), 0, zone)))
			return true
		}
		for i := range t.NumField() {
			name := t.String() + "." + t.Field(i).Name
			ft := t.Field(i).Type
			if k := ft.Kind(); (k == reflect.Pointer || k == reflect.Slice || k == reflect.Map) && copyPanics(ft.Elem()) {
				f.skipped[name] = true
			} else if f.fill(v.Field(i)) {
				f.filled[name] = true
			}
		}
	default:
		return false
	}
	return true
}

// copyPanics reports whether the copy panics on a value of type t: whether t
// holds, itself or in a struct-typed field at any depth, a struct with an
// unexported field other than time.Time.
func copyPanics(t reflect.Type) bool {
	if t.Kind() != reflect.Struct || t == timeValueType {
		return false
	}
	for field := range t.Fields() {
		if !field.IsExported() || copyPanics(field.Type) {
			return true
		}
	}
	return false
}

// structFields lists "Type.Field" for every field of every struct type
// reachable from t through pointers, slices, arrays, maps and struct fields.
// It does not enter time.Time, which the filler sets as a whole.
func structFields(t reflect.Type, seen map[reflect.Type]bool, out map[string]bool) {
	if seen[t] || t == timeValueType {
		return
	}
	seen[t] = true
	switch t.Kind() {
	case reflect.Pointer, reflect.Slice, reflect.Array:
		structFields(t.Elem(), seen, out)
	case reflect.Map:
		structFields(t.Key(), seen, out)
		structFields(t.Elem(), seen, out)
	case reflect.Struct:
		for field := range t.Fields() {
			out[t.String()+"."+field.Name] = true
			structFields(field.Type, seen, out)
		}
	}
}

// fillAll returns a value of type T with every reachable field set, including
// fields a later genai release adds, and fails the test if any field is left
// unset other than those in wantSkipped.
func fillAll[T any](t *testing.T, wantSkipped map[string]bool) *T {
	t.Helper()
	f := newFiller()
	v := new(T)
	f.fill(reflect.ValueOf(v).Elem())
	if !reflect.DeepEqual(f.skipped, wantSkipped) {
		t.Fatalf("fields left nil = %v, want %v", f.skipped, wantSkipped)
	}
	all := map[string]bool{}
	structFields(reflect.TypeFor[T](), map[reflect.Type]bool{}, all)
	for name := range all {
		if !f.filled[name] && !f.skipped[name] {
			t.Errorf("field %s was not set by the filler", name)
		}
	}
	return v
}

// representativeGenerateContentConfigs returns hand-written configs: what
// agents set in practice, plus nil and empty values, nil elements, spare
// capacity and values held in interfaces.
func representativeGenerateContentConfigs() map[string]*genai.GenerateContentConfig {
	stops := make([]string, 2, 8)
	copy(stops, []string{"END", "STOP"})
	return map[string]*genai.GenerateContentConfig{
		"nil":   nil,
		"empty": {},
		"sampling, safety, thinking, labels": {
			Temperature:     genai.Ptr[float32](0.2),
			TopP:            genai.Ptr[float32](0.95),
			MaxOutputTokens: 1024,
			StopSequences:   stops,
			SafetySettings: []*genai.SafetySetting{
				{Category: genai.HarmCategoryHarassment, Threshold: genai.HarmBlockThresholdBlockOnlyHigh},
				nil,
				{Category: genai.HarmCategoryDangerousContent, Method: genai.HarmBlockMethodProbability},
			},
			ThinkingConfig: &genai.ThinkingConfig{IncludeThoughts: true, ThinkingBudget: genai.Ptr[int32](0)},
			Labels:         map[string]string{"team": "adk", "unicode": "żółw ✓"},
		},
		"empty non-nil slices and maps": {
			StopSequences:      []string{},
			SafetySettings:     []*genai.SafetySetting{},
			Tools:              make([]*genai.Tool, 0, 4),
			Labels:             map[string]string{},
			ResponseModalities: []string{},
			SystemInstruction:  &genai.Content{Parts: []*genai.Part{}},
		},
		"response schema and tools": {
			ResponseMIMEType: "application/json",
			ResponseSchema:   benchGenerateContentConfig(1, 0).Tools[0].FunctionDeclarations[0].Parameters,
			Tools: append(benchGenerateContentConfig(3, 0).Tools, &genai.Tool{
				GoogleSearch:  &genai.GoogleSearch{ExcludeDomains: []string{"example.com"}},
				CodeExecution: &genai.ToolCodeExecution{},
				FunctionDeclarations: []*genai.FunctionDeclaration{{
					Name:                 "raw_schema",
					ParametersJsonSchema: map[string]any{"type": "object"},
					Parameters: &genai.Schema{
						Type:       genai.TypeObject,
						Properties: map[string]*genai.Schema{"nil_property": nil},
						AnyOf:      []*genai.Schema{{Type: genai.TypeString}, nil},
						Default:    map[string]any{"q": "x"},
						Example:    []any{"a", 1.0},
						Nullable:   new(true),
					},
				}},
			}),
			ToolConfig: &genai.ToolConfig{FunctionCallingConfig: &genai.FunctionCallingConfig{
				Mode:                 genai.FunctionCallingConfigModeAny,
				AllowedFunctionNames: []string{"lookup_order_0"},
			}},
		},
		"system instruction with inline data": {
			SystemInstruction: &genai.Content{Role: genai.RoleUser, Parts: []*genai.Part{
				{Text: "Odpowiadaj po polsku. 🙂"},
				{InlineData: &genai.Blob{MIMEType: "image/png", Data: make([]byte, 64<<10, 80<<10), DisplayName: "logo"}},
				{FileData: &genai.FileData{FileURI: "gs://bucket/policy.pdf", MIMEType: "application/pdf"}},
				nil,
				{Text: "thought", Thought: true, ThoughtSignature: []byte("sig")},
			}},
		},
		"speech, http options, json schema": {
			SpeechConfig: &genai.SpeechConfig{
				LanguageCode: "pl-PL",
				MultiSpeakerVoiceConfig: &genai.MultiSpeakerVoiceConfig{SpeakerVoiceConfigs: []*genai.SpeakerVoiceConfig{
					{Speaker: "a", VoiceConfig: &genai.VoiceConfig{PrebuiltVoiceConfig: &genai.PrebuiltVoiceConfig{VoiceName: "Kore"}}},
				}},
			},
			HTTPOptions: &genai.HTTPOptions{
				BaseURL:   "https://example.com",
				Headers:   http.Header{"X-Trace": {"1", "2"}, "X-Nil": nil, "X-Empty": {}},
				Timeout:   genai.Ptr(5 * time.Second),
				ExtraBody: map[string]any{"nested": map[string]any{"k": []any{"v"}}},
			},
			ResponseMIMEType:   "application/json",
			ResponseJsonSchema: map[string]any{"type": "object"},
			ResponseModalities: []string{"TEXT", "AUDIO"},
			MediaResolution:    genai.MediaResolutionHigh,
		},
	}
}

// representativeContents returns hand-written history contents: the part
// kinds sessions hold, plus nil and empty parts slices, nil and zero parts,
// spare capacity, and nested values held in interfaces.
func representativeContents() map[string]*genai.Content {
	parts := make([]*genai.Part, 2, 5)
	parts[0] = &genai.Part{Text: "a"}
	parts[1] = &genai.Part{Text: "b"}
	return map[string]*genai.Content{
		"nil":             nil,
		"nil parts":       {Role: genai.RoleUser},
		"empty parts":     {Role: genai.RoleUser, Parts: []*genai.Part{}},
		"spare capacity":  {Role: genai.RoleModel, Parts: parts},
		"nil, zero parts": {Parts: []*genai.Part{nil, {}, {Text: "x"}}},
		"text and thought": {Role: genai.RoleModel, Parts: []*genai.Part{
			{Text: "thinking", Thought: true, ThoughtSignature: make([]byte, 3, 9)},
			{Text: "answer"},
		}},
		"media": {Role: genai.RoleUser, Parts: []*genai.Part{
			{InlineData: &genai.Blob{MIMEType: "image/png", Data: make([]byte, 1<<10), DisplayName: "img"}},
			{InlineData: &genai.Blob{MIMEType: "image/png", Data: []byte{}}},
			{FileData: &genai.FileData{FileURI: "gs://b/f.pdf", DisplayName: "f"}},
			{VideoMetadata: &genai.VideoMetadata{FPS: new(2.0)}, MediaResolution: &genai.PartMediaResolution{NumTokens: genai.Ptr[int32](3)}},
		}},
		"call and response": {Role: genai.RoleModel, Parts: []*genai.Part{
			{FunctionCall: &genai.FunctionCall{
				ID: "adk-1", Name: "f",
				Args:         map[string]any{"a": map[string]any{"b": 1}, "list": []any{"x"}},
				PartialArgs:  []*genai.PartialArg{{JsonPath: "$.a", NumberValue: new(1.5)}, nil},
				WillContinue: new(true),
			}},
			{FunctionResponse: &genai.FunctionResponse{
				ID: "adk-1", Name: "f",
				Response: map[string]any{"result": "ok"},
				Parts: []*genai.FunctionResponsePart{
					{InlineData: &genai.FunctionResponseBlob{Data: []byte("png")}},
					{FileData: &genai.FunctionResponseFileData{FileURI: "gs://b/r"}},
				},
			}},
			{FunctionCall: &genai.FunctionCall{Name: "empty args", Args: map[string]any{}}},
		}},
		"server tools and transcripts": {Role: genai.RoleModel, Parts: []*genai.Part{
			{ExecutableCode: &genai.ExecutableCode{Code: "print(1)"}},
			{CodeExecutionResult: &genai.CodeExecutionResult{Output: "1"}},
			{ToolCall: &genai.ToolCall{Args: map[string]any{"q": "x"}}},
			{ToolResponse: &genai.ToolResponse{Response: map[string]any{"r": "y"}}},
			{AudioTranscription: &genai.Transcription{Text: "hi", Words: []*genai.WordInfo{{Word: "hi"}}}},
			{SpeechMetadata: &genai.SpeechMetadata{Speaker: "a"}, PartMetadata: map[string]any{"k": []any{1}}},
		}},
	}
}

// copyChecker walks a source value and two copies of it in step, ref and got,
// and records every difference between the copies: values, nil-ness, lengths
// and capacities and, unless valuesOnly, which parts share memory with the
// source and whether got's spare slice capacity is zeroed.
type copyChecker struct {
	valuesOnly bool
	diffs      []string
}

func (c *copyChecker) errorf(path, format string, args ...any) {
	c.diffs = append(c.diffs, path+": "+fmt.Sprintf(format, args...))
}

// diffCopies lists the differences between ref and got, two copies of src,
// including differences in what they share with src.
func diffCopies(src, ref, got any) []string {
	c := &copyChecker{}
	c.check("", reflect.ValueOf(src), reflect.ValueOf(ref), reflect.ValueOf(got))
	return c.diffs
}

// diffValues lists the differences in value between want and got.
func diffValues(want, got any) []string {
	c := &copyChecker{valuesOnly: true}
	c.check("", reflect.ValueOf(want), reflect.ValueOf(want), reflect.ValueOf(got))
	return c.diffs
}

// sameRef reports whether a and b, two values of the same type, refer to the
// same memory: the same pointer target, slice backing array or map.
func sameRef(a, b reflect.Value) bool {
	switch a.Kind() {
	case reflect.Pointer:
		return a.Pointer() == b.Pointer() && a.Type().Elem().Size() > 0
	case reflect.Slice:
		return a.Pointer() == b.Pointer() && a.Cap() > 0 && a.Type().Elem().Size() > 0
	case reflect.Map, reflect.Func, reflect.Chan, reflect.UnsafePointer:
		return a.Pointer() == b.Pointer()
	}
	return false
}

func (c *copyChecker) check(path string, src, ref, got reflect.Value) {
	if ref.Type() != got.Type() {
		c.errorf(path, "type %v, want %v", got.Type(), ref.Type())
		return
	}
	shared := func(what string) {
		if !c.valuesOnly && sameRef(src, ref) != sameRef(src, got) {
			c.errorf(path, "shares the %s with the source = %v, want %v", what, sameRef(src, got), sameRef(src, ref))
		}
	}
	switch src.Kind() {
	case reflect.Pointer, reflect.Slice, reflect.Map, reflect.Func, reflect.Chan, reflect.Interface:
		if ref.IsNil() != got.IsNil() {
			c.errorf(path, "nil = %v, want %v", got.IsNil(), ref.IsNil())
			return
		}
		if got.IsNil() {
			return
		}
	}
	switch src.Kind() {
	case reflect.Pointer:
		shared("pointer target")
		c.check(path, src.Elem(), ref.Elem(), got.Elem())
	case reflect.Slice:
		if ref.Len() != got.Len() || ref.Cap() != got.Cap() {
			c.errorf(path, "len, cap = %d, %d, want %d, %d", got.Len(), got.Cap(), ref.Len(), ref.Cap())
			return
		}
		shared("backing array")
		for i := range src.Len() {
			c.check(fmt.Sprintf("%s[%d]", path, i), src.Index(i), ref.Index(i), got.Index(i))
		}
		if c.valuesOnly {
			return
		}
		full := got.Slice3(0, got.Cap(), got.Cap())
		for i := got.Len(); i < got.Cap(); i++ {
			if !full.Index(i).IsZero() {
				c.errorf(path, "element %d beyond len is %v, want zero", i, full.Index(i))
			}
		}
	case reflect.Map:
		if ref.Len() != got.Len() {
			c.errorf(path, "len = %d, want %d", got.Len(), ref.Len())
			return
		}
		shared("map")
		for _, k := range src.MapKeys() {
			rv, gv := ref.MapIndex(k), got.MapIndex(k)
			if !gv.IsValid() {
				c.errorf(path, "key %v missing", k)
				continue
			}
			c.check(fmt.Sprintf("%s[%v]", path, k), src.MapIndex(k), rv, gv)
		}
	case reflect.Interface:
		// The reference assigns interface values, so what they hold is
		// shared with the source.
		s, r, g := src.Elem(), ref.Elem(), got.Elem()
		if r.Type() != g.Type() {
			c.errorf(path, "holds %v, want %v", g.Type(), r.Type())
			return
		}
		if !c.valuesOnly && sameRef(s, r) != sameRef(s, g) {
			c.errorf(path, "shares the held value with the source = %v, want %v", sameRef(s, g), sameRef(s, r))
		}
		if !reflect.DeepEqual(r.Interface(), g.Interface()) {
			c.errorf(path, "holds %#v, want %#v", g.Interface(), r.Interface())
		}
	case reflect.Func:
		if ref.Pointer() != got.Pointer() {
			c.errorf(path, "func differs")
		}
	case reflect.Struct:
		for i := range src.NumField() {
			c.check(path+"."+src.Type().Field(i).Name, src.Field(i), ref.Field(i), got.Field(i))
		}
	case reflect.Array:
		for i := range src.Len() {
			c.check(fmt.Sprintf("%s[%d]", path, i), src.Index(i), ref.Index(i), got.Index(i))
		}
	default:
		if !ref.Equal(got) {
			c.errorf(path, "= %v, want %v", got, ref)
		}
	}
}

// mutate changes every value reachable from v, other than map keys, without
// going through interfaces, which both copies share with the source by design.
func mutate(v reflect.Value) {
	switch v.Kind() {
	case reflect.Bool:
		v.SetBool(!v.Bool())
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		v.SetInt(v.Int() + 1)
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64, reflect.Uintptr:
		v.SetUint(v.Uint() + 1)
	case reflect.Float32, reflect.Float64:
		v.SetFloat(v.Float() + 1)
	case reflect.String:
		v.SetString(v.String() + "!")
	case reflect.Pointer:
		if !v.IsNil() {
			mutate(v.Elem())
		}
	case reflect.Slice, reflect.Array:
		for i := range v.Len() {
			mutate(v.Index(i))
		}
		if v.Kind() == reflect.Slice && !v.IsNil() && v.Len() < v.Cap() {
			// Write into the spare capacity, as append would.
			mutate(v.Slice(0, v.Len()+1).Index(v.Len()))
		}
	case reflect.Map:
		if v.IsNil() {
			return
		}
		for _, k := range v.MapKeys() {
			e := reflect.New(v.Type().Elem()).Elem()
			e.Set(v.MapIndex(k))
			if e.Kind() == reflect.Pointer {
				mutate(e) // the value is the copy's own pointer
			} else if e.Kind() != reflect.Interface {
				mutate(e)
				v.SetMapIndex(k, e)
			}
		}
		k := reflect.New(v.Type().Key()).Elem()
		if k.Kind() == reflect.String {
			k.SetString("added by mutate")
			v.SetMapIndex(k, reflect.Zero(v.Type().Elem()))
		}
	case reflect.Struct:
		// A time.Time's fields are unexported; move the instant instead.
		if v.Type() == timeValueType {
			v.Set(reflect.ValueOf(v.Interface().(time.Time).Add(time.Second)))
			return
		}
		for _, field := range v.Fields() {
			mutate(field)
		}
	}
}

// checkCopy compares copyFn(src) with referenceClone(src), then checks that
// mutating the copy leaves src as it was and the other way round.
func checkCopy[T any](t *testing.T, src *T, copyFn func(*T) *T) {
	t.Helper()
	ref := referenceClone(src)
	got := copyFn(src)
	if (got == nil) != (src == nil) || (got != nil && got == src) {
		t.Fatalf("copy(%p) = %p", src, got)
	}
	for _, d := range diffCopies(src, ref, got) {
		t.Errorf("copy differs from the reference copy at %s", d)
	}
	if src == nil {
		return
	}
	snapshot := referenceClone(src)
	mutate(reflect.ValueOf(got))
	for _, d := range diffValues(snapshot, src) {
		t.Errorf("mutating the copy changed the source at %s", d)
	}
	gotSnapshot := referenceClone(got)
	mutate(reflect.ValueOf(src))
	for _, d := range diffValues(gotSnapshot, got) {
		t.Errorf("mutating the source changed the copy at %s", d)
	}
	if len(diffValues(snapshot, src)) == 0 {
		t.Error("mutate changed nothing, so the checks above are vacuous")
	}
}

func TestCloneGenerateContentConfigMatchesReference(t *testing.T) {
	for name, cfg := range representativeGenerateContentConfigs() {
		t.Run(name, func(t *testing.T) {
			checkCopy(t, cfg, CloneGenerateContentConfig)
		})
	}
	t.Run("every field set", func(t *testing.T) {
		checkCopy(t, fillAll[genai.GenerateContentConfig](t, map[string]bool{}), CloneGenerateContentConfig)
	})
	for _, n := range []int{0, 5, 20} {
		t.Run(fmt.Sprintf("benchmark config fds=%d", n), func(t *testing.T) {
			checkCopy(t, benchGenerateContentConfig(n, 100<<10), CloneGenerateContentConfig)
		})
	}
}

func TestCopyContentMatchesReference(t *testing.T) {
	for name, c := range representativeContents() {
		t.Run(name, func(t *testing.T) {
			checkCopy(t, c, copyContent)
		})
	}
	t.Run("every field set", func(t *testing.T) {
		checkCopy(t, fillAll[genai.Content](t, map[string]bool{}), copyContent)
	})
}

// TestCopyPartCoversEveryField sets each field of genai.Part, and of
// genai.Content, on its own and compares the copy with the reference, so a
// field a later genai release adds is either copied like clone copies it or
// fails here by name.
func TestCopyPartCoversEveryField(t *testing.T) {
	for _, tc := range []struct {
		typ  reflect.Type
		copy func(v reflect.Value) reflect.Value
	}{
		{reflect.TypeFor[genai.Part](), func(v reflect.Value) reflect.Value {
			return reflect.ValueOf(copyPart(v.Interface().(*genai.Part)))
		}},
		{reflect.TypeFor[genai.Content](), func(v reflect.Value) reflect.Value {
			return reflect.ValueOf(copyContent(v.Interface().(*genai.Content)))
		}},
	} {
		for i := range tc.typ.NumField() {
			field := tc.typ.Field(i)
			t.Run(tc.typ.Name()+"."+field.Name, func(t *testing.T) {
				src := reflect.New(tc.typ)
				if !newFiller().fill(src.Elem().Field(i)) {
					t.Fatalf("cannot set field %s", field.Name)
				}
				ref := reflect.ValueOf(referenceClone(src.Interface()))
				got := tc.copy(src)
				for _, d := range diffCopies(src.Interface(), ref.Interface(), got.Interface()) {
					t.Errorf("copy differs from the reference copy at %s", d)
				}
			})
		}
	}
}

func TestCopyPartNil(t *testing.T) {
	if got := copyPart(nil); got != nil {
		t.Errorf("copyPart(nil) = %v, want nil", got)
	}
}

// TestIsZeroPartCoversEveryField sets each field of genai.Part on its own and
// checks isZeroPart agrees with reflect.Value.IsZero, which it replaces.
func TestIsZeroPartCoversEveryField(t *testing.T) {
	if !isZeroPart(&genai.Part{}) {
		t.Fatal("isZeroPart(&genai.Part{}) = false, want true")
	}
	typ := reflect.TypeFor[genai.Part]()
	for i := range typ.NumField() {
		var p genai.Part
		if !newFiller().fill(reflect.ValueOf(&p).Elem().Field(i)) {
			t.Fatalf("cannot set field %s", typ.Field(i).Name)
		}
		if got, want := isZeroPart(&p), reflect.ValueOf(p).IsZero(); got != want {
			t.Errorf("isZeroPart with only %s set = %v, want %v", typ.Field(i).Name, got, want)
		}
	}
	// Empty but non-nil values are not zero to reflect either.
	for _, p := range []genai.Part{{ThoughtSignature: []byte{}}, {PartMetadata: map[string]any{}}} {
		if got, want := isZeroPart(&p), reflect.ValueOf(p).IsZero(); got != want {
			t.Errorf("isZeroPart(%+v) = %v, want %v", p, got, want)
		}
	}
}

// TestBasicRequestProcessorIsolatesConfig checks through the request
// processor that editing req.Config leaves the agent's GenerateContentConfig
// as it was, and the other way round, for a config with every field set,
// GoogleSearch.TimeRangeFilter included.
func TestBasicRequestProcessorIsolatesConfig(t *testing.T) {
	agentCfg := fillAll[genai.GenerateContentConfig](t, map[string]bool{})
	requestConfig := newConfigRequester(t, agentCfg)

	agentSnapshot := referenceClone(agentCfg)
	mutate(reflect.ValueOf(requestConfig()))
	for _, d := range diffValues(agentSnapshot, agentCfg) {
		t.Errorf("editing req.Config changed the agent's config at %s", d)
	}

	reqCfg := requestConfig()
	reqSnapshot := referenceClone(reqCfg)
	mutate(reflect.ValueOf(agentCfg))
	for _, d := range diffValues(reqSnapshot, reqCfg) {
		t.Errorf("editing the agent's config changed req.Config at %s", d)
	}
}

// newConfigRequester returns a function that runs basicRequestProcessor for
// an agent with cfg and returns the request's config.
func newConfigRequester(t *testing.T, cfg *genai.GenerateContentConfig) func() *genai.GenerateContentConfig {
	t.Helper()
	base, err := agent.New(agent.Config{Name: "isolation_agent"})
	if err != nil {
		t.Fatal(err)
	}
	a := &mockLLMAgent{Agent: base, s: &State{Model: &mockLLM{name: "m"}, GenerateContentConfig: cfg}}
	ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{Agent: a})
	return func() *genai.GenerateContentConfig {
		req := &model.LLMRequest{}
		for _, err := range basicRequestProcessor(ctx, req, &Flow{}) {
			if err != nil {
				t.Fatal(err)
			}
		}
		return req.Config
	}
}

// TestClonePanicsLikeReference pins that clone still panics, with the same
// message as the reference, on a struct with unexported fields other than
// time.Time. No genai config holds one, so the struct is made up.
func TestClonePanicsLikeReference(t *testing.T) {
	type withUnexported struct {
		When time.Time
		note string
	}
	src := &struct{ Inner *withUnexported }{Inner: &withUnexported{When: time.Unix(60, 0), note: "x"}}
	recovered := func(f func()) (r any) {
		defer func() { r = recover() }()
		f()
		return nil
	}
	want := recovered(func() { referenceClone(src) })
	got := recovered(func() { clone(src) })
	if want == nil || got != want {
		t.Errorf("clone panicked with %v, want %v", got, want)
	}
}

// TestCloneMatchesReferenceOnOtherKinds covers kinds no genai type uses
// today, so a later genai release that adds one is already covered: slices
// whose elements are structs, slices or maps, and maps with pointer keys,
// including a nil key, which map iteration may visit after a non-nil one.
func TestCloneMatchesReferenceOnOtherKinds(t *testing.T) {
	type inner struct {
		P *int
		B []byte
	}
	type kinds struct {
		Structs []inner
		Slices  [][]byte
		Maps    []map[string]*int
		Keys    map[*int]string
		Array   [2]*int
	}
	src := &kinds{
		Structs: []inner{{P: new(1), B: []byte("a")}, {}},
		Slices:  [][]byte{[]byte("b"), nil},
		Maps:    []map[string]*int{{"k": new(2)}, nil},
		Keys:    map[*int]string{nil: "nil"},
		Array:   [2]*int{new(3), nil},
	}
	for i := range 10 {
		src.Keys[new(i)] = fmt.Sprint(i)
	}
	// Both copies give pointer keys fresh targets, so diffCopies cannot look
	// them up by the source key; keyed compares them by what they point to.
	keyed := func(m map[*int]string) map[string]string {
		out := map[string]string{}
		for k, v := range m {
			if _, ok := src.Keys[k]; ok && k != nil {
				t.Errorf("copy shares key %p with the source", k)
			}
			name := "nil"
			if k != nil {
				name = fmt.Sprint(*k)
			}
			out[name] = v
		}
		return out
	}
	for range 20 {
		ref, got := referenceClone(src), clone(src)
		if diff := cmp.Diff(keyed(ref.Keys), keyed(got.Keys)); diff != "" {
			t.Fatalf("copy of Keys differs from the reference copy (-want +got):\n%s", diff)
		}
		srcKeys := src.Keys
		src.Keys, ref.Keys, got.Keys = nil, nil, nil
		for _, d := range diffCopies(src, ref, got) {
			t.Fatalf("copy differs from the reference copy at %s", d)
		}
		src.Keys = srcKeys
	}
}

// Prompt assembly copies every call and response of the history on each model
// call, so the usual one, without partial arguments or response parts, must
// allocate only the Part and the struct it holds.
func TestCopyPartAllocations(t *testing.T) {
	for name, part := range map[string]*genai.Part{
		"function call":     {FunctionCall: &genai.FunctionCall{ID: "id", Name: "f"}},
		"function response": {FunctionResponse: &genai.FunctionResponse{ID: "id", Name: "f"}},
	} {
		if got := testing.AllocsPerRun(100, func() { copyPart(part) }); got != 2 {
			t.Errorf("copyPart(%s) allocated %v times, want 2", name, got)
		}
	}
}
