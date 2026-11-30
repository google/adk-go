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
	"bufio"
	"errors"
	"fmt"
	"io"
	"reflect"
	"strings"
	"sync"
	"testing"
	"testing/fstest"
	"testing/iotest"
	"time"

	"github.com/google/go-cmp/cmp"
)

func TestValidate(t *testing.T) {
	tests := []struct {
		name        string
		frontmatter *Frontmatter
		wantErr     bool
	}{
		{
			name:        "valid frontmatter",
			frontmatter: &Frontmatter{Name: "valid-name", Description: "A valid description."},
		},
		{
			name:        "nil frontmatter",
			frontmatter: nil,
			wantErr:     true,
		},
		{
			name:        "name too short",
			frontmatter: &Frontmatter{Name: "", Description: "Valid description."},
			wantErr:     true,
		},
		{
			name:        "name too long",
			frontmatter: &Frontmatter{Name: strings.Repeat("a", 65), Description: "Valid description."},
			wantErr:     true,
		},
		{
			name:        "name starts with hyphen",
			frontmatter: &Frontmatter{Name: "-name", Description: "Valid description."},
			wantErr:     true,
		},
		{
			name:        "name ends with hyphen",
			frontmatter: &Frontmatter{Name: "name-", Description: "Valid description."},
			wantErr:     true,
		},
		{
			name:        "name has consecutive hyphens",
			frontmatter: &Frontmatter{Name: "na--me", Description: "Valid description."},
			wantErr:     true,
		},
		{
			name:        "name contains uppercase letters",
			frontmatter: &Frontmatter{Name: "Invalid-Name", Description: "Valid description."},
			wantErr:     true,
		},
		{
			name:        "description too short",
			frontmatter: &Frontmatter{Name: "valid-name", Description: ""},
			wantErr:     true,
		},
		{
			name:        "description too long",
			frontmatter: &Frontmatter{Name: "valid-name", Description: strings.Repeat("a", 1025)},
			wantErr:     true,
		},
		{
			name:        "description at unicode character limit",
			frontmatter: &Frontmatter{Name: "valid-name", Description: strings.Repeat("技", 1024)},
		},
		{
			name:        "description exceeds unicode character limit",
			frontmatter: &Frontmatter{Name: "valid-name", Description: strings.Repeat("技", 1025)},
			wantErr:     true,
		},
		{
			name:        "compatibility too long",
			frontmatter: &Frontmatter{Name: "valid-name", Description: "Valid.", Compatibility: strings.Repeat("a", 501)},
			wantErr:     true,
		},
		{
			name:        "compatibility at unicode character limit",
			frontmatter: &Frontmatter{Name: "valid-name", Description: "Valid.", Compatibility: strings.Repeat("é", 500)},
		},
		{
			name:        "compatibility exceeds unicode character limit",
			frontmatter: &Frontmatter{Name: "valid-name", Description: "Valid.", Compatibility: strings.Repeat("é", 501)},
			wantErr:     true,
		},
	}

	for _, testcase := range tests {
		t.Run(testcase.name, func(t *testing.T) {
			err := Validate(testcase.frontmatter)
			if got, want := (err != nil), testcase.wantErr; got != want {
				t.Fatalf("expected error %v, got %v", want, got)
			}
		})
	}
}

func TestParse_Valid(t *testing.T) {
	tests := []struct {
		name            string
		input           string
		want            *Frontmatter
		wantInstruction string
	}{
		{
			name:  "valid minimal frontmatter",
			input: "---\nname: skill\ndescription: skill\n---\nMarkdown Body",
			want: &Frontmatter{
				Name:        "skill",
				Description: "skill",
			},
			wantInstruction: "Markdown Body",
		},
		{
			name:  "valid minimal frontmatter with windows line endings",
			input: "---\r\nname: skill\r\ndescription: skill\r\n---\r\nMarkdown Body",
			want: &Frontmatter{
				Name:        "skill",
				Description: "skill",
			},
			wantInstruction: "Markdown Body",
		},
		{
			name:  "closing separator ends the file",
			input: "---\nname: skill\ndescription: skill\n---",
			want: &Frontmatter{
				Name:        "skill",
				Description: "skill",
			},
		},
		{
			name:  "closing separator ends a file with windows line endings",
			input: "---\r\nname: skill\r\ndescription: skill\r\n---",
			want: &Frontmatter{
				Name:        "skill",
				Description: "skill",
			},
		},
		{
			name:  "allowed tools as specification scalar",
			input: "---\nname: skill\ndescription: skill\nallowed-tools: Bash(git:*) Bash(jq:*) Read\n---\nMarkdown Body",
			want: &Frontmatter{
				Name:         "skill",
				Description:  "skill",
				AllowedTools: []string{"Bash(git:*)", "Bash(jq:*)", "Read"},
			},
			wantInstruction: "Markdown Body",
		},
		{
			name:  "allowed tools comma-separated with spaces inside parentheses",
			input: "---\nname: skill\ndescription: skill\nallowed-tools: Read, Bash(kubectl get:*)\n---\nMarkdown Body",
			want: &Frontmatter{
				Name:         "skill",
				Description:  "skill",
				AllowedTools: []string{"Read", "Bash(kubectl get:*)"},
			},
			wantInstruction: "Markdown Body",
		},
		{
			name: "valid full frontmatter",
			input: `---
name: my-cool-skill
description: A cool skill.
metadata:
  author: "Cool Author"
  version: "1.0.0"
allowed-tools:
  - tool1
  - tool2
compatibility: "compatible indeed"
license: "yes"
---

# Long

Multi-line
Markdown
Body

`,
			want: &Frontmatter{
				Name:        "my-cool-skill",
				Description: "A cool skill.",
				Metadata: map[string]string{
					"author":  "Cool Author",
					"version": "1.0.0",
				},
				AllowedTools:  []string{"tool1", "tool2"},
				Compatibility: "compatible indeed",
				License:       "yes",
			},
			wantInstruction: "\n# Long\n\nMulti-line\nMarkdown\nBody\n\n",
		},
	}

	for _, testcase := range tests {
		t.Run(testcase.name, func(t *testing.T) {
			t.Parallel()
			reader := bufio.NewReader(strings.NewReader(testcase.input))
			got, err := Parse(reader)
			if err != nil {
				t.Fatalf("Parse: expected no error, got: %v", err)
			}

			if !reflect.DeepEqual(got, testcase.want) {
				t.Errorf("Parse: got %v, want %v", got, testcase.want)
			}
			bytes, err := io.ReadAll(reader)
			if err != nil {
				t.Fatalf("io.ReadAll: expected no error, got: %v", err)
			}
			if string(bytes) != testcase.wantInstruction {
				t.Errorf("expected unread instruction %q, got %q", testcase.wantInstruction, string(bytes))
			}
		})
	}
}

func TestParse_InvalidFormat(t *testing.T) {
	tests := []struct {
		name    string
		input   string
		wantErr string
	}{
		{
			name:  "missing opening separator",
			input: "name: skill\ndescription: skill\n---\n# Markdown\nBody",
		},
		{
			name:  "missing newline after opening separator",
			input: "---name: skill\ndescription: skill\n---\n# Markdown\nBody",
		},
		{
			name:  "whitespace after opening separator",
			input: "--- \nname: skill\ndescription: skill\n---\n# Markdown\nBody",
		},
		{
			name:  "missing closing separator",
			input: "---\nname: skill\ndescription: skill\n",
		},
		{
			name:  "missing newline after closing separator",
			input: "---\nname: skill\ndescription: skill\n---# Markdown\nBody",
		},
		{
			name:  "whitespace after closing separator",
			input: "---\nname: skill\ndescription: skill\n--- \n# Markdown\nBody",
		},
		{
			name:  "missing closing separator in a file without a final newline",
			input: "---\nname: skill\ndescription: skill",
		},
		{
			name:  "whitespace after closing separator at end of file",
			input: "---\nname: skill\ndescription: skill\n--- ",
		},
		{
			name:  "text after closing separator at end of file",
			input: "---\nname: skill\ndescription: skill\n---# Markdown",
		},
		{
			name:  "invalid yaml",
			input: "---\n_ : invalid : _\n---\n# Markdown\nBody",
		},
		{
			name:  "fails frontmatter validation",
			input: "---\nname: INVALID_NAME\ndescription: test\n---\n# Markdown\nBody",
		},
		{
			name:  "unknown fields",
			input: "---\nname: skill\ndescription: skill\nunknown-field: field\n---\n# Markdown\nBody",
		},
		{
			name:    "allowed tools with unexpected closing parenthesis",
			input:   "---\nname: skill\ndescription: skill\nallowed-tools: Read) Bash\n---\n# Markdown\nBody",
			wantErr: "allowed-tools must be a whitespace- or comma-separated list of Tool or Tool(well-balanced expression): unexpected ')'",
		},
		{
			name:    "allowed tools with unclosed opening parenthesis",
			input:   "---\nname: skill\ndescription: skill\nallowed-tools: Bash(git:* Read\n---\n# Markdown\nBody",
			wantErr: "allowed-tools must be a whitespace- or comma-separated list of Tool or Tool(well-balanced expression): unclosed '('",
		},
		{
			name:    "allowed tools with closing parenthesis before opening parenthesis",
			input:   "---\nname: skill\ndescription: skill\nallowed-tools: Bash)(git:*)\n---\n# Markdown\nBody",
			wantErr: "allowed-tools must be a whitespace- or comma-separated list of Tool or Tool(well-balanced expression): unexpected ')'",
		},
	}
	for _, testcase := range tests {
		t.Run(testcase.name, func(t *testing.T) {
			t.Parallel()
			reader := bufio.NewReader(strings.NewReader(testcase.input))

			_, err := Parse(reader)

			if err == nil {
				t.Fatal("expected error, got nil")
			}
			if testcase.wantErr != "" && !strings.Contains(err.Error(), testcase.wantErr) {
				t.Errorf("error %q does not contain %q", err, testcase.wantErr)
			}
		})
	}
}

func TestParse_FailingReader(t *testing.T) {
	errImmediate := fmt.Errorf("immediate error")
	tests := []struct {
		name    string
		reader  io.Reader
		wantErr error
	}{
		{
			name:    "immediate error",
			reader:  iotest.ErrReader(errImmediate),
			wantErr: errImmediate,
		},
		{
			name:    "timeout error",
			reader:  iotest.TimeoutReader(strings.NewReader("---")),
			wantErr: iotest.ErrTimeout,
		},
		{
			name:    "timeout error in frontmatter",
			reader:  iotest.TimeoutReader(strings.NewReader("---\nname: skill\n")),
			wantErr: iotest.ErrTimeout,
		},
	}
	for _, testcase := range tests {
		t.Run(testcase.name, func(t *testing.T) {
			t.Parallel()
			_, err := Parse(bufio.NewReader(testcase.reader))
			if !errors.Is(err, testcase.wantErr) {
				t.Errorf("Parse: expected error %v, got %v", testcase.wantErr, err)
			}
		})
	}
}

func TestParseBytes(t *testing.T) {
	input := []byte("---\nname: my-skill\ndescription: A cool skill\n---\n# Markdown Content\nHere.")
	wantFrontmatter := &Frontmatter{
		Name:        "my-skill",
		Description: "A cool skill",
	}
	wantInstruction := "# Markdown Content\nHere."

	gotFrontmatter, gotInstruction, err := ParseBytes(input)
	if err != nil {
		t.Fatalf("ParseBytes failed: %v", err)
	}

	if !reflect.DeepEqual(gotFrontmatter, wantFrontmatter) {
		t.Errorf("ParseBytes: got frontmatter %v, want %v", gotFrontmatter, wantFrontmatter)
	}
	if gotInstruction != wantInstruction {
		t.Errorf("ParseBytes: got instruction %q, want %q", gotInstruction, wantInstruction)
	}
}

func TestParseBytes_Error(t *testing.T) {
	input := []byte("---\ninvalid-frontmatter without closing")
	_, _, err := ParseBytes(input)

	if err == nil {
		t.Fatalf("ParseBytes: expected error for invalid frontmatter bytes, got nil")
	}
}

func TestBuild(t *testing.T) {
	frontmatter := &Frontmatter{
		Name:        "my-skill",
		Description: "A test skill.",
		Metadata: map[string]string{
			"author": "Cool Author",
		},
		AllowedTools: []string{"tool1", "tool2"},
	}
	instruction := "# Instruction\nDo something cool."

	outBytes, err := Build(frontmatter, instruction)
	if err != nil {
		t.Fatalf("Build failed: %v", err)
	}

	outStr := string(outBytes)
	// We don't rely on strict exact string matching for the entire block.
	if !strings.HasPrefix(outStr, "---\n") {
		t.Errorf("Build: output must start with frontmatter separator")
	}
	if !strings.Contains(outStr, "\n---\n") {
		t.Errorf("Build: output missing proper closing separator")
	}
	for _, field := range []string{"name", "description", "metadata", "allowed-tools"} {
		if !strings.Contains(outStr, field) {
			t.Errorf("Build: output missing %s field", field)
		}
	}
	for _, field := range []string{"compatibility", "license"} {
		if strings.Contains(outStr, field) {
			t.Errorf("Build: output should not contain %s field", field)
		}
	}
	// Parse the output to verify it's correct.
	parsedFrontmatter, parsedInstruction, err := ParseBytes([]byte(outStr))
	if err != nil {
		t.Fatalf("ParseBytes: failed to parse frontmatter after Build: %v", err)
	}
	if !reflect.DeepEqual(parsedFrontmatter, frontmatter) {
		t.Errorf("ParseBytes: parsed frontmatter after Build: %v, want %v", parsedFrontmatter, frontmatter)
	}
	if parsedInstruction != instruction {
		t.Errorf("ParseBytes: parsed instruction after Build: %q, want %q", parsedInstruction, instruction)
	}
}

func TestBuild_ValidationError(t *testing.T) {
	fm := &Frontmatter{
		Name:        "INVALID_NAME!!!",
		Description: "A test skill.",
	}

	_, err := Build(fm, "Some markdown")

	if err == nil {
		t.Fatalf("Build: expected validation error, got nil")
	}
}

// kebabMessage is the Validate error for a malformed skill name.
const kebabMessage = "name must be lowercase kebab-case (a-z, 0-9, hyphens), with no leading, trailing, or consecutive delimiters"

func TestValidate_NameFormatMessage(t *testing.T) {
	for _, name := range []string{"", "My-Skill", "my_skill", "my-skill_1", "my--skill", "-skill", "skill-", "skill&name", "skill\n"} {
		t.Run(fmt.Sprintf("%q", name), func(t *testing.T) {
			err := Validate(&Frontmatter{Name: name, Description: "d"})
			if err == nil || err.Error() != kebabMessage {
				t.Errorf("Validate(name %q) error = %v, want %q", name, err, kebabMessage)
			}
		})
	}
}

func TestValidate_NameAccepted(t *testing.T) {
	for _, name := range []string{"az-09", "0", "z9"} {
		t.Run(name, func(t *testing.T) {
			if err := Validate(&Frontmatter{Name: name, Description: "d"}); err != nil {
				t.Errorf("Validate(name %q) error = %v, want nil", name, err)
			}
		})
	}
}

func TestValidate_NameLength(t *testing.T) {
	const tooLong = "name must be at most 64 characters"
	tests := []struct {
		name    string
		skill   string
		wantErr string
	}{
		{name: "64 letters", skill: strings.Repeat("a", 64)},
		{name: "65 letters", skill: strings.Repeat("a", 65), wantErr: tooLong},
		{name: "65 upper-case letters, length checked before format", skill: strings.Repeat("A", 65), wantErr: tooLong},
		{name: "33 ligatures are 66 letters after NFKC", skill: strings.Repeat("\ufb01", 33), wantErr: tooLong},
		{name: "33 two-byte runes are 33 characters", skill: strings.Repeat("é", 33), wantErr: kebabMessage},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := Validate(&Frontmatter{Name: tc.skill, Description: "d"})
			if gotErr := errorText(err); gotErr != tc.wantErr {
				t.Errorf("Validate() error = %q, want %q", gotErr, tc.wantErr)
			}
		})
	}
}

func TestValidate_NormalizesName(t *testing.T) {
	tests := []struct {
		name  string
		skill string
		want  string
	}{
		{name: "full-width letters", skill: "ｓｋｉｌｌ", want: "skill"},
		{name: "full-width letters and hyphen", skill: "ｍｙ－skill-2", want: "my-skill-2"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			fm := &Frontmatter{Name: tc.skill, Description: "d"}
			if err := Validate(fm); err != nil {
				t.Fatalf("Validate() error = %v, want nil", err)
			}
			if fm.Name != tc.want {
				t.Errorf("Validate() left Name = %q, want %q", fm.Name, tc.want)
			}
		})
	}
}

func TestValidate_ErrorLeavesNameUnchanged(t *testing.T) {
	fm := &Frontmatter{Name: "ｓｋｉｌｌ", Description: ""}

	err := Validate(fm)

	if got, want := errorText(err), "description must not be empty"; got != want {
		t.Errorf("Validate() error = %q, want %q", got, want)
	}
	if fm.Name != "ｓｋｉｌｌ" {
		t.Errorf("Validate() changed Name to %q on error, want it unchanged", fm.Name)
	}
}

func TestValidate_DescriptionMessages(t *testing.T) {
	tests := []struct {
		name        string
		description string
		wantErr     string
	}{
		{name: "empty", description: "", wantErr: "description must not be empty"},
		{name: "1025 letters", description: strings.Repeat("x", 1025), wantErr: "description must be at most 1024 characters. Description length: 1025"},
		{name: "1025 three-byte runes", description: strings.Repeat("技", 1025), wantErr: "description must be at most 1024 characters. Description length: 1025"},
		{name: "342 three-byte runes", description: strings.Repeat("技", 342)},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := Validate(&Frontmatter{Name: "skill", Description: tc.description})
			if got := errorText(err); got != tc.wantErr {
				t.Errorf("Validate() error = %q, want %q", got, tc.wantErr)
			}
		})
	}
}

func TestValidate_CompatibilityMessage(t *testing.T) {
	err := Validate(&Frontmatter{Name: "skill", Description: "d", Compatibility: strings.Repeat("é", 501)})

	if got, want := errorText(err), "compatibility must be at most 500 characters"; got != want {
		t.Errorf("Validate() error = %q, want %q", got, want)
	}
}

func TestParse_NormalizesName(t *testing.T) {
	got, err := Parse(bufio.NewReader(strings.NewReader("---\nname: ｓｋｉｌｌ\ndescription: d\n---\n")))
	if err != nil {
		t.Fatalf("Parse() error = %v, want nil", err)
	}
	if got.Name != "skill" {
		t.Errorf("Parse() Name = %q, want %q", got.Name, "skill")
	}
}

func TestBuild_WritesNormalizedName(t *testing.T) {
	fm := &Frontmatter{Name: "ｓｋｉｌｌ", Description: "d"}

	got, err := Build(fm, "body")
	if err != nil {
		t.Fatalf("Build() error = %v, want nil", err)
	}

	if want := "---\nname: skill\ndescription: d\n---\nbody"; string(got) != want {
		t.Errorf("Build() = %q, want %q", got, want)
	}
	if fm.Name != "skill" {
		t.Errorf("Build() left Name = %q, want %q", fm.Name, "skill")
	}
}

func TestBuild_ConcurrentSharedFrontmatter(t *testing.T) {
	shared := &Frontmatter{Name: "my-skill", Description: "d"}
	const want = "---\nname: my-skill\ndescription: d\n---\nx"
	var wg sync.WaitGroup
	got := make([]string, 8)
	errs := make([]error, 8)
	for i := range got {
		wg.Go(func() {
			out, err := Build(shared, "x")
			got[i], errs[i] = string(out), err
		})
	}
	wg.Wait()

	for i := range got {
		if errs[i] != nil || got[i] != want {
			t.Errorf("Build() in goroutine %d = %q, %v, want %q, nil", i, got[i], errs[i], want)
		}
	}
}

func TestFileSystemSource_NormalizedNameMatchesDirectory(t *testing.T) {
	source := NewFileSystemSource(fstest.MapFS{
		"skill/SKILL.md": &fstest.MapFile{Data: []byte("---\nname: ｓｋｉｌｌ\ndescription: d\n---\n")},
	})

	got, err := source.LoadFrontmatter(t.Context(), "skill")
	if err != nil {
		t.Fatalf("LoadFrontmatter() error = %v, want nil", err)
	}
	if got.Name != "skill" {
		t.Errorf("LoadFrontmatter() Name = %q, want %q", got.Name, "skill")
	}
}

const (
	additionalToolsMessage = "adk_additional_tools must be a list of strings"
	injectStateMessage     = "adk_inject_state must be a bool"
)

func TestValidate_AdditionalToolsRejectsNonStringElement(t *testing.T) {
	fm := &Frontmatter{Name: "skill", Description: "d", MetadataJSON: MetadataJSON{"adk_additional_tools": []any{"a", 1}}}

	if got := errorText(Validate(fm)); got != additionalToolsMessage {
		t.Errorf("Validate() error = %q, want %q", got, additionalToolsMessage)
	}
}

func TestValidate_AdditionalToolsType(t *testing.T) {
	tests := []struct {
		name    string
		value   any
		wantErr string
	}{
		{name: "number", value: 123, wantErr: additionalToolsMessage},
		{name: "string", value: "tool1 tool2", wantErr: additionalToolsMessage},
		{name: "null", value: nil, wantErr: additionalToolsMessage},
		{name: "empty list", value: []any{}},
		{name: "list of strings", value: []any{"a", "b"}},
		{name: "Go string slice", value: []string{"a"}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			fm := &Frontmatter{Name: "skill", Description: "d", MetadataJSON: MetadataJSON{"adk_additional_tools": tc.value}}
			if got := errorText(Validate(fm)); got != tc.wantErr {
				t.Errorf("Validate() error = %q, want %q", got, tc.wantErr)
			}
		})
	}
}

func TestValidate_InjectStateType(t *testing.T) {
	tests := []struct {
		name    string
		value   any
		wantErr string
	}{
		{name: "string", value: "true", wantErr: injectStateMessage},
		{name: "number", value: 1, wantErr: injectStateMessage},
		{name: "null", value: nil, wantErr: injectStateMessage},
		{name: "true", value: true},
		{name: "false", value: false},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			fm := &Frontmatter{Name: "skill", Description: "d", MetadataJSON: MetadataJSON{"adk_inject_state": tc.value}}
			if got := errorText(Validate(fm)); got != tc.wantErr {
				t.Errorf("Validate() error = %q, want %q", got, tc.wantErr)
			}
		})
	}
}

func TestValidate_MetadataSourcePrecedence(t *testing.T) {
	tests := []struct {
		name         string
		metadata     map[string]string
		metadataJSON MetadataJSON
		wantErr      string
	}{
		{
			name:     "string copy alone is checked",
			metadata: map[string]string{"adk_inject_state": "true"},
			wantErr:  injectStateMessage,
		},
		{
			name:         "typed value wins over the string copy",
			metadata:     map[string]string{"adk_inject_state": "true"},
			metadataJSON: MetadataJSON{"adk_inject_state": true},
		},
		{
			name:         "string copy is checked when the typed map lacks the key",
			metadata:     map[string]string{"adk_additional_tools": "a b"},
			metadataJSON: MetadataJSON{"other": 1},
			wantErr:      additionalToolsMessage,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			fm := &Frontmatter{Name: "skill", Description: "d", Metadata: tc.metadata, MetadataJSON: tc.metadataJSON}
			if got := errorText(Validate(fm)); got != tc.wantErr {
				t.Errorf("Validate() error = %q, want %q", got, tc.wantErr)
			}
		})
	}
}

func TestParse_MetadataValues(t *testing.T) {
	tests := []struct {
		name             string
		metadata         string
		wantMetadata     map[string]string
		wantMetadataJSON MetadataJSON
	}{
		{
			name:         "lists, booleans, numbers and maps",
			metadata:     "  adk_additional_tools: [a, b]\n  adk_inject_state: true\n  n: 5\n  nested: {x: 1}\n  s: v\n",
			wantMetadata: map[string]string{"adk_inject_state": "true", "n": "5", "s": "v"},
			wantMetadataJSON: MetadataJSON{
				"adk_additional_tools": []any{"a", "b"},
				"adk_inject_state":     true,
				"n":                    5,
				"nested":               map[string]any{"x": 1},
				"s":                    "v",
			},
		},
		{
			name:             "float keeps its source text",
			metadata:         "  version: 1.0\n",
			wantMetadata:     map[string]string{"version": "1.0"},
			wantMetadataJSON: MetadataJSON{"version": 1.0},
		},
		{
			name:             "hex int keeps its source text",
			metadata:         "  hex: 0x1F\n",
			wantMetadata:     map[string]string{"hex": "0x1F"},
			wantMetadataJSON: MetadataJSON{"hex": 31},
		},
		{
			name:             "timestamp keeps its source text",
			metadata:         "  d: 2026-01-02\n",
			wantMetadata:     map[string]string{"d": "2026-01-02"},
			wantMetadataJSON: MetadataJSON{"d": time.Date(2026, 1, 2, 0, 0, 0, 0, time.UTC)},
		},
		{
			name:         "merge key adds the merged keys",
			metadata:     "  <<: {x: y}\n  k: v\n",
			wantMetadata: map[string]string{"x": "y", "k": "v"},
		},
		{
			name:         "quoted number key is a string",
			metadata:     "  '1': a\n",
			wantMetadata: map[string]string{"1": "a"},
		},
		{
			name:             "null is an empty string",
			metadata:         "  nul: ~\n",
			wantMetadata:     map[string]string{"nul": ""},
			wantMetadataJSON: MetadataJSON{"nul": nil},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			input := "---\nname: skill\ndescription: d\nmetadata:\n" + tc.metadata + "---\n"

			got, err := Parse(bufio.NewReader(strings.NewReader(input)))
			if err != nil {
				t.Fatalf("Parse() error = %v, want nil", err)
			}

			if diff := cmp.Diff(tc.wantMetadata, got.Metadata); diff != "" {
				t.Errorf("Parse() Metadata mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tc.wantMetadataJSON, got.MetadataJSON); diff != "" {
				t.Errorf("Parse() MetadataJSON mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestParse_ResolvesAliases(t *testing.T) {
	input := "---\nname: &n skill\ndescription: *n\nmetadata:\n  a: &x foo\n  b: *x\n---\n"
	want := &Frontmatter{Name: "skill", Description: "skill", Metadata: map[string]string{"a": "foo", "b": "foo"}}

	got, err := Parse(bufio.NewReader(strings.NewReader(input)))
	if err != nil {
		t.Fatalf("Parse() error = %v, want nil", err)
	}

	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Parse() mismatch (-want +got):\n%s", diff)
	}
}

func TestParse_MetadataTypeErrors(t *testing.T) {
	tests := []struct {
		name     string
		metadata string
		wantErr  string
	}{
		{name: "additional tools number", metadata: "adk_additional_tools: 123", wantErr: additionalToolsMessage},
		{name: "additional tools string", metadata: "adk_additional_tools: tool1 tool2", wantErr: additionalToolsMessage},
		{name: "additional tools non-string element", metadata: "adk_additional_tools: [a, 1]", wantErr: additionalToolsMessage},
		{name: "inject state quoted", metadata: `adk_inject_state: "true"`, wantErr: injectStateMessage},
		{name: "inject state number", metadata: "adk_inject_state: 1", wantErr: injectStateMessage},
		{name: "inject state bool", metadata: "adk_inject_state: true"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			input := "---\nname: skill\ndescription: d\nmetadata:\n  " + tc.metadata + "\n---\n"

			_, err := Parse(bufio.NewReader(strings.NewReader(input)))

			if tc.wantErr == "" {
				if err != nil {
					t.Errorf("Parse() error = %v, want nil", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Errorf("Parse() error = %v, want it to contain %q", err, tc.wantErr)
			}
		})
	}
}

func TestParse_OptionalStringTypeErrors(t *testing.T) {
	tests := []struct {
		name    string
		yaml    string
		wantErr string
	}{
		{name: "number license", yaml: "license: 123\n", wantErr: "license must be a string"},
		{name: "bool license", yaml: "license: true\n", wantErr: "license must be a string"},
		{name: "list license", yaml: "license: [a]\n", wantErr: "license must be a string"},
		{name: "int compatibility", yaml: "compatibility: 5\n", wantErr: "compatibility must be a string"},
		{name: "float compatibility", yaml: "compatibility: 1.0\n", wantErr: "compatibility must be a string"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			input := "---\nname: skill\ndescription: d\n" + tc.yaml + "---\n"

			_, err := Parse(bufio.NewReader(strings.NewReader(input)))

			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Errorf("Parse() error = %v, want it to contain %q", err, tc.wantErr)
			}
		})
	}
}

func TestParse_OptionalStringNullAndAlias(t *testing.T) {
	input := "---\nname: &n skill\ndescription: d\nlicense:\ncompatibility: *n\n---\n"
	want := &Frontmatter{Name: "skill", Description: "d", Compatibility: "skill"}

	got, err := Parse(bufio.NewReader(strings.NewReader(input)))
	if err != nil {
		t.Fatalf("Parse() error = %v, want nil", err)
	}

	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Parse() mismatch (-want +got):\n%s", diff)
	}
}

func TestParse_MetadataKeyNotString(t *testing.T) {
	tests := []struct {
		name     string
		metadata string
	}{
		{name: "int key", metadata: "  1: a\n"},
		{name: "bool key", metadata: "  true: a\n"},
		{name: "null key", metadata: "  ~: a\n"},
		{name: "int key in a merged mapping", metadata: "  <<: {1: a}\n"},
		{name: "int key in a merged sequence", metadata: "  <<: [{x: y}, {1: a}]\n"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			input := "---\nname: skill\ndescription: d\nmetadata:\n" + tc.metadata + "---\n"

			_, err := Parse(bufio.NewReader(strings.NewReader(input)))

			if want := "metadata keys must be strings"; err == nil || !strings.Contains(err.Error(), want) {
				t.Errorf("Parse() error = %v, want it to contain %q", err, want)
			}
		})
	}
}

func TestParse_MetadataNotMapping(t *testing.T) {
	for _, metadata := range []string{"metadata: x", "metadata: [a]", "metadata:", "metadata: ~"} {
		t.Run(metadata, func(t *testing.T) {
			input := "---\nname: skill\ndescription: d\n" + metadata + "\n---\n"

			_, err := Parse(bufio.NewReader(strings.NewReader(input)))

			if want := "metadata must be a mapping"; err == nil || !strings.Contains(err.Error(), want) {
				t.Errorf("Parse() error = %v, want it to contain %q", err, want)
			}
		})
	}
}

func TestParse_RequiredFieldMessages(t *testing.T) {
	tests := []struct {
		name    string
		yaml    string
		wantErr string
	}{
		{name: "missing description", yaml: "name: skill\n", wantErr: "description is required"},
		{name: "missing name", yaml: "description: d\n", wantErr: "name is required"},
		{name: "number description", yaml: "name: skill\ndescription: 5\n", wantErr: "description must be a string"},
		{name: "null description", yaml: "name: skill\ndescription:\n", wantErr: "description must be a string"},
		{name: "null name", yaml: "name:\ndescription: d\n", wantErr: "name must be a string"},
		{name: "empty name", yaml: "name: \"\"\ndescription: d\n", wantErr: kebabMessage},
		{name: "empty description", yaml: "name: skill\ndescription: \"\"\n", wantErr: "description must not be empty"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := Parse(bufio.NewReader(strings.NewReader("---\n" + tc.yaml + "---\n")))

			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Errorf("Parse() error = %v, want it to contain %q", err, tc.wantErr)
			}
		})
	}
}

func TestBuild_RoundTripsTypedMetadata(t *testing.T) {
	tests := []struct {
		name             string
		metadataJSON     MetadataJSON
		wantInOutput     []string
		wantMetadataJSON MetadataJSON
	}{
		{
			name:             "list and bool from YAML decoding",
			metadataJSON:     MetadataJSON{"adk_additional_tools": []any{"a", "b"}, "adk_inject_state": true},
			wantInOutput:     []string{"adk_inject_state: true\n", "adk_additional_tools:\n        - a\n        - b\n"},
			wantMetadataJSON: MetadataJSON{"adk_additional_tools": []any{"a", "b"}, "adk_inject_state": true},
		},
		{
			name:             "Go string slice",
			metadataJSON:     MetadataJSON{"adk_additional_tools": []string{"a"}},
			wantInOutput:     []string{"adk_additional_tools:\n        - a\n"},
			wantMetadataJSON: MetadataJSON{"adk_additional_tools": []any{"a"}},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			out, err := Build(&Frontmatter{Name: "s", Description: "d", MetadataJSON: tc.metadataJSON}, "")
			if err != nil {
				t.Fatalf("Build() error = %v, want nil", err)
			}
			for _, want := range tc.wantInOutput {
				if !strings.Contains(string(out), want) {
					t.Errorf("Build() = %q, want it to contain %q", out, want)
				}
			}

			got, _, err := ParseBytes(out)
			if err != nil {
				t.Fatalf("ParseBytes(Build()) error = %v, want nil", err)
			}
			if diff := cmp.Diff(tc.wantMetadataJSON, got.MetadataJSON); diff != "" {
				t.Errorf("ParseBytes(Build()) MetadataJSON mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestBuild_TypedMetadataBeatsStringCopy(t *testing.T) {
	fm := &Frontmatter{
		Name:         "s",
		Description:  "d",
		Metadata:     map[string]string{"adk_inject_state": "true"},
		MetadataJSON: MetadataJSON{"adk_inject_state": true},
	}

	out, err := Build(fm, "")
	if err != nil {
		t.Fatalf("Build() error = %v, want nil", err)
	}

	if want := "adk_inject_state: true\n"; !strings.Contains(string(out), want) {
		t.Errorf("Build() = %q, want it to contain %q", out, want)
	}
	if _, _, err := ParseBytes(out); err != nil {
		t.Errorf("ParseBytes(Build()) error = %v, want nil", err)
	}
}

func TestBuild_RoundTripKeepsParsedMetadata(t *testing.T) {
	tests := []struct {
		name             string
		metadata         string
		wantMetadata     map[string]string
		wantMetadataJSON MetadataJSON
	}{
		{
			name:             "float",
			metadata:         "  version: 1.0\n  f: 1.10\n",
			wantMetadata:     map[string]string{"version": "1.0", "f": "1.10"},
			wantMetadataJSON: MetadataJSON{"version": 1.0, "f": 1.1},
		},
		{
			name:             "hex int",
			metadata:         "  hex: 0x1F\n",
			wantMetadata:     map[string]string{"hex": "0x1F"},
			wantMetadataJSON: MetadataJSON{"hex": 31},
		},
		{
			name:             "timestamp",
			metadata:         "  d: 2026-01-02\n",
			wantMetadata:     map[string]string{"d": "2026-01-02"},
			wantMetadataJSON: MetadataJSON{"d": time.Date(2026, 1, 2, 0, 0, 0, 0, time.UTC)},
		},
		{
			name:             "int, bool, null and strings",
			metadata:         "  n: 5\n  b: true\n  nul: ~\n  s: v\n  q: \"5\"\n",
			wantMetadata:     map[string]string{"n": "5", "b": "true", "nul": "", "s": "v", "q": "5"},
			wantMetadataJSON: MetadataJSON{"n": 5, "b": true, "nul": nil, "s": "v", "q": "5"},
		},
		{
			name:             "list and map",
			metadata:         "  lst: [a, b]\n  mp: {x: 0x10}\n",
			wantMetadata:     map[string]string{},
			wantMetadataJSON: MetadataJSON{"lst": []any{"a", "b"}, "mp": map[string]any{"x": 16}},
		},
		{
			name:         "strings only",
			metadata:     "  s: v\n  q: \"1.0\"\n",
			wantMetadata: map[string]string{"s": "v", "q": "1.0"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			parsed, _, err := ParseBytes([]byte("---\nname: s\ndescription: d\nmetadata:\n" + tc.metadata + "---\n"))
			if err != nil {
				t.Fatalf("ParseBytes() error = %v, want nil", err)
			}
			out, err := Build(parsed, "")
			if err != nil {
				t.Fatalf("Build() error = %v, want nil", err)
			}

			got, _, err := ParseBytes(out)
			if err != nil {
				t.Fatalf("ParseBytes(Build()) error = %v, want nil", err)
			}

			if diff := cmp.Diff(tc.wantMetadata, got.Metadata); diff != "" {
				t.Errorf("ParseBytes(Build()) Metadata mismatch (-want +got):\n%s\nBuild() = %q", diff, out)
			}
			if diff := cmp.Diff(tc.wantMetadataJSON, got.MetadataJSON); diff != "" {
				t.Errorf("ParseBytes(Build()) MetadataJSON mismatch (-want +got):\n%s\nBuild() = %q", diff, out)
			}
		})
	}
}

func TestBuild_WritesTypedValueThatDiffersFromText(t *testing.T) {
	tests := []struct {
		name         string
		metadata     map[string]string
		metadataJSON MetadataJSON
		want         string
	}{
		{name: "number over other number text", metadata: map[string]string{"num": "1.0"}, metadataJSON: MetadataJSON{"num": 2}, want: "num: 2\n"},
		{name: "string over number text", metadata: map[string]string{"num": "5"}, metadataJSON: MetadataJSON{"num": "5"}, want: "num: \"5\"\n"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			out, err := Build(&Frontmatter{Name: "s", Description: "d", Metadata: tc.metadata, MetadataJSON: tc.metadataJSON}, "")
			if err != nil {
				t.Fatalf("Build() error = %v, want nil", err)
			}

			if !strings.Contains(string(out), tc.want) {
				t.Errorf("Build() = %q, want it to contain %q", out, tc.want)
			}
		})
	}
}

// errorText returns err's message, or "" for a nil error.
func errorText(err error) string {
	if err == nil {
		return ""
	}
	return err.Error()
}

// unhashableMergeKeyInputs are SKILL.md files with a mapping that has a merge
// key ("<<") and a key that is a mapping or a sequence, or that merges such a
// key into a mapping with a non-string key. gopkg.in/yaml.v3 panics with
// "hash of unhashable type" on each of them.
var unhashableMergeKeyInputs = map[string]string{
	"mapping key in the frontmatter":            "---\nname: bad\n? description: &d d\nx: *d\n<<: {y: 1}\n---\nbody\n",
	"sequence key in the frontmatter":           "---\nname: bad\ndescription: d\n? [a]\n: 1\n<<: {y: 1}\n---\nbody\n",
	"mapping key merged into a metadata value":  "---\nname: bad\ndescription: d\nmetadata:\n  k:\n    1: x\n    <<: {? {a: 1}: 1}\n---\nbody\n",
	"sequence key merged into a metadata value": "---\nname: bad\ndescription: d\nmetadata:\n  k:\n    1: x\n    <<: [{? [a]: 1}]\n---\nbody\n",
}

func TestParse_UnhashableKeyWithMergeKey(t *testing.T) {
	for name, input := range unhashableMergeKeyInputs {
		t.Run(name, func(t *testing.T) {
			fm, err := Parse(bufio.NewReader(strings.NewReader(input)))

			if err == nil || !strings.HasPrefix(err.Error(), "parse frontmatter: ") {
				t.Errorf("Parse() error = %v, want an error starting with \"parse frontmatter: \"", err)
			}
			if fm != nil {
				t.Errorf("Parse() frontmatter = %+v, want nil", fm)
			}
		})
	}
}

func TestParseBytes_UnhashableKeyWithMergeKey(t *testing.T) {
	for name, input := range unhashableMergeKeyInputs {
		t.Run(name, func(t *testing.T) {
			fm, body, err := ParseBytes([]byte(input))

			if err == nil {
				t.Errorf("ParseBytes() error = nil, want an error")
			}
			if fm != nil || body != "" {
				t.Errorf("ParseBytes() = %+v, %q, want nil, \"\"", fm, body)
			}
		})
	}
}

func TestFileSystemSource_ListFrontmatters_SkipsUnhashableMergeKey(t *testing.T) {
	reported := map[string]error{}
	source, err := NewFileSystemSourceWithConfig(FileSystemSourceConfig{
		FileSystem: fstest.MapFS{
			"bad/SKILL.md":  &fstest.MapFile{Data: []byte(unhashableMergeKeyInputs["mapping key in the frontmatter"])},
			"good/SKILL.md": &fstest.MapFile{Data: []byte("---\nname: good\ndescription: d\n---\nbody\n")},
		},
		OnListInvalidSkill: func(name string, err error) error {
			reported[name] = err
			return nil
		},
	})
	if err != nil {
		t.Fatalf("NewFileSystemSourceWithConfig() error = %v", err)
	}

	got, err := source.ListFrontmatters(t.Context())
	if err != nil {
		t.Fatalf("ListFrontmatters() error = %v, want nil", err)
	}
	want := []*Frontmatter{{Name: "good", Description: "d"}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("ListFrontmatters() mismatch (-want +got):\n%s", diff)
	}
	if len(reported) != 1 || !errors.Is(reported["bad"], ErrInvalidFrontmatter) {
		t.Errorf("OnListInvalidSkill calls = %v, want one for \"bad\" matching ErrInvalidFrontmatter", reported)
	}
}
