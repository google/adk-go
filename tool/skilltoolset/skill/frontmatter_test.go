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
	"testing"
	"testing/iotest"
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
		{
			name: "keys outside the specification set are ignored",
			input: `---
name: shared-skill
description: A skill shared with another agent runtime.
user-invocable: true
argument-hint: "<query>"
version: 2
metadata:
  author: Someone
---
# Markdown
Body`,
			want: &Frontmatter{
				Name:        "shared-skill",
				Description: "A skill shared with another agent runtime.",
				Metadata:    map[string]string{"author": "Someone"},
			},
			wantInstruction: "# Markdown\nBody",
		},
		{
			name: "metadata lists and mappings become JSON text",
			input: `---
name: skill
description: skill
metadata:
  version: 1.19.0
  tags: [a, b]
  requires:
    install: "make deps && make <tool>"
    bins:
      - agents-cli
---
Markdown Body`,
			want: &Frontmatter{
				Name:        "skill",
				Description: "skill",
				Metadata: map[string]string{
					"version":  "1.19.0",
					"tags":     `["a","b"]`,
					"requires": `{"bins":["agents-cli"],"install":"make deps && make <tool>"}`,
				},
			},
			wantInstruction: "Markdown Body",
		},
		{
			name: "metadata scalars keep their text",
			input: `---
name: skill
description: skill
metadata: {version: 1.10, internal: true, released: 2026-01-02, owner: null, base: &a x, alias: *a}
---
Markdown Body`,
			want: &Frontmatter{
				Name:        "skill",
				Description: "skill",
				Metadata: map[string]string{
					"version": "1.10", "internal": "true", "released": "2026-01-02", "owner": "", "base": "x", "alias": "x",
				},
			},
			wantInstruction: "Markdown Body",
		},
		{
			name: "keys outside the specification set with list and mapping values are ignored",
			input: `---
name: shared-skill
description: A skill shared with another agent runtime.
tags: [a, b]
hooks:
  pre: cmd
  post:
    - one
    - two
---
# Markdown
Body`,
			want: &Frontmatter{
				Name:        "shared-skill",
				Description: "A skill shared with another agent runtime.",
			},
			wantInstruction: "# Markdown\nBody",
		},
		{
			name:  "allowed_tools spelling",
			input: "---\nname: skill\ndescription: skill\nallowed_tools: Read Bash(git:*)\n---\nMarkdown Body",
			want: &Frontmatter{
				Name:         "skill",
				Description:  "skill",
				AllowedTools: []string{"Read", "Bash(git:*)"},
			},
			wantInstruction: "Markdown Body",
		},
		{
			name:  "allowed-tools takes precedence over allowed_tools",
			input: "---\nname: skill\ndescription: skill\nallowed_tools: Write\nallowed-tools: Read\n---\nMarkdown Body",
			want: &Frontmatter{
				Name:         "skill",
				Description:  "skill",
				AllowedTools: []string{"Read"},
			},
			wantInstruction: "Markdown Body",
		},
		{
			name:  "null allowed-tools shadows allowed_tools",
			input: "---\nname: skill\ndescription: skill\nallowed-tools:\nallowed_tools: Write\n---\nMarkdown Body",
			want: &Frontmatter{
				Name:        "skill",
				Description: "skill",
			},
			wantInstruction: "Markdown Body",
		},
		{
			name:  "allowed-tools from a merge key",
			input: "---\nname: skill\ndescription: skill\n<<: {allowed-tools: Read}\n---\nMarkdown Body",
			want: &Frontmatter{
				Name:         "skill",
				Description:  "skill",
				AllowedTools: []string{"Read"},
			},
			wantInstruction: "Markdown Body",
		},
		{
			name:  "allowed-tools from a merge key takes precedence over allowed_tools",
			input: "---\nname: skill\ndescription: skill\n<<: {allowed-tools: Read}\nallowed_tools: Write\n---\nMarkdown Body",
			want: &Frontmatter{
				Name:         "skill",
				Description:  "skill",
				AllowedTools: []string{"Read"},
			},
			wantInstruction: "Markdown Body",
		},
		{
			name:  "allowed-tools from a merged anchor",
			input: "---\nname: skill\ndescription: skill\nbase: &a {allowed-tools: Read}\n<<: *a\n---\nMarkdown Body",
			want: &Frontmatter{
				Name:         "skill",
				Description:  "skill",
				AllowedTools: []string{"Read"},
			},
			wantInstruction: "Markdown Body",
		},
		{
			name:  "allowed-tools from an alias key",
			input: "---\nname: skill\ndescription: skill\nk: &k allowed-tools\n*k : Read\n---\nMarkdown Body",
			want: &Frontmatter{
				Name:         "skill",
				Description:  "skill",
				AllowedTools: []string{"Read"},
			},
			wantInstruction: "Markdown Body",
		},
		{
			name:  "explicit allowed-tools overrides a merged one",
			input: "---\nname: skill\ndescription: skill\n<<: {allowed-tools: Write}\nallowed-tools: Read\n---\nMarkdown Body",
			want: &Frontmatter{
				Name:         "skill",
				Description:  "skill",
				AllowedTools: []string{"Read"},
			},
			wantInstruction: "Markdown Body",
		},
		{
			name:  "allowed_tools integer is ignored next to allowed-tools",
			input: "---\nname: skill\ndescription: skill\nallowed-tools: Read\nallowed_tools: 42\n---\nMarkdown Body",
			want: &Frontmatter{
				Name:         "skill",
				Description:  "skill",
				AllowedTools: []string{"Read"},
			},
			wantInstruction: "Markdown Body",
		},
		{
			name:  "allowed_tools mapping is ignored next to allowed-tools",
			input: "---\nname: skill\ndescription: skill\nallowed-tools: Read\nallowed_tools: {a: b}\n---\nMarkdown Body",
			want: &Frontmatter{
				Name:         "skill",
				Description:  "skill",
				AllowedTools: []string{"Read"},
			},
			wantInstruction: "Markdown Body",
		},
		{
			name:  "allowed_tools sequence of mappings is ignored next to allowed-tools",
			input: "---\nname: skill\ndescription: skill\nallowed-tools: Read\nallowed_tools: [{name: x}]\n---\nMarkdown Body",
			want: &Frontmatter{
				Name:         "skill",
				Description:  "skill",
				AllowedTools: []string{"Read"},
			},
			wantInstruction: "Markdown Body",
		},
		{
			name:  "allowed_tools unclosed parenthesis is ignored next to allowed-tools",
			input: "---\nname: skill\ndescription: skill\nallowed-tools: Read\nallowed_tools: Bash(git:*\n---\nMarkdown Body",
			want: &Frontmatter{
				Name:         "skill",
				Description:  "skill",
				AllowedTools: []string{"Read"},
			},
			wantInstruction: "Markdown Body",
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

func TestParse_AllowedToolsAlias(t *testing.T) {
	tests := []struct {
		name    string
		value   string
		want    []string
		wantErr string
	}{
		{
			name:  "string",
			value: "Read Bash(git:*)",
			want:  []string{"Read", "Bash(git:*)"},
		},
		{
			name:  "sequence",
			value: "[Read, Bash(git:*)]",
			want:  []string{"Read", "Bash(git:*)"},
		},
		{
			name:  "sequence with an aliased element",
			value: "[&tool Read, *tool]",
			want:  []string{"Read", "Read"},
		},
		{
			name:  "null",
			value: "null",
		},
		{
			name:    "integer",
			value:   "42",
			wantErr: "%s must be a string or a sequence of strings",
		},
		{
			name:    "mapping",
			value:   "{tool: Read}",
			wantErr: "%s must be a string or a sequence of strings",
		},
		{
			name:    "unbalanced expression",
			value:   "Bash(git:*",
			wantErr: "%s must be a whitespace- or comma-separated list of Tool or Tool(well-balanced expression): unclosed '('",
		},
		{
			name:    "sequence of mappings",
			value:   "[{tool: Read}]",
			wantErr: "%s: yaml: unmarshal errors:",
		},
		{
			name:    "recursive sequence",
			value:   "[*value]",
			wantErr: "%s: yaml: unmarshal errors:",
		},
	}
	for _, key := range []string{"allowed-tools", "allowed_tools"} {
		for _, testcase := range tests {
			t.Run(key+"/"+testcase.name, func(t *testing.T) {
				t.Parallel()
				input := fmt.Sprintf("---\nname: skill\ndescription: skill\nvalue: &value %s\n%s: *value\n", testcase.value, key)
				if key == "allowed-tools" {
					input += "allowed_tools: Write\n"
				}
				input += "---\nMarkdown Body"
				reader := bufio.NewReader(strings.NewReader(input))
				got, err := Parse(reader)
				if testcase.wantErr != "" {
					if err == nil || !strings.Contains(err.Error(), fmt.Sprintf(testcase.wantErr, key)) {
						t.Fatalf("Parse: got error %v, want error containing %q", err, fmt.Sprintf(testcase.wantErr, key))
					}
					return
				}
				if err != nil {
					t.Fatalf("Parse: expected no error, got: %v", err)
				}
				want := &Frontmatter{Name: "skill", Description: "skill", AllowedTools: testcase.want}
				if !reflect.DeepEqual(got, want) {
					t.Errorf("Parse: got %v, want %v", got, want)
				}
				instruction, err := io.ReadAll(reader)
				if err != nil {
					t.Fatalf("io.ReadAll: expected no error, got: %v", err)
				}
				if string(instruction) != "Markdown Body" {
					t.Errorf("expected unread instruction %q, got %q", "Markdown Body", instruction)
				}
			})
		}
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
			name:  "empty frontmatter",
			input: "---\n---\n# Markdown\nBody",
		},
		{
			name:  "fails frontmatter validation",
			input: "---\nname: INVALID_NAME\ndescription: test\n---\n# Markdown\nBody",
		},
		{
			name:    "metadata is a list",
			input:   "---\nname: skill\ndescription: skill\nmetadata: [a, b]\n---\n# Markdown\nBody",
			wantErr: "cannot unmarshal !!seq into map",
		},
		{
			name:    "metadata value with a key that is not a string",
			input:   "---\nname: skill\ndescription: skill\nmetadata:\n  ports: {80: http}\n---\n# Markdown\nBody",
			wantErr: "line 4: metadata value has no JSON form",
		},
		{
			name:    "metadata value that contains itself",
			input:   "---\nname: skill\ndescription: skill\nmetadata:\n  tags: &a [*a]\n---\n# Markdown\nBody",
			wantErr: "anchor 'a' value contains itself",
		},
		{
			name:    "description is a mapping",
			input:   "---\nname: skill\ndescription:\n  text: skill\n---\n# Markdown\nBody",
			wantErr: "cannot unmarshal !!map into string",
		},
		{
			name:    "allowed_tools with unclosed opening parenthesis",
			input:   "---\nname: skill\ndescription: skill\nallowed_tools: Bash(git:* Read\n---\n# Markdown\nBody",
			wantErr: "allowed_tools must be a whitespace- or comma-separated list of Tool or Tool(well-balanced expression): unclosed '('",
		},
		{
			name:    "allowed_tools integer",
			input:   "---\nname: skill\ndescription: skill\nallowed_tools: 42\n---\n# Markdown\nBody",
			wantErr: "allowed_tools must be a string or a sequence of strings",
		},
		{
			name:    "allowed-tools from a merge key is validated",
			input:   "---\nname: skill\ndescription: skill\n<<: {allowed-tools: Read)}\nallowed_tools: Write\n---\n# Markdown\nBody",
			wantErr: "allowed-tools must be a whitespace- or comma-separated list of Tool or Tool(well-balanced expression): unexpected ')'",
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
			"tags":   `["a","b"]`,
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
