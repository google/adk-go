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

// Package skill provides structs and functions for working with agent skills.
package skill

import (
	"bufio"
	"bytes"
	"errors"
	"fmt"
	"io"
	"reflect"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"golang.org/x/text/unicode/norm"
	"gopkg.in/yaml.v3"
)

var (
	frontmatterSeparator    = []byte("---\n")
	frontmatterSeparatorWin = []byte("---\r\n")
	// frontmatterSeparatorAtEOF is the closing separator as the last line of
	// a file without a final newline: ReadBytes returns a line without '\n'
	// only at the end of the input.
	frontmatterSeparatorAtEOF = []byte("---")
)

// MetadataJSON holds the full, type-preserved metadata map from the
// SKILL.md frontmatter. It allows reading complex values such as lists
// and booleans.
//
// Values have the types gopkg.in/yaml.v3 decodes into an any: string, bool,
// int, float64, time.Time for a timestamp, nil for a null, []any for a
// sequence and map[string]any for a mapping. [Parse] sets Frontmatter.MetadataJSON only when at least one
// metadata value is not a YAML string; it is nil when metadata is absent,
// empty or holds only strings. Frontmatter.Metadata holds the source
// text of every scalar value in either case.
type MetadataJSON map[string]any

// Frontmatter represents the YAML metadata at the top of a SKILL.md file.
// For more details, see https://agentskills.io/specification#frontmatter.
type Frontmatter struct {
	// Name identifies the skill. Validate NFKC-normalizes it and requires
	// lowercase kebab-case (a-z, 0-9, single inner hyphens) of at most 64
	// characters.
	Name string `yaml:"name"`
	// Description summarizes when and why to use the skill. Validate requires a
	// non-empty string of at most 1024 characters.
	Description string `yaml:"description"`
	// License names the license under which the skill is distributed. Optional.
	License string `yaml:"license,omitempty"`
	// Compatibility describes runtime or environment requirements. Optional;
	// Validate requires at most 500 characters.
	Compatibility string `yaml:"compatibility,omitempty"`

	// Metadata holds the source text of each scalar metadata value: "1.0"
	// for version: 1.0, "true" for flag: true, and "" for a null. Sequence
	// and mapping values are left out; MetadataJSON holds them. Metadata is
	// nil when the metadata key is absent.
	Metadata map[string]string `yaml:"metadata,omitempty"`

	// MetadataJSON holds the full, type-preserved YAML metadata values.
	// Parse sets it only when at least one metadata value is not a YAML
	// string, such as a list, a bool, a number or a null; otherwise it is
	// nil, and Metadata holds every value. When both fields hold a key,
	// MetadataJSON is the one Validate checks and Build writes.
	MetadataJSON MetadataJSON `yaml:"-"`

	// AllowedTools lists pre-approved tool names or expressions parsed from a
	// whitespace- or comma-separated string (or YAML sequence) in
	// allowed-tools. Optional.
	AllowedTools []string `yaml:"allowed-tools,omitempty"`
}

// frontmatterYAML keeps the public Frontmatter representation stable while
// accepting both the specification's scalar allowed-tools value and the YAML
// sequence accepted by earlier ADK Go releases. The other keys stay nodes,
// so that a missing key, a null and a value of another type can be told apart
// and metadata values keep their YAML types.
type frontmatterYAML struct {
	Name          yaml.Node        `yaml:"name"`
	Description   yaml.Node        `yaml:"description"`
	License       yaml.Node        `yaml:"license,omitempty"`
	Compatibility yaml.Node        `yaml:"compatibility,omitempty"`
	Metadata      yaml.Node        `yaml:"metadata,omitempty"`
	AllowedTools  allowedToolsYAML `yaml:"allowed-tools,omitempty"`
}

type allowedToolsYAML []string

const allowedToolsFormat = "allowed-tools must be a whitespace- or comma-separated list of Tool or Tool(well-balanced expression)"

func (a *allowedToolsYAML) UnmarshalYAML(node *yaml.Node) error {
	switch node.Kind {
	case yaml.SequenceNode:
		var tools []string
		if err := node.Decode(&tools); err != nil {
			return err
		}
		*a = tools
		return nil
	case yaml.ScalarNode:
		if node.Tag == "!!null" {
			*a = nil
			return nil
		}
		if node.Tag != "!!str" {
			return fmt.Errorf("allowed-tools must be a string or a sequence of strings")
		}
		tools, err := splitAllowedTools(node.Value)
		if err != nil {
			return err
		}
		*a = tools
		return nil
	default:
		return fmt.Errorf("allowed-tools must be a string or a sequence of strings")
	}
}

// splitAllowedTools splits tool names or tool expressions separated by
// whitespace or commas. Separators inside balanced parentheses are preserved.
func splitAllowedTools(value string) ([]string, error) {
	var tools []string
	var current strings.Builder
	depth := 0
	flush := func() {
		if current.Len() == 0 {
			return
		}
		tools = append(tools, current.String())
		current.Reset()
	}

	for _, r := range value {
		switch {
		case r == '(':
			depth++
			current.WriteRune(r)
		case r == ')':
			if depth == 0 {
				return nil, fmt.Errorf("%s: unexpected ')'", allowedToolsFormat)
			}
			depth--
			current.WriteRune(r)
		case depth == 0 && (unicode.IsSpace(r) || r == ','):
			flush()
		default:
			current.WriteRune(r)
		}
	}
	if depth != 0 {
		return nil, fmt.Errorf("%s: unclosed '('", allowedToolsFormat)
	}
	flush()
	return tools, nil
}

func (f *frontmatterYAML) toFrontmatter() (*Frontmatter, error) {
	name, err := requiredString("name", &f.Name)
	if err != nil {
		return nil, err
	}
	description, err := requiredString("description", &f.Description)
	if err != nil {
		return nil, err
	}
	license, err := optionalString("license", &f.License)
	if err != nil {
		return nil, err
	}
	compatibility, err := optionalString("compatibility", &f.Compatibility)
	if err != nil {
		return nil, err
	}
	metadata, metadataJSON, err := decodeMetadata(&f.Metadata)
	if err != nil {
		return nil, err
	}
	return &Frontmatter{
		Name:          name,
		Description:   description,
		License:       license,
		Compatibility: compatibility,
		Metadata:      metadata,
		MetadataJSON:  metadataJSON,
		AllowedTools:  []string(f.AllowedTools),
	}, nil
}

// requiredString returns the text of the value node of a required key. A
// zero node means the key is absent.
func requiredString(key string, node *yaml.Node) (string, error) {
	if node.Kind == 0 {
		return "", fmt.Errorf("%s is required", key)
	}
	node = resolveAlias(node)
	if node.Kind != yaml.ScalarNode || node.ShortTag() != "!!str" {
		return "", fmt.Errorf("%s must be a string", key)
	}
	return node.Value, nil
}

// optionalString returns the text of the value node of an optional key, or
// "" when the key is absent or null.
func optionalString(key string, node *yaml.Node) (string, error) {
	node = resolveAlias(node)
	if node.Kind == 0 || node.ShortTag() == "!!null" {
		return "", nil
	}
	if node.Kind != yaml.ScalarNode || node.ShortTag() != "!!str" {
		return "", fmt.Errorf("%s must be a string", key)
	}
	return node.Value, nil
}

// decodeMetadata returns the Metadata and MetadataJSON fields for the value
// node of the metadata key. A zero node means the key is absent; a null is
// not a mapping.
func decodeMetadata(node *yaml.Node) (map[string]string, MetadataJSON, error) {
	if node.Kind == 0 {
		return nil, nil, nil
	}
	if node.Kind != yaml.MappingNode {
		return nil, nil, errors.New("metadata must be a mapping")
	}
	if err := checkMetadataKeys(node); err != nil {
		return nil, nil, err
	}
	var values map[string]yaml.Node
	if err := node.Decode(&values); err != nil {
		return nil, nil, fmt.Errorf("decode metadata: %w", err)
	}

	metadata := make(map[string]string, len(values))
	typed := false
	for key, value := range values {
		value := resolveAlias(&value)
		if value.Kind != yaml.ScalarNode {
			typed = true
			continue
		}
		if value.ShortTag() != "!!str" {
			typed = true
		}
		// Decoding into a string keeps the scalar's source text ("1.0" stays
		// "1.0") and turns a null into "".
		var text string
		if err := value.Decode(&text); err != nil {
			return nil, nil, fmt.Errorf("decode metadata: %w", err)
		}
		metadata[key] = text
	}
	if !typed {
		return metadata, nil, nil
	}
	// A plain map, because yaml.v3 gives nested mappings the type of the map
	// it decodes into, and nested values should be map[string]any.
	var metadataJSON map[string]any
	if err := node.Decode(&metadataJSON); err != nil {
		return nil, nil, fmt.Errorf("decode metadata: %w", err)
	}
	return metadata, metadataJSON, nil
}

// checkMetadataKeys returns an error if a key of the metadata mapping, or of
// a mapping it merges with "<<", is not a YAML string. Decoding into a
// map[string] would turn the key 1 into "1".
func checkMetadataKeys(mapping *yaml.Node) error {
	for i := 0; i+1 < len(mapping.Content); i += 2 {
		key := resolveAlias(mapping.Content[i])
		if key.ShortTag() == "!!merge" {
			if err := checkMergedKeys(resolveAlias(mapping.Content[i+1])); err != nil {
				return err
			}
			continue
		}
		if key.Kind != yaml.ScalarNode || key.ShortTag() != "!!str" {
			return errors.New("metadata keys must be strings")
		}
	}
	return nil
}

// checkMergedKeys checks the keys of the value of a "<<" key: a mapping or a
// sequence of mappings. Decoding reports any other value.
func checkMergedKeys(value *yaml.Node) error {
	switch value.Kind {
	case yaml.MappingNode:
		return checkMetadataKeys(value)
	case yaml.SequenceNode:
		for _, elem := range value.Content {
			if elem := resolveAlias(elem); elem.Kind == yaml.MappingNode {
				if err := checkMetadataKeys(elem); err != nil {
					return err
				}
			}
		}
	}
	return nil
}

func resolveAlias(node *yaml.Node) *yaml.Node {
	for node.Kind == yaml.AliasNode {
		node = node.Alias
	}
	return node
}

// Parse reads and validates YAML frontmatter from a SKILL.md reader.
// On success, the reader will contain the remaining Markdown instruction.
// Use when reading the entire file into memory is expensive.
//
// Parse refuses unknown keys, a missing name or description ("name is
// required"), a name or description that is not a YAML string, null
// included ("description must be a string"), a license or compatibility
// that is neither a YAML string nor null ("license must be a string"), a
// metadata value that is not a mapping, null included ("metadata must be a
// mapping"), and a metadata key that is not a YAML string ("metadata keys
// must be strings"). It then applies [Validate], so the returned name is
// NFKC-normalized.
func Parse(r *bufio.Reader) (*Frontmatter, error) {
	line, err := r.ReadBytes('\n')
	if err != nil {
		return nil, fmt.Errorf("reading first line: %w", err)
	}
	if !bytes.Equal(line, frontmatterSeparator) && !bytes.Equal(line, frontmatterSeparatorWin) {
		return nil, fmt.Errorf("invalid frontmatter separator line: must be '---' followed by a new line")
	}

	yamlBytes := bytes.Buffer{}
	for {
		line, err := r.ReadBytes('\n')
		atEOF := errors.Is(err, io.EOF)
		if err != nil && !atEOF {
			return nil, fmt.Errorf("read a line of frontmatter: %w", err)
		}
		// The closing separator may also be the last line of a file that has
		// no final newline, as adk-python accepts; the skill then has no
		// instructions. Unlike adk-python, whitespace after it is still
		// rejected.
		if bytes.Equal(line, frontmatterSeparator) || bytes.Equal(line, frontmatterSeparatorWin) ||
			bytes.Equal(line, frontmatterSeparatorAtEOF) {
			break
		}
		if atEOF {
			return nil, fmt.Errorf("missing closing frontmatter separator line: must be '---' on a line of its own")
		}
		yamlBytes.Write(line)
	}

	fm, err := decodeStrict(yamlBytes.Bytes())
	if err != nil {
		return nil, err
	}
	if err := Validate(fm); err != nil {
		return nil, fmt.Errorf("invalid frontmatter: %w", err)
	}
	return fm, nil
}

// decodeStrict decodes the frontmatter YAML for Parse. gopkg.in/yaml.v3
// panics with "hash of unhashable type" instead of returning an error when
// it applies a merge key ("<<") to a mapping that has, or merges, a key that
// is a mapping or a sequence; decodeStrict returns such a panic as an error.
func decodeStrict(yamlBytes []byte) (fm *Frontmatter, err error) {
	defer func() {
		if p := recover(); p != nil {
			fm, err = nil, fmt.Errorf("parse frontmatter: %v", p)
		}
	}()
	fmYAML := frontmatterYAML{}
	decoder := yaml.NewDecoder(bytes.NewReader(yamlBytes))
	decoder.KnownFields(true)
	if err := decoder.Decode(&fmYAML); err != nil {
		return nil, fmt.Errorf("parse frontmatter: %w", err)
	}
	fm, err = fmYAML.toFrontmatter()
	if err != nil {
		return nil, fmt.Errorf("invalid frontmatter: %w", err)
	}
	return fm, nil
}

// ParseBytes splits and validates YAML frontmatter from SKILL.md content bytes.
// It returns the Frontmatter and the Markdown instruction string.
// Use when the entire file content is in memory.
func ParseBytes(content []byte) (*Frontmatter, string, error) {
	reader := bufio.NewReader(bytes.NewReader(content))
	frontmatter, err := Parse(reader)
	if err != nil {
		return nil, "", fmt.Errorf("parse frontmatter: %w", err)
	}
	markdown, err := io.ReadAll(reader)
	if err != nil {
		return nil, "", fmt.Errorf("read markdown: %w", err)
	}
	return frontmatter, string(markdown), nil
}

// Validate checks if the Frontmatter struct is valid according to the
// specification. It enforces field lengths, formats, required fields, etc.
//
// The name is NFKC-normalized before it is checked: it must be at most 64
// characters and lowercase kebab-case (a-z, 0-9, single inner hyphens). The
// description must be non-empty and at most 1024 characters, and the
// compatibility at most 500; lengths count Unicode code points. The metadata
// key adk_additional_tools must hold a list of strings and adk_inject_state
// a bool; each is read from fm.MetadataJSON when it holds the key and from
// fm.Metadata otherwise.
//
// On success, Validate stores the normalized name in fm.Name if it differs
// from the given one, so it writes to a Frontmatter only when its name is not
// already normalized. On failure it returns an error that names the rule
// the frontmatter breaks and leaves fm unchanged.
//
// Note: "skill name must match the parent directory name" check is omitted from
// this function as the Frontmatter struct lacks the file path context.
func Validate(fm *Frontmatter) error {
	if fm == nil {
		return fmt.Errorf("frontmatter cannot be nil")
	}

	name := norm.NFKC.String(fm.Name)
	if utf8.RuneCountInString(name) > 64 {
		return errors.New("name must be at most 64 characters")
	}
	if !isKebabCase(name) {
		return errors.New("name must be lowercase kebab-case (a-z, 0-9, hyphens), with no leading, trailing, or consecutive delimiters")
	}

	if fm.Description == "" {
		return errors.New("description must not be empty")
	}
	if n := utf8.RuneCountInString(fm.Description); n > 1024 {
		return fmt.Errorf("description must be at most 1024 characters. Description length: %d", n)
	}

	if utf8.RuneCountInString(fm.Compatibility) > 500 {
		return errors.New("compatibility must be at most 500 characters")
	}

	if v, ok := metadataValue(fm, "adk_additional_tools"); ok && !isStringList(v) {
		return errors.New("adk_additional_tools must be a list of strings")
	}
	if v, ok := metadataValue(fm, "adk_inject_state"); ok {
		if _, isBool := v.(bool); !isBool {
			return errors.New("adk_inject_state must be a bool")
		}
	}

	// Assigning only a changed name keeps Validate read-only for a normalized
	// Frontmatter, which preload sources share between goroutines.
	if name != fm.Name {
		fm.Name = name
	}
	return nil
}

// metadataValue returns the metadata value of key, read from fm.MetadataJSON
// when it holds the key and from fm.Metadata otherwise.
func metadataValue(fm *Frontmatter, key string) (any, bool) {
	if v, ok := fm.MetadataJSON[key]; ok {
		return v, true
	}
	if v, ok := fm.Metadata[key]; ok {
		return v, true
	}
	return nil, false
}

// isStringList reports whether v is a []string, or a []any whose elements
// are all strings, as YAML decoding produces. A list with a non-string
// element is refused, because no tool can be found under such a name.
func isStringList(v any) bool {
	switch list := v.(type) {
	case []string:
		return true
	case []any:
		for _, elem := range list {
			if _, ok := elem.(string); !ok {
				return false
			}
		}
		return true
	default:
		return false
	}
}

// isKebabCase reports whether name is one or more runs of a-z and 0-9 joined
// by single hyphens.
func isKebabCase(name string) bool {
	for word := range strings.SplitSeq(name, "-") {
		if word == "" {
			return false
		}
		for _, ch := range word {
			if (ch < 'a' || ch > 'z') && (ch < '0' || ch > '9') {
				return false
			}
		}
	}
	return true
}

// Build creates the full SKILL.md file content from a Frontmatter struct and a
// Markdown instruction body. It validates the Frontmatter before building,
// which stores the NFKC-normalized name in fm.Name (see [Validate]). The
// written metadata holds the keys of both fm.Metadata and fm.MetadataJSON,
// with the value from fm.MetadataJSON for a key both hold. That value is
// written as fm.Metadata's text when [Parse] reads the text back as the same
// value, so that parsing what Build writes from a parsed Frontmatter gives
// the same Metadata and MetadataJSON.
func Build(fm *Frontmatter, markdown string) ([]byte, error) {
	if err := Validate(fm); err != nil {
		return nil, fmt.Errorf("invalid frontmatter: %w", err)
	}
	marshaled, err := yaml.Marshal(newFrontmatterOutYAML(fm))
	if err != nil {
		return nil, fmt.Errorf("marshal frontmatter: %w", err)
	}
	return slices.Concat(frontmatterSeparator, marshaled, frontmatterSeparator, []byte(markdown)), nil
}

// frontmatterOutYAML is the form of a Frontmatter that Build writes. Its
// metadata holds both metadata fields, so typed values are written with their
// YAML types.
type frontmatterOutYAML struct {
	Name          string         `yaml:"name"`
	Description   string         `yaml:"description"`
	License       string         `yaml:"license,omitempty"`
	Compatibility string         `yaml:"compatibility,omitempty"`
	Metadata      map[string]any `yaml:"metadata,omitempty"`
	AllowedTools  []string       `yaml:"allowed-tools,omitempty"`
}

// newFrontmatterOutYAML lays fm.MetadataJSON over fm.Metadata, the same
// precedence Validate applies, so that Parse accepts what Build writes.
func newFrontmatterOutYAML(fm *Frontmatter) *frontmatterOutYAML {
	var metadata map[string]any
	if len(fm.Metadata) > 0 || len(fm.MetadataJSON) > 0 {
		metadata = make(map[string]any, len(fm.Metadata)+len(fm.MetadataJSON))
		for key, value := range fm.Metadata {
			metadata[key] = value
		}
		for key, value := range fm.MetadataJSON {
			metadata[key] = typedMetadataOut(fm.Metadata, key, value)
		}
	}
	return &frontmatterOutYAML{
		Name:          fm.Name,
		Description:   fm.Description,
		License:       fm.License,
		Compatibility: fm.Compatibility,
		Metadata:      metadata,
		AllowedTools:  fm.AllowedTools,
	}
}

// typedMetadataOut returns what Build writes for the MetadataJSON value of
// key. When metadata holds text for key that Parse reads back as value, the
// text is written as a plain scalar, so that a Parse, Build, Parse round trip
// keeps "1.0", "0x1F" and "2026-01-02" as they were; yaml.Marshal of the
// value would write 1, 31 and 2026-01-02T00:00:00Z. Otherwise value is
// written.
func typedMetadataOut(metadata map[string]string, key string, value any) any {
	text, ok := metadata[key]
	if !ok {
		return value
	}
	plain := &yaml.Node{Kind: yaml.ScalarNode, Value: text}
	var parsed any
	if err := plain.Decode(&parsed); err != nil {
		// Text that does not decode is not the text of value.
		return value
	}
	if !reflect.DeepEqual(parsed, value) {
		return value
	}
	return plain
}
