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

package a2aserve

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"strings"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2acompat/a2av0"
	"github.com/a2aproject/a2a-go/v2/a2asrv"

	adka2a "google.golang.org/adk/v2/server/adka2a/v2"
)

// deprecatedCardPath is the card path of A2A before 0.3, which the reference
// SDK's server also serves when the card path is the default.
const deprecatedCardPath = "/.well-known/agent.json"

// cardPaths returns the paths the card is served at under prefix. A prefix
// makes the card path non-default, so the deprecated path is served only at
// the root.
func cardPaths(prefix string) []string {
	paths := []string{prefix + a2asrv.WellKnownAgentCardPath}
	if prefix == "" {
		paths = append(paths, deprecatedCardPath)
	}
	return paths
}

// servedCard returns the card the handler serves: the supplied card, the
// card file, or the card built for cfg.Agent. The card file is loaded before
// the supplied-card warnings, so a file that fails to load logs none.
func (cfg *Config) servedCard(ctx context.Context, prefix string) (*a2a.AgentCard, error) {
	if cfg.AgentCard == nil && cfg.AgentCardFile == "" {
		return cfg.builtCard(ctx, prefix)
	}
	card := cfg.AgentCard
	if card == nil {
		var err error
		if card, err = loadAgentCard(cfg.AgentCardFile); err != nil {
			return nil, err
		}
	}
	log := cfg.logger()
	if prefix != "" {
		log.WarnContext(ctx, "both agent_card and rpc_path were provided; routes are mounted under the prefix but the provided agent_card's advertised url is left unchanged, so clients reading the card may not reach the served location",
			"prefix", prefix)
	}
	if cfg.SecuritySchemes != nil || cfg.DefaultSkillSecurity != nil {
		log.WarnContext(ctx, "both agent_card and security_schemes/default_skill_security were provided; the provided agent_card is used as is, so SecuritySchemes and DefaultSkillSecurity are ignored")
	}
	return card, nil
}

// builtCard builds the card for cfg.Agent and appends a copy of its A2A 1.0
// interface with version 0.3: a2a-go writes the top-level "url" that 0.3
// clients read only from an interface of that version.
func (cfg *Config) builtCard(ctx context.Context, prefix string) (*a2a.AgentCard, error) {
	b, err := adka2a.NewAgentCardBuilder(adka2a.AgentCardBuilderConfig{
		Agent:                cfg.Agent,
		RPCURL:               cfg.advertisedURL(prefix),
		SecuritySchemes:      cfg.SecuritySchemes,
		DefaultSkillSecurity: cfg.DefaultSkillSecurity,
		Logger:               cfg.Logger,
	})
	if err != nil {
		return nil, fmt.Errorf("a2aserve: %w", err)
	}
	card, err := b.Build(ctx)
	if err != nil {
		return nil, fmt.Errorf("a2aserve: %w", err)
	}
	compat := *card.SupportedInterfaces[0]
	compat.ProtocolVersion = a2av0.Version
	card.SupportedInterfaces = append(card.SupportedInterfaces, &compat)
	return card, nil
}

// requiredCardFields are the keys, other than "url" or
// "supportedInterfaces", that a card file must hold with a non-null value in
// both forms: the fields without a default of the reference SDK's AgentCard
// model.
var requiredCardFields = [...]string{"name", "description", "version", "capabilities", "defaultInputModes", "defaultOutputModes", "skills"}

// endpointField names the entry of the missing-field list for a file with
// neither "url" (the 0.3 form) nor "supportedInterfaces" (the 1.0 form).
const endpointField = "url or supportedInterfaces"

// loadAgentCard reads the card file at path in the A2A 0.3 or 1.0 form. A
// 0.3-form file (one with a non-null "url") gets the reference SDK's default
// preferredTransport "JSONRPC" when it has none, and its interfaces of
// version "0.3.x" are read as a2av0.Version, so a2a-go writes the file's url
// back to 0.3 clients. A 1.0-form file is parsed as given. Every error
// starts with "Failed to load agent card from <path>: ".
func loadAgentCard(path string) (*a2a.AgentCard, error) {
	card, err := parseCardFile(path)
	if err != nil {
		return nil, fmt.Errorf("Failed to load agent card from %s: %w", path, err) //nolint:staticcheck // ST1005: callers see the text, and tests compare it.
	}
	return card, nil
}

// parseCardFile does the work of loadAgentCard and returns the cause of a
// failure without the path prefix.
func parseCardFile(path string) (*a2a.AgentCard, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return nil, err
	}
	if missing := missingCardFields(fields); len(missing) > 0 {
		return nil, errors.New("missing required fields: " + strings.Join(missing, ", "))
	}
	form03 := present(fields, "url")
	if form03 && !present(fields, "preferredTransport") {
		fields["preferredTransport"] = json.RawMessage(`"JSONRPC"`)
	}
	data, err = json.Marshal(fields)
	if err != nil {
		return nil, err
	}
	card, err := a2av0.NewAgentCardParser()(data)
	if err != nil {
		return nil, err
	}
	if form03 {
		for _, iface := range card.SupportedInterfaces {
			if strings.HasPrefix(string(iface.ProtocolVersion), "0.3.") {
				iface.ProtocolVersion = a2av0.Version
			}
		}
	}
	return card, nil
}

// missingCardFields returns the required entries fields lacks, in the order
// of the reference SDK's AgentCard model, with the endpoint alternative after
// "description". A nil map (the file "null") lacks every entry.
func missingCardFields(fields map[string]json.RawMessage) []string {
	var missing []string
	for _, k := range requiredCardFields {
		if !present(fields, k) {
			missing = append(missing, k)
		}
		if k == "description" && !present(fields, "url") && !present(fields, "supportedInterfaces") {
			missing = append(missing, endpointField)
		}
	}
	return missing
}

// present reports whether fields holds key with a value other than null.
func present(fields map[string]json.RawMessage, key string) bool {
	v, ok := fields[key]
	return ok && string(v) != "null"
}
