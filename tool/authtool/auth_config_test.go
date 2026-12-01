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

package authtool_test

import (
	"testing"

	"github.com/google/go-cmp/cmp"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/authtool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/toolauth"
)

// authConfigHolder is how a caller outside the package reaches the auth config
// of a tool New or NewBaseTool built.
type authConfigHolder interface {
	AuthConfig() *toolauth.Config
}

type authConfigArgs struct {
	A string `json:"a"`
}

func newAuthConfigTool(t *testing.T, cfg *toolauth.Config) tool.Tool {
	t.Helper()
	tl, err := authtool.New(authtool.Config{Config: functiontool.Config{Name: "fetch", Description: "Fetches."}, AuthConfig: cfg},
		func(agent.Context, authConfigArgs, *toolauth.Credential, error) (map[string]any, error) {
			return nil, nil
		})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	return tl
}

func newAuthConfigBaseTool(t *testing.T, cfg *toolauth.Config) tool.Tool {
	t.Helper()
	tl, err := authtool.NewBaseTool(authtool.Config{
		Config:     functiontool.Config{Name: "fetch", Description: "Fetches.", InputSchema: toolSchema()},
		AuthConfig: cfg,
	}, &toolBaseHandler{})
	if err != nil {
		t.Fatalf("NewBaseTool() error = %v", err)
	}
	return tl
}

// Fails if AuthConfig returns nil for a tool built with a config, returns
// another config than the one the tool was built with, or returns a config for
// a tool that has no auth scheme.
func TestAuthTool_AuthConfig(t *testing.T) {
	zeroScheme := &toolauth.Config{
		RawAuthCredential: &toolauth.Credential{AuthType: toolauth.CredentialTypeAPIKey, APIKey: "test-api-key-1"},
		CredentialKey:     "key-1",
	}
	for _, tc := range []struct {
		name  string
		build func(t *testing.T, cfg *toolauth.Config) tool.Tool
		cfg   *toolauth.Config
		want  *toolauth.Config
	}{
		{name: "New with a config", build: newAuthConfigTool, cfg: apiKeyConfig(), want: apiKeyConfig()},
		{name: "NewBaseTool with a config", build: newAuthConfigBaseTool, cfg: apiKeyConfig(), want: apiKeyConfig()},
		{name: "New with a nil config", build: newAuthConfigTool, cfg: nil, want: nil},
		{name: "NewBaseTool with a nil config", build: newAuthConfigBaseTool, cfg: nil, want: nil},
		{name: "New with a zero scheme", build: newAuthConfigTool, cfg: zeroScheme, want: nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tl := tc.build(t, tc.cfg)

			holder, ok := tl.(authConfigHolder)
			if !ok {
				t.Fatalf("%T has no AuthConfig() *toolauth.Config method", tl)
			}
			if diff := cmp.Diff(tc.want, holder.AuthConfig()); diff != "" {
				t.Errorf("AuthConfig() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
