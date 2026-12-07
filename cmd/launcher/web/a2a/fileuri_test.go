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

package a2a

import (
	"iter"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	a2acore "github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2aclient"
	"github.com/a2aproject/a2a-go/v2/a2aclient/agentcard"
	"github.com/gorilla/mux"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/session"
)

func TestParseFileURIPrefixes(t *testing.T) {
	for _, value := range []string{"", " ", "\t"} {
		policy, err := parseFileURIPrefixes(value)
		if err != nil || policy != nil {
			t.Errorf("parseFileURIPrefixes(%q) = %v, %v, want nil, nil", value, policy, err)
		}
	}
	for _, value := range []string{",", " , ", ",,"} {
		if _, err := parseFileURIPrefixes(value); err == nil || !strings.Contains(err.Error(), "a2a_file_uri_prefixes") {
			t.Errorf("parseFileURIPrefixes(%q) error = %v, want one naming the flag", value, err)
		}
	}

	policy, err := parseFileURIPrefixes(" gs://shared-docs/public/ ,https://files.example.com/a/")
	if err != nil {
		t.Fatalf("parseFileURIPrefixes() error = %v", err)
	}
	for uri, want := range map[string]bool{
		"gs://shared-docs/public/x.pdf":     true,
		"https://files.example.com/a/x.pdf": true,
		"gs://shared-docs/private/x.pdf":    false,
	} {
		in := &genai.Part{FileData: &genai.FileData{FileURI: uri}}
		if got := policy.CheckPart(t.Context(), in) == in; got != want {
			t.Errorf("policy admits %q = %v, want %v", uri, got, want)
		}
	}

	// An empty entry keeps its place, so the error names the bad entry.
	if _, err := parseFileURIPrefixes("gs://shared-docs/public/,,gs://shared-docs/other/"); err == nil {
		t.Error("parseFileURIPrefixes() accepted an empty entry")
	} else if !strings.Contains(err.Error(), "index 1 ") {
		t.Errorf("parseFileURIPrefixes() error %q does not name entry 1", err)
	}
	if _, err := parseFileURIPrefixes("gs://shared-docs/public/,gs://shared-docs/no-slash"); err == nil {
		t.Error("parseFileURIPrefixes() accepted a prefix without a trailing /")
	} else if !strings.Contains(err.Error(), "a2a_file_uri_prefixes") {
		t.Errorf("parseFileURIPrefixes() error %q does not name the flag", err)
	}
}

func TestA2ALauncher_InvalidFileURIPrefixesFlag(t *testing.T) {
	agnt, err := agent.New(agent.Config{
		Name: "files",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, value := range []string{"gs://bucket/no-slash", ","} {
		l := NewLauncher()
		if _, err := l.Parse([]string{"--a2a_agent_url", "http://localhost:8080", "--a2a_file_uri_prefixes", value}); err != nil {
			t.Fatalf("Parse(%q) error = %v", value, err)
		}
		config := &launcher.Config{AgentLoader: agent.NewSingleLoader(agnt), SessionService: session.InMemoryService()}
		if err := l.SetupSubrouters(mux.NewRouter(), config); err == nil {
			t.Errorf("SetupSubrouters() with -a2a_file_uri_prefixes=%q succeeded, want an error", value)
		}
	}
}

func TestA2ALauncher_FileURIPrefixesFlag(t *testing.T) {
	t.Setenv("ADK_A2A_ALLOW_ALL_FILE_URIS", "")
	router := mux.NewRouter()
	server := httptest.NewServer(router)
	t.Cleanup(server.Close)

	l := NewLauncher()
	if _, err := l.Parse([]string{"--a2a_agent_url", server.URL, "--a2a_file_uri_prefixes", "gs://shared-docs/public/"}); err != nil {
		t.Fatalf("Parse() error = %v", err)
	}
	var mu sync.Mutex
	var got []*genai.Part
	agnt, err := agent.New(agent.Config{
		Name: "files",
		Run: func(ic agent.InvocationContext) iter.Seq2[*session.Event, error] {
			mu.Lock()
			got = ic.UserContent().Parts
			mu.Unlock()
			return func(yield func(*session.Event, error) bool) {}
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	config := &launcher.Config{AgentLoader: agent.NewSingleLoader(agnt), SessionService: session.InMemoryService()}
	if err := l.SetupSubrouters(router, config); err != nil {
		t.Fatalf("SetupSubrouters() error = %v", err)
	}

	card, err := agentcard.DefaultResolver.Resolve(t.Context(), server.URL)
	if err != nil {
		t.Fatalf("Resolve() error = %v", err)
	}
	client, err := a2aclient.NewFromCard(t.Context(), card)
	if err != nil {
		t.Fatalf("NewFromCard() error = %v", err)
	}
	if _, err := client.SendMessage(t.Context(), &a2acore.SendMessageRequest{Message: a2acore.NewMessage(a2acore.MessageRoleUser,
		a2acore.NewFileURLPart("gs://shared-docs/public/a.pdf", "application/pdf"),
		a2acore.NewFileURLPart("gs://shared-docs/private/b.pdf", "application/pdf"),
	)}); err != nil {
		t.Fatalf("SendMessage() error = %v", err)
	}

	mu.Lock()
	defer mu.Unlock()
	if len(got) != 2 {
		t.Fatalf("agent got %d parts, want 2", len(got))
	}
	if got[0].FileData == nil || got[0].FileData.FileURI != "gs://shared-docs/public/a.pdf" {
		t.Errorf("first part = %+v, want the admitted file", got[0])
	}
	if want := `[A2A file reference not loaded: name="", mime="application/pdf"]`; got[1].FileData != nil || got[1].Text != want {
		t.Errorf("second part = %+v, want the placeholder", got[1])
	}
}
