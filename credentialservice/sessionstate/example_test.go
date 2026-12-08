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

package sessionstate_test

import (
	"context"
	"encoding/json"
	"fmt"
	"iter"
	"log"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/credentialservice/sessionstate"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
	"google.golang.org/adk/v2/tool/toolauth"
)

// A runner whose credential service keeps credentials in the session state.
// Tool sign_in saves the credential a sign-in produced with
// agent.SaveCredential; tool whoami loads it with agent.LoadCredential. The
// session state holds the credential without the agent's OAuth2 client
// secret, and the load puts back the secret of the auth config.
func ExampleNew() {
	// The auth config of the tools. RawAuthCredential holds the OAuth2
	// client the agent is registered as, with its secret.
	cfg := &toolauth.Config{
		AuthScheme: toolauth.Scheme{Type: toolauth.SchemeTypeOAuth2},
		RawAuthCredential: &toolauth.Credential{
			AuthType: toolauth.CredentialTypeOAuth2,
			OAuth2:   &toolauth.OAuth2Auth{ClientID: "calendar-client", ClientSecret: "configured-secret"},
		},
	}

	signIn, err := functiontool.New(functiontool.Config{Name: "sign_in", Description: "Signs the user in."},
		func(ctx agent.Context, _ struct{}) (map[string]any, error) {
			// A real tool obtains the tokens here, from the OAuth2 flow.
			signedIn := *cfg
			signedIn.ExchangedAuthCredential = &toolauth.Credential{
				AuthType: toolauth.CredentialTypeOAuth2,
				OAuth2: &toolauth.OAuth2Auth{
					ClientID:     "calendar-client",
					ClientSecret: "exchanged-secret",
					AccessToken:  "access-token-1",
				},
			}
			if err := agent.SaveCredential(ctx, &signedIn); err != nil {
				return nil, err
			}
			return map[string]any{"signed_in": true}, nil
		})
	if err != nil {
		log.Fatal(err)
	}
	whoami, err := functiontool.New(functiontool.Config{Name: "whoami", Description: "Reports the user's credential."},
		func(ctx agent.Context, _ struct{}) (map[string]any, error) {
			cred, err := agent.LoadCredential(ctx, cfg)
			if err != nil {
				return nil, err
			}
			if cred == nil {
				return map[string]any{"credential": "none"}, nil
			}
			// The response is a session event, so it reports whether the
			// secret was put back instead of carrying the secret.
			return map[string]any{
				"access_token":    cred.OAuth2.AccessToken,
				"secret_restored": cred.OAuth2.ClientSecret == "configured-secret",
			}, nil
		})
	if err != nil {
		log.Fatal(err)
	}

	// A scripted model stands in for Gemini: it calls sign_in, then whoami,
	// then answers.
	m := &scriptedModel{replies: []*genai.Content{
		genai.NewContentFromFunctionCall("sign_in", map[string]any{}, genai.RoleModel),
		genai.NewContentFromFunctionCall("whoami", map[string]any{}, genai.RoleModel),
		genai.NewContentFromText("Done.", genai.RoleModel),
	}}
	a, err := llmagent.New(llmagent.Config{Name: "calendar_agent", Model: m, Tools: []tool.Tool{signIn, whoami}})
	if err != nil {
		log.Fatal(err)
	}
	sessions := session.InMemoryService()
	r, err := runner.New(runner.Config{
		AppName:           "calendar",
		Agent:             a,
		SessionService:    sessions,
		CredentialService: sessionstate.New(),
		AutoCreateSession: true,
	})
	if err != nil {
		log.Fatal(err)
	}

	ctx := context.Background()
	msg := genai.NewContentFromText("Who am I?", genai.RoleUser)
	for ev, err := range r.Run(ctx, "user-1", "session-1", msg, agent.RunConfig{}) {
		if err != nil {
			log.Fatal(err)
		}
		for _, p := range ev.Content.Parts {
			if p.FunctionResponse != nil && p.FunctionResponse.Name == "whoami" {
				resp := p.FunctionResponse.Response
				fmt.Println("access token:", resp["access_token"])
				fmt.Println("client secret restored:", resp["secret_restored"])
			}
		}
	}

	// The credential is in the state of the session, under the key of the
	// auth config, without the secret it was saved with.
	got, err := sessions.Get(ctx, &session.GetRequest{AppName: "calendar", UserID: "user-1", SessionID: "session-1"})
	if err != nil {
		log.Fatal(err)
	}
	key, err := cfg.Key()
	if err != nil {
		log.Fatal(err)
	}
	stored, err := got.Session.State().Get(key)
	if err != nil {
		log.Fatal(err)
	}
	data, err := json.Marshal(stored)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("secret in session state:", strings.Contains(string(data), "exchanged-secret"))
	// Output:
	// access token: access-token-1
	// client secret restored: true
	// secret in session state: false
}

// scriptedModel answers each request with the next of its replies.
type scriptedModel struct {
	replies []*genai.Content
}

func (m *scriptedModel) Name() string { return "scripted" }

func (m *scriptedModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *scriptedModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		if len(m.replies) == 0 {
			yield(nil, fmt.Errorf("scripted model has no reply left"))
			return
		}
		reply := m.replies[0]
		m.replies = m.replies[1:]
		yield(&model.LLMResponse{Content: reply, FinishReason: genai.FinishReasonStop}, nil)
	}
}
