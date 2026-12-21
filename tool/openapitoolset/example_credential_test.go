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

package openapitoolset_test

import (
	"context"
	"fmt"
	"iter"
	"log"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/openapitoolset"
	"google.golang.org/adk/v2/tool/toolauth"
)

// callingModel stands in for a real model: it calls the tool "list_events"
// when the last content of the request is the user's text, and otherwise
// replies "done".
type callingModel struct{}

func (callingModel) Name() string { return "scripted" }

func (callingModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (callingModel) GenerateContent(_ context.Context, req *model.LLMRequest, _ bool) iter.Seq2[*model.LLMResponse, error] {
	reply := genai.NewContentFromText("done", genai.RoleModel)
	if last := req.Contents[len(req.Contents)-1]; last.Role == genai.RoleUser && last.Parts[0].Text != "" {
		reply = genai.NewContentFromFunctionCall("list_events", map[string]any{}, genai.RoleModel)
	}
	return func(yield func(*model.LLMResponse, error) bool) {
		yield(&model.LLMResponse{Content: reply}, nil)
	}
}

// A tool whose OAuth2 client has no access token yet asks the client for a
// credential instead of calling the API. The model gets a pending result, and
// ADK yields an adk_request_credential call after it and ends the
// invocation; the client answers that call as for any tool that asks for a
// credential.
func ExampleRESTAPITool_Run_credentialRequest() {
	ctx := context.Background()
	calendar, err := openapitoolset.NewTool(openapitoolset.ToolConfig{
		Name:      "list_events",
		Endpoint:  openapitoolset.Endpoint{BaseURL: "https://calendar.example", Path: "/events", Method: "get"},
		Operation: map[string]any{},
		AuthScheme: &toolauth.Scheme{
			Type: toolauth.SchemeTypeOAuth2,
			Flows: &toolauth.OAuthFlows{AuthorizationCode: &toolauth.OAuthFlow{
				AuthorizationURL: "https://auth.example/authorize",
				TokenURL:         "https://auth.example/token",
				Scopes:           map[string]string{"calendar.read": "Read your calendar"},
			}},
		},
		AuthCredential: &toolauth.Credential{
			AuthType: toolauth.CredentialTypeOAuth2,
			OAuth2:   &toolauth.OAuth2Auth{ClientID: "YOUR_CLIENT_ID", ClientSecret: "YOUR_CLIENT_SECRET"},
		},
	})
	if err != nil {
		log.Fatal(err)
	}
	a, err := llmagent.New(llmagent.Config{Name: "assistant", Model: callingModel{}, Tools: []tool.Tool{calendar}})
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.Config{AppName: "app", Agent: a, SessionService: session.InMemoryService(), AutoCreateSession: true})
	if err != nil {
		log.Fatal(err)
	}

	msg := genai.NewContentFromText("What is on my calendar?", genai.RoleUser)
	for ev, err := range r.Run(ctx, "user", "session", msg, agent.RunConfig{}) {
		if err != nil {
			log.Fatal(err)
		}
		for _, p := range ev.Content.Parts {
			switch {
			case p.FunctionCall != nil:
				fmt.Println("call:", p.FunctionCall.Name)
			case p.FunctionResponse != nil:
				fmt.Println("response:", p.FunctionResponse.Response)
			case p.Text != "":
				fmt.Println("text:", p.Text)
			}
		}
	}
	// Output:
	// call: list_events
	// response: map[message:Needs your authorization to access your data. pending:true]
	// call: adk_request_credential
}
