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

package remoteagent_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"

	"github.com/a2aproject/a2a-go/v2/a2a"

	"google.golang.org/adk/v2/agent/remoteagent/v2"
)

func ExampleNewAgentCardProvider() {
	// A peer on a loopback address publishes its card at the well-known path.
	// The card names an interface on the peer's own origin, so it passes the
	// provider's checks and an agent can send to it.
	var requests int
	server := httptest.NewUnstartedServer(nil)
	base := "http://" + server.Listener.Addr().String()
	server.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		_ = json.NewEncoder(w).Encode(&a2a.AgentCard{
			Name:                "currency_agent",
			Description:         "Converts currencies",
			SupportedInterfaces: []*a2a.AgentInterface{a2a.NewAgentInterface(base+"/invoke", a2a.TransportProtocolJSONRPC)},
		})
	})
	server.Start()
	defer server.Close()

	ctx := context.Background()
	provider := remoteagent.NewAgentCardProvider(server.URL)
	card, err := provider(ctx)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Println(card.Name, "-", card.Description)

	// The provider keeps the card: a second call makes no request.
	again, _ := provider(ctx)
	fmt.Println("same name:", again.Name == card.Name, "requests:", requests)

	// A plain-http source on a public host is refused before any request.
	_, err = remoteagent.NewAgentCardProvider("http://agents.example.com/agent.json?api_key=SECRET")(ctx)
	fmt.Println(errors.Is(err, remoteagent.ErrUntrustedCardInterface))
	fmt.Println(err)

	// The provider is passed to the agent, which resolves the card when it runs.
	if _, err := remoteagent.NewA2A(remoteagent.A2AConfig{Name: "currency_agent", AgentCardProvider: provider}); err != nil {
		fmt.Println("error:", err)
	}

	// Output:
	// currency_agent - Converts currencies
	// same name: true requests: 1
	// true
	// untrusted agent card interface: Agent card URL must use https, or http on a loopback host: http://agents.example.com/agent.json
}
