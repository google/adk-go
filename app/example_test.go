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

package app_test

import (
	"errors"
	"fmt"
	"iter"
	"log"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/app"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/workflow"
)

// New validates the configuration once and returns an immutable App whose
// accessors report the root and the application-wide settings.
func ExampleNew() {
	weather, err := agent.New(agent.Config{
		Name: "weather",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) {}
		},
	})
	if err != nil {
		log.Fatal(err)
	}

	weatherApp, err := app.New(app.Config{Name: "weather_app", Agent: weather})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(weatherApp.Name(), weatherApp.Agent().Name(), weatherApp.Node() == nil, weatherApp.Resumable())

	// Output:
	// weather_app weather true false
}

// An application name starts with an ASCII letter and continues with ASCII
// letters, digits, underscores or hyphens. "user" is reserved for the end
// user's events; the check is case-sensitive, so "User" is allowed. Every
// error wraps ErrInvalidApp.
func ExampleValidateName() {
	for _, name := range []string{"weather_app", "billing-v2", "User", "user", "2fast", "my app", "app\n"} {
		err := app.ValidateName(name)
		fmt.Printf("%q valid=%t invalid_app=%t\n", name, err == nil, errors.Is(err, app.ErrInvalidApp))
	}

	// Output:
	// "weather_app" valid=true invalid_app=false
	// "billing-v2" valid=true invalid_app=false
	// "User" valid=true invalid_app=false
	// "user" valid=false invalid_app=true
	// "2fast" valid=false invalid_app=true
	// "my app" valid=false invalid_app=true
	// "app\n" valid=false invalid_app=true
}

// New refuses a configuration without a root, with both roots, or with a node
// root whose name is "user". Each error wraps ErrInvalidApp.
func ExampleNew_errors() {
	greeter, err := agent.New(agent.Config{
		Name: "greeter",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(func(*session.Event, error) bool) {}
		},
	})
	if err != nil {
		log.Fatal(err)
	}
	node := workflow.NewFunctionNode("greet", func(_ agent.Context, in string) (string, error) {
		return in, nil
	}, workflow.NodeConfig{})
	userNode := workflow.NewFunctionNode("user", func(_ agent.Context, in string) (string, error) {
		return in, nil
	}, workflow.NodeConfig{})

	for _, cfg := range []app.Config{
		{Name: "greeter_app"},
		{Name: "greeter_app", Agent: greeter, Node: node},
		{Name: "greeter_app", Node: userNode},
	} {
		_, err := app.New(cfg)
		fmt.Println(errors.Is(err, app.ErrInvalidApp), err)
	}

	// Output:
	// true invalid app configuration: root Agent or Node must be provided
	// true invalid app configuration: only one of Agent or Node may be provided
	// true invalid app configuration: node name cannot be "user": reserved for end-user input
}
