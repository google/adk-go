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

package functiontool_test

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"log"
	"strings"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// A function tool drops an argument its struct does not declare, and answers a
// call that lacks a required argument with an error result the model sees,
// without running the handler. Both calls below come in one model turn, and
// the function response event holds their responses in call order.
func ExampleNew_arguments() {
	type weatherArgs struct {
		City string `json:"city"`
	}
	type weatherReport struct {
		Report string `json:"report"`
	}
	weather, err := functiontool.New(functiontool.Config{Name: "get_weather", Description: "Returns the weather in a city."},
		func(_ agent.Context, args weatherArgs) (weatherReport, error) {
			return weatherReport{Report: "Sunny in " + args.City + "."}, nil
		})
	if err != nil {
		log.Fatal(err)
	}

	r := argsExampleRunner(weather,
		&genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
			// "units" is not a field of weatherArgs, so the tool drops it.
			{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "get_weather", Args: map[string]any{"city": "Paris", "units": "celsius"}}},
			// "city" is required (its json tag has no omitempty) and missing.
			{FunctionCall: &genai.FunctionCall{ID: "c2", Name: "get_weather", Args: map[string]any{}}},
		}},
		genai.NewContentFromText("It is sunny in Paris.", genai.RoleModel),
	)
	argsPrintRun(r.Run(context.Background(), "user", "s1", genai.NewContentFromText("Weather in Paris?", genai.RoleUser), agent.RunConfig{}))

	// Output:
	// assistant calls get_weather map[city:Paris units:celsius]
	// assistant calls get_weather map[]
	// response c1: map[report:Sunny in Paris.]
	// response c2: error: Invoking `get_weather()` failed as the following mandatory input parameters are not present:
	// assistant: It is sunny in Paris.
}

// argsExampleRunner returns a runner for an LLM agent named assistant with one
// tool, whose model answers with turns, one per request.
func argsExampleRunner(t tool.Tool, turns ...*genai.Content) *runner.Runner {
	a, err := llmagent.New(llmagent.Config{Name: "assistant", Model: &argsExampleModel{turns: turns}, Tools: []tool.Tool{t}})
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.Config{AppName: "shop", Agent: a, SessionService: session.InMemoryService(), AutoCreateSession: true})
	if err != nil {
		log.Fatal(err)
	}
	return r
}

// argsExampleModel is a model that answers each request with the next of its
// scripted turns.
type argsExampleModel struct{ turns []*genai.Content }

func (m *argsExampleModel) Name() string { return "scripted" }

func (m *argsExampleModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *argsExampleModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		if len(m.turns) == 0 {
			yield(nil, errors.New("script exhausted"))
			return
		}
		turn := m.turns[0]
		m.turns = m.turns[1:]
		yield(&model.LLMResponse{Content: turn, FinishReason: genai.FinishReasonStop}, nil)
	}
}

// argsPrintRun prints the function calls, function responses and texts of a run.
// Of an error result it prints the first line.
func argsPrintRun(events iter.Seq2[*session.Event, error]) {
	for ev, err := range events {
		if err != nil {
			fmt.Println("error:", err)
			return
		}
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			switch {
			case p.FunctionCall != nil:
				fmt.Printf("%s calls %s %v\n", ev.Author, p.FunctionCall.Name, p.FunctionCall.Args)
			case p.FunctionResponse != nil:
				if e, ok := p.FunctionResponse.Response["error"].(string); ok {
					first, _, _ := strings.Cut(e, "\n")
					fmt.Printf("response %s: error: %s\n", p.FunctionResponse.ID, first)
					continue
				}
				fmt.Printf("response %s: %v\n", p.FunctionResponse.ID, p.FunctionResponse.Response)
			case p.Text != "":
				fmt.Printf("%s: %s\n", ev.Author, p.Text)
			}
		}
	}
}
