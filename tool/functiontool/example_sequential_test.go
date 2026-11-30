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

// The calls of one model turn run concurrently, and State does not order
// them. A tool whose calls read a key and write a value computed from it sets
// Sequential, so that each call starts after the earlier calls of its turn
// have returned and sees their writes. Without Sequential, two such calls can
// both read 0 and store 1.
func ExampleConfig_sequential() {
	type addArgs struct {
		Item string `json:"item"`
	}
	type addResult struct {
		Count int `json:"count"`
	}
	addToCart, err := functiontool.New(functiontool.Config{
		Name:        "add_to_cart",
		Description: "Adds an item to the cart and returns the number of items in it.",
		Sequential:  true,
	}, func(ctx agent.Context, _ addArgs) (addResult, error) {
		n := 0
		if v, err := ctx.State().Get("cart_count"); err == nil {
			n = v.(int)
		} else if !errors.Is(err, session.ErrStateKeyNotExist) {
			return addResult{}, err
		}
		n++
		if err := ctx.State().Set("cart_count", n); err != nil {
			return addResult{}, err
		}
		return addResult{Count: n}, nil
	})
	if err != nil {
		log.Fatal(err)
	}

	r := seqExampleRunner(addToCart,
		&genai.Content{Role: genai.RoleModel, Parts: []*genai.Part{
			{FunctionCall: &genai.FunctionCall{ID: "c1", Name: "add_to_cart", Args: map[string]any{"item": "apples"}}},
			{FunctionCall: &genai.FunctionCall{ID: "c2", Name: "add_to_cart", Args: map[string]any{"item": "pears"}}},
		}},
		genai.NewContentFromText("Your cart has 2 items.", genai.RoleModel),
	)
	seqPrintRun(r.Run(context.Background(), "user", "s1", genai.NewContentFromText("Add apples and pears.", genai.RoleUser), agent.RunConfig{}))

	// Output:
	// assistant calls add_to_cart map[item:apples]
	// assistant calls add_to_cart map[item:pears]
	// response c1: map[count:1]
	// response c2: map[count:2]
	// assistant: Your cart has 2 items.
}

// seqExampleRunner returns a runner for an LLM agent named assistant with one
// tool, whose model answers with turns, one per request.
func seqExampleRunner(t tool.Tool, turns ...*genai.Content) *runner.Runner {
	a, err := llmagent.New(llmagent.Config{Name: "assistant", Model: &seqExampleModel{turns: turns}, Tools: []tool.Tool{t}})
	if err != nil {
		log.Fatal(err)
	}
	r, err := runner.New(runner.Config{AppName: "shop", Agent: a, SessionService: session.InMemoryService(), AutoCreateSession: true})
	if err != nil {
		log.Fatal(err)
	}
	return r
}

// seqExampleModel is a model that answers each request with the next of its
// scripted turns.
type seqExampleModel struct{ turns []*genai.Content }

func (m *seqExampleModel) Name() string { return "scripted" }

func (m *seqExampleModel) Capabilities() model.Capabilities { return model.Capabilities{} }

func (m *seqExampleModel) GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error] {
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

// seqPrintRun prints the function calls, function responses and texts of a run.
// Of an error result it prints the first line.
func seqPrintRun(events iter.Seq2[*session.Event, error]) {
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
