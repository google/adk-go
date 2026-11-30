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

package toolargsmatcher_test

import (
	"context"
	"fmt"
	"log"

	"google.golang.org/adk/v2/tool/toolargsmatcher"
)

func ExampleToolArgsMatcher_Match() {
	amount, err := toolargsmatcher.NewNumeric(0.01)
	if err != nil {
		log.Fatal(err)
	}
	m := toolargsmatcher.ToolArgsMatcher{
		PerArgMatchers: map[string]toolargsmatcher.ArgMatcher{
			"city":       toolargsmatcher.Casefold(),
			"amount":     amount,
			"request_id": toolargsmatcher.Ignore(),
		},
	}
	expected := map[string]any{"city": "Paris", "amount": 10.0, "request_id": ""}
	actual := map[string]any{"city": " paris ", "amount": 10.004, "request_id": "r-17", "note": "extra arguments are allowed"}

	result, err := m.Match(context.Background(), "book_hotel", expected, actual, false)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("matched:", result.Matched, "score:", result.Score)

	actual["city"] = "Lyon"
	result, err = m.Match(context.Background(), "book_hotel", expected, actual, false)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("matched: %v score: %.2f city: %v\n", result.Matched, result.Score, result.PerArg["city"].Matched)
	// Output:
	// matched: true score: 1
	// matched: false score: 0.67 city: false
}
