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

package environment_test

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"path/filepath"

	"google.golang.org/adk/v2/environment"
)

func ExampleNewLocal() {
	ctx := context.Background()
	env := environment.NewLocal(environment.LocalConfig{})
	defer func() {
		if err := env.Close(); err != nil {
			log.Fatal(err)
		}
	}()

	_, err := env.WorkingDir()
	fmt.Println("before init:", errors.Is(err, environment.ErrNotInitialized))

	if err := env.Initialize(ctx); err != nil {
		log.Fatal(err)
	}
	fmt.Println("initialized:", env.IsInitialized())

	if err := env.WriteFile(ctx, "notes/hello.txt", []byte("hello workspace")); err != nil {
		log.Fatal(err)
	}
	data, err := env.ReadFile(ctx, "notes/hello.txt")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("content:", string(data))

	_, err = env.ReadFile(ctx, "../outside.txt")
	fmt.Println("escape blocked:", errors.Is(err, environment.ErrPathEscapes))

	if err := env.Close(); err != nil {
		log.Fatal(err)
	}
	fmt.Println("after close:", env.IsInitialized())
	// Output:
	// before init: true
	// initialized: true
	// content: hello workspace
	// escape blocked: true
	// after close: false
}

// A working directory named in LocalConfig is created by Initialize when it is
// missing and stays on disk after Close, with the files the agent wrote, so a
// later run can read them.
func ExampleLocalConfig() {
	ctx := context.Background()
	parent, err := os.MkdirTemp("", "example")
	if err != nil {
		log.Fatal(err)
	}
	defer func() {
		if err := os.RemoveAll(parent); err != nil {
			log.Fatal(err)
		}
	}()
	dir := filepath.Join(parent, "workspace")

	env := environment.NewLocal(environment.LocalConfig{WorkingDir: dir})
	if err := env.Initialize(ctx); err != nil {
		log.Fatal(err)
	}
	if err := env.WriteFile(ctx, "report.txt", []byte("done")); err != nil {
		log.Fatal(err)
	}
	if err := env.Close(); err != nil {
		log.Fatal(err)
	}

	data, err := os.ReadFile(filepath.Join(dir, "report.txt"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("after close:", string(data))
	// Output:
	// after close: done
}
