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

//go:build unix

package environment_test

import (
	"context"
	"fmt"
	"log"
	"time"

	"google.golang.org/adk/v2/environment"
)

// Execute runs a shell command in the working directory, with
// LocalConfig.EnvVars added to the environment of the agent process. A
// command that exits non-zero is a result, not an error.
func ExampleLocalEnvironment_Execute() {
	ctx := context.Background()
	env := environment.NewLocal(environment.LocalConfig{
		EnvVars: map[string]string{"APP_ENV": "test"},
	})
	defer func() {
		if err := env.Close(); err != nil {
			log.Fatal(err)
		}
	}()
	if err := env.Initialize(ctx); err != nil {
		log.Fatal(err)
	}

	res, err := env.Execute(ctx, `echo "env=$APP_ENV"; echo oops >&2; exit 3`, new(5*time.Second))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("exit code:", res.ExitCode)
	fmt.Printf("stdout: %q\n", res.Stdout)
	fmt.Printf("stderr: %q\n", res.Stderr)
	fmt.Println("timed out:", res.TimedOut)
	// Output:
	// exit code: 3
	// stdout: "env=test\n"
	// stderr: "oops\n"
	// timed out: false
}

// When the timeout expires, Execute terminates the command and its process
// group and still returns a result, with TimedOut set. A nil timeout means no
// limit.
func ExampleLocalEnvironment_Execute_timeout() {
	ctx := context.Background()
	env := environment.NewLocal(environment.LocalConfig{})
	defer func() {
		if err := env.Close(); err != nil {
			log.Fatal(err)
		}
	}()
	if err := env.Initialize(ctx); err != nil {
		log.Fatal(err)
	}

	res, err := env.Execute(ctx, "sleep 30", new(100*time.Millisecond))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println("timed out:", res.TimedOut)

	res, err = env.Execute(ctx, "echo finished", nil)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("no limit: %q timed out: %v\n", res.Stdout, res.TimedOut)
	// Output:
	// timed out: true
	// no limit: "finished\n" timed out: false
}
