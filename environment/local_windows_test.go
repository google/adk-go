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

//go:build windows

package environment_test

import (
	"context"
	"testing"

	"google.golang.org/adk/v2/environment"
)

func TestLocalEnvironment_ExecuteQuotedCommandWindows(t *testing.T) {
	ctx := context.Background()
	env := environment.NewLocal(environment.LocalConfig{WorkingDir: t.TempDir()})
	if err := env.Initialize(ctx); err != nil {
		t.Fatalf("Initialize() = %v, want nil", err)
	}
	if err := env.WriteFile(ctx, "my notes.txt", []byte("hello")); err != nil {
		t.Fatalf("WriteFile() = %v, want nil", err)
	}

	res, err := env.Execute(ctx, `echo "hello world"`, nil)
	if err != nil {
		t.Fatalf("Execute(echo quoted) error = %v, want nil", err)
	}
	if want := (environment.ExecutionResult{ExitCode: 0, Stdout: "\"hello world\"\r\n"}); res != want {
		t.Errorf("Execute(echo quoted) = %+v, want %+v", res, want)
	}

	resType, err := env.Execute(ctx, `type "my notes.txt"`, nil)
	if err != nil {
		t.Fatalf("Execute(type quoted path) error = %v, want nil", err)
	}
	if want := (environment.ExecutionResult{ExitCode: 0, Stdout: "hello"}); resType != want {
		t.Errorf("Execute(type quoted path) = %+v, want %+v", resType, want)
	}
}
