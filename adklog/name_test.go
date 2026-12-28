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

package adklog

import (
	"runtime"
	"testing"
)

func TestPackagePath(t *testing.T) {
	for function, want := range map[string]string{
		"google.golang.org/adk/v2/runner.(*Runner).Run.func1":          "google.golang.org/adk/v2/runner",
		"google.golang.org/adk/v2/internal/llminternal.(*Flow).runOne": "google.golang.org/adk/v2/internal/llminternal",
		"google.golang.org/adk/v2.init":                                "google.golang.org/adk/v2",
		"github.com/example/tools/weather.Lookup":                      "github.com/example/tools/weather",
		"main.main": "main",
	} {
		if got := packagePath(function); got != want {
			t.Errorf("packagePath(%q) = %q, want %q", function, got, want)
		}
	}
}

func TestLoggerNameShortensADK(t *testing.T) {
	// The PC of a function in this package stands in for an ADK call site.
	pc := pcOf(t)
	if got, want := loggerName(pc), "adk.adklog"; got != want {
		t.Errorf("loggerName = %q, want %q", got, want)
	}
	if got := loggerName(0); got != "" {
		t.Errorf("loggerName(0) = %q, want empty", got)
	}
}

func pcOf(t *testing.T) uintptr {
	t.Helper()
	var pcs [1]uintptr
	runtime.Callers(1, pcs[:])
	return pcs[0]
}
