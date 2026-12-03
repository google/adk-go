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

package console

import (
	"os"
	"os/signal"
	"syscall"
	"testing"
)

// Ctrl-Z at the prompt must not suspend the console: where the kernel discards
// the stop signal, nothing would ever resume it.
func TestEditedInputIgnoresCtrlZ(t *testing.T) {
	// Catch SIGTSTP so that, if the console does send it, this test fails
	// instead of stopping the test binary.
	tstp := make(chan os.Signal, 1)
	signal.Notify(tstp, syscall.SIGTSTP)
	defer signal.Stop(tstp)

	ft := newFakeTerminal(t)
	in := newEditedInput(t, ft)
	// Runs before the input is closed. If readline did suspend, it waits for
	// SIGCONT, and closing the input would wait for it forever.
	t.Cleanup(func() {
		if p, err := os.FindProcess(os.Getpid()); err == nil {
			_ = p.Signal(syscall.SIGCONT)
		}
	})
	ft.press(t, "ab\x1acd\r")

	got, err := nextLine(t, in)
	if err != nil || got != "abcd" {
		t.Errorf("nextLine() = %q, %v, want %q, nil", got, err, "abcd")
	}
	select {
	case <-tstp:
		t.Error("Ctrl-Z sent SIGTSTP")
	default:
	}
}
