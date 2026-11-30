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

package environment

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"maps"
	"os"
	"os/exec"
	"slices"
	"sync"
	"time"

	"google.golang.org/adk/v2/internal/utils"
)

const terminateGrace = 5 * time.Second

type shellRun struct {
	cmd            *exec.Cmd
	outR, errR     *os.File
	stdout, stderr bytes.Buffer
	readersDone    chan struct{}
	waited         chan struct{}
	reaping        bool
}

func runShell(ctx context.Context, workingDir string, envVars map[string]string, command string, timeout *time.Duration) (ExecutionResult, error) {
	cmd := shellCommand(command)
	cmd.Dir = workingDir
	env := os.Environ()
	for _, k := range slices.Sorted(maps.Keys(envVars)) {
		env = append(env, k+"="+envVars[k])
	}
	cmd.Env = env
	startSession(cmd)

	outR, outW, err := os.Pipe()
	if err != nil {
		return ExecutionResult{}, fmt.Errorf("local environment: create pipe: %w", err)
	}
	errR, errW, err := os.Pipe()
	if err != nil {
		closeFiles(outR, outW)
		return ExecutionResult{}, fmt.Errorf("local environment: create pipe: %w", err)
	}
	cmd.Stdout = outW
	cmd.Stderr = errW
	if err := cmd.Start(); err != nil {
		closeFiles(outR, outW, errR, errW)
		return ExecutionResult{}, fmt.Errorf("local environment: start command: %w", err)
	}
	closeFiles(outW, errW)

	x := &shellRun{
		cmd:         cmd,
		outR:        outR,
		errR:        errR,
		readersDone: make(chan struct{}),
		waited:      make(chan struct{}),
	}
	defer x.closePipes()

	var readers sync.WaitGroup
	readers.Go(func() { _, _ = io.Copy(&x.stdout, outR) })
	readers.Go(func() { _, _ = io.Copy(&x.stderr, errR) })
	go func() {
		readers.Wait()
		close(x.readersDone)
	}()

	var (
		runCtx context.Context
		cancel context.CancelFunc
	)
	if timeout != nil {
		runCtx, cancel = context.WithTimeout(ctx, *timeout)
	} else {
		runCtx, cancel = context.WithCancel(ctx)
	}
	defer cancel()

	if runCtx.Err() == nil {
		select {
		case <-x.readersDone:
			x.startReaper()
			select {
			case <-x.waited:
				return ExecutionResult{
					ExitCode: exitCode(x.cmd.ProcessState),
					Stdout:   utils.DecodeUTF8(x.stdout.Bytes()),
					Stderr:   utils.DecodeUTF8(x.stderr.Bytes()),
					TimedOut: false,
				}, nil
			case <-runCtx.Done():
			}
		case <-runCtx.Done():
		}
	}

	return x.terminateProcessGroup(ctx)
}

func (x *shellRun) startReaper() {
	if x.reaping {
		return
	}
	x.reaping = true
	go func() {
		_ = x.cmd.Wait()
		close(x.waited)
	}()
}

func (x *shellRun) terminateProcessGroup(ctx context.Context) (ExecutionResult, error) {
	signalExecution(x.cmd, false)

	firstTimer := time.NewTimer(terminateGrace)
	defer firstTimer.Stop()
	done := x.awaitGrace(firstTimer.C)
	if !done {
		signalExecution(x.cmd, true)
		x.startReaper()
		secondTimer := time.NewTimer(terminateGrace)
		defer secondTimer.Stop()
		done = x.awaitBoth(secondTimer.C)
	}

	if ctx.Err() != nil {
		if !done {
			x.closePipes()
			<-x.readersDone
		}
		return ExecutionResult{}, fmt.Errorf("local environment: %w", ctx.Err())
	}

	if !done {
		x.closePipes()
		<-x.readersDone
		code := 0
		if isClosed(x.waited) {
			code = exitCode(x.cmd.ProcessState)
		}
		return ExecutionResult{
			ExitCode: code,
			Stdout:   "",
			Stderr:   "",
			TimedOut: true,
		}, nil
	}

	return ExecutionResult{
		ExitCode: exitCode(x.cmd.ProcessState),
		Stdout:   utils.DecodeUTF8(x.stdout.Bytes()),
		Stderr:   utils.DecodeUTF8(x.stderr.Bytes()),
		TimedOut: true,
	}, nil
}

// awaitGrace waits for pipes to drain before starting the process reaper so the
// session leader stays unreaped (pinning its PID/PGID against reuse) if the
// grace window expires while a descendant still holds the pipes open.
func (x *shellRun) awaitGrace(deadline <-chan time.Time) bool {
	if !x.reaping {
		select {
		case <-x.readersDone:
			x.startReaper()
		case <-deadline:
			return false
		}
	}
	return x.awaitBoth(deadline)
}

func (x *shellRun) awaitBoth(deadline <-chan time.Time) bool {
	for _, done := range []chan struct{}{x.waited, x.readersDone} {
		select {
		case <-done:
		case <-deadline:
			return false
		}
	}
	return true
}

func (x *shellRun) closePipes() {
	closeFiles(x.outR, x.errR)
}

func isClosed(ch chan struct{}) bool {
	select {
	case <-ch:
		return true
	default:
		return false
	}
}

func closeFiles(files ...*os.File) {
	for _, f := range files {
		_ = f.Close()
	}
}
