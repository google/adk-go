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

package bashtool

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"os/exec"
	"sync"
	"syscall"
	"time"

	"google.golang.org/adk/v2/internal/utils"
)

const (
	noStdout = "<no stdout captured>"
	noStderr = "<no stderr captured>"

	// streamWait bounds the wait for the output streams after the timeout
	// kill. The kill closes the pipe ends of every process in the group at
	// once, so the bound matters only for a descendant that left the group
	// and still holds a pipe; the tool cannot find that process and leaves
	// it running.
	streamWait = time.Second
)

// execute runs argv as a new process in t.workspace, without a shell, with
// an empty standard input, in a new process group. It answers the completed,
// timed-out or failed result map; on every path it has killed the group,
// reaped the child and closed every pipe before it returns. When ctx is
// already done, it starts nothing and returns context.Cause(ctx); when ctx
// is done while the command runs, it kills the group, waits for the child
// and returns context.Cause(ctx) and no result.
func (t *bashTool) execute(ctx context.Context, argv []string) (map[string]any, error) {
	if ctx.Err() != nil {
		return nil, context.Cause(ctx)
	}
	// Every path closes all four pipe ends through these defers.
	outR, outW, err := os.Pipe()
	if err != nil {
		return failedResult(err), nil
	}
	defer closeFiles(outR, outW)
	errR, errW, err := os.Pipe()
	if err != nil {
		return failedResult(err), nil
	}
	defer closeFiles(errR, errW)

	// cmd.Stdin stays nil, so the command reads the null device and never
	// the standard input of the agent process.
	cmd := exec.Command(argv[0], argv[1:]...)
	cmd.Dir, cmd.Stdout, cmd.Stderr = t.workspace, outW, errW
	if err := launch(cmd); err != nil {
		return failedResult(err), nil
	}
	// The child holds its own copies of the write ends; the readers see end
	// of file once the last process holding one has closed it.
	closeFiles(outW, errW)
	r := readBoth(outR, errR)
	w := waitFor(cmd)

	if t.timeout == 0 {
		return t.timedOut(cmd, r, w, outR, errR), nil
	}
	var expired <-chan time.Time
	if t.timeout > 0 {
		timer := time.NewTimer(t.timeout)
		defer timer.Stop()
		expired = timer.C
	}
	streams, exit := r.done, w.done
	for streams != nil || exit != nil {
		select {
		case <-streams:
			streams = nil
		case <-exit:
			exit = nil
		case <-expired:
			return t.timedOut(cmd, r, w, outR, errR), nil
		case <-ctx.Done():
			killGroup(cmd.Process.Pid)
			<-w.done
			closeAfter(r, outR, errR, streamWait)
			return nil, context.Cause(ctx)
		}
	}
	killGroup(cmd.Process.Pid)
	if cmd.ProcessState == nil {
		return failedResult(w.err), nil
	}
	if r.err != nil {
		return failedResult(r.err), nil
	}
	return completedResult(&r.stdout, &r.stderr, cmd.ProcessState), nil
}

// timedOut kills the process group, waits for the child to be reaped, waits
// at most streamWait for the streams, and answers the timed-out result with
// the output read so far.
func (t *bashTool) timedOut(cmd *exec.Cmd, r *reads, w *waited, outR, errR *os.File) map[string]any {
	killGroup(cmd.Process.Pid)
	<-w.done
	closeAfter(r, outR, errR, streamWait)
	if cmd.ProcessState == nil {
		return failedResult(w.err)
	}
	return timedOutResult(t.timeout, &r.stdout, &r.stderr, cmd.ProcessState)
}

// waited reports the end of cmd.Wait for a started command.
type waited struct {
	// done is closed when cmd.Wait has returned.
	done chan struct{}
	// err is the error of cmd.Wait, written before done is closed. When the
	// exit status could not be read (for example because the process
	// ignores SIGCHLD and the kernel reaped the child), cmd.ProcessState
	// stays nil and err says why.
	err error
}

// waitFor runs cmd.Wait in its own goroutine.
func waitFor(cmd *exec.Cmd) *waited {
	w := &waited{done: make(chan struct{})}
	go func() {
		w.err = cmd.Wait()
		close(w.done)
	}()
	return w
}

// reads collects the two output streams of a command.
type reads struct {
	stdout, stderr bytes.Buffer
	// err is the first read error other than end of file and os.ErrClosed.
	// It is written before done is closed.
	err error
	// done is closed when both readers have returned. The buffers and err
	// may be read only after that.
	done chan struct{}
}

// readBoth copies outR into stdout and errR into stderr, each in its own
// goroutine, until end of file or the first error. An error that wraps
// os.ErrClosed means the tool closed the pipe itself and is not recorded.
func readBoth(outR, errR *os.File) *reads {
	r := &reads{done: make(chan struct{})}
	var mu sync.Mutex
	var wg sync.WaitGroup
	read := func(dst *bytes.Buffer, src *os.File) {
		_, err := io.Copy(dst, src)
		if err == nil || errors.Is(err, os.ErrClosed) {
			return
		}
		mu.Lock()
		defer mu.Unlock()
		if r.err == nil {
			r.err = err
		}
	}
	wg.Go(func() { read(&r.stdout, outR) })
	wg.Go(func() { read(&r.stderr, errR) })
	go func() {
		wg.Wait()
		close(r.done)
	}()
	return r
}

// closeAfter waits up to d for both readers of r to return. Then it closes
// both read ends, which makes a blocked read return an error wrapping
// os.ErrClosed, and waits for the readers. It never returns before both
// reader goroutines have ended.
func closeAfter(r *reads, outR, errR *os.File, d time.Duration) {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-r.done:
		return
	case <-timer.C:
	}
	closeFiles(outR, errR)
	<-r.done
}

// closeFiles closes each pipe end. The errors are ignored: closing an end
// that was closed before returns os.ErrClosed, and closing a pipe end loses
// no data.
func closeFiles(files ...*os.File) {
	for _, f := range files {
		_ = f.Close()
	}
}

// killGroup sends SIGKILL to the process group pid. The error is ignored:
// "no such process" means every member has already exited.
func killGroup(pid int) {
	_ = syscall.Kill(-pid, syscall.SIGKILL)
}

// completedResult is the result of a command that ran to its end.
func completedResult(stdout, stderr *bytes.Buffer, ps *os.ProcessState) map[string]any {
	return map[string]any{
		"stdout":     decode(stdout, noStdout),
		"stderr":     decode(stderr, noStderr),
		"returncode": exitCode(ps),
	}
}

// timedOutResult is completedResult plus the timeout error, with timeout
// written in seconds as formatSeconds writes it.
func timedOutResult(timeout time.Duration, stdout, stderr *bytes.Buffer, ps *os.ProcessState) map[string]any {
	result := completedResult(stdout, stderr, ps)
	result["error"] = "Command timed out after " + formatSeconds(timeout) + " seconds."
	return result
}

// failedResult is the result of a command that did not run, or whose output
// could not be read: no returncode, and both output placeholders.
func failedResult(err error) map[string]any {
	return map[string]any{
		"error":  "Execution failed: " + err.Error(),
		"stdout": noStdout,
		"stderr": noStderr,
	}
}

// decode returns b decoded as UTF-8 with U+FFFD for invalid bytes, or
// placeholder when b is empty.
func decode(b *bytes.Buffer, placeholder string) string {
	if b.Len() == 0 {
		return placeholder
	}
	return utils.DecodeUTF8(b.Bytes())
}

// exitCode returns the returncode of a reaped child: minus the signal number
// when a signal ended it, otherwise its exit status.
func exitCode(ps *os.ProcessState) int {
	ws, ok := ps.Sys().(syscall.WaitStatus)
	if !ok {
		return ps.ExitCode()
	}
	if ws.Signaled() {
		return -int(ws.Signal())
	}
	return ws.ExitStatus()
}
