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

package console

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"unicode/utf8"

	"github.com/ergochat/readline"
	"github.com/mattn/go-isatty"
)

// consoleInput delivers the user's lines on lines, and the error that ends
// input on errs.
//
// When stdin and stdout are both terminals, each line is edited with readline,
// so Backspace removes a whole character however many bytes it is encoded in.
// The kernel's line editing removes a single byte unless the terminal has
// IUTF8 set, which leaves a broken character behind (#978). adk-python's
// console uses the builtin input(), which has the same defect because it never
// loads Python's readline module; Go has no built-in line editor to fall back
// on, hence the dependency. readline puts the
// terminal in raw mode only while it waits for a line, and a line is read only
// after prompt is called. While the agent is answering, the terminal is in its
// normal mode: Ctrl-C raises SIGINT, and lines typed ahead wait in the kernel
// for the next prompt.
//
// Otherwise, as for piped input, lines are read as they arrive and passed on
// unchanged.
type consoleInput struct {
	lines chan string
	errs  chan error

	rl    *readline.Instance // nil when input is not edited
	ready chan struct{}      // asks for the next edited line
	stop  chan struct{}      // closed by close
	done  chan struct{}      // closed when the edited-line reader exits
}

// newConsoleInput starts reading input. term, when non-nil, replaces the
// process terminal; tests use it to drive line editing without a TTY.
func newConsoleInput(term *readline.Config) (*consoleInput, error) {
	in := &consoleInput{
		lines: make(chan string),
		errs:  make(chan error, 1),
	}
	if term == nil && isatty.IsTerminal(os.Stdin.Fd()) && isatty.IsTerminal(os.Stdout.Fd()) {
		term = &readline.Config{}
	}
	if term == nil {
		go in.readLines(bufio.NewReader(os.Stdin))
		return in, nil
	}

	cfg := *term
	if cfg.Stdin == nil {
		cfg.Stdin = os.Stdin
	}
	if cfg.Stdout == nil {
		cfg.Stdout = os.Stdout
	}
	cursor := &lineStartCursor{in: cfg.Stdin, out: cfg.Stdout}
	cfg.Stdin, cfg.Stdout = cursor, cursor
	cfg.FuncFilterInputRune = ignoreSuspend
	rl, err := readline.NewFromConfig(&cfg)
	if err != nil {
		return nil, err
	}
	in.rl = rl
	in.ready = make(chan struct{}, 1)
	in.stop = make(chan struct{})
	in.done = make(chan struct{})
	go in.readEditedLines()
	return in, nil
}

// prompt shows p and asks for the next line. It is called once for each line
// the caller receives.
func (in *consoleInput) prompt(p string) {
	if in.rl == nil {
		fmt.Print(p)
		return
	}
	// readline draws the prompt itself. Leading newlines are printed here so
	// that the prompt starts a line, which lineStartCursor relies on.
	text := strings.TrimLeft(p, "\n")
	fmt.Print(p[:len(p)-len(text)])
	in.rl.SetPrompt(text)
	in.ready <- struct{}{}
}

// close ends line editing and restores the terminal. It waits for a pending
// read to return, so the terminal is restored before the process can exit.
func (in *consoleInput) close() error {
	if in.rl == nil {
		return nil
	}
	close(in.stop)
	err := in.rl.Close()
	<-in.done
	return err
}

func (in *consoleInput) readLines(reader *bufio.Reader) {
	for {
		line, err := reader.ReadString('\n')
		// A final line without a newline is still delivered (#2198).
		if len(line) > 0 && (err == nil || errors.Is(err, io.EOF)) {
			in.lines <- line
		}
		if err != nil {
			in.errs <- err
			return
		}
	}
}

func (in *consoleInput) readEditedLines() {
	defer close(in.done)
	for {
		select {
		case <-in.ready:
		case <-in.stop:
			return
		}
		line, err := in.rl.ReadLine()
		if err != nil {
			in.errs <- err
			return
		}
		select {
		case in.lines <- line:
		case <-in.stop:
			return
		}
	}
}

// ignoreSuspend drops Ctrl-Z at the prompt. readline would stop the process
// and wait for SIGCONT, which never arrives where the kernel discards the stop
// signal, as it does for a process group with no parent shell or for PID 1 in
// a container. The console would then stop answering.
func ignoreSuspend(r rune) (rune, bool) {
	return r, r != readline.CharCtrlZ
}

const (
	cursorPositionQuery = "\x1b[6n"
	// cursorPositionReply reports row 1, column 1. readline uses only the
	// column, to find where the prompt starts.
	cursorPositionReply = "\x1b[1;1R"
)

// lineStartCursor answers readline's cursor-position query itself instead of
// sending it to the terminal.
//
// Before each prompt readline asks the terminal where the cursor is and waits,
// with no timeout, for the reply on stdin. A terminal that never replies would
// leave the console with no prompt and with Ctrl-C unread. The console starts
// every prompt at the beginning of a line, so the answer is known in advance.
type lineStartCursor struct {
	in  io.Reader
	out io.Writer

	mu    sync.Mutex
	reply string // what remains to be read of the replies to queries
	// midRune is set when the last read from in ended partway through a
	// UTF-8 character. A reply is held back until the character is complete,
	// so it never lands between its bytes.
	midRune bool
}

func (c *lineStartCursor) Write(p []byte) (int, error) {
	if string(p) != cursorPositionQuery {
		return c.out.Write(p)
	}
	c.mu.Lock()
	c.reply += cursorPositionReply
	c.mu.Unlock()
	return len(p), nil
}

func (c *lineStartCursor) Read(p []byte) (int, error) {
	c.mu.Lock()
	if c.reply != "" && !c.midRune {
		n := copy(p, c.reply)
		c.reply = c.reply[n:]
		c.mu.Unlock()
		return n, nil
	}
	c.mu.Unlock()
	n, err := c.in.Read(p)
	c.mu.Lock()
	c.midRune = endsMidRune(p[:n])
	c.mu.Unlock()
	return n, err
}

// endsMidRune reports whether b ends with the first bytes of a UTF-8 character
// whose remaining bytes have not arrived yet.
func endsMidRune(b []byte) bool {
	for i := len(b) - 1; i >= 0 && i >= len(b)-utf8.UTFMax; i-- {
		if utf8.RuneStart(b[i]) {
			return !utf8.FullRune(b[i:])
		}
	}
	return false
}
