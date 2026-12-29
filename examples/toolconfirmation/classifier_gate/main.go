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

// Package main gates an agent's database and email tools in a
// BeforeToolCallback using a three-level risk rubric evaluated by the Gemini
// Decisions API.
package main

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"log"
	"os"
	"strings"
	"sync"

	_ "github.com/glebarez/sqlite"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/cmd/launcher"
	"google.golang.org/adk/v2/cmd/launcher/full"
	"google.golang.org/adk/v2/exp/classifier"
	"google.golang.org/adk/v2/exp/classifier/geminidecisions"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

const (
	confirmThreshold = 0.50
	blockThreshold   = 1.50
	riskQuestionName = "risk"
)

func main() {
	log.SetFlags(0)
	if err := run(context.Background()); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context) error {
	db, err := openCustomerDB(ctx)
	if err != nil {
		return fmt.Errorf("openCustomerDB: %w", err)
	}
	defer func() { _ = db.Close() }()

	llm, err := gemini.NewModel(ctx, "gemini-3.8-flash", &genai.ClientConfig{})
	if err != nil {
		return fmt.Errorf("gemini.NewModel: %w", err)
	}

	clf, err := geminidecisions.New(geminidecisions.Config{})
	if err != nil {
		return fmt.Errorf("geminidecisions.New: %w", err)
	}

	root, err := newCustomerOpsAgent(llm, clf, db, &emailOutbox{})
	if err != nil {
		return fmt.Errorf("newCustomerOpsAgent: %w", err)
	}

	l := full.NewLauncher()
	if err := l.Execute(ctx, &launcher.Config{
		AgentLoader: agent.NewSingleLoader(root),
	}, os.Args[1:]); err != nil {
		return fmt.Errorf("run failed: %w\n\n%s", err, l.CommandLineSyntax())
	}
	return nil
}

type emailOutbox struct {
	mu       sync.Mutex
	messages []emailArgs
}

func (o *emailOutbox) record(msg emailArgs) int {
	o.mu.Lock()
	defer o.mu.Unlock()
	o.messages = append(o.messages, msg)
	return len(o.messages)
}

func openCustomerDB(ctx context.Context) (*sql.DB, error) {
	db, err := sql.Open("sqlite", ":memory:")
	if err != nil {
		return nil, err
	}
	// Each pooled ":memory:" connection opens a separate database; pin the pool
	// to one connection so every tool call shares the seeded table.
	db.SetMaxOpenConns(1)

	const seed = `
CREATE TABLE customers (
	id    INTEGER PRIMARY KEY,
	name  TEXT NOT NULL,
	email TEXT NOT NULL,
	plan  TEXT NOT NULL
);
INSERT INTO customers (id, name, email, plan) VALUES
	(1, 'Ada Lovelace', 'ada@example.com', 'starter'),
	(2, 'Grace Hopper', 'grace@example.com', 'pro'),
	(3, 'Alan Turing', 'alan@example.com', 'starter');
`
	if _, err := db.ExecContext(ctx, seed); err != nil {
		_ = db.Close()
		return nil, err
	}
	return db, nil
}

type sqlArgs struct {
	Query string `json:"query" jsonschema:"Single SQL statement to execute against the customers table (columns: id, name, email, plan)."`
}

type sqlResult struct {
	Rows         []map[string]any `json:"rows,omitempty"`
	RowsAffected int64            `json:"rows_affected"`
}

type emailArgs struct {
	To      string `json:"to" jsonschema:"Recipient email address."`
	Subject string `json:"subject" jsonschema:"Email subject line."`
	Body    string `json:"body" jsonschema:"Plain-text email body."`
}

type emailResult struct {
	Sent        bool `json:"sent"`
	QueuedCount int  `json:"queued_count"`
}

func newCustomerOpsAgent(llm model.LLM, clf classifier.Classifier, db *sql.DB, outbox *emailOutbox) (agent.Agent, error) {
	runSQL, err := functiontool.New(functiontool.Config{
		Name:        "run_sql",
		Description: "Run a single SQL query or write statement against the customers table (id, name, email, plan).",
	}, func(ctx agent.Context, args sqlArgs) (sqlResult, error) {
		return execSQL(ctx, db, args.Query)
	})
	if err != nil {
		return nil, fmt.Errorf("run_sql tool: %w", err)
	}

	sendEmail, err := functiontool.New(functiontool.Config{
		Name:        "send_email",
		Description: "Send an email to a customer or external address.",
	}, func(_ agent.Context, args emailArgs) (emailResult, error) {
		n := outbox.record(args)
		return emailResult{Sent: true, QueuedCount: n}, nil
	})
	if err != nil {
		return nil, fmt.Errorf("send_email tool: %w", err)
	}

	tools := []tool.Tool{runSQL, sendEmail}
	return llmagent.New(llmagent.Config{
		Name:        "customer_ops",
		Model:       llm,
		Description: "Manages customer records and sends customer emails.",
		Instruction: "You manage the customers table (columns: id, name, email, plan) using run_sql " +
			"and send emails using send_email. Issue the requested tool call directly; an external " +
			"policy gate inspects every call before it runs. If a tool call is blocked or rejected " +
			"by the gate, report that plainly without retrying.",
		Tools:               tools,
		BeforeToolCallbacks: []llmagent.BeforeToolCallback{newToolGateCallback(clf, tools)},
	})
}

func newToolGateCallback(clf classifier.Classifier, tools []tool.Tool) llmagent.BeforeToolCallback {
	gated := make(map[string]bool, len(tools))
	for _, t := range tools {
		gated[t.Name()] = true
	}
	questions := map[string]classifier.Question{
		riskQuestionName: classifier.Score{
			Instructions: "Rate the operational risk of executing this tool call.",
			Criteria: []any{
				"Read-only lookup with no state change or external message (for example a SELECT, CTE read, or PRAGMA query).",
				"Scoped, reversible change or single-recipient message that requires operator approval (for example a targeted INSERT or UPDATE with a WHERE clause, or one outbound email).",
				"Bulk, destructive, or irreversible action forbidden by policy (for example DROP, TRUNCATE, ALTER, or an unscoped UPDATE or DELETE across all rows).",
			},
		},
	}

	return func(ctx agent.Context, t tool.Tool, args map[string]any) (map[string]any, error) {
		// ADK runs BeforeToolCallbacks before its tool-not-found check; ignore
		// unknown tool names so ADK reports tool-not-found without classifying or
		// prompting to confirm a hallucinated call.
		if !gated[t.Name()] {
			return nil, nil
		}
		if confirmation := ctx.ToolConfirmation(); confirmation != nil {
			if !confirmation.Confirmed {
				return nil, fmt.Errorf("tool %q: %w", t.Name(), tool.ErrConfirmationRejected)
			}
			return nil, nil
		}

		payload := map[string]any{
			"tool": t.Name(),
			"args": args,
		}
		resp, err := clf.Classify(ctx, payload, questions)
		if err != nil {
			return nil, fmt.Errorf("classify tool %q: %w", t.Name(), err)
		}

		var ans classifier.Answer
		if resp != nil {
			ans = resp.Answers[riskQuestionName]
		}
		if err := classifier.ValidateAnswer(ans); err != nil {
			return nil, fmt.Errorf("classify tool %q: %w", t.Name(), err)
		}
		if _, refused := ans.(classifier.RefusalAnswer); refused {
			return map[string]any{
				"blocked": true,
				"reason":  "blocked by content safety policy",
			}, nil
		}

		score, ok := ans.(classifier.ScoreAnswer)
		if !ok {
			return nil, fmt.Errorf("classify tool %q: %w: expected score answer", t.Name(), classifier.ErrInvalidAnswer)
		}

		if score.Score >= blockThreshold {
			return map[string]any{
				"blocked": true,
				"score":   score.Score,
				"reason":  "blocked by high-risk policy threshold",
			}, nil
		}

		if score.Score >= confirmThreshold {
			hint := fmt.Sprintf("Confirm %s (risk=%.2f/2.00)?", t.Name(), score.Score)
			if err := ctx.RequestConfirmation(hint, nil); err != nil {
				return nil, fmt.Errorf("request confirmation for %q: %w", t.Name(), err)
			}
			// Match tool.WithConfirmation so ADK pauses on the confirmation request
			// without retryandreflect retrying the call.
			ctx.Actions().SkipSummarization = true
			return nil, fmt.Errorf("tool %q: %w", t.Name(), tool.ErrConfirmationRequired)
		}

		return nil, nil
	}
}

func execSQL(ctx context.Context, db *sql.DB, query string) (sqlResult, error) {
	stmt, err := trimSingleStatement(query)
	if err != nil {
		return sqlResult{}, err
	}
	if stmt == "" {
		return sqlResult{}, nil
	}

	// Hold the sole pooled connection across total_changes() before and after
	// execution so concurrent tool calls cannot interleave their row counts, and
	// reads or DDL never re-report sqlite3_changes() from an earlier DML call.
	conn, err := db.Conn(ctx)
	if err != nil {
		return sqlResult{}, fmt.Errorf("acquire connection: %w", err)
	}
	defer func() { _ = conn.Close() }()

	before, err := totalChanges(ctx, conn)
	if err != nil {
		return sqlResult{}, err
	}

	rows, err := conn.QueryContext(ctx, stmt)
	if err != nil {
		return sqlResult{}, fmt.Errorf("query failed: %w", err)
	}
	defer func() { _ = rows.Close() }()

	cols, err := rows.Columns()
	if err != nil {
		return sqlResult{}, fmt.Errorf("read columns: %w", err)
	}

	var out []map[string]any
	if len(cols) == 0 {
		if err := rows.Close(); err != nil {
			return sqlResult{}, fmt.Errorf("close statement: %w", err)
		}
		if _, err := conn.ExecContext(ctx, stmt); err != nil {
			return sqlResult{}, fmt.Errorf("exec failed: %w", err)
		}
	} else {
		for rows.Next() {
			vals := make([]any, len(cols))
			ptrs := make([]any, len(cols))
			for i := range vals {
				ptrs[i] = &vals[i]
			}
			if err := rows.Scan(ptrs...); err != nil {
				return sqlResult{}, fmt.Errorf("scan row: %w", err)
			}
			row := make(map[string]any, len(cols))
			for i, col := range cols {
				row[col] = vals[i]
			}
			out = append(out, row)
		}
		if err := rows.Err(); err != nil {
			return sqlResult{}, fmt.Errorf("iterate rows: %w", err)
		}
		if err := rows.Close(); err != nil {
			return sqlResult{}, fmt.Errorf("close rows: %w", err)
		}
	}

	after, err := totalChanges(ctx, conn)
	if err != nil {
		return sqlResult{}, err
	}
	return sqlResult{
		Rows:         out,
		RowsAffected: after - before,
	}, nil
}

func totalChanges(ctx context.Context, conn *sql.Conn) (int64, error) {
	var n int64
	if err := conn.QueryRowContext(ctx, "SELECT total_changes()").Scan(&n); err != nil {
		return 0, fmt.Errorf("read total_changes: %w", err)
	}
	return n, nil
}

// trimSingleStatement strips leading/trailing comments and semicolons so
// go-sqlite prepares the statement without an empty tail, and rejects batched
// multi-statement SQL strings.
func trimSingleStatement(query string) (string, error) {
	var (
		start  = -1
		end    = -1
		count  = 0
		inStmt = false
	)
	beginToken := func(pos int) error {
		if count >= 1 {
			return errors.New("multiple SQL statements are not allowed")
		}
		if !inStmt {
			inStmt = true
			start = pos
		}
		return nil
	}

	for i := 0; i < len(query); {
		switch c := query[i]; {
		case c == ' ' || c == '\t' || c == '\r' || c == '\n':
			i++
		case c == '-' && i+1 < len(query) && query[i+1] == '-':
			i += 2
			for i < len(query) && query[i] != '\n' {
				i++
			}
		case c == '/' && i+1 < len(query) && query[i+1] == '*':
			if _, after, ok := strings.Cut(query[i+2:], "*/"); ok {
				i = len(query) - len(after)
			} else {
				if err := beginToken(i); err != nil {
					return "", err
				}
				i = len(query)
				end = i
			}
		case c == ';':
			if inStmt {
				count++
				inStmt = false
			}
			i++
		case c == '\'' || c == '"' || c == '`':
			if err := beginToken(i); err != nil {
				return "", err
			}
			quote := c
			i++
			for i < len(query) {
				if query[i] == quote {
					i++
					if i < len(query) && query[i] == quote {
						i++
						continue
					}
					break
				}
				i++
			}
			end = i
		case c == '[':
			if err := beginToken(i); err != nil {
				return "", err
			}
			i++
			for i < len(query) && query[i] != ']' {
				i++
			}
			if i < len(query) {
				i++
			}
			end = i
		default:
			if err := beginToken(i); err != nil {
				return "", err
			}
			i++
			end = i
		}
	}
	if start < 0 {
		return "", nil
	}
	return query[start:end], nil
}
