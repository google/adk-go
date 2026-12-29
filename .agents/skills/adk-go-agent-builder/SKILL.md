---
name: adk-go-agent-builder
description: Build applications on ADK Go (google.golang.org/adk/v2) — agents, tools, callbacks, plugins, sessions — and avoid the misconfigurations that compile and pass tests but fail or degrade at runtime. Use when writing or changing code that imports google.golang.org/adk/v2, adding a callback or plugin, redacting or filtering what an agent stores, or asking which ADK Go hook to use for something. Don't use for changes to the adk-go repository itself (use adk-go-self-review) or for authoring an example under examples/ (use adk-sample-creator).
---

# ADK Go agent builder

Read only the reference that matches the task.

This skill states rules and traps, and points at runnable examples for code.
The examples compile in CI, so they stay current. When a reference and the
code disagree, the code wins: read the doc comment with `go doc` before
relying on a rule here.

## Find the examples

From a project that depends on ADK Go, the examples and this skill ship inside
the module:

```bash
ADK=$(go list -m -f '{{.Dir}}' google.golang.org/adk/v2)
ls "$ADK/examples"
```

## References

| Task | Reference |
|---|---|
| Intercept, rewrite or block a model call, tool call, message or event; write a plugin; redact what gets stored | [plugins-and-callbacks.md](references/plugins-and-callbacks.md) |

## Rules that apply everywhere

- **Run results are a stream.** `runner.Run` returns
  `iter.Seq2[*session.Event, error]`. Range over it and handle each error.
  Stopping early stops the run.
- **Construct with the package's `New`.** `llmagent.New`, `runner.New`,
  `functiontool.New`, `plugin.New`. Check every returned error. A constructor
  error is a configuration mistake, and failing there is cheaper than failing
  at the first model call.
- **Test offline.** Give the agent a `model.LLM` that replays fixed responses
  and records requests, and assert on the requests and on the events the
  session stored. `examples/redaction/main_test.go` and
  `examples/toolsearch/main_test.go` show the pattern. Never call a live model
  from a unit test.
