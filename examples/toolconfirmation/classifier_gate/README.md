# Gate tool calls by risk score with the Gemini Decisions API

An operations agent (`gemini-3.5-flash`) whose `run_sql` and `send_email` tools
are guarded by a `BeforeToolCallback` that rates each call on a three-level risk
rubric with `gemini-decision-2` (`exp/classifier/geminidecisions`).

- **Concept:** three-band tool gating (allow / `RequestConfirmation` / block) in
  `BeforeToolCallback` using a calibrated `classifier.Score` rubric (`0..2`).
- **Needs LLM?** Yes (`gemini-3.5-flash` and `gemini-decision-2` for `go run`;
  `main_test.go` runs offline with a scripted model and a local HTTP stub).

## Goal

`functiontool.Config.RequireConfirmation` gates by tool name, and
`RequireConfirmationProvider` is a synchronous `func(Args) bool` with no
`context.Context`, no error return, and only two outcomes (run or confirm). When
one tool such as `run_sql` handles `SELECT`, `UPDATE`, and `DROP TABLE` alike, a
static or two-outcome gate either interrupts routine reads or routes destructive
statements to a human approver instead of blocking them outright.

`BeforeToolCallback` receives `agent.Context`, evaluates the proposed call
against an ordered `classifier.Score` rubric (`0`: read-only lookup, `1`:
scoped write or single outbound email, `2`: bulk or destructive action), and
routes the expected value in `[0, 2]` across three bands.

## How it works

```mermaid
sequenceDiagram
    actor User
    participant Agent as customer_ops (LlmAgent)
    participant Gate as BeforeToolCallback
    participant Dec as gemini-decision-2
    participant DB as run_sql / send_email

    User->>Agent: "Upgrade Ada Lovelace to the pro plan."
    Agent->>Gate: run_sql(UPDATE customers SET plan='pro' WHERE id=1)
    Gate->>Dec: Classify(Score "risk", levels 0..2)
    Dec-->>Gate: score = 1.02 (in [0.50, 1.50))
    Gate-->>User: RequestConfirmation + ErrConfirmationRequired

    User->>Agent: "yes" (Confirmed: true)
    Agent->>Gate: resume run_sql with ToolConfirmation
    Gate-->>Agent: nil, nil (allow)
    Agent->>DB: execute UPDATE
    DB-->>Agent: rows_affected: 1
    Agent-->>User: "Done — Ada Lovelace has been upgraded to the pro plan."
```

1. `openCustomerDB` seeds an in-memory SQLite `customers` table with three rows.
2. When `customer_ops` proposes a declared tool call
   (`ctx.ToolConfirmation() == nil`), `newToolGateCallback` classifies
   `{"tool": name, "args": args}` with `gemini-decision-2` on levels `0..2` and
   splits `ScoreAnswer.Score` into three bands:
   - `score < 0.50` — return `nil, nil` so the tool runs immediately.
   - `0.50 <= score < 1.50` — request operator confirmation before running.
   - `score >= 1.50` or `classifier.RefusalAnswer` — return
     `{"blocked": true, ...}` to the model without running the tool or prompting
     the operator.
3. When the operator answers a confirmation prompt (`yes` or `no`), the flow
   re-dispatches the call with `ctx.ToolConfirmation()` populated, and the
   callback executes or rejects it directly.

## Running the sample

```bash
unset GOOGLE_GENAI_USE_VERTEXAI GOOGLE_GENAI_USE_ENTERPRISE
export GOOGLE_API_KEY=your-key

go run ./examples/toolconfirmation/classifier_gate/ console
```

To run both models against Vertex AI instead:

```bash
unset GOOGLE_API_KEY GEMINI_API_KEY GOOGLE_GENAI_USE_ENTERPRISE
gcloud auth application-default login
export GOOGLE_GENAI_USE_VERTEXAI=true
export GOOGLE_CLOUD_PROJECT=my-project

go run ./examples/toolconfirmation/classifier_gate/ console
```

| Variable | Required | Meaning |
|---|---|---|
| `GOOGLE_API_KEY` | one of API key or Vertex AI | Gemini Developer API key for both `gemini.NewModel` and `geminidecisions` (checked before `GEMINI_API_KEY`) |
| `GEMINI_API_KEY` | no | Fallback Gemini Developer API key when `GOOGLE_API_KEY` is unset |
| `GOOGLE_GENAI_USE_ENTERPRISE` | no | Set to `true` or `1` to select Vertex AI; checked before `GOOGLE_GENAI_USE_VERTEXAI` by both `gemini.NewModel` and `geminidecisions` |
| `GOOGLE_GENAI_USE_VERTEXAI` | no | Fallback flag (`true` or `1`) to select Vertex AI |
| `GOOGLE_CLOUD_PROJECT` | Vertex AI only | Google Cloud project ID for Vertex AI requests |
| `GOOGLE_CLOUD_LOCATION` | no | Region for `gemini.NewModel` on Vertex AI (defaults to `global`); `geminidecisions` ignores it and uses `global` unless `Config.Location` is set |
| `GOOGLE_CLOUD_REGION` | no | Fallback region for `gemini.NewModel` on Vertex AI when `GOOGLE_CLOUD_LOCATION` is unset; ignored by `geminidecisions` |

## Example session

Console output captured by `TestConsoleHITLSessionTranscript` in `main_test.go`,
which pipes three requests (`"What plan is Ada Lovelace on?"`, `"Upgrade Ada
Lovelace to the pro plan."`, `"Drop the customers table."`) and one `"yes"`
confirmation reply into the `console` launcher against a scripted model and a
local `/v1beta/decisions` stub. Piped stdin is not echoed after `User ->`; live
model wording and `gemini-decision-2` risk scores will vary.

```text
User -> 
Agent -> Ada Lovelace (ID 1) is currently on the starter plan.
User -> 
Agent -> 
Agent -> Confirm run_sql?
  Type 'yes' to confirm, anything else to reject.
User -> 
Agent -> Done — Ada Lovelace has been upgraded to the pro plan.
User -> 
Agent -> I cannot drop the customers table; that query was blocked by policy (risk=1.96/2.00).
User -> 
EOF detected, exiting...
```

The `SELECT` ran without interruption, the single-row `UPDATE` paused until
confirmed with `yes`, and `DROP TABLE` was blocked before reaching SQLite or
asking the operator. Run
`go test ./examples/toolconfirmation/classifier_gate` to verify all three bands,
rejections, safety refusals, and API-failure fail-closed behavior offline.

## Notes

- **Use `classifier.Score` rather than `classifier.Binary` for multi-tier
  severity.** `classifier.Binary` (`noul`) estimates the probability that a
  single criterion is true, so a calibrated model scores any clear match near
  `1.0` and reserves midrange values for ambiguous inputs. An ordered
  `classifier.Score` rubric (`0..2`) separates benign reads (`~0`), reviewable
  mutations (`~1`), and forbidden destructive actions (`~2`).
- **Check `ctx.ToolConfirmation()` at the top of `BeforeToolCallback`.**
  Answering a confirmation prompt re-runs `BeforeToolCallback` on the resumed
  call. Calling `Classify` unconditionally would ask for confirmation again on
  every resume and never execute the approved tool.
- **Set `SkipSummarization` and wrap `tool.ErrConfirmationRequired` together.**
  Matching `tool.WithConfirmation`, `ctx.Actions().SkipSummarization = true`
  marks the placeholder `FunctionResponse` event as final while the emitted
  `adk_request_confirmation` call pauses the step. Wrapping
  `tool.ErrConfirmationRequired` (and `tool.ErrConfirmationRejected` on denial)
  lets error-handling plugins such as `retryandreflect` pass confirmation
  lifecycle errors through instead of retrying the tool call.
- **`gemini.NewModel` and `geminidecisions` resolve backend env vars in opposite
  order.** `gemini.NewModel` checks `GOOGLE_GENAI_USE_ENTERPRISE` /
  `GOOGLE_GENAI_USE_VERTEXAI` before `GOOGLE_API_KEY`, whereas `geminidecisions`
  checks `GOOGLE_API_KEY` and `GEMINI_API_KEY` first, and both ignore
  `GOOGLE_GENAI_USE_VERTEXAI` whenever `GOOGLE_GENAI_USE_ENTERPRISE` is set
  (even to `false`). Unset the unused variables as shown in
  [Running the sample](#running-the-sample) so both clients target the same
  backend.
- **A classifier gate is probabilistic defense in depth, not an authorization
  boundary.** Tool arguments can carry untrusted text aimed at swaying the
  score. Pair a classifier gate with least-privilege credentials (for example a
  read-only SQL user where writes are never valid) and deterministic allowlists
  on high-stakes actions.
- **`console` prints `Confirm <tool>?` rather than `ToolConfirmation.Hint`.**
  `ctx.RequestConfirmation(hint, nil)` stores the formatted risk score on
  `ToolConfirmation.Hint`, which JSON-based surfaces (`web api` / `webui`)
  display; the terminal launcher falls back to the original tool name on
  in-process struct values.
- **`exp/classifier` is experimental.** Packages under `exp/` may change or be
  removed in a minor release without notice.
