# Route a workflow with the Gemini Decisions API

A support-ticket workflow whose entry node evaluates a `Choice` question
(`department`) and a `Score` rubric (`urgency`) in one `gemini-decision-2` call
via `geminidecisions.New` and `classifier.NewNode`, then dispatches to one of
five branches with zero generated output tokens.

- **Concept:** evaluate multiple typed questions in one `classifier.Node` and
  pick a validated route with `RouteFunc` (`exp/classifier` +
  `exp/classifier/geminidecisions`).
- **Needs LLM?** Yes (Gemini Decisions API for `go run`; `main_test.go` runs
  offline against a local HTTP stub).

Compare with [`../llm`](../llm), which pairs a generative `LlmAgent` with a
separate Go routing node.

## Goal

[`../llm`](../llm) uses two nodes — an `LlmAgent` prompted to reply with one
word and a function node that parses free-form text into `Event.Routes` — and
the classifier's one-word reply replaces the user's message on `Event.Output`,
forcing downstream handlers to re-read `ctx.UserContent()`.

`classifier.Node` combines classification and routing in one node. It evaluates
both questions in a single prefill pass, checks declared routes against the
graph's outgoing edges during `workflowagent.New`, saves the answer maps under
`AnswerKey`, and forwards the original ticket text on `Event.Output` to the
winning handler.

## Workflow

```mermaid
graph LR
    User["User"]
    subgraph "support_triage workflow"
        Start((Start)) --> T{"triage (classifier.Node)"}
        T -- "billing" --> B["handle_billing"]
        T -- "technical" --> Tech["handle_technical"]
        T -- "general" --> G["handle_general"]
        T -- "escalate" --> E["handle_escalation"]
        T -- "refused" --> R["handle_refusal"]
        B --> End((End))
        Tech --> End
        G --> End
        E --> End
        R --> End
    end
    User -- "ticket text" --> Start
    End -- "routed summary" --> User
```

1. `triage` sends `department` (`classifier.Choice`) and `urgency`
   (`classifier.Score`, levels `0..2`) to `gemini-decision-2` and writes the
   answers to session state under `"triage"`.
2. `selectSupportRoute` routes `classifier.RefusalAnswer` entries to
   `"refused"`, diverts tickets with `urgency.Score >= 1.5` to `"escalate"`, and
   otherwise emits `department.Choice`.
3. The matching `FunctionNode` receives the ticket string as its input parameter
   and reads `"triage"` from session state to format its reply.

## Running the sample

```bash
export GOOGLE_API_KEY=your-key

go run ./examples/workflow/routing/classifier/ console
```

To use Vertex AI instead:

```bash
unset GOOGLE_API_KEY GEMINI_API_KEY GOOGLE_GENAI_USE_ENTERPRISE
gcloud auth application-default login
export GOOGLE_GENAI_USE_VERTEXAI=true
export GOOGLE_CLOUD_PROJECT=my-project

go run ./examples/workflow/routing/classifier/ console
```

| Variable | Required | Meaning |
|---|---|---|
| `GOOGLE_API_KEY` | one of API key or Vertex AI | Gemini Developer API key (checked before `GEMINI_API_KEY`) |
| `GEMINI_API_KEY` | no | Fallback Gemini Developer API key when `GOOGLE_API_KEY` is unset |
| `GOOGLE_GENAI_USE_ENTERPRISE` | no | Set to `true` or `1` to select Vertex AI; checked before `GOOGLE_GENAI_USE_VERTEXAI` |
| `GOOGLE_GENAI_USE_VERTEXAI` | no | Fallback flag (`true` or `1`) to select Vertex AI |
| `GOOGLE_CLOUD_PROJECT` | Vertex AI only | Google Cloud project ID for Vertex AI `/decisions` requests (falls back to ADC project when unset) |

## Example session

Real output from running against live `gemini-decision-2` with piped stdin
(`"I was charged twice on my March invoice."`, `"CSV export fails in Safari."`,
`"Can you add dark mode to the mobile app?"`, and `"Production checkout API has
returned 503 for 20 minutes!"`). Piped stdin is not echoed after `User ->`; live
urgency scores may vary slightly across model versions.

```text
User -> 
Agent -> [billing | dept=billing urgency=0.96] I was charged twice on my March invoice.
User -> 
Agent -> [technical | dept=technical urgency=0.94] CSV export fails in Safari.
User -> 
Agent -> [general | dept=general urgency=0.08] Can you add dark mode to the mobile app?
User -> 
Agent -> [escalate | dept=technical urgency=1.96] Production checkout API has returned 503 for 20 minutes!
User -> 
EOF detected, exiting...
```

The fourth ticket's department is `technical`, like the second, but its urgency
score (`1.96 >= 1.50`) diverts it to `handle_escalation`. Run
`go test ./examples/workflow/routing/classifier` to exercise all five routes
(including HTTP 400 and `prompt_feedback` refusals) offline.

## Notes

- **An API key or `GOOGLE_GENAI_USE_ENTERPRISE` overrides `GOOGLE_GENAI_USE_VERTEXAI`.**
  When `Config.VertexAI` is `nil`, `geminidecisions` checks `GOOGLE_API_KEY` and
  `GEMINI_API_KEY` first, and stops falling back to `GOOGLE_GENAI_USE_VERTEXAI`
  whenever `GOOGLE_GENAI_USE_ENTERPRISE` is set (even to `false`). Unset all
  three as shown above when using `GOOGLE_GENAI_USE_VERTEXAI=true`, or set
  `VertexAI: new(true)` in `geminidecisions.Config`.
- **`GOOGLE_CLOUD_LOCATION` does not move `geminidecisions`.** Vertex AI
  defaults to `geminidecisions.DefaultVertexLocation` (`"global"`). Set
  `Config.Location` explicitly (for example `"us"` or `"eu"`) when you need a
  multi-region endpoint.
- **`RouteFunc` requires `Routes` for build-time edge checking.** A
  single-question `Choice` node infers its routes from `Criteria`, whereas an
  arbitrary Go function cannot be inspected statically. Declaring all five
  routes in `NodeConfig.Routes` lets `workflowagent.New` reject missing or
  misspelled outgoing edges at construction time.
- **Safety blocks return `classifier.RefusalAnswer`, not an error.** When the
  Decisions API blocks an input (HTTP `400` safety code or `200`
  `prompt_feedback.block_reason`), every requested question receives
  `RefusalAnswer{}`. Check for it in `RouteFunc` before type-asserting to
  `ChoiceAnswer` or `ScoreAnswer`.
- **`exp/classifier` is experimental.** Packages under `exp/` may change or be
  removed in a minor release without notice.
