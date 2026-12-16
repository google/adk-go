# Keep sensitive values out of the session store

An IT support agent that verifies employees by ID and Social Security number. A
plugin replaces every SSN with a placeholder before the session service stores
an event, and puts the real value back into model requests made by the same
invocation. The model and the `verify_employee` tool see the SSN during the turn
it was given in. The session store and later turns see only the placeholder, and
so does the client, because the plugin drops the content of partial streamed
events (see [Notes](#notes)).

- **Concept:** redact in `OnUserMessageCallback` and `OnEventCallback`, restore
  in `BeforeModelCallback`.
- **Needs LLM?** Yes. Set `GOOGLE_API_KEY`.

## Goal

The runner stores every non-partial event, and later turns rebuild the model's
context from those stored events. The `temp:` state prefix keeps values out of
stored state, but not out of messages, tool calls or tool results. This sample
shows how to keep a value out of storage without hiding it from the model while
the current turn still needs it.

## How it works

```mermaid
sequenceDiagram
    actor User
    participant Runner
    participant Plugin as redaction plugin
    participant Store as session store
    participant Model

    User->>Runner: "my SSN is 123-45-6789"
    Runner->>Plugin: OnUserMessageCallback
    Plugin-->>Runner: "my SSN is [redacted:K3Q...]"
    Runner->>Store: append user event (placeholder)
    Runner->>Plugin: BeforeModelCallback
    Plugin-->>Runner: request with 123-45-6789 restored
    Runner->>Model: request
    Model-->>Runner: verify_employee(ssn: 123-45-6789)
    Runner->>Plugin: OnEventCallback
    Plugin-->>Runner: copy with [redacted:7MZ...]
    Runner->>Store: append call event (placeholder)
    Note over Runner: the tool runs with the real SSN
    Runner->>Plugin: AfterRunCallback
    Note over Plugin: forget this invocation's originals
```

1. `OnUserMessageCallback` redacts the user's message. The runner stores the
   user message before the agent runs, and that event does not pass through
   `OnEventCallback`.
2. `OnEventCallback` redacts every non-partial event the agent emits: text,
   function call arguments, function responses and `Actions.StateDelta`. It
   returns a copy. The flow runs the function calls from the event's content, so
   editing it in place would hand the tool the placeholder. For partial streamed
   events (`ev.Partial`), it strips the content and the state delta. That keeps a
   value split across chunks from reaching the client before the final event is
   redacted.
3. `BeforeModelCallback` swaps this invocation's placeholders back for the
   originals in the request contents and the system instruction, so a follow-up
   model call within the same turn still sees them.
4. `AfterRunCallback` drops the originals. Placeholders from earlier turns stay
   in the next turn's history as they are.

Each placeholder is random text, and originals are keyed by session and
invocation. A run that answers a paused call reuses the paused invocation's ID,
so a counter per invocation would repeat a placeholder that the earlier run
already stored and restore it with the later run's value. A random placeholder
never repeats, even across a process restart.

## Running the sample

```bash
export GOOGLE_API_KEY=your-key

go run ./examples/redaction console
```

| Variable | Required | Meaning |
|---|---|---|
| `GOOGLE_API_KEY` | yes | Gemini API key |

## Example session

Example output captured from a run of the sample against
`gemini-flash-lite-latest` (`main.go` defaults to `gemini-3.5-flash`), with the
stored events printed after the run. The console prints only the agent's text.
Your wording and placeholders will differ. This run predates random placeholders,
so the stored ones below carry an invocation ID and a counter instead.

```text
User -> My employee ID is E-1001 and my SSN is 123-45-6789. Please verify me.
Agent -> Hello Ada Lovelace! You have been successfully verified. How can I help you with IT support today?
User -> What did I tell you my SSN was?
Agent -> You provided your Social Security number as part of the verification process, but for security and privacy reasons, I do not store or display your SSN. Is there anything else I can assist you with today?

stored user       "My employee ID is E-1001 and my SSN is [redacted:e-3d8ca357-4623-4f3a-8343-231db51f2603#1]. Please verify me."
stored it_support {"args":{"employee_id":"E-1001","ssn":"[redacted:e-3d8ca357-4623-4f3a-8343-231db51f2603#2]"},"call":"verify_employee"}
stored it_support {"response":"verify_employee","result":{"name":"Ada Lovelace","verified":true}}
stored it_support "Hello Ada Lovelace! You have been successfully verified. How can I help you with IT support today?"
stored user       "What did I tell you my SSN was?"
stored it_support "You provided your Social Security number as part of the verification process, but for security and privacy reasons, I do not store or display your SSN. Is there anything else I can assist you with today?"
```

Verification succeeded, so the tool received the real SSN. Every stored event
holds the placeholder instead. In the second turn the model had only the
placeholder to go on. `main_test.go` checks the same properties with a scripted
model, and runs offline.

## Notes

- **The session store is not the only place content goes.** Telemetry records
  model inputs and outputs (and tool arguments and results) when message content
  capture is on. The `agentanalytics` plugin logs user messages, events and
  model requests. Check each path you enable. Two paths reach the session store
  without this plugin rewriting them:
  - A state delta passed with `runner.WithStateDelta`, as the REST server does
    for a request's `stateDelta`, is put on the user event, which no plugin
    callback rewrites.
  - `Runner.RunLive` stores live user messages without calling
    `OnUserMessageCallback`. Its transcriptions do pass through
    `OnEventCallback`, but the plugin does not rewrite `InputTranscription` or
    `OutputTranscription`.
- **Streaming trades latency for redaction.** With `StreamingModeSSE`, which
  `console` uses in a terminal, a value can be split across chunks, and streamed
  function call arguments arrive in `PartialArgs`. The plugin drops the content
  and state delta of every partial event. The client receives the reply once,
  redacted, when the final event arrives.
- **Strings in content and state deltas are redacted.** Typed values inside tool
  arguments, tool results and state deltas are rewritten through their JSON form.
  That covers a `[]map[string]string` result and the `*genai.FunctionCall` in a
  confirmation request. A typed value that holds a match comes back as
  JSON-decoded types, and one with nothing to redact keeps its Go type. A value
  `encoding/json` cannot marshal is left as it is. These are not rewritten:
  - A `[]byte` value, which JSON encodes as base64, so the pattern never sees
    the original text.
  - Attachments in `InlineData` parts. With `SaveInputBlobsAsArtifacts` they are
    written to the artifact service as they arrived.
  - An agent's `OutputArtifact`, which is saved before the plugin sees the event.
  - Non-text part fields such as `ExecutableCode` or `CodeExecutionResult`.
  - Other event fields, such as grounding and citation metadata,
    `CustomMetadata`, `ErrorMessage`, `Output` and
    `Actions.RequestedToolConfirmations`.
- **State holds the placeholder, within the turn too.** The session copies the
  redacted state delta into live state, so a later tool in the same turn reads
  the placeholder from any key the plugin redacted. That includes `temp:` keys,
  which the plugin redacts like any other because the caller receives the event
  before the session drops them.
- **A confirmed tool gets the placeholder.** A tool with `RequireConfirmation`
  runs in the run that answers the confirmation, after the first run's originals
  are gone, so it receives the placeholder instead of the value.
- **Register observer plugins before this one.** The runner stops at the first
  plugin whose `OnEventCallback` or `OnUserMessageCallback` returns a value. This
  plugin returns one for every message and event it redacts, so the plugins
  after it never see those. A plugin that only observes and returns `nil`, such
  as `agentanalytics`, loses no callbacks when registered first. It then sees
  raw values, so scrub its output with its own `ContentFormatter` or
  `PayloadColumnDenylist`. A plugin that returns a replacement event goes after
  this one, or it skips redaction.
- **Bound the in-memory vault.** The runner defers `AfterRunCallback` only after
  it stores the user message. A run that fails while storing it, on an artifact
  save or session append error, leaves its entry behind. So does a caller that
  stops reading at the user event yielded by `runner.WithYieldUserMessage`. Real
  services should expire entries with a TTL or size bound.
- **A regular expression is only an example.** Swap `redact` for a call to a
  data loss prevention service, or for whatever rule your data needs.
- **Values that should never reach the model** need a different approach: keep
  them out of the conversation entirely and let a tool fetch them.
