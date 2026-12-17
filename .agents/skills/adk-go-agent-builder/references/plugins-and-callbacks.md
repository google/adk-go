# Plugins and callbacks

ADK Go has two places to hook into a run:

- **Agent callbacks** sit on one agent's config: `BeforeAgentCallbacks`,
  `AfterAgentCallbacks` (any agent), and `BeforeModelCallbacks`,
  `AfterModelCallbacks`, `OnModelErrorCallbacks`, `BeforeToolCallbacks`,
  `AfterToolCallbacks`, `OnToolErrorCallbacks` (`llmagent.Config`).
- **Plugins** are built with `plugin.New(plugin.Config{...})` and registered on
  the runner in `runner.Config.PluginConfig.Plugins`, or on
  `launcher.Config.PluginConfig` with the launcher. A plugin applies to every
  agent the runner runs. It adds hooks that agents do not have: the run-level
  `OnUserMessageCallback`, `BeforeRunCallback`, `AfterRunCallback` and
  `OnEventCallback`, and `OnAgentErrorCallback`, which is told about an error
  an agent returned but cannot replace it.
- An agent run through `agenttool` gets the calling runner's plugins for its
  model, tool and agent hooks, but not the run-level ones.

Use a plugin for anything that must hold for the whole application: logging,
redaction, policy, metrics. Use an agent callback for behavior that belongs to
one agent.

## Order and short-circuit

- For model, tool and agent hooks, **plugins run before the agent's own
  callbacks.** If a plugin's callback returns a value or an error, the agent's
  callbacks for that hook do not run.
- Within a list, callbacks run in order, and **the first one to return a
  non-nil value or an error wins.** The rest are skipped. This holds for the
  plugins list too, so the order of `Plugins` matters.
- Returning `nil, nil` means "carry on". It is the only way to observe without
  changing anything.
- **`BeforeAgentCallback` errors are reported to the caller of `Run`.** To
  block an agent, return content.

What a returned value does, per hook:

| Hook | A non-nil return |
|---|---|
| `BeforeModelCallback` | skips the model call and is used as its response |
| `AfterModelCallback` | replaces the model's response |
| `OnModelErrorCallback` | replaces the model error, and the after-model callbacks run on it |
| `BeforeToolCallback` | skips the tool, and the after-tool callbacks run on it |
| `AfterToolCallback` | replaces the tool's result |
| `OnToolErrorCallback` | replaces the tool error, and the after-tool callbacks run on it |
| `BeforeAgentCallback` | skips the agent and is emitted as its reply |
| `AfterAgentCallback` | is emitted as an extra event after the agent's own |
| `OnUserMessageCallback` | replaces the user's message |
| `OnEventCallback` | replaces the event |
| `BeforeRunCallback` | ends the run with that content as the reply |

To change a tool's arguments and still run the tool, edit `args` in place in
`BeforeToolCallback` and return `nil, nil`. The edit reaches the tool, not the
stored function call event.

## What gets stored, and what the model sees next turn

The runner stores every non-partial event in the session, and later turns
rebuild the model's context from the stored events. So whatever a hook returns
for an event is what the next turn sees.

- **`OnUserMessageCallback`'s replacement is what the session stores** as the
  user's message. The user message does not pass through `OnEventCallback`.
- **`OnEventCallback`'s replacement is what the session stores and what the
  caller of `Run` receives.** Return a modified copy. The flow runs function
  calls from the original event's content, so editing that event's content in
  place changes the arguments the tool receives.
- **`BeforeModelCallback` changes one request only, if it replaces values
  rather than editing them in place.** The request holds its own copy of each
  content and part, and of the top-level map of each function call's arguments
  and function response. Values nested inside those maps are shared with the
  stored event, so setting a key in a nested map changes the event the session
  holds. This is the place to add something the model should see now but that
  must not be persisted.
- **State keys with the `temp:` prefix are not stored**, but the prefix covers
  state only. It does not keep a value out of messages, tool calls or tool
  results.

### Redacting before storage

Sometimes a value must stay out of the session while the model and tools still
see it during the turn it was given in. Combine four hooks in one plugin:

- `OnUserMessageCallback` and `OnEventCallback` replace the value with a
  placeholder, in the content and in `Actions.StateDelta`, which is where
  `OutputKey` writes the agent's reply.
- `BeforeModelCallback` restores this invocation's originals in the request.
- `AfterRunCallback` forgets them.

Key the originals by session and invocation ID, and make each placeholder
random. One invocation can span several runs: a `Run` that answers a paused
call (a tool confirmation, a long-running tool, a request for input) reuses the
paused invocation's ID, while `AfterRunCallback` fires after each run. So on
the resumed run the originals are already gone. A placeholder numbered per
invocation could then be minted again for a different value, and restored with
the wrong one. A tool with `RequireConfirmation` runs in that resumed run, so it
receives the placeholder, not the value.

With `StreamingModeSSE` a value can be split across partial events, and
streamed function call arguments arrive in `PartialArgs`, so a rule applied to
each partial misses it. Drop the content and state delta of partial events in
`OnEventCallback`. The caller then receives the reply once, redacted, in the
final event.

Rewrite typed values through their JSON form, not only strings, `map[string]any`
and `[]any`. The original call in a confirmation request is a
`*genai.FunctionCall`, and a tool result can hold typed values such as a
`[]map[string]string`. Return a value with nothing to redact unchanged, so it
keeps its Go type.

State holds the placeholder within the turn too. The session copies the
redacted state delta into live state, so a later tool in the same turn reads
the placeholder from any key the plugin redacted, `temp:` keys included.

See `examples/redaction`, whose test checks each of those properties, and whose
README Notes list the limits below in more detail.

Redaction in a plugin does not reach every copy of the content. Check the ones
your application uses:

- telemetry, which records model inputs and outputs, and tool arguments and
  results, when message content capture is on
- the `agentanalytics` plugin, which logs user messages, events and model
  requests
- a state delta passed with `runner.WithStateDelta`, as the REST server does
  for a request's `stateDelta`. It is put on the user event, which no plugin
  callback rewrites
- `Runner.RunLive`, which stores live user messages without calling
  `OnUserMessageCallback` and runs no model hooks. Its transcriptions pass
  through `OnEventCallback`, in `InputTranscription` and `OutputTranscription`
  rather than in the content
- attachments (`InlineData` parts). With `RunConfig.SaveInputBlobsAsArtifacts`
  the runner writes them to the artifact service after `OnUserMessageCallback`
  returns, so strip or replace them there if they must not be saved
- `[]byte` values, which JSON encodes as base64, so a pattern never sees the
  original text
- an agent's `OutputArtifact`, which is saved before `OnEventCallback` sees the
  event
- non-text part fields such as `ExecutableCode` or `CodeExecutionResult`, and
  other event fields such as grounding metadata, `CustomMetadata`,
  `ErrorMessage`, `Output` and `Actions.RequestedToolConfirmations`

Keeping originals in memory also needs a bound. `AfterRunCallback` does not run
for a run that fails while storing the user message, or whose caller stops
reading at the user event that `runner.WithYieldUserMessage` yields, so those
entries stay behind. Expire entries with a TTL or a size limit.

## Traps

- **Callbacks can run concurrently.** Tool calls from one model response run in
  parallel by default, and parallel sub-agents run at the same time. Guard any
  state a callback shares, and key per-invocation data by session and
  invocation ID, as `examples/redaction` does, so one session cannot read or
  delete another's data.
  A `Run` that answers a paused call reuses the paused invocation's ID, so
  data keyed by it must not assume one `Run` per ID.
- **A tool error is not a run error.** A tool that returns an error reaches the
  model as an `{"error": ...}` result, and the run continues. Use
  `OnToolErrorCallback` to replace that result. `tool.ErrConfirmationRequired`
  and `tool.ErrConfirmationRejected` reach it too, so pass those through with
  `nil, nil`, as `retryandreflect` does, or the model sees your replacement
  instead of the rejection.
- **Only plugins that return replacements need ordering.** Because the first
  non-nil return wins, a plugin that replaces a message or an event hides it
  from every later plugin's `OnUserMessageCallback` or `OnEventCallback`, both
  the original and the replacement. A plugin that only observes and returns
  `nil`, such as `loggingplugin` or `agentanalytics`, never skips a later one,
  so it can go first. It then sees raw values, so scrub its output with its own
  options (`agentanalytics` has `ContentFormatter` and
  `PayloadColumnDenylist`). Among plugins that return replacements, put the
  one that must always run, such as redaction, first.
- **`AfterAgentCallback` does not run** when the caller stops iterating or the
  invocation ends early. For cleanup, prefer the plugin's `AfterRunCallback`.
  It runs once the user's message is stored, including when the caller stops
  iterating or `BeforeRunCallback` ends the run. It does not run when storing
  the message fails, for example when `OnUserMessageCallback` returns an
  error, or when the caller stops at the user event yielded by
  `runner.WithYieldUserMessage`. So state that only `AfterRunCallback`
  removes needs a bound, such as a TTL or a size limit.

## Built-in plugins

Under `plugin/`: `loggingplugin` (logs each stage), `retryandreflect` (replaces
a tool error with guidance for the model to correct its call and try again, up
to a retry limit), `functioncallmodifier` (adds arguments to tool declarations
and moves the values the model sends for them into session state), and
`agentanalytics` (BigQuery event logging, a separate Go module). Read the
package doc before using one.
