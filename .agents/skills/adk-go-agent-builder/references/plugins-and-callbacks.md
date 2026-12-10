# Plugins and callbacks

ADK Go has two places to hook into a run:

- **Agent callbacks** sit on one agent's config: `BeforeAgentCallbacks`,
  `AfterAgentCallbacks` (any agent), and `BeforeModelCallbacks`,
  `AfterModelCallbacks`, `OnModelErrorCallbacks`, `BeforeToolCallbacks`,
  `AfterToolCallbacks`, `OnToolErrorCallbacks` (`llmagent.Config`).
- **Plugins** are built with `plugin.New(plugin.Config{...})` and registered on
  the runner in `runner.Config.PluginConfig.Plugins`, or on
  `launcher.Config.PluginConfig` with the launcher. A plugin applies to every
  agent the runner runs, and adds run-level hooks that agents do not have:
  `OnUserMessageCallback`, `BeforeRunCallback`, `AfterRunCallback`,
  `OnEventCallback`.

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
- **`BeforeAgentCallback` is the exception.** An error from it is reported to
  the caller of `Run`, but the agent still runs. To block an agent, return
  content.

What a returned value does, per hook:

| Hook | A non-nil return |
|---|---|
| `BeforeModelCallback` | skips the model call and is used as its response |
| `AfterModelCallback` | replaces the model's response |
| `BeforeToolCallback` | skips the tool and is used as its result |
| `AfterToolCallback` | replaces the tool's result |
| `BeforeAgentCallback` | skips the agent and is emitted as its reply |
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
  calls from the original event's content, so editing that event in place
  changes the arguments the tool receives.
- **`BeforeModelCallback` changes one request only.** Adding, removing or
  replacing contents and parts in `req.Contents` is not stored. This is the
  place to add something the model should see now but that must not be
  persisted. Values nested inside function call arguments and function
  responses are shared with the stored events, so replace those maps rather
  than editing them in place.
- **State keys with the `temp:` prefix are not stored**, but the prefix covers
  state only. It does not keep a value out of messages, tool calls or tool
  results.

### Redacting before storage

Sometimes a value must stay out of the session while the model and tools still
see it during the turn it was given in. Combine four hooks in one plugin:

- `OnUserMessageCallback` and `OnEventCallback` replace the value with a
  placeholder.
- `BeforeModelCallback` restores this invocation's originals in the request.
- `AfterRunCallback` forgets them.

See `examples/redaction`, whose test checks each of those properties.

This section describes `Runner.Run`. `Runner.RunLive` never calls
`OnUserMessageCallback`: live user input reaches the session as transcription
events, which pass through `OnEventCallback`.

Redaction in a plugin does not reach every copy of the content. Check the ones
your application uses:

- telemetry, when message content capture is on
- the `agentanalytics` plugin, which logs events
- attachments (`InlineData` parts). With `RunConfig.SaveInputBlobsAsArtifacts`
  the runner writes them to the artifact service after `OnUserMessageCallback`
  returns, so strip or replace them there if they must not be saved

## Traps

- **Callbacks can run concurrently.** Tool calls from one model response run in
  parallel by default, and parallel sub-agents run at the same time. Guard any
  state a callback shares, and key per-invocation data by
  `ctx.InvocationID()`. A `Run` that answers a paused long-running call
  reuses the paused run's invocation ID, so data keyed by it must not assume
  one `Run` per ID.
- **A tool error is not a run error.** A tool that returns an error reaches the
  model as an `{"error": ...}` result, and the run continues. Use
  `OnToolErrorCallback` to replace that result.
- **A plugin placed before yours can skip it.** Because the first non-nil
  return wins, register plugins that must always run, such as redaction or
  policy, first. The cost: when a plugin replaces a message or an event, no
  later plugin's `OnUserMessageCallback` or `OnEventCallback` sees it at all,
  neither the original nor the replacement. That includes `loggingplugin` and
  `agentanalytics`.
- **`AfterAgentCallback` does not run** when the caller stops iterating or the
  invocation ends early. For cleanup, prefer the plugin's `AfterRunCallback`.
  It runs once the user's message is stored, including when the caller stops
  iterating or `BeforeRunCallback` ends the run. It does not run when storing
  the message fails, for example when `OnUserMessageCallback` returns an
  error, so don't leave state behind in `OnUserMessageCallback` that only
  `AfterRunCallback` removes.

## Built-in plugins

Under `plugin/`: `loggingplugin` (logs each stage), `retryandreflect` (replaces
a tool error with guidance for the model to correct its call and try again, up
to a retry limit), `functioncallmodifier` (adds arguments to tool declarations
and moves the values the model sends for them into session state), and
`agentanalytics` (BigQuery event logging, a separate Go module). Read the
package doc before using one.
