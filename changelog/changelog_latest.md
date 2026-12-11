# Unreleased Changes

## Breaking & Behavior Changes

- **runner,agenttool:** Inherited `OnEventCallback` plugin hooks on a calling runner now receive events from nested runs started via `agenttool.New` while suppressing nested partial SSE chunks when the calling run is non-streaming, and `agenttool.Config` adds `DisablePlugins` to run a wrapped agent without inheriting caller plugins.
- **agenttool:** Nested sessions now seed caller `temp:` state one-way (with shallow-copied top-level maps and slices) alongside pending `Actions().StateDelta` entries, share the calling runner's `memory.Service`, and write non-partial non-`temp:` state updates back to the caller, failing the call if a write fails.
- **agenttool:** Nested runs drain the full event stream, ignore committed partial chunks unless the stream ends unclosed, return the latest `ErrorMessage` under `"result"` with a `nil` error when no text was produced, fail on unanswered `RequestedInput` pauses, validate composite sub-agent `OutputSchema` replies (including arrays, scalars, nullables, and markdown-fenced JSON), and set `SkipSummarization` only when the call succeeds without error or panic.
- **agenttool:** Nested runs now forward `RunConfig.SaveInputBlobsAsArtifacts`, inherit active token-threshold compaction (skipping post-invocation compaction and lazily building per-agent default summarizers), and propagate `ContextCacheConfig` with TTL capped at 5 minutes.
- **llmagent:** Single-turn workflow-node `OutputSchema` validation in `ProcessLLMAgentOutput` now strips wrapping markdown code fences before parsing JSON objects.
