# Unreleased Changes

## Breaking & Behavior Changes

- **agenttool:** An unanswered `RequestedInput` from a nested agent in `tool/agenttool` now returns an unresolved-call error and clears `SkipSummarization`. Previously the tool call returned an empty result with no error and left `SkipSummarization` enabled.
