# Unreleased Changes

## Breaking & Behavior Changes

- **exitlooptool:** The `exit_loop` tool in `tool/exitlooptool` now declares an open object response schema (`"additionalProperties": true`) so `{"result": null}` passes validation, while keeping `Escalate`, `SkipSummarization`, and its `nil` return value unchanged. Previously, the declared schema required all response values to be strings.
