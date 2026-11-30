# Unreleased Changes

## Breaking & Behavior Changes

- **agenttool:** Nested runs in `tool/agenttool` now ignore events with `Partial` set to `true`, so partial `ErrorMessage` or `ErrorCode` chunks do not fail the call and trailing partial chunks do not overwrite the last non-partial reply. Previously partial error chunks failed the tool call and trailing partial chunks replaced the committed result.
