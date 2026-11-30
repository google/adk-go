# Unreleased Changes

## Breaking & Behavior Changes

- **agenttool:** Wrapped agents in `tool/agenttool` now drain the nested stream, return later text if produced, return `{"result": <latest ErrorMessage>}` with a `nil` error when only `ErrorMessage` appears, and report the latest `ErrorCode` when only error codes appear. Previously the tool failed on the first error event and ran `OnToolErrorCallback`.
