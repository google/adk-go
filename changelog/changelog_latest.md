# Unreleased Changes

## Breaking & Behavior Changes

- **tool:** `FilterToolset` and `WithConfirmation` in `tool` now forward `ProcessRequest`, `WithConfirmation` also forwards `DefersResponse` and `DisplayResultOnSkipSummarization`, and request preprocessing runs own tools first, then each toolset's `ProcessRequest` before its listed tools. Previously, wrappers dropped those hooks and flags, and every tool hook ran before every toolset hook.
