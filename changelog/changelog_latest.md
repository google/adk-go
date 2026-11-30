# Unreleased Changes

## Breaking & Behavior Changes

- **agent:** Calling `Agent()` on a tool or callback context now returns the active `agent.Agent` without logging a warning. Previously, both contexts returned `nil` and logged a warning on every call.
