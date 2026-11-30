# Unreleased Changes

## Breaking & Behavior Changes

- **agenttool:** Nested sessions in `tool/agenttool` now seed pending `Actions().StateDelta` values while excluding `temp:` keys, and propagate non-partial non-`temp:` state writes back to the caller, failing the tool call if a write fails. Previously nested runs missed pending deltas, leaked `temp:` keys, and discarded state updates.
