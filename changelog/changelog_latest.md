# Unreleased Changes

## Breaking & Behavior Changes

- **llminternal:** Placeholder resolution and `InjectSessionState` in `util/instructionutil` now include the missing key and agent name in state errors (preserving `session.ErrStateKeyNotExist`), prefix artifact errors with the agent name (preserving `fs.ErrNotExist`), and return errors for nil parts or unavailable sessions. Previously errors omitted those names and nil parts or session-less contexts panicked.
