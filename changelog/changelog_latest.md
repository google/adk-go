# Unreleased Changes

## Breaking & Behavior Changes

- **session:** Calling `Get` with a negative `GetRequest.NumRecentEvents` across `session.InMemoryService`, `session/database`, and `session/vertexai` now returns `"num_recent_events must not be negative, got <n>"` before lookup, even when `GetRequest.ExcludeEvents` is `true`. Previously, negative values were silently ignored and returned all stored events.
