# Unreleased Changes

## Breaking & Behavior Changes

- **session:** Adds `session.ErrAlreadyExists`, wrapped on duplicate session IDs by `session.InMemoryService` and `session/database`, and maps it to HTTP `409` in `CreateSessionHandler`. Previously, duplicate creates returned untyped or raw driver errors without a sentinel and `CreateSessionHandler` returned HTTP `500`.
