# Unreleased Changes

## Breaking & Behavior Changes

- **vertexai:** In `session/vertexai`, `Create`, `Get`, and `Delete` extract short IDs from same-engine `.../sessions/<id>` names and reject foreign-engine ones, all four methods including `AppendEvent` reject IDs outside `^[A-Za-z0-9_-]+$` locally, and `AppendEvent` returns an error on a `nil` session. Previously, invalid IDs hit the backend and `nil` sessions panicked.
