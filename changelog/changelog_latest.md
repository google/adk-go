# Unreleased Changes

## Breaking & Behavior Changes

- **session:** Adds `EventActions.SetModelResponse` (`setModelResponse` in JSON) in `session`, deep-cloned in memory and persisted across `session/database`, `session/vertexai`, and REST payloads, so REST requests carrying `actions.setModelResponse` now populate the event. Previously, the REST API ignored `actions.setModelResponse`.
