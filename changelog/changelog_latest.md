# Unreleased Changes

## Breaking & Behavior Changes

- **model,session,adkrest:** Adds `model.LLMResponse.LiveSessionID` (embedded on `session.Event`), stamped on live model and function responses, serialized as `liveSessionId`, stored via `raw_event` in `session/vertexai`, and written to a nullable `live_session_id` column in `session/database` that self-managed schemas must add.
