# Unreleased Changes

## Breaking & Behavior Changes

- **model:** Adds `model.LLMResponse.LiveSessionID` (embedded on `session.Event`), populated on `RunLive` and live function responses, serialized as `liveSessionId`, stored via `raw_event` in `session/vertexai`, and written to a new nullable `live_session_id` database column that self-managed schemas must add. Previously, live events carried no session ID and did not write `live_session_id`.
