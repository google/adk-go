# Unreleased Changes

## Features

- **model:** Adds `model.LiveConnector`, `model.LiveConnection`, `model.LiveContextUpdate`, `model.ErrLiveConnectionClosed`, `model.LLMRequest.LiveConnectConfig`, `model.LLMResponse.GoAway`, and `model.LLMResponse.VoiceActivity`.

## Breaking & Behavior Changes

- **model,session,adkrest:** Adds `model.LLMResponse.LiveSessionID` (embedded on `session.Event`), serialized as `liveSessionId`, stored via `raw_event` in `session/vertexai`, and written to a nullable `live_session_id` column in `session/database` that self-managed schemas must add.
