# Unreleased Changes

## Breaking & Behavior Changes

- **model,session,adkrest:** Adds `model.LLMResponse.LiveSessionID` (embedded on `session.Event`), stamped on live model and function responses, serialized as `liveSessionId`, stored via `raw_event` in `session/vertexai`, and written to a nullable `live_session_id` column in `session/database` that self-managed schemas must add.
- **model,gemini:** Defaults `"projects/"` model names to Vertex AI when `ClientConfig.Backend` is unset, selects backend live API versions (`v1alpha` on Gemini API, `v1beta1` on Vertex AI) when `HTTPOptions.APIVersion` is unset, and updates live connections to buffer streamed text chunks, merge multi-chunk grounding metadata, flush finished transcriptions, and wrap normal WebSocket 1000 closures with `model.ErrLiveConnectionClosed`.

## Features & Additions

- **model,gemini:** Adds `model.LiveConnector`, `model.LiveConnection`, `model.LiveContextUpdate`, `model.ErrLiveConnectionClosed`, `model.LLMRequest.LiveConnectConfig`, `model.LLMResponse.GoAway`, `model.LLMResponse.VoiceActivity`, and `Connect` on Gemini models.
