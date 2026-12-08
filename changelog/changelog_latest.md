# Unreleased Changes

## Features

- **model:** Adds `model.LiveConnector`, `model.LiveConnection`, `model.LiveContextUpdate`, `model.ErrLiveConnectionClosed`, `model.LLMRequest.LiveConnectConfig`, `model.LLMResponse.GoAway`, and `model.LLMResponse.VoiceActivity`.
- **agent,artifact:** Tool and callback artifact saves keep custom metadata through `SaveWithMetadata` on the session artifacts and the forwarding service.
- **agent:** Adds `agent.LiveRequestQueue`, `agent.WithLiveRequestQueue`, `agent.LiveRequestQueueFromContext`, `agent.RunConfig.Live`, `LiveRequest.Partial`, `LiveRequest.AudioStreamEnd`, `LiveRequest.Close`, and `LiveRunConfig` connection options (`DisableInputAudioTranscription`, `DisableOutputAudioTranscription`, `ExplicitVADSignal`, `EnableAffectiveDialogSet`, `HistoryConfig`, `ContextWindowCompression`, `AvatarConfig`, `TranslationConfig`).
- **agent:** Adds `agent.LiveAgent`, `agent.RunLive`, and `agent.Config.RunLive` so custom agents can run live and callers can start a live run of any agent directly.

## Breaking & Behavior Changes

- **model,session,adkrest:** Adds `model.LLMResponse.LiveSessionID` (embedded on `session.Event`), serialized as `liveSessionId`, stored via `raw_event` in `session/vertexai`, and written to a nullable `live_session_id` column in `session/database` that self-managed schemas must add.
- **agent:** Adds `StateDelta` (`map[string]any`) to `agent.LiveRequest`, making `agent.LiveRequest` uncomparable with `==`.
- **gemini:** The Gemini live connection buffers streamed text chunks as partial events followed by one joined complete turn event, and stamps `LiveSessionID` on its responses.
