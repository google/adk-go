# Unreleased Changes

## Breaking & Behavior Changes

- **model,session,adkrest:** Adds `model.LLMResponse.LiveSessionID` (embedded on `session.Event`), stamped on live model and function responses, serialized as `liveSessionId`, stored via `raw_event` in `session/vertexai`, and written to a nullable `live_session_id` column in `session/database` that self-managed schemas must add.
- **model,gemini:** Defaults `"projects/"` model names to Vertex AI when `ClientConfig.Backend` is unset, selects backend live API versions (`v1alpha` on Gemini API, `v1beta1` on Vertex AI) when `HTTPOptions.APIVersion` is unset, and updates live connections to buffer streamed text chunks, merge multi-chunk grounding metadata, flush finished transcriptions, and wrap normal WebSocket 1000 closures with `model.ErrLiveConnectionClosed`.
- **llminternal:** Derives saved live audio artifact file extensions from `audio/*` MIME subtypes instead of defaulting non-MP3 audio to `.pcm`, skips live cache saves without panicking when no artifact service is configured, stamps the invocation `Branch` on flushed live artifact events, and detaches cached media before saving so caches flush independently.
- **llminternal,artifact:** Adds `AudioCacheManager.CacheVisualFrame` to pack cached user `image/*` frames into uncompressed ZIP archives with summary `CustomMetadata`, forwards `CustomMetadata` through `internal/artifact` `SaveWithMetadata` and `NewForwardingService`, and adds `googlellm.IsAudioPart`, `googlellm.FilterOutMediaParts`, and `googlellm.FilterOutMediaHistory` for replayed live history.
- **gemini:** Drops audio file references, not only inline audio, from the history a Gemini live connection replays.

## Features & Additions

- **model,gemini:** Adds `model.LiveConnector`, `model.LiveConnection`, `model.LiveContextUpdate`, `model.ErrLiveConnectionClosed`, `model.LLMRequest.LiveConnectConfig`, `model.LLMResponse.GoAway`, `model.LLMResponse.VoiceActivity`, and `Connect` on Gemini models.
- **agent:** Adds `agent.ArtifactMetadataSaver`, an optional interface for an `agent.Artifacts` that stores custom metadata with a saved artifact.
