# Unreleased Changes

## Breaking & Behavior Changes

- **model,session,adkrest:** Adds `model.LLMResponse.LiveSessionID` (embedded on `session.Event`), stamped on live model and function responses, serialized as `liveSessionId`, stored via `raw_event` in `session/vertexai`, and written to a nullable `live_session_id` column in `session/database` that self-managed schemas must add.
- **model,gemini:** Defaults `"projects/"` model names to Vertex AI when `ClientConfig.Backend` is unset, selects backend live API versions (`v1alpha` on Gemini API, `v1beta1` on Vertex AI) when `HTTPOptions.APIVersion` is unset, and updates live connections to buffer streamed text chunks, merge multi-chunk grounding metadata, flush finished transcriptions, and wrap normal WebSocket 1000 closures with `model.ErrLiveConnectionClosed`.
- **llminternal:** Derives saved live audio artifact file extensions from `audio/*` MIME subtypes instead of defaulting non-MP3 audio to `.pcm`, skips live cache saves without panicking when no artifact service is configured, stamps the invocation `Branch` on flushed live artifact events, and detaches cached media before saving so caches flush independently.
- **llminternal,artifact:** Adds `AudioCacheManager.CacheVisualFrame` to pack cached user `image/*` frames into uncompressed ZIP archives with summary `CustomMetadata`, forwards `CustomMetadata` through `internal/artifact` `SaveWithMetadata` and `NewForwardingService`, and adds `googlellm.IsAudioPart`, `googlellm.FilterMediaParts`, and `googlellm.FilterMediaHistory` for replayed live history.
- **agent:** Adds `StateDelta` (`map[string]any`) to `agent.LiveRequest`, making `agent.LiveRequest` uncomparable with `==`, and updates `sequentialagent` live sessions to normalize and validate user requests, route sends to an attached `agent.LiveRequestQueue`, and return `io.EOF` once closed or finished.
- **agent:** Adds `agent.LiveRequestQueue`, `agent.WithLiveRequestQueue`, `agent.LiveRequestQueueFromContext`, `agent.LiveAgent`, `agent.Config.RunLive`, `agent.RunLive`, `agent.RunConfig.Live`, `LiveRequest.Partial`, `LiveRequest.AudioStreamEnd`, `LiveRequest.Close`, and `LiveRunConfig` connection options (`DisableInputAudioTranscription`, `DisableOutputAudioTranscription`, `ExplicitVADSignal`, `EnableAffectiveDialogSet`, `HistoryConfig`, `ContextWindowCompression`, `AvatarConfig`, `TranslationConfig`).

## Features & Additions

- **model,gemini:** Adds `model.LiveConnector`, `model.LiveConnection`, `model.LiveContextUpdate`, `model.ErrLiveConnectionClosed`, `model.LLMRequest.LiveConnectConfig`, `model.LLMResponse.GoAway`, `model.LLMResponse.VoiceActivity`, and `Connect` on Gemini models.
