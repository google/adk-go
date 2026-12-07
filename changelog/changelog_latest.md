# Unreleased Changes

## Breaking & Behavior Changes

- **agent:** Adds `StateDelta` (`map[string]any`) to `agent.LiveRequest`, making `agent.LiveRequest` uncomparable with `==`, and updates `sequentialagent` live sessions to normalize and validate user requests, route sends to an attached `agent.LiveRequestQueue`, and return `io.EOF` once closed or finished.
- **agent:** Adds `agent.LiveRequestQueue`, `agent.WithLiveRequestQueue`, `agent.LiveRequestQueueFromContext`, `agent.LiveAgent`, `agent.Config.RunLive`, `agent.RunLive`, `agent.RunConfig.Live`, `LiveRequest.Partial`, `LiveRequest.AudioStreamEnd`, `LiveRequest.Close`, and `LiveRunConfig` connection options (`DisableInputAudioTranscription`, `DisableOutputAudioTranscription`, `ExplicitVADSignal`, `EnableAffectiveDialogSet`, `HistoryConfig`, `ContextWindowCompression`, `AvatarConfig`, `TranslationConfig`).
