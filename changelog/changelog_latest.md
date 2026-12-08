# Unreleased Changes

## Features

- **model:** Adds `model.LiveConnector`, `model.LiveConnection`, `model.LiveContextUpdate`, `model.ErrLiveConnectionClosed`, `model.LLMRequest.LiveConnectConfig`, `model.LLMResponse.GoAway`, and `model.LLMResponse.VoiceActivity`.
- **agent,artifact:** Tool and callback artifact saves keep custom metadata through `SaveWithMetadata` on the session artifacts and the forwarding service.
- **agent:** Adds `agent.LiveRequestQueue`, `agent.WithLiveRequestQueue`, `agent.LiveRequestQueueFromContext`, `agent.RunConfig.Live`, `LiveRequest.Partial`, `LiveRequest.AudioStreamEnd`, `LiveRequest.Close`, and `LiveRunConfig` connection options (`DisableInputAudioTranscription`, `DisableOutputAudioTranscription`, `ExplicitVADSignal`, `EnableAffectiveDialogSet`, `HistoryConfig`, `ContextWindowCompression`, `AvatarConfig`, `TranslationConfig`).
- **agent:** Adds `agent.LiveAgent`, `agent.RunLive`, and `agent.Config.RunLive` so custom agents can run live and callers can start a live run of any agent directly.
- **gemini:** `gemini.NewModel` implements `model.LiveConnector`, defaults `projects/` model names to the Vertex AI backend, and selects the live API version (`v1alpha` on Gemini API, `v1beta1` on Vertex AI) unless the caller set one.
- **llminternal:** The live media cache can keep user image frames and pack them into one uncompressed ZIP artifact with a `metadata.json` manifest; each cache is saved independently and a failed save drops only that cache.
- **runner:** Adds `runner.WithLiveRequestQueue`.
- **exp/cascadelive:** Adds the experimental `cascadelive` package with the `LiveIngress` and `LiveEgress` transform interfaces and their ingress and egress events.
- **exp/cascadelive:** Adds `GeminiSTT`, a `LiveIngress` over Gemini streaming live transcription.
- **exp/cascadelive:** Adds `GeminiTTS`, a `LiveEgress` over Gemini streaming text-to-speech.
- **exp/cascadelive:** Adds experimental `CascadeLive`, a `model.LiveConnector` that composes a text model with `LiveIngress` and `LiveEgress` transforms, with barge-in interruption and mid-session context updates.

## Breaking & Behavior Changes

- **model,session,adkrest:** Adds `model.LLMResponse.LiveSessionID` (embedded on `session.Event`), serialized as `liveSessionId`, stored via `raw_event` in `session/vertexai`, and written to a nullable `live_session_id` column in `session/database` that self-managed schemas must add.
- **agent:** Adds `StateDelta` (`map[string]any`) to `agent.LiveRequest`, making `agent.LiveRequest` uncomparable with `==`.
- **gemini:** The Gemini live connection buffers streamed text chunks as partial events followed by one joined complete turn event, and stamps `LiveSessionID` on its responses.
- **runner,agent:** Runs live through `model.LiveConnector`: defaults nil `LiveRunConfig.ResponseModalities` to `AUDIO` in `Runner.RunLive`, enables input and output audio transcription by default unless opted out, stamps `LiveSessionID` on live model and function response events, reconnects on GoAway through the reconnect policy, honors `LiveRequestQueue`, `LiveRequest.StateDelta`/`Partial`/`AudioStreamEnd`/`Close`, and makes `LiveSession.Close` wait for the run's goroutines to stop (so `Close` must not be called from a tool, callback or processor of the same run).
- **runner,agent:** Live runs hand the live session to `transfer_to_agent` targets: the target opens a new live connection without the resumption handle, the transfer's function response is persisted before the target starts, and held events are persisted before an event of another author or a transfer.
- **llminternal:** With `SaveLiveBlob`, live runs also archive user image frames into a ZIP artifact, emit the `Interrupted` event before saving model audio on a barge-in, and keep `TurnComplete` and `Interrupted` events in the stream when an artifact save fails.
