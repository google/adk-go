# Unreleased Changes

## Breaking & Behavior Changes

- **model,gemini:** Defaults `"projects/"` model names to Vertex AI when `ClientConfig.Backend` is unset, selects backend live API versions (`v1alpha` on Gemini API, `v1beta1` on Vertex AI) when `HTTPOptions.APIVersion` is unset, and updates live connections to buffer streamed text chunks, merge multi-chunk grounding metadata, flush finished transcriptions, and wrap normal WebSocket 1000 closures with `model.ErrLiveConnectionClosed`.

## Features & Additions

- **model,gemini:** Adds `model.LiveConnector`, `model.LiveConnection`, `model.LiveContextUpdate`, `model.ErrLiveConnectionClosed`, `model.LLMRequest.LiveConnectConfig`, `model.LLMResponse.GoAway`, `model.LLMResponse.VoiceActivity`, and `Connect` on Gemini models.
- **exp/cascadelive:** Adds experimental `CascadeLive`, `Config`, `New`, `ErrInvalidConfig`, `LiveIngress`, `LiveEgress`, `IngressEvent` (`PartialTranscript`, `UserTurnFinished`, `UserSpeechStarted`), and `EgressEvent` (`AudioChunk`, `AgentSpokenOutput`) to compose text LLMs with speech-to-text and text-to-speech transforms in live sessions.
- **exp/cascadelive:** Adds experimental `GeminiSTT`, `GeminiSTTConfig`, `NewGeminiSTT`, `GeminiTTS`, `GeminiTTSConfig`, and `NewGeminiTTS` for Gemini streaming live transcription and sentence-level text-to-speech synthesis.
