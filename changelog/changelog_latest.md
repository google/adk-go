# Unreleased Changes

## Breaking & Behavior Changes

- **model,session,adkrest:** Adds `model.LLMResponse.LiveSessionID` and database `live_session_id` column.
- **model,gemini:** Adds `LiveConnector`, Gemini live client updates, and live connection signals.
- **runner,llminternal:** Defaults nil `LiveRunConfig.ResponseModalities` to `AUDIO` in `Runner.RunLive`, enables input and output audio transcription by default on `LiveRunConfig` unless opted out, routes live runs through `model.LiveConnector` and `agent.LiveRequestQueue`, reconnects with bounded backoff on `GoAway` and resumable disconnects, hands off live sessions across `transfer_to_agent` and `task_completed`, skips `OutputSchema` in live runs, and makes `LiveSession.Close` interrupt history replay and wait for connection and streaming-tool goroutines to stop.

## Features & Additions

- **runner,llmagent:** Adds `runner.WithLiveRequestQueue`, persists `LiveRequest.StateDelta` while keeping `temp:` keys in memory, flushes cached live audio and visual frames without ending the run on save errors, and prevents duplicate `OutputKey` writes after a live transfer.
