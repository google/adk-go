# Unreleased Changes

## Breaking & Behavior Changes

- **compaction:** `LLMSummarizer` in `session/compaction` now omits `adk_request_credential` calls and responses from compaction transcripts and shrink calculations, and `SummarizeEvents` always sets the returned content role to `genai.RoleModel` without mutating the model response. Previously credential-request payloads were sent to the summarization model and non-model roles were left unchanged.
