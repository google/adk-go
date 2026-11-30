# Unreleased Changes

## Breaking & Behavior Changes

- **database:** The `session/database` service now persists `FinishReason`, `ModelVersion`, `AvgLogprobs`, `LogprobsResult`, and `SessionResumptionHandle` in five new nullable `events` columns (`finish_reason`, `model_version`, `avg_logprobs`, `logprobs_result`, `session_resumption_handle`); schemas managed without `AutoMigrate` must add them. Previously, those fields were dropped on write and returned empty on `Get`.
