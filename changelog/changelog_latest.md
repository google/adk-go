# Unreleased Changes

## Breaking & Behavior Changes

- **llminternal:** SSE stream aggregation now yields nil `Content` on finish-only streams, keeps one `adk-` ID across partial and final ID-less function calls, preserves `ModelVersion` and `ErrorCode`/`ErrorMessage` across trailing chunks, and separates consecutive calls. Previously, finish-only streams returned empty `Content`, ID-less calls changed IDs, trailing chunks dropped metadata, and nil chunks panicked.
