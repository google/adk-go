# Unreleased Changes

## Breaking & Behavior Changes

- **llminternal:** Merged parallel function response events now receive a fresh event ID from `platform.NewUUID`, keep the session's matching value for shared map or non-empty slice state keys, and fail the turn on state read errors. Previously, merged responses reused the first event's ID and let call order overwrite shared container writes.
