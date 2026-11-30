# Unreleased Changes

## Breaking & Behavior Changes

- **session:** `InMemoryService` and `session/database` now accept user `""`, add `ListRequest.FilterEmptyUserID`, return `session.ErrNotFound` on `Get` and `nil` on `Delete` for empty session IDs, and trim in-memory session ID whitespace, while REST and Agent Engine reject empty user IDs. Previously, empty IDs failed validation and in-memory IDs kept surrounding spaces.
