# Unreleased Changes

## Breaking & Behavior Changes

- **session:** Adds `session.ErrStaleSession`, wrapped by `session/database` on stale `AppendEvent` calls for `errors.Is` checks, and serializes concurrent appends per session so SQLite stores one event and returns `session.ErrStaleSession`. Previously, no sentinel existed and concurrent SQLite appends could fail with `"database is locked"`.
