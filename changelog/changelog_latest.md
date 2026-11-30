# Unreleased Changes

## Breaking & Behavior Changes

- **artifact:** `ListRequest.Validate` and `Service.List` in `artifact` now accept an empty `SessionID` when `AppName` and `UserID` are set, returning only `user:`-scoped filenames, and `artifact/gcsartifact` skips the session prefix query. Previously, listing without a `SessionID` failed with a missing-field error.
