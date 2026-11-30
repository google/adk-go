# Unreleased Changes

## Breaking & Behavior Changes

- **artifact:** Request `Validate` methods and both in-memory and GCS services in `artifact` now reject unsafe `AppName`, `UserID`, and `SessionID` values (NUL bytes, leading slashes, drive prefixes, traversal, or reserved segments) via `ValidatePathSegment` and wrap input and reference errors with `ErrInputValidation`. Previously, validation only checked non-empty IDs and slashes in filenames.
