# Unreleased Changes

## Features & Additions

- **plugin:** Adds package `plugin/contextfilter` with `New` and `Config` (`Name`, `NumInvocationsToKeep`, `RemoveAmount`, `CustomFilter`) to trim model requests to recent user invocations while keeping function calls paired with their responses. Filter errors or panics record on the active trace span and leave the request unchanged.
