# Unreleased Changes

## Breaking & Behavior Changes

- **artifact:** `SaveRequest.Validate` in `artifact` now accepts empty text parts on `InMemoryService` and `artifact/gcsartifact`, `InMemoryService` stores and loads external `FileData` parts, and `InMemoryService.GetArtifactVersion` reports `text/plain` or `FileData.MIMEType`. Previously, saving empty text or non-reference `FileData` parts returned a validation error and `GetArtifactVersion` returned an empty media type.
