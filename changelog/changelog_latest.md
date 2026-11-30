# Unreleased Changes

## Breaking & Behavior Changes

- **workflow:** `NewRequestInputEvent` in `workflow` now writes the response schema under `response_schema` (exported as `ResponseSchemaArg`) and emits `nil` for an absent `message` or schema, while resume validates `response_schema` and JSON-map schemas with `ErrInvalidResumeResponse`. Previously, it wrote `responseSchema`, used an empty string for a missing `message`, and skipped those stored schemas.
