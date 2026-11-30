# Unreleased Changes

## Breaking & Behavior Changes

- **vertexai:** Events read back from `session/vertexai` now populate `VideoMetadata`, `FunctionCall.PartialArgs`, `FunctionCall.WillContinue`, and `FunctionResponse.Parts`. Previously, those content part fields were dropped during event retrieval.
