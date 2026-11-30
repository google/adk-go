# Unreleased Changes

## Breaking & Behavior Changes

- **llminternal:** In `Instruction`, `GlobalInstruction`, and `InjectSessionState` in `util/instructionutil`, `{artifact.<name>}` placeholders with nil `InlineData.Data` and a non-media MIME type now render `[Artifact: <name>, type: <mime>. No inline data was provided.]`, replacing any `Text` on that part. Previously those placeholders rendered an empty string or the part's `Text`.
