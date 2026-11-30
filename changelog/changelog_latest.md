# Unreleased Changes

## Breaking & Behavior Changes

- **runner:** Stopping iteration right after the yielded user message when using `WithYieldUserMessage` with an `LlmAgent` root now invokes plugin `AfterRunCallback` once. Previously, plugins received zero `AfterRunCallback` calls on that early exit.
