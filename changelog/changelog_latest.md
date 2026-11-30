# Unreleased Changes

## Breaking & Behavior Changes

- **llmagent:** An `LlmAgent` now lists toolsets concurrently and skips a failing toolset's `Tools` error unless the run context is done, while adding `tool.AsToolset` to wrap one `tool.Tool` as a `tool.Toolset`. Previously, toolsets ran sequentially and any listing error failed the entire model step.
