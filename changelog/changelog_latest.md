# Unreleased Changes

## Breaking & Behavior Changes

- **llminternal:** Agent transfer system instructions now render names and descriptions as plain text without HTML escaping, omit the parent fallback line under non-LLM parents (`SequentialAgent`, `LoopAgent`, `ParallelAgent`), and drop `github.com/google/safehtml` from `go.mod`. Previously, special characters were HTML-escaped and instructions referenced unreachable non-LLM parents.
