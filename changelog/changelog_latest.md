# Unreleased Changes

## Features & Additions

- **compaction:** Adds `NewSummaryEvent` in `session/compaction` so callers running a `Summarizer` outside a runner can build the same stamped summary event with author, covered timestamp bounds, and token usage that the runner stores.
