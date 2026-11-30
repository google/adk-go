# Unreleased Changes

## Breaking & Behavior Changes

- **llmagent:** An `LlmAgent` configured with `OutputKey` and no `OutputSchema` now accumulates text across every non-partial event and stores the running total in `StateDelta` for both `Run` and `RunLive`. Previously, only the final turn's text was saved, dropping text emitted before or between tool calls.
