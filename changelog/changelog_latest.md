# Unreleased Changes

## Breaking & Behavior Changes

- **llminternal:** Each streamed model response event now receives its own cloned `Actions.StateDelta` and `Actions.ArtifactDelta` maps, so partial SSE events no longer reflect `OutputKey` or later callback writes and callers needing `OutputKey` must read the closing event. Previously, events from one streamed call shared delta maps, mutating earlier partial events.
