# Unreleased Changes

## Breaking & Behavior Changes

- **llminternal:** Request history rearrangement now drops orphaned function responses while keeping sibling non-response parts, splits multi-call trailing response events per owning call (failing if a plain event follows the newest owner), and drops superseded model replies between updates of the same call. Previously, non-response parts were dropped, reused IDs could misattribute, and split trailing responses failed.
