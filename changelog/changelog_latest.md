# Unreleased Changes

## Breaking & Behavior Changes

- **agenttool:** When `Config.SkipSummarization` is enabled in `tool/agenttool`, `Actions.SkipSummarization` is now set to `true` only on success and cleared to `false` on any error, including when set by a `BeforeToolCallback`. Previously `SkipSummarization` was enabled before execution and stayed `true` on failure, hiding errors from the calling model.
