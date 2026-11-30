# Unreleased Changes

## Breaking & Behavior Changes

- **workflow:** Breaking from event iteration or canceling a node context now stops workflow nodes with `ctx.Err()` before running tool calls, and `ParallelWorker` skips canceled retries while starting uncapped (`maxConcurrency` `0`) items after sibling failures. Previously, nodes could still run tools after caller break, and uncapped `ParallelWorker` skipped items after a sibling failed.
