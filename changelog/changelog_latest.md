# Unreleased Changes

## Breaking & Behavior Changes

- **workflow:** Nodes after `Start` in `workflow` can now receive `*genai.Content` via `NodeConfig.ContentInput` (auto-enabled for content-typed function and dynamic nodes), `JoinNode` receives the user text as `START` and completes on resume, and `ReconstructRunState` returns `(nil, nil)` for nil `Events()`. Previously, content-typed nodes failed conversion, `JoinNode` got nil for `START`, and resume dropped the start seed.
