# Unreleased Changes

## Breaking & Behavior Changes

- **workflow:** Resumed nodes in `workflow` now rebuild their branch from their own events, using a descendant's interrupt only when the node has no event of its own. Previously, a descendant pausing on a sub-branch or override branch overwrote the parent's branch on resume and pushed the child one level deeper.
