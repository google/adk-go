# Unreleased Changes

## Breaking & Behavior Changes

- **workflow:** LLM agent nodes created with `workflow.NewAgentNode`, `workflow.NewAgentNodeTyped`, or `workflow.NewAgentNodeWithSchemas` now default `RerunOnResume` to `&true` and re-run with the tool answer on resume (set `RerunOnResume: new(false)` to opt out). Previously, `RerunOnResume` stayed `nil` and the workflow passed the raw tool answer straight to the next node.
