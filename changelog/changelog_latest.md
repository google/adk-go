# Unreleased Changes

## Features & Additions

- **runner:** Adds `CustomMetadata` to `agent.RunConfig` and `agent.LiveRunConfig` so `Runner.Run` and `Runner.RunLive` merge caller-supplied metadata into every persisted and yielded event. Event-owned keys take precedence on conflict, and reserved framework keys (`__adk_internal_*`, `adk.workflow.*`, `adk:before_run_reply`) are dropped.
