# Unreleased Changes

## Features & Additions

- **agent:** Adds `agent.ArtifactVersion` to look up artifact version metadata through an invocation context's artifact service, defaulting to the latest version when `version` is nil and forwarding lookups from nested `agenttool` invocations.
