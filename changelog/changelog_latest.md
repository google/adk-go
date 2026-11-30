# Unreleased Changes

## Breaking & Behavior Changes

- **session:** The REST API now preserves `actions.endOfAgent` and `actions.agentState` on posted and listed events, backed by new `session.EventActions.EndOfAgent` and `session.EventActions.AgentState` fields stored by all session services. Previously, the REST API dropped both fields.
