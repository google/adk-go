# Unreleased Changes

## Breaking & Behavior Changes

- **remoteagent:** Agent card resolution in `agent/remoteagent/v2` and `agent/remoteagent` now requires HTTPS or loopback HTTP and same-origin URLs, fails with `ErrInvalidAgentCard` when no RPC URL is usable, caches public cards, redacts URL details in errors, and fills empty `Description` fields. Previously cards were refetched without these checks; `agent/remoteagent/v2` also adds `AgentCardFetcher` and `NewAgentCardProviderWithFetcher`.
