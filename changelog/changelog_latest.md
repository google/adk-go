# Unreleased Changes

## Features & Additions

- **agent,model:** Adds `model.ServiceTier` (`ServiceTierFlex`, `ServiceTierStandard`, `ServiceTierPriority`, and `ServiceTierDeferred`) and `agent.RunConfig.ServiceTier` to select per-run serving capacity. LLM runs configured with `ServiceTierDeferred` and SSE streaming fail early before sending a model request.
