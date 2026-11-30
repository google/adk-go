# Unreleased Changes

## Breaking & Behavior Changes

- **agent:** `Memory()` on ADK contexts is now non-nil (returning `"memory service is not available"` when unconfigured), callback contexts expose `Session()` and `RunConfig()`, tool contexts expose `RunConfig()`, and `agent` and `memory` add `AddMemory`, `AddSessionToMemory`, `AddEventsToMemory`, and `MemoryAdder`. Previously, `Memory()` returned nil (logging warnings on tool and callback contexts) and those `Session()` and `RunConfig()` getters returned nil.
