# Unreleased Changes

## Breaking & Behavior Changes

- **mcptoolset:** Calling `Tools(nil)` on an MCP toolset in `tool/mcptoolset` now returns the filtered tool list instead of failing. Previously, passing a `nil` context panicked with a nil pointer dereference.
