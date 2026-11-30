# Unreleased Changes

## Breaking & Behavior Changes

- **runner:** Stored events yielded by `Runner.Run` and `Runner.RunLive` now omit `temp:` keys from `StateDelta` on a shallow copy, while keeping them in session state, `OnEvent` callbacks, and partial or unstored events. Previously, yielded stored events still contained `temp:` state keys.
