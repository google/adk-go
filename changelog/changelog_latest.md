# Unreleased Changes

## Breaking & Behavior Changes

- **artifact:** `InMemoryService` in `artifact` now returns `fs.ErrNotExist` when loading an empty `application/octet-stream` inline-data part, while keeping earlier versions readable; the package also adds `NewRewindTombstone` and `IsRewindTombstone`. Previously, `InMemoryService` loaded empty `application/octet-stream` parts as present artifacts.
