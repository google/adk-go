# Unreleased Changes

## Breaking & Behavior Changes

- **skill:** `FileSystemSource.LoadResource` in `tool/skilltoolset/skill` now returns an error wrapping `ErrResourceNotFound` for directory paths, and `WithCompletePreloadSource` updates its resource read error wording; the package also adds `NewSourceFromSkills`, `Skill`, `ResourceReader`, and `ReadResource` for in-memory skills and typed resources. Previously, `FileSystemSource.LoadResource` returned an opened directory handle for directory paths.
