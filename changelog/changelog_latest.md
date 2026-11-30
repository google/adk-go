# Unreleased Changes

## Features & Additions

- **agent:** Adds `agent.MergeArtifactDelta` so callbacks and tools can merge saved artifact file names and versions into the current event's artifact delta, overwriting prior versions for the same file name. Contexts without event actions return an error wrapping `errors.ErrUnsupported`.
