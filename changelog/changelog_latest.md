# Unreleased Changes

## Features & Additions

- **session:** Adds `session.EventActions.TransferReason` (JSON `"transferReason"`, omitted when empty) to carry an agent transfer reason across in-memory and Vertex AI session services, REST events, and parallel tool response merging, along with a round-trip check in `session/sessiontestsuite`.
