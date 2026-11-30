# Unreleased Changes

## Features & Additions

- **session:** Adds `session.EventActions.RewindBeforeInvocationID` (JSON `rewindBeforeInvocationId`) to mark session rewind boundaries, preserved by the in-memory and Vertex AI session services and the REST API. Prompt assembly, compaction, workflow and runner resume, and LLM task delegation now skip rewound event spans.
