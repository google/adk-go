# Unreleased Changes

## Breaking & Behavior Changes

- **compaction:** Context compaction call recovery now pairs reused tool call IDs with the latest earlier call, skips empty call IDs, deduplicates shared sibling responses, and stops an event from answering its own call. Previously matching by call ID alone mispaired reused IDs, pulled in unrelated empty-ID responses, and could duplicate shared sibling responses.
