# Unreleased Changes

## Breaking & Behavior Changes

- **llminternal:** With `IncludeContents: llmagent.IncludeContentsNone`, the current turn now starts at the newest visible user or other-agent event, and sends no session contents when none can start a turn or hand over control. Previously, an invisible event could drop the preceding user message, or send the entire session history.
