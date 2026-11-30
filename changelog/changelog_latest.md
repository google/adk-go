# Unreleased Changes

## Breaking & Behavior Changes

- **agent:** Constructing an agent with `Name: "user"` via `agent.New`, or calling `llmagent.New` with `Tools`, `SystemInstruction`, or `HTTPOptions.BaseURL` in `GenerateContentConfig`, now fails with an error wrapping `agent.ErrInvalidAgentConfig`. Previously, both configurations were accepted at construction time.
