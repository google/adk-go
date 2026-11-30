# Unreleased Changes

## Features & Additions

- **interactionsutil:** Adds Interactions API request conversion helpers that map GenAI content parts (text, media, tool calls and responses, thoughts, and code) to interaction steps. They also map `GoogleSearch`, `CodeExecution`, `URLContext`, and `ComputerUse` from `GenerateContentConfig` to Interactions API tool descriptors.
