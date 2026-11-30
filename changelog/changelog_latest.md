# Unreleased Changes

## Breaking & Behavior Changes

- **llminternal:** Empty resolved `Instruction`, `InstructionProvider`, `GlobalInstruction`, and `GlobalInstructionProvider` values now add nothing to `GenerateContentConfig.SystemInstruction`, omit extra `\n\n` separators, and leave `SystemInstruction` nil when no text remains. Previously empty resolved instructions appended an empty text part or redundant blank-line separators to the system instruction.
