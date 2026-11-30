# Unreleased Changes

## Breaking & Behavior Changes

- **llminternal:** Delegated task and single-turn agents now receive call arguments as readable JSON with spaced separators, unescaped `<`, `>`, and `&`, and `NaN`, `Infinity`, and `-Infinity` tokens. Previously, arguments used compact JSON with escaped HTML characters, and non-finite floats fell back to `fmt.Sprint` map text.
