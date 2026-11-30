# Unreleased Changes

## Breaking & Behavior Changes

- **agenttool:** Wrapped composite agents in `tool/agenttool` now validate replies against the last sub-agent's `OutputSchema`, returning valid JSON objects directly, wrapping matching arrays, scalars, or nullable values under `"result"`, and failing on schema or type mismatches. Previously nested schemas were ignored with `{"result": "<raw JSON>"}` returned, and non-object schemas failed JSON parsing.
