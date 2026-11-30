# Unreleased Changes

## Breaking & Behavior Changes

- **functiontool:** Strict-schema tools in `tool/functiontool` now drop undeclared arguments and return `map[string]any{"error": ...}` naming missing required parameters instead of a Go error, while map-typed tools and `tool/bigquerytoolset` keep their existing handling. Previously, both extra keys on struct-inferred schemas and missing required arguments failed with Go validation errors.
