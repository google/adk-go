# Unreleased Changes

## Features & Additions

- **tool:** Adds the experimental `tool/toolargsmatcher` package for comparing tool call arguments with deterministic and concurrent custom matchers. It exports `ToolArgsMatcher` (with `Match` and `Validate`), `ArgMatcher`, `MatchResult`, `NewMatchResult`, `ToolMatchResult`, `ErrInvalidConfig`, `ValuesEqual`, `Exact`, `Casefold`, `Contains`, `Ignore`, and `NewNumeric`.
