# Unreleased Changes

## Features & Additions

- **tool:** Adds `tool.SequentialRunner` and `functiontool.Config.Sequential` so a tool can wait for earlier function calls in the same model turn before running. `tool.WithConfirmation` forwards `RunsSequentially`, and `functiontool.NewStreaming` rejects `Sequential: true` with an error wrapping `ErrInvalidArgument`.
