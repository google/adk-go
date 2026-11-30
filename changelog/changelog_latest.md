# Unreleased Changes

## Features & Additions

- **tool:** Adds `tool.ResponseScheduler` and `functiontool.Config.ResponseScheduling` so tools can set `FunctionResponse.Scheduling` on tool results, callbacks, and confirmation responses. `tool.WithConfirmation` preserves the wrapped tool's scheduling, while unset tools leave `Scheduling` empty.
