# Unreleased Changes

## Features & Additions

- **plugin:** Adds `ResultErrorExtractor` and `WithResultErrorExtractor` to `plugin/retryandreflect` so callers can extract failures from normal tool result payloads and feed them into the plugin's retry budget and reflection guidance as `ToolError`.
