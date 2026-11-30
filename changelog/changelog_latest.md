# Unreleased Changes

## Breaking & Behavior Changes

- **toolconfirmation:** Confirmation requests now keep `"args": {}` in `adk_request_confirmation` (passing `"originalFunctionCall"` as `map[string]any`), omit `"payload"` when `toolconfirmation.ToolConfirmation.Payload` is `nil`, and return a uniform error when `RequestConfirmation` lacks a function call ID. Previously, empty arguments were dropped, nil payloads serialized as `"payload": null`, and `"originalFunctionCall"` held `*genai.FunctionCall`.
