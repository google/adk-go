# Unreleased Changes

## Features & Additions

- **agent:** Tools and callbacks can now attach UI widget descriptors to events using `agent.RenderUIWidget`, `agent.UIWidgetRenderer`, `agent.ErrUnsupportedContext`, `session.UIWidget`, and `session.EventActions.RenderUIWidgets`. Widgets merge across parallel function responses and model callbacks and persist through in-memory, Vertex AI, and REST event serialization as `renderUiWidgets`.
