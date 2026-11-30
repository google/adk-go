# Unreleased Changes

## Features & Additions

- **tool/openapitoolset:** Adds the `tool/openapitoolset` package with `NewTool`, `ToolConfig`, `Endpoint`, `RESTAPITool`, `ErrInvalidToolConfig`, and `ErrInvalidOperation` for validating OpenAPI 3 operations and building function declarations. `NewTool` covers path, query, header, cookie, and request body fields and normalizes property names to snake case unless `PreservePropertyNames` is set.
