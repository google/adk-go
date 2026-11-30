# Unreleased Changes

## Features & Additions

- **tool/ragretrievaltool:** Adds the `tool/ragretrievaltool` package with `Config`, `New`, `Tool`, `ErrInvalidConfig`, `Retriever`, and `RetrieveRequest` for Vertex AI RAG retrieval. `New` validates and copies store settings into an immutable `Tool` backed by a default Application Default Credentials REST client that closes its connection pool on `Close`.
