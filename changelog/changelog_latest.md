# Unreleased Changes

## Features & Additions

- **tool:** Adds `io.Closer` forwarding and `Unwrap() tool.Toolset` to the toolset wrappers returned by `tool.FilterToolset`, `tool.WithConfirmation`, and `toolsearch.New`, so closing a wrapper closes the underlying toolset.
