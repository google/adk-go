# Unreleased Changes

## Features & Additions

- **plugin:** Adds package `plugin/multimodaltoolresults` with `New`, `Config`, and `Retention` (`RetentionNextModelCall`, `RetentionSession`) to attach GenAI parts returned by tools to model requests. Under `RetentionNextModelCall` parts attach once to the next request, while `RetentionSession` retains non-inline parts across later turns and leaves non-part results unchanged.
