# Unreleased Changes

## Features & Additions

- **app:** Adds the `app` package with `App`, `Config`, `New`, `ValidateName`, and `ErrInvalidApp` to construct validated, immutable application definitions. `New` checks application names, requires one non-nil `Agent` or `Node` root, validates plugins, `Compaction`, and `ContextCache` settings, and copies mutable inputs into `*App`.
