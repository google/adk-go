# Unreleased Changes

## Breaking & Behavior Changes

- **skill:** Frontmatter parsing and validation in `tool/skilltoolset/skill` now decode typed metadata into `Frontmatter.MetadataJSON`, reject malformed fields, return parse errors instead of panicking on YAML merge keys, NFKC-normalize `Frontmatter.Name`, and update validation errors. Previously, typed metadata failed to decode, malformed merge keys panicked, and missing or mistyped fields were not rejected.
