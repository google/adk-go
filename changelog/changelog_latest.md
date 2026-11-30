# Unreleased Changes

## Breaking & Behavior Changes

- **mcptoolset:** Model requests packed by `tool/mcptoolset` now fence server-supplied tool and schema descriptions in untrusted-description markers, replace forged markers with `<<<ELIDED_MARKER>>>`, and add an explanatory paragraph to text system instructions while leaving `Description()` and `Declaration()` unchanged. Previously, server-supplied descriptions were sent verbatim without markers or a preamble.
