# Unreleased Changes

## Features & Additions

- **urlvalidator:** Adds internal URL validation and host-resolution checks for tools that fetch model-chosen web pages. The validator cleans and normalizes HTTP URLs, applies IDNA encoding, and blocks loopback, private, link-local, shared-space, and metadata addresses before connecting.
