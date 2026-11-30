# Unreleased Changes

## Features & Additions

- **geminitool:** Adds managed-agent context support to `GoogleSearch` and `UrlContext` in `tool/geminitool` so both tools attach their declarations when `LLMRequest.Model` is empty. Unmarked contexts keep rejecting empty or non-Gemini model names.
