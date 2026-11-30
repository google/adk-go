# Unreleased Changes

## Breaking & Behavior Changes

- **adka2a:** `ToA2APart` copies `PartMetadata` and `adk_media_resolution`, `ToGenAIPart` and `ToGenAIParts` restore `adk_media_resolution` and `adk_video_metadata` and wrap data parts with metadata, and both return `(nil, nil)` for empty or content-less parts. Previously those fields were dropped and empty parts stayed non-nil; `server/adka2a` and `server/adka2a/v2` also add `ToGenAIConfig` and `ToGenAIPartsWithConfig` for Gemini API `PartMetadata`.
