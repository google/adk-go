# Unreleased Changes

## Breaking & Behavior Changes

- **llminternal:** Derives saved live audio artifact file extensions from `audio/*` MIME subtypes instead of defaulting non-MP3 audio to `.pcm`, skips live cache saves without panicking when no artifact service is configured, stamps the invocation `Branch` on flushed live artifact events, and detaches cached media before saving so caches flush independently.
- **llminternal,artifact:** Adds `AudioCacheManager.CacheVisualFrame` to pack cached user `image/*` frames into uncompressed ZIP archives with summary `CustomMetadata`, forwards `CustomMetadata` through `internal/artifact` `SaveWithMetadata` and `NewForwardingService`, and adds `googlellm.IsAudioPart`, `googlellm.FilterMediaParts`, and `googlellm.FilterMediaHistory` for replayed live history.
