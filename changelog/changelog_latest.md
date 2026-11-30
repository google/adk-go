# Unreleased Changes

## Breaking & Behavior Changes

- **model,session:** Adds `InteractionID` and `EnvironmentID` to `model.LLMResponse` and `session.Event` across REST events, `session/vertexai`, and `session/database`, which adds nullable `interaction_id` and `environment_id` columns to the `events` table. Previously those columns did not exist, so applications managing database schemas without `AutoMigrate` must add them before upgrading or `AppendEvent` fails.
