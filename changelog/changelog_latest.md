# Unreleased Changes

## Features & Additions

- **runner:** Adds `agent.GetSessionConfig` (`NumRecentEvents` and `After`) and `GetSessionConfig` fields on `agent.RunConfig` and `agent.LiveRunConfig`. When set, `Runner.Run` and `Runner.RunLive` forward those limits to `session.GetRequest` to bound the session history loaded at run start.
