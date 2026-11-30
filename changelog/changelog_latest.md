# Unreleased Changes

## Breaking & Behavior Changes

- **remoteagent:** Outgoing requests in `agent/remoteagent/v2` now strip `adk_request_credential` calls, credential responses, and authentication-shaped tool responses, mark user-authored parts with `is_user_input: true`, and skip sending or running before-request callbacks when no parts remain. Previously remote peers received credential payloads, history parts lacked `is_user_input`, and empty requests were sent.
