# Unreleased Changes

## Breaking & Behavior Changes

- **plugin:** Errors from eight plugin lifecycle callbacks (`OnUserMessageCallback`, `BeforeRunCallback`, `OnEventCallback`, `BeforeAgentCallback`, `AfterAgentCallback`, `BeforeModelCallback`, `AfterModelCallback`, and `OnModelErrorCallback`) now wrap the cause as `Error in plugin '<name>' during '<callback>' callback: <error>`, preserving `errors.Is` and `errors.As`. Previously, these callbacks returned the error unwrapped, so `==` and exact string checks see a different value.
