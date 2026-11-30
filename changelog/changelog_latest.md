# Unreleased Changes

## Breaking & Behavior Changes

- **functioncallmodifier:** In `plugin/functioncallmodifier`, added arguments now merge into `ParametersJsonSchema` (leaving `Parameters` `nil`), `BeforeModelCallback` rejects unsupported schemas, non-map `properties`, or unmarshalable arguments, and OpenAI schema errors read `typeutil: marshal schema`. Previously, arguments were added to `Parameters` alongside `ParametersJsonSchema`, malformed schemas went unrejected, and OpenAI errors read `openai: marshal schema`.
