# Changelog

## [2.12.0](https://github.com/google/adk-go/compare/v2.11.0...v2.12.0) (2026-12-19)


### Features

* **artifact:** add filesystem store package for fileartifact ([#2985](https://github.com/google/adk-go/issues/2985)) ([@foxfrikses](https://github.com/foxfrikses)) ([4e860f2](https://github.com/google/adk-go/commit/4e860f2787b95c3d09311819e1a93fb1c436433c))


### Bug Fixes

* **runconfig:** trim whitespace around the ADK_MAX_LLM_CALLS override ([#2803](https://github.com/google/adk-go/issues/2803)) (@PratikDhanave) ([9b48688](https://github.com/google/adk-go/commit/9b486880e597b7146af0b04ff0a8015e21ab6871)), refs [#2802](https://github.com/google/adk-go/issues/2802)

## [2.11.0](https://github.com/google/adk-go/compare/v2.10.0...v2.11.0) (2026-12-18)


### Security

* **gcsartifact:** escape app name, user ID, session ID and filename in Cloud Storage object names, so artifacts of different apps, users or sessions can no longer share an object name ([GHSA-v8g9-9ph5-xcxr](https://github.com/google/adk-go/security/advisories/GHSA-v8g9-9ph5-xcxr)) ([@KookaS](https://github.com/KookaS)) ([df61cf5](https://github.com/google/adk-go/commit/df61cf5ee9ab9e633707a60a3df7895a50ba3e3f))
  * `NewService` keeps its signature and is deprecated. It now writes escaped names and still reads objects stored under the old layout.
  * New `New` reads and writes escaped names only. Switch to it once the bucket is migrated.
  * New deprecated `NewWithLegacyReadWrite` keeps writing the old layout, for buckets that instances on older releases or other ADK languages still read during a rolling upgrade.
  * Buckets where no app name, user ID, session ID or filename contains `/` or `~` need no migration. Otherwise see [MIGRATION.md](https://github.com/google/adk-go/blob/v2.11.0/artifact/gcsartifact/MIGRATION.md).
  * Users on v2.9.x or v2.10.x should upgrade to this release, which has no breaking changes over either.


### Features

* **adka2a:** add an option to reject tool confirmations from unauthenticated callers ([#2847](https://github.com/google/adk-go/issues/2847)) ([@baptmont](https://github.com/baptmont)) ([adddb7f](https://github.com/google/adk-go/commit/adddb7f923555b5d11b2e3745e74bb6d26325daf)), refs [#2846](https://github.com/google/adk-go/issues/2846)
* **telemetry:** add tool, agent, and workflow duration and call-count metrics ([#2965](https://github.com/google/adk-go/issues/2965)) ([@argaj](https://github.com/argaj)) ([1f371b7](https://github.com/google/adk-go/commit/1f371b7cf4aa13fe61f3146382389613dc12eb58))


### Bug Fixes

* adapt to google.golang.org/genai v1.82.0 ([#2999](https://github.com/google/adk-go/issues/2999)) ([@baptmont](https://github.com/baptmont)) ([65fa1c4](https://github.com/google/adk-go/commit/65fa1c445ede28fa52f6468cd83414b472afd6fc)), refs [#2998](https://github.com/google/adk-go/issues/2998)
* **adka2a:** strip internal metadata over A2A ([#2995](https://github.com/google/adk-go/issues/2995)) ([@wolo-lab](https://github.com/wolo-lab)) ([1a3af07](https://github.com/google/adk-go/commit/1a3af07f543b138f9d173ac54f15b78e6546c218))
* **adkrest:** answer 400 when /run_live is missing a required parameter ([#2984](https://github.com/google/adk-go/issues/2984)) (@PratikDhanave) ([536f60d](https://github.com/google/adk-go/commit/536f60d7da9878375a61c56606d6b100f3a3ede5)), refs [#2983](https://github.com/google/adk-go/issues/2983)
* **adkrest:** ignore closed-socket writes during live teardown ([#2972](https://github.com/google/adk-go/issues/2972)) ([@mangeshraut712](https://github.com/mangeshraut712)) ([2f44f8b](https://github.com/google/adk-go/commit/2f44f8b21362032e791cfb5e96012f01172a05d7))
* **adkrest:** point the event graph's function call edge at the tool ([#2806](https://github.com/google/adk-go/issues/2806)) (@Markgugg) ([fc9f135](https://github.com/google/adk-go/commit/fc9f135a869fc36a4dd3f7e2f5c17c03bb94d72a)), refs [#2805](https://github.com/google/adk-go/issues/2805)
* **agentengine:** don't start a new session when the lookup fails ([#2982](https://github.com/google/adk-go/issues/2982)) ([@ayush-void](https://github.com/ayush-void)) ([21d6351](https://github.com/google/adk-go/commit/21d6351d04c44ae20c57e06b642a9a94fbb369ca))
* **agentregistry:** keep the request query out of transport errors ([#3010](https://github.com/google/adk-go/issues/3010)) (@KookaS) ([c01653c](https://github.com/google/adk-go/commit/c01653c1636ed5e63ae73b419065a4cd6de349d0))
* **agentregistry:** leave the response body out of APIError.Error ([#3009](https://github.com/google/adk-go/issues/3009)) (@KookaS) ([83bc2a0](https://github.com/google/adk-go/commit/83bc2a050c8b3cdb1ac6c9f5581387dafcbc462f))
* **agenttool:** allow concurrent artifact saves ([#2899](https://github.com/google/adk-go/issues/2899)) ([@ktsoator](https://github.com/ktsoator)) ([8cf04b9](https://github.com/google/adk-go/commit/8cf04b9ba48b6f20d852c6b288d5213a5923e676)), refs [#2897](https://github.com/google/adk-go/issues/2897)
* **apigee:** treat blank proxy URL and project/location as unset ([#2432](https://github.com/google/adk-go/issues/2432)) ([@beiryu](https://github.com/beiryu)) ([ac0ce5d](https://github.com/google/adk-go/commit/ac0ce5d02a5e9368f30aa3bb10b847f49561d231)), refs [#1771](https://github.com/google/adk-go/issues/1771)
* **mcptoolset:** adapt to MCP go-sdk v1.9.0 ([#2942](https://github.com/google/adk-go/issues/2942)) ([@baptmont](https://github.com/baptmont)) ([1f0d43c](https://github.com/google/adk-go/commit/1f0d43cce4913df89c788fe0beb752cf93e27998))
* **memory/vertexai:** guard nil inputs and parse RFC3339 state timestamps ([#2883](https://github.com/google/adk-go/issues/2883)) ([@karthik-0306](https://github.com/karthik-0306)) ([8690b82](https://github.com/google/adk-go/commit/8690b82b8d1e59cc6c51e79c3327163202fbb76b))
* **memory:** keep combining marks in in-memory search words ([#2922](https://github.com/google/adk-go/issues/2922)) (@Vivek1106-04) ([ad02f1a](https://github.com/google/adk-go/commit/ad02f1a78a382733d4847f20a130cbbdc0bb1e5f))
* **model/anthropicmodel:** move schema keywords Claude rejects into the description ([#2044](https://github.com/google/adk-go/issues/2044)) ([@baptmont](https://github.com/baptmont)) ([db196bf](https://github.com/google/adk-go/commit/db196bf2cb626465047abfc50dfce68a7ef23ed7))
* **model/gemini:** keep the Gemini API on v1beta with genai v1.80.0 ([#2941](https://github.com/google/adk-go/issues/2941)) ([@baptmont](https://github.com/baptmont)) ([6ca4f51](https://github.com/google/adk-go/commit/6ca4f5104a949aa4d2fbf5c0f9fff264f8ce94ce))
* **model:** recognize Gemini model names without a numeric version as current models ([#3004](https://github.com/google/adk-go/issues/3004)) ([@baptmont](https://github.com/baptmont)) ([b843b3e](https://github.com/google/adk-go/commit/b843b3e90e3170099065b768deb2498c42ee0a79))
* **openaimodel:** enforce strict schema on nullable object types ([#2977](https://github.com/google/adk-go/issues/2977)) ([@somuai](https://github.com/somuai)) ([a989bdf](https://github.com/google/adk-go/commit/a989bdf3f10002ce28a0c985fabddbcc7ae74963))
* **session/vertexai:** preserve sub-second precision in After filter ([#2879](https://github.com/google/adk-go/issues/2879)) ([@karthik-0306](https://github.com/karthik-0306)) ([81ae128](https://github.com/google/adk-go/commit/81ae128a27da6385b64036fd718183e47a04c27b)), refs [#2878](https://github.com/google/adk-go/issues/2878)
* **session:** strip temp and scoped keys from stored state in inMemoryService.Create ([#2980](https://github.com/google/adk-go/issues/2980)) ([@sakkee37](https://github.com/sakkee37)) ([6d91c44](https://github.com/google/adk-go/commit/6d91c444f4a3d64ae54fad0e85444d9f968b7aaf))
* **workflow:** schedule shared joins once when resuming handoffs ([#2956](https://github.com/google/adk-go/issues/2956)) (@RealThanhNguyxn) ([0ceea0b](https://github.com/google/adk-go/commit/0ceea0bcf08fbee9d035b42834c78352dd34d239)), refs [#2955](https://github.com/google/adk-go/issues/2955)


### Documentation

* **agentregistry:** bring the examples up to date with v2.6 and v2.9 ([#2988](https://github.com/google/adk-go/issues/2988)) (@KookaS) ([0b78520](https://github.com/google/adk-go/commit/0b7852022a40d6d3ba8b8d1c2450443d3cb44dee))
* **examples:** add redaction plugin example ([#2813](https://github.com/google/adk-go/issues/2813)) ([@wolo-lab](https://github.com/wolo-lab)) ([4060b49](https://github.com/google/adk-go/commit/4060b49ecc286d32c9d5d580d75cdc872053e350))
* **skills:** add adk-go-agent-builder skill ([#2817](https://github.com/google/adk-go/issues/2817)) ([@wolo-lab](https://github.com/wolo-lab)) ([279d2bc](https://github.com/google/adk-go/commit/279d2bcc7488608d92679845a449f1c69b7bcc28))
* **workflowagents:** deprecate legacy agents ([#2902](https://github.com/google/adk-go/issues/2902)) ([@wolo-lab](https://github.com/wolo-lab)) ([7248fb2](https://github.com/google/adk-go/commit/7248fb22bbe938b3061394e777fb8b87e511b6dd))

## [2.10.0](https://github.com/google/adk-go/compare/v2.9.0...v2.10.0) (2026-12-15)


### ⚠ BREAKING CHANGES

* **llminternal:** AfterModelCallback replacements that omit Partial, TurnComplete, or UsageMetadata no longer inherit them from the model response. In SSE streaming runs, a replacement for a partial chunk that leaves Partial false emits a complete, saved event. Any function call in that chunk runs immediately insted of waiting for the aggregated response. Context caching also needs UsageMetadata copied onto replacements to create a new cache.
* **llminternal:** For callers running live sessions with SaveLiveBlob enabled: 1. Flushed audio file-data events are now yielded before the TurnComplete    control event instead of after it (barge-in Interrupted without TurnComplete    still precedes its model-audio flush; combined Interrupted+TurnComplete    flushes model audio only before the control event). 2. Input and output blobs with an empty MIME type are no longer cached or    saved as audio/pcm artifacts in Flow.RunLive; only blobs whose MIME type    starts with "audio/" are cached. 3. Artifact save failures during live audio flushes no longer push an error or    terminate the live run; the failed cache is dropped, the failure is logged,    any surviving cache event is still yielded, and the session continues unless    torn down. 4. Saved audio artifact filenames now use the validated audio/* MIME subtype as    their extension (e.g. .wav, .ogg) instead of defaulting non-MP3 audio to    .pcm.
* **server:** check caller file URIs on REST and Agent Engine ([#2915](https://github.com/google/adk-go/issues/2915))
* **agent:** agent.LiveRunConfig.EnableAffectiveDialog changed type from bool to *bool to match genai.LiveConnectConfig and distinguish unset (nil) from explicit false. Update callers setting EnableAffectiveDialog: true to EnableAffectiveDialog: new(true) (or a *bool pointer), and omit it (nil) to keep the previous unset behavior or pass new(false) to send an explicit false.
* **model/gemini:** Live API WebSocket connections created by gemini.NewModel on the Gemini Developer API backend without an explicit ClientConfig.HTTPOptions.APIVersion now connect to v1alpha instead of the genai SDK default v1beta (and *.googleapis.com/<version> BaseURL suffixes are extracted into APIVersion for the live client). Callers type-asserting Client() *genai.Client on the returned model.LLM also receive this live client on the Gemini API. Unary GenerateContent calls remain on v1beta. Set ClientConfig.HTTPOptions.APIVersion = "v1beta" explicitly to retain the previous Gemini API live endpoint (which also pins unary calls to v1beta).
* **gemini:** Callers passing a "projects/" model name to gemini.NewModel with a nil config or genai.BackendUnspecified now select genai.BackendVertexAI even when GOOGLE_GENAI_USE_VERTEXAI or GOOGLE_GENAI_USE_ENTERPRISE is unset or false. This changes default APIVersion (v1beta -> v1beta1), env base URL (GOOGLE_GEMINI_BASE_URL -> GOOGLE_VERTEX_BASE_URL), request Labels (preserved instead of stripped), PartMetadata (stripped), file upload DisplayName (preserved), context cache scope ("gemini" -> "vertex"), model Capabilities, live reconnect SessionResumption.Transparent (true), and telemetry provider ("gcp.vertex_ai"); mixed-env shells with both GOOGLE_API_KEY and GOOGLE_CLOUD_PROJECT set but without ADC now fail NewModel with an ADC error because genai prefers project/location over the env API key on Vertex AI. Callers that intentionally route "projects/" names through the Gemini Developer API (or a custom proxy expecting the Gemini Developer API wire format or configured via GOOGLE_GEMINI_BASE_URL) must set cfg.Backend = genai.BackendGeminiAPI explicitly.
* **llminternal:** Live LlmAgents that configure GenerateContentConfig sampling fields (Temperature, TopP, TopK, MaxOutputTokens, Seed, MediaResolution) or SafetySettings now have those settings forwarded into genai.LiveConnectConfig and take effect in RunLive instead of being ignored. Existing live agents with those fields set will send different setup payloads on the wire, and SafetySettings entries with Method set now fail Live.Connect on the Gemini Developer API.
* **adka2a:** check file URIs in A2A parts against a FileURIPolicy ([#2901](https://github.com/google/adk-go/issues/2901))
* **exampletool:** vertexai.NewProvider now takes variadic ...option.ClientOption as a third parameter, changing its function type from func(context.Context, *ProviderConfig) (exampletool.Provider, error) to func(context.Context, *ProviderConfig, ...option.ClientOption) (exampletool.Provider, error).
* **adka2a:** take the ADK user ID only from an authenticated A2A caller ([#2766](https://github.com/google/adk-go/issues/2766))

### Features

* **adkgo:** add --secret flag to deploy agentengine ([#2040](https://github.com/google/adk-go/issues/2040)) ([@beiryu](https://github.com/beiryu)) ([3f58616](https://github.com/google/adk-go/commit/3f586165f76b55d81448fd954d7b72e113c9de6d))
* **agent:** add LiveRunConfig fields and make EnableAffectiveDialog *bool ([#2891](https://github.com/google/adk-go/issues/2891)) ([@foxfrikses](https://github.com/foxfrikses)) ([022e251](https://github.com/google/adk-go/commit/022e251ba92d096e2d20e2b69e604a514c07d9e4))
* **agentregistry:** label registry requests as ADK traffic ([#2939](https://github.com/google/adk-go/issues/2939)) (@KookaS) ([fd57cdd](https://github.com/google/adk-go/commit/fd57cdd45b0620ddbe97912544c92be084f785cc))
* **artifact:** add path layout package for fileartifact ([#2961](https://github.com/google/adk-go/issues/2961)) ([@foxfrikses](https://github.com/foxfrikses)) ([c03dc7b](https://github.com/google/adk-go/commit/c03dc7bdaf7671fe74902c547a6afd72379f73b8))
* **exampletool:** accept client options in vertexai.NewProvider ([#2744](https://github.com/google/adk-go/issues/2744)) ([@foxfrikses](https://github.com/foxfrikses)) ([42cbb4f](https://github.com/google/adk-go/commit/42cbb4f26b040844c179cec2d9e6c3fd0fa0508d))
* **mcptoolset:** add elicitation handlers to Config ([#2534](https://github.com/google/adk-go/issues/2534)) (@QuentinBisson) ([0e63aaa](https://github.com/google/adk-go/commit/0e63aaaf44a301766bec36e720892ecffd72c2a5))
* **model/gemini:** default Live API client to v1alpha on Gemini API and v1beta1 on Vertex AI ([#2885](https://github.com/google/adk-go/issues/2885)) ([@foxfrikses](https://github.com/foxfrikses)) ([ec41a57](https://github.com/google/adk-go/commit/ec41a57532238e48569aa01ac63accc287b2738b))
* **plugins/context filter plugin:** adds new plugin for context filtering ([#2745](https://github.com/google/adk-go/issues/2745)) ([@kdroste-google](https://github.com/kdroste-google)) ([bc27004](https://github.com/google/adk-go/commit/bc27004a4bf1126be80de2e2177855a36a83949f))
* **remoteagent:** add DisallowEscalate option to ignore peer escalate metadata ([#2910](https://github.com/google/adk-go/issues/2910)) ([@yarolegovich](https://github.com/yarolegovich)) ([7fcd1d5](https://github.com/google/adk-go/commit/7fcd1d5492454ee6bdf5886d4d26861fad7b3218))
* **session/firestore:** add Firestore session service ([#2058](https://github.com/google/adk-go/issues/2058)) ([@neochaotic](https://github.com/neochaotic)) ([d3a5537](https://github.com/google/adk-go/commit/d3a55372549215478f09289e9e2ed2d8933a2fc3))
* **session/firestore:** read event_data maps written by adk-python 2.13 and earlier ([#2818](https://github.com/google/adk-go/issues/2818)) ([@neochaotic](https://github.com/neochaotic)) ([0ba99e9](https://github.com/google/adk-go/commit/0ba99e9161d711f4b852ab3ea7cfa87d0878e267))
* **telemetry:** add internal tooltype classification for built-in tools ([#2795](https://github.com/google/adk-go/issues/2795)) ([@argaj](https://github.com/argaj)) ([138d7dc](https://github.com/google/adk-go/commit/138d7dc2c12aa53bc69cd1886e4c7779c029aea0))
* **telemetry:** improve tool, agent, and workflow span lifecycle and attributes ([#2884](https://github.com/google/adk-go/issues/2884)) ([@argaj](https://github.com/argaj)) ([3fb0923](https://github.com/google/adk-go/commit/3fb092345c0500404cab1adc44ed5b3eb697e204))
* **telemetry:** record client inference metrics ([#2314](https://github.com/google/adk-go/issues/2314)) ([@argaj](https://github.com/argaj)) ([1780627](https://github.com/google/adk-go/commit/1780627f23b715a75cc47c0bb661d54b6bf0fedc))
* **telemetry:** report cache writes on the inference span and add token accounting ([#2698](https://github.com/google/adk-go/issues/2698)) ([@argaj](https://github.com/argaj)) ([51d57ab](https://github.com/google/adk-go/commit/51d57ab694fedbef0a86ef81ab40de91d373db46))
* **telemetry:** resolve gen_ai.provider.name from the model ([#2761](https://github.com/google/adk-go/issues/2761)) ([@argaj](https://github.com/argaj)) ([b046b62](https://github.com/google/adk-go/commit/b046b629f1994cafd63fd5067c953c7f47773ed9))
* **tool/bigquerytoolset:** add write mode and KMS key ([#2449](https://github.com/google/adk-go/issues/2449)) (@Vivek1106-04) ([fd82b3d](https://github.com/google/adk-go/commit/fd82b3d88a2479c042d7d505ca0c4676ab098f0a))


### Bug Fixes

* **adka2a:** check file URIs in A2A parts against a FileURIPolicy ([#2901](https://github.com/google/adk-go/issues/2901)) (@KookaS) ([0759cf3](https://github.com/google/adk-go/commit/0759cf309ff654fa6425f046e5ab6041b9c210d8))
* **adka2a:** collect long-running calls only from complete events ([#2584](https://github.com/google/adk-go/issues/2584)) ([@karthik-0306](https://github.com/karthik-0306)) ([6efbcf2](https://github.com/google/adk-go/commit/6efbcf27df716ee7cdea4100ae7ffc6e55ba21c9)), refs [#2583](https://github.com/google/adk-go/issues/2583)
* **adka2a:** restore actions from Artifact.Metadata and guard nil Artifact ([#2959](https://github.com/google/adk-go/issues/2959)) ([@karthik-0306](https://github.com/karthik-0306)) ([7587ce3](https://github.com/google/adk-go/commit/7587ce36f95e18a95b4de4e065fcf728daa70d2a)), refs [#2958](https://github.com/google/adk-go/issues/2958)
* **adka2a:** support non-object JSON values in A2A data parts ([#2950](https://github.com/google/adk-go/issues/2950)) ([@beiryu](https://github.com/beiryu)) ([3fdbda5](https://github.com/google/adk-go/commit/3fdbda5a34fc2a99a7fd886888866fd270a12281)), refs [#2936](https://github.com/google/adk-go/issues/2936)
* **adka2a:** take the ADK user ID only from an authenticated A2A caller ([#2766](https://github.com/google/adk-go/issues/2766)) ([@frostyhand](https://github.com/frostyhand)) ([df7f02d](https://github.com/google/adk-go/commit/df7f02ddbb91a79305d1b8b2e08b9dab04bdd476)), refs [#2765](https://github.com/google/adk-go/issues/2765)
* **adkrest:** keep client state out of app- and user-scoped state ([#2820](https://github.com/google/adk-go/issues/2820)) ([@baptmont](https://github.com/baptmont)) ([a412439](https://github.com/google/adk-go/commit/a412439bdfcd755dc03dd97a62464b3efa879c14)), refs [#2819](https://github.com/google/adk-go/issues/2819)
* **adkrest:** replace invalid UTF-8 in run_live close reasons ([#2808](https://github.com/google/adk-go/issues/2808)) (@PratikDhanave) ([8ab0455](https://github.com/google/adk-go/commit/8ab0455418fcdcf16653f924921ddf9d0a4c3b89)), refs [#2807](https://github.com/google/adk-go/issues/2807)
* **adkrest:** stamp a timestamp on create-session events sent without one ([#2387](https://github.com/google/adk-go/issues/2387)) ([@msteiner-google](https://github.com/msteiner-google)) ([736713e](https://github.com/google/adk-go/commit/736713ee1bd80d8846e04a9e848b865e53e0a920)), refs [#2386](https://github.com/google/adk-go/issues/2386)
* **adkrest:** validate artifact load and delete requests before calling service ([#2967](https://github.com/google/adk-go/issues/2967)) ([@karthik-0306](https://github.com/karthik-0306)) ([5981e14](https://github.com/google/adk-go/commit/5981e1498c3fa2dc2dc7c2a9dd117e45dea1b4a4)), refs [#2966](https://github.com/google/adk-go/issues/2966)
* **agentengine:** require user_id on session and query methods ([#2770](https://github.com/google/adk-go/issues/2770)) ([@ocharrez](https://github.com/ocharrez)) ([bd5c6e6](https://github.com/google/adk-go/commit/bd5c6e6f3f351c0cc51acc07f0fbe6141957e4cd))
* **agentregistry:** accept A2A 0.3 embedded agent cards ([#2938](https://github.com/google/adk-go/issues/2938)) (@KookaS) ([f584e8d](https://github.com/google/adk-go/commit/f584e8dbeced4467dba3bccfb46133a21fd1b987))
* **anthropicmodel:** keep only latest thinking when merging assistant turns ([#1997](https://github.com/google/adk-go/issues/1997)) ([@ninglin](https://github.com/ninglin)Liu) ([33587c7](https://github.com/google/adk-go/commit/33587c74970ec76cbb7a3fc696e8d77f351891b9))
* **anthropicmodel:** replay empty-text thinking blocks as thinking, not redacted_thinking ([#2488](https://github.com/google/adk-go/issues/2488)) ([@0x](https://github.com/0x)ABCD01) ([179139b](https://github.com/google/adk-go/commit/179139bd9ba8fe66284aa2542dcd547a5b70c83a))
* **apigee:** report the proxy's Google backend ([#2590](https://github.com/google/adk-go/issues/2590)) (@Vivek1106-04) ([9113a92](https://github.com/google/adk-go/commit/9113a92d67e90caefdf0f854e07dbb0077e9d3ce))
* **compaction:** redact summarizer panic values from spans and runner errors ([#2947](https://github.com/google/adk-go/issues/2947)) ([@xixi-box](https://github.com/xixi-box)) ([2c01062](https://github.com/google/adk-go/commit/2c01062e11f24b801e5165a1b3e0848a726bc744))
* **compaction:** stop the tool-content cap truncating the rolling summary ([#1434](https://github.com/google/adk-go/issues/1434)) ([@baptmont](https://github.com/baptmont)) ([16a226f](https://github.com/google/adk-go/commit/16a226f93c263d9e29f6238e4c1f6873f1e929ab))
* **configurable:** omit raw values from MCP config errors ([#2594](https://github.com/google/adk-go/issues/2594)) ([@ktsoator](https://github.com/ktsoator)) ([f01c9ff](https://github.com/google/adk-go/commit/f01c9ffdaf7e4cffef158a9c185c07eb6606d610))
* **deps:** bump Go to 1.26.11 and agentanalytics x/net to v0.62.0 ([#2717](https://github.com/google/adk-go/issues/2717)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([b15b94b](https://github.com/google/adk-go/commit/b15b94b7a6cbab5fdb47e215fdf6f889efbac0c7)), refs [#2716](https://github.com/google/adk-go/issues/2716)
* **deps:** bump Go to 1.26.12 and x/net to v0.64.0 ([#2940](https://github.com/google/adk-go/issues/2940)) ([@wolo-lab](https://github.com/wolo-lab)) ([f4ec5fd](https://github.com/google/adk-go/commit/f4ec5fd830ee242a98e9187c5c52058579b3221a))
* **gemini:** default projects/ model names to Vertex AI ([#2887](https://github.com/google/adk-go/issues/2887)) ([@foxfrikses](https://github.com/foxfrikses)) ([a72a9dc](https://github.com/google/adk-go/commit/a72a9dc6367a3e070b69e36d54f4e08f0ee84b00))
* **launcher/console:** deliver final prompt when stdin ends without newline ([#2198](https://github.com/google/adk-go/issues/2198)) (@Fire162) ([4e58335](https://github.com/google/adk-go/commit/4e583350d811b203e6c05e0e9d97196243dd1c4f))
* **llminternal,runner:** deep-clone LiveRunConfig before starting RunLive ([#2890](https://github.com/google/adk-go/issues/2890)) ([@foxfrikses](https://github.com/foxfrikses)) ([a7cae28](https://github.com/google/adk-go/commit/a7cae28c01732c8364bfb32bd6bf155460df3ec7))
* **llminternal:** close a streamed function call on its end chunk ([#2462](https://github.com/google/adk-go/issues/2462)) ([@payallenka](https://github.com/payallenka)) ([f28d6cf](https://github.com/google/adk-go/commit/f28d6cff60f436297043782471b14ccc07aa93eb))
* **llminternal:** copy time.Time by value when cloning a config ([#2586](https://github.com/google/adk-go/issues/2586)) ([@lebeg](https://github.com/lebeg)) ([dee1a0d](https://github.com/google/adk-go/commit/dee1a0dc0e64b247d026f248b191cd02028b5100))
* **llminternal:** forward GenerateContentConfig sampling and safety settings to LiveConnectConfig ([#2892](https://github.com/google/adk-go/issues/2892)) ([@foxfrikses](https://github.com/foxfrikses)) ([395f39c](https://github.com/google/adk-go/commit/395f39c6a219217591f77cd2e0fdb247ced9c1da))
* **llminternal:** harden live audio cache and align flush order with adk-python ([#2888](https://github.com/google/adk-go/issues/2888)) ([@foxfrikses](https://github.com/foxfrikses)) ([72aa35b](https://github.com/google/adk-go/commit/72aa35b47a106a93d87d9c67dcbcf413e5cf03c9))
* **llminternal:** run the tool callbacks for streaming tools ([#2485](https://github.com/google/adk-go/issues/2485)) ([@sandeepvijayarao09](https://github.com/sandeepvijayarao09)) ([95086b3](https://github.com/google/adk-go/commit/95086b3656383f5a22b03f47e2c2eef103ef5558))
* **llminternal:** skip OutputSchema in live runs ([#2886](https://github.com/google/adk-go/issues/2886)) ([@foxfrikses](https://github.com/foxfrikses)) ([b24e7d5](https://github.com/google/adk-go/commit/b24e7d567dd45980e91660276fc12f4fbdafda02))
* **llminternal:** stop inheriting Partial, TurnComplete and UsageMetadata on after-model replacements ([#2582](https://github.com/google/adk-go/issues/2582)) ([@jjsasha63](https://github.com/jjsasha63)) ([52a9635](https://github.com/google/adk-go/commit/52a963576a80b29c6deb5e4db8ea040080bb4093)), refs [#1762](https://github.com/google/adk-go/issues/1762) [#1763](https://github.com/google/adk-go/issues/1763) [#2471](https://github.com/google/adk-go/issues/2471)
* **mcptoolset:** show the body of a 401 or 403 response to the model ([#2713](https://github.com/google/adk-go/issues/2713)) ([@baptmont](https://github.com/baptmont)) ([ba8e3db](https://github.com/google/adk-go/commit/ba8e3db31a9cf81f69c8d8969671a528423eefd9))
* **model/anthropicmodel:** mark failed tool calls as is_error in tool_result ([#2441](https://github.com/google/adk-go/issues/2441)) ([@karthik-0306](https://github.com/karthik-0306)) ([027a3f5](https://github.com/google/adk-go/commit/027a3f53973af8e695985677902662580e952a2a))
* **openaimodel:** point the RetryOptions error at option.WithMaxRetries ([#2453](https://github.com/google/adk-go/issues/2453)) ([@karthik-0306](https://github.com/karthik-0306)) ([23dc066](https://github.com/google/adk-go/commit/23dc06614b2c3f1e0ca0c0be7b0200a4936fe2e1)), refs [#2397](https://github.com/google/adk-go/issues/2397)
* **plugin/functioncallmodifier:** add arguments to ParametersJsonSchema declarations ([#2439](https://github.com/google/adk-go/issues/2439)) ([@karthik-0306](https://github.com/karthik-0306)) ([02e26aa](https://github.com/google/adk-go/commit/02e26aa07541437622045cc8c088c00e66ca6acd))
* **remoteagent:** use configured UUID provider for A2A message ID ([#2496](https://github.com/google/adk-go/issues/2496)) ([@harsharora-code](https://github.com/harsharora-code)) ([5e164dd](https://github.com/google/adk-go/commit/5e164dd7a7243e3beb06c0954b31bc4267fa1dfa)), refs [#2027](https://github.com/google/adk-go/issues/2027)
* **server:** check caller file URIs on REST and Agent Engine ([#2915](https://github.com/google/adk-go/issues/2915)) (@KookaS) ([594af66](https://github.com/google/adk-go/commit/594af665e4aae3b57ea387b003a42fb68c9d1887))
* **session/firestore:** decode adk-python times the way Python rounds them ([#2974](https://github.com/google/adk-go/issues/2974)) ([@baptmont](https://github.com/baptmont)) ([633a856](https://github.com/google/adk-go/commit/633a8563a7d7ab935909cf0168dc571c177edc99))
* **session/vertexai:** validate session before AppendEvent RPC ([#2881](https://github.com/google/adk-go/issues/2881)) ([@karthik-0306](https://github.com/karthik-0306)) ([1ddb4c3](https://github.com/google/adk-go/commit/1ddb4c3cc698f40aa0860d39cb63dce6fd86c53d))
* **session:** apply After before NumRecentEvents in in-memory Get ([#2514](https://github.com/google/adk-go/issues/2514)) ([@rishabhsai](https://github.com/rishabhsai)) ([a65fcd6](https://github.com/google/adk-go/commit/a65fcd67fbf8e909c0a2abb036ca72363c98583f))
* **session:** tolerate concurrent schema creation during migration ([#2565](https://github.com/google/adk-go/issues/2565)) ([@louisfy](https://github.com/louisfy)) ([f84db98](https://github.com/google/adk-go/commit/f84db98a31d05f9828c71cdf44a530e53f586e0b))
* **skilltoolset:** accept SKILL.md frontmatter keys outside the spec set ([#1958](https://github.com/google/adk-go/issues/1958)) (@QuentinBisson) ([4262c2f](https://github.com/google/adk-go/commit/4262c2f00fc2eb0d24877fa1c532b30294c5e412))
* **skilltoolset:** reject symlinks in skill resource paths ([#1776](https://github.com/google/adk-go/issues/1776)) ([@behnam1990adel-hash](https://github.com/behnam1990adel-hash)) ([657024a](https://github.com/google/adk-go/commit/657024af08f9d43928ebdfce22352e08ce0a620c))
* skip nil parts in the console launcher and logging plugin ([#2782](https://github.com/google/adk-go/issues/2782)) (@KookaS) ([5b0ecee](https://github.com/google/adk-go/commit/5b0ecee34c9504147941a6c3d22380459c4c7f45))
* **sqlitememory:** normalize Python content during search ([#2593](https://github.com/google/adk-go/issues/2593)) ([@xixi-box](https://github.com/xixi-box)) ([8aa22e4](https://github.com/google/adk-go/commit/8aa22e4e638e260b15fa49acd3bf75db10e98312))
* **telemetry:** gate legacy tool content capture ([#2816](https://github.com/google/adk-go/issues/2816)) ([@wolo-lab](https://github.com/wolo-lab)) ([80f9af6](https://github.com/google/adk-go/commit/80f9af61e6f11e215c7b4ac4e5d48d7a69309d83))
* **toolsearch:** keep search from ending the turn ([#1946](https://github.com/google/adk-go/issues/1946)) ([@leilei3167](https://github.com/leilei3167)) ([db3673f](https://github.com/google/adk-go/commit/db3673f308dd834a51b5b7b204585686c3045a63)), refs [#1945](https://github.com/google/adk-go/issues/1945)
* **triggers:** drop a throttled attempt's events from the retry result ([#2780](https://github.com/google/adk-go/issues/2780)) (@KookaS) ([c2e2205](https://github.com/google/adk-go/commit/c2e22052976445aad15ed823fceba1f57776d3f3))
* **triggers:** retry only on a 429 written as a status ([#2912](https://github.com/google/adk-go/issues/2912)) (@KookaS) ([78d8662](https://github.com/google/adk-go/commit/78d86621b593e2ddacc53263d170daaf668ba029))
* use the stable OpenTelemetry logger provider API ([#2712](https://github.com/google/adk-go/issues/2712)) ([@pellared](https://github.com/pellared)) ([6b5d14f](https://github.com/google/adk-go/commit/6b5d14f8ae3b67ea092c7ccd244cef447d874eae)), refs [#2711](https://github.com/google/adk-go/issues/2711)
* **workflow:** keep tool panic text out of run errors ([#2187](https://github.com/google/adk-go/issues/2187)) (@PratikDhanave) ([f526ae7](https://github.com/google/adk-go/commit/f526ae7f189ad134f570a603ea1c22ca2a3c840e))
* **workflow:** normalize dependentRequired property order in canonical schema JSON ([#2731](https://github.com/google/adk-go/issues/2731)) (@Reason07) ([ca97c13](https://github.com/google/adk-go/commit/ca97c1394ebc11ea10d4ed7c8a2faf0bb9cd14ac))
* **workflow:** rerun a resumed node with the input that triggered it ([#2329](https://github.com/google/adk-go/issues/2329)) ([@xmasdev](https://github.com/xmasdev)) ([25764b7](https://github.com/google/adk-go/commit/25764b7ef853ea9e5560425acd6b96bc68a3d636))
* **workflow:** serialize activations of the same node ([#2491](https://github.com/google/adk-go/issues/2491)) ([@baptmont](https://github.com/baptmont)) ([e787c3f](https://github.com/google/adk-go/commit/e787c3f2fbead8c0b47c18838d90b7cc5354add9))
* **workflow:** wait for detached dynamic children, as adk-python does ([#2493](https://github.com/google/adk-go/issues/2493)) ([@baptmont](https://github.com/baptmont)) ([6442b20](https://github.com/google/adk-go/commit/6442b200514c3a418a22450af409bdd7746b0a41))


### Performance Improvements

* **compaction:** scan only later records for subsumption ([#2506](https://github.com/google/adk-go/issues/2506)) ([@moodbased](https://github.com/moodbased)) ([5f4f02a](https://github.com/google/adk-go/commit/5f4f02ae0855282722e1e255caf4cc138486f077))


### Documentation

* **agentregistry:** add a package overview, runnable examples and a doc coverage test ([#2937](https://github.com/google/adk-go/issues/2937)) (@KookaS) ([9950c6e](https://github.com/google/adk-go/commit/9950c6e6d8f16fa21632af7ea7c6b4743aed7187))
* update pull request template with checkable description fields ([#2845](https://github.com/google/adk-go/issues/2845)) ([@jjsasha63](https://github.com/jjsasha63)) ([595fac7](https://github.com/google/adk-go/commit/595fac7b9e82ed1d43adb64181fe776a6c746a79))

## [2.9.0](https://github.com/google/adk-go/compare/v2.8.0...v2.9.0) (2026-11-30)


### Features

* **adkrest:** list artifact versions over REST ([#2473](https://github.com/google/adk-go/issues/2473)) ([fea9549](https://github.com/google/adk-go/commit/fea95495a9f55d13536e03e0230f247c63e10adb))
* **agent:** merge RunConfig HTTP options and labels into model requests, and label requests with the agent name ([#2475](https://github.com/google/adk-go/issues/2475)) ([02368df](https://github.com/google/adk-go/commit/02368df10c8e85a7de6b5e6502fff7dbe5c0e4f0))
* **auth/gcp:** follow adk-python's client certificate rule and select the mTLS endpoints ([#2408](https://github.com/google/adk-go/issues/2408)) ([8ce0838](https://github.com/google/adk-go/commit/8ce0838cdc58387e8725238ac091c4b4c6882c7f))
* **exp:** add fallbackmodel, a port of adk-python's FallbackModel ([#2553](https://github.com/google/adk-go/issues/2553)) ([084b0c3](https://github.com/google/adk-go/commit/084b0c3fd1b716cbb2701157805dffef90a7775c))
* **llmagent,loadartifactstool:** add OutputArtifact and versioned artifact loading ([#1688](https://github.com/google/adk-go/issues/1688)) ([4de6a96](https://github.com/google/adk-go/commit/4de6a9667904f8fbc885950098525cd306f39e51))
* **mcptoolset,remoteagent:** present the client certificate to Google API hosts ([#2418](https://github.com/google/adk-go/issues/2418)) ([7abba56](https://github.com/google/adk-go/commit/7abba5655551d344b8ec4c56a92f3578631bcf4c))
* **model/gemini:** add context cache lifecycle management for agent sessions ([#1951](https://github.com/google/adk-go/issues/1951)) ([3156d7b](https://github.com/google/adk-go/commit/3156d7b86a40deaba0af3d60c4f084accda936a3))
* **model/gemini:** present the client certificate to Vertex AI ([#2459](https://github.com/google/adk-go/issues/2459)) ([07a469d](https://github.com/google/adk-go/commit/07a469d220d4637bc6a973b72f631bab412fe309))
* **model/gemini:** trace context cache actions and failures ([#2419](https://github.com/google/adk-go/issues/2419)) ([29465f6](https://github.com/google/adk-go/commit/29465f6d392a6775079447b66f0c11cc03f890a6))
* **model:** add Capabilities() to model.LLM for output schema with tools ([#2492](https://github.com/google/adk-go/issues/2492)) ([eb2f354](https://github.com/google/adk-go/commit/eb2f3543f45debd5d8fb4b1e6ce2ae32824bb720))
* **model:** add function call, function response and code result accessors to LLMResponse ([#2479](https://github.com/google/adk-go/issues/2479)) ([ca6c64e](https://github.com/google/adk-go/commit/ca6c64e922b5f093a8177ea9adf4b7e49528c9eb))
* **plugin:** add FromContext to read active runner plugins ([#2709](https://github.com/google/adk-go/issues/2709)) ([c605dab](https://github.com/google/adk-go/commit/c605dab7a9f4812164b342fd4dc5802b4aa0e8ba))
* **session:** add NodeInfo.Name, RunID and ParentRunID ([#2480](https://github.com/google/adk-go/issues/2480)) ([90450b1](https://github.com/google/adk-go/commit/90450b1874de4f9462680ab2bacfd3f5a8ce03b7))
* **skill_registy:** Skill registry support ([#1732](https://github.com/google/adk-go/issues/1732)) ([6b4c6d5](https://github.com/google/adk-go/commit/6b4c6d558c3794da5a7ff2a1423a6263405ddd53))
* **sqlitememory:** add SQLite event storage ([#2564](https://github.com/google/adk-go/issues/2564)) ([3d10eb6](https://github.com/google/adk-go/commit/3d10eb629b3a470d055ee6e45aa9e675ada1d924))
* **sqlitememory:** add SQLite memory search ([#2579](https://github.com/google/adk-go/issues/2579)) ([573d448](https://github.com/google/adk-go/commit/573d448ba281711f985b3dfb3e6a05205d1782bd))
* **tool/bigquerytoolset:** add execute_sql in read-only mode ([#2209](https://github.com/google/adk-go/issues/2209)) ([f2b4f99](https://github.com/google/adk-go/commit/f2b4f99ba02110a8de39f81db60b3ed9a14baf2a))
* **tool/skilltoolset/skill/gcsskill:** add Cloud Storage skill source ([#2384](https://github.com/google/adk-go/issues/2384)) ([012af4d](https://github.com/google/adk-go/commit/012af4d94fb0ad67713180a4233d63c5fd520d1c))
* **tool/skilltoolset/skill:** add an in-memory skill source ([#2395](https://github.com/google/adk-go/issues/2395)) ([3559cd8](https://github.com/google/adk-go/commit/3559cd80a15608605f9113a89c9826ac899e53dd))
* **tool/skilltoolset/skill:** let a file-system listing skip invalid skills ([#2390](https://github.com/google/adk-go/issues/2390)) ([0b6973c](https://github.com/google/adk-go/commit/0b6973ca52816e887f0f4a5e3adc7060996deb2f))
* **toolcallintegrityplugin:** added support for ToolCallIntegrityPlugin ([#2280](https://github.com/google/adk-go/issues/2280)) ([bfb63ad](https://github.com/google/adk-go/commit/bfb63ada27c1cb546a2ff48861d45a60b9f4b76a))
* **version:** report the hosting runtime in tracking headers ([#2457](https://github.com/google/adk-go/issues/2457)) ([3a53b39](https://github.com/google/adk-go/commit/3a53b396b622cb4e3768957d1b9d8f93c801136b))
* **vertexairagtool:** expose RAG retrieval configuration ([#2324](https://github.com/google/adk-go/issues/2324)) ([b289e33](https://github.com/google/adk-go/commit/b289e334241085f59f76b096e8f0682f16f6e76b))


### Bug Fixes

* **adka2a:** order task history chronologically for input-required tasks ([#2407](https://github.com/google/adk-go/issues/2407)) ([4a56d9f](https://github.com/google/adk-go/commit/4a56d9f2addcf9896a4104538119f561c59eedeb))
* **adka2a:** redact raw run errors in failed task status by default ([#2571](https://github.com/google/adk-go/issues/2571)) ([977f6a2](https://github.com/google/adk-go/commit/977f6a266340764ca96fd04d4788ee1379c15aee)), closes [#2162](https://github.com/google/adk-go/issues/2162)
* **adkrest:** reject runtime-only fields in create-session events ([#1995](https://github.com/google/adk-go/issues/1995)) ([57c6bd8](https://github.com/google/adk-go/commit/57c6bd80dc6a981e2db426fecb33adc139e509ac))
* **agentengine:** encode values the snake_case walk cannot represent with their own marshaler ([#2456](https://github.com/google/adk-go/issues/2456)) ([3b05c49](https://github.com/google/adk-go/commit/3b05c4972a01f2a99249033e4ff35ec99a9dad1e))
* **agentengine:** preserve events without content ([#2140](https://github.com/google/adk-go/issues/2140)) ([7cb18f2](https://github.com/google/adk-go/commit/7cb18f28d5a21054e08deb43d8cfb4404586f353))
* **agentregistry:** authenticate MCP egress only to Google API hosts ([#2476](https://github.com/google/adk-go/issues/2476)) ([754138b](https://github.com/google/adk-go/commit/754138be96daa9a6d51d6e152e99ba56c889f7cf))
* **agenttool:** keep code artifacts out of structured replies ([#2468](https://github.com/google/adk-go/issues/2468)) ([df0eec1](https://github.com/google/adk-go/commit/df0eec19d3c58812e7efa41531f193b72e4279b6))
* **agenttool:** share the caller's memory service with the sub-agent ([#2562](https://github.com/google/adk-go/issues/2562)) ([a47a800](https://github.com/google/adk-go/commit/a47a800bc3508660c87c1c8369ae8a6a129fded2))
* **anthropicmodel:** serialize tool schemas with a stable key order ([#2556](https://github.com/google/adk-go/issues/2556)) ([505e487](https://github.com/google/adk-go/commit/505e4873efa52540329f4f942fe9e2cb7ed54a5b))
* **anthropic:** update default model configuration ([#2486](https://github.com/google/adk-go/issues/2486)) ([ed17582](https://github.com/google/adk-go/commit/ed1758224eea3315507619446f3fc79e6d5ac25a))
* **artifact:** number artifact versions from 0 and use *int64 for optional versions ([#2411](https://github.com/google/adk-go/issues/2411)) ([8cacb10](https://github.com/google/adk-go/commit/8cacb10e0feec3f7f086f8b34d23838f9d86ba00))
* **auth:** keep the ID token exchange out of SDK debug logs ([#2396](https://github.com/google/adk-go/issues/2396)) ([f01ccf8](https://github.com/google/adk-go/commit/f01ccf8724d45c25e6d0a0edac01a04945f3d147))
* **backport:** skip a leftover backport branch instead of failing the run ([#2022](https://github.com/google/adk-go/issues/2022))q ([da88258](https://github.com/google/adk-go/commit/da88258f08ae849f7228627a51e88e9b3f0c15f3))
* **configurable:** require opt-in for stdio MCP configs ([#2497](https://github.com/google/adk-go/issues/2497)) ([97864da](https://github.com/google/adk-go/commit/97864da015410867e1cbc8a981123077066aec41))
* **deps:** bump gorilla/websocket past GO-2026-6278 ([#2567](https://github.com/google/adk-go/issues/2567)) ([881ee33](https://github.com/google/adk-go/commit/881ee33ad2c8edf91987f2268dcddd240b3059bc))
* drop null parts from REST requests and skip nil parts on read ([#1769](https://github.com/google/adk-go/issues/1769)) ([dcb7ad9](https://github.com/google/adk-go/commit/dcb7ad905225ff7027fa97b0156073dfd6770d74))
* **instructionutil:** resolve placeholders from callback and tool contexts ([#2401](https://github.com/google/adk-go/issues/2401)) ([4a734d2](https://github.com/google/adk-go/commit/4a734d2b0167600c5c5ec675611ec0c3269543a5)), closes [#2399](https://github.com/google/adk-go/issues/2399)
* **live:** send tracking headers on live connections ([#2369](https://github.com/google/adk-go/issues/2369)) ([126ad4e](https://github.com/google/adk-go/commit/126ad4e816ca9ef1b6deb53adb766f30cb7c6303)), closes [#2365](https://github.com/google/adk-go/issues/2365)
* **llminternal:** accept Unicode identifier characters in instruction state names ([#2334](https://github.com/google/adk-go/issues/2334)) ([534f30b](https://github.com/google/adk-go/commit/534f30b654787ac6fff386adac223be83c686eca))
* **llminternal:** don't replay history into a resumed live session ([#2370](https://github.com/google/adk-go/issues/2370)) ([aed66ba](https://github.com/google/adk-go/commit/aed66baf489976de2dc1eb9726efb38a6d124689)), closes [#2183](https://github.com/google/adk-go/issues/2183)
* **llminternal:** leave grounding metadata out of Gemini error responses ([#2481](https://github.com/google/adk-go/issues/2481)) ([d8c996c](https://github.com/google/adk-go/commit/d8c996c4ac0d0fb7eaa31d285cb21c7b010cd566))
* **llminternal:** recover panics in tool callbacks and in tools not built with functiontool ([#2393](https://github.com/google/adk-go/issues/2393)) ([26f36ba](https://github.com/google/adk-go/commit/26f36ba47fd168d949d9dd656d10c6a473dd6bc3))
* **loadartifactstool:** attach artifacts from every parallel call ([#2417](https://github.com/google/adk-go/issues/2417)) ([8b338c2](https://github.com/google/adk-go/commit/8b338c2e7569be4d3a07f544efe0597cd6f43a59))
* **loggingplugin:** truncate text by character, not byte ([#2342](https://github.com/google/adk-go/issues/2342)) ([b388580](https://github.com/google/adk-go/commit/b388580ea8fd9562c8311a64bb7a61c8f67bcb85)), closes [#2341](https://github.com/google/adk-go/issues/2341)
* **mcptoolset:** keep the Config.Auth credential on the endpoint's origin across redirects ([#1986](https://github.com/google/adk-go/issues/1986)) ([b9a5db9](https://github.com/google/adk-go/commit/b9a5db9c924cdf8220d09059814172f43ce4db01))
* **memory:** preserve Vertex AI Memory Bank result metadata ([#2577](https://github.com/google/adk-go/issues/2577)) ([b265a12](https://github.com/google/adk-go/commit/b265a12730ff55e1597d4ba62f9f55fd6af549ef))
* **memory:** split mixed-script search queries like stored text ([#2400](https://github.com/google/adk-go/issues/2400)) ([10a4650](https://github.com/google/adk-go/commit/10a4650e82b3d8f46685b30eee9c963aca5848af))
* **model/anthropicmodel:** report a content-less refusal or truncation as a model error ([#2434](https://github.com/google/adk-go/issues/2434)) ([aa80163](https://github.com/google/adk-go/commit/aa801636b8c6bcfea0330f92e24d64f394ccfdd8)), closes [#2433](https://github.com/google/adk-go/issues/2433)
* **model/gemini:** stop retrying context cache creation on models that refuse it ([#2539](https://github.com/google/adk-go/issues/2539)) ([a0cca55](https://github.com/google/adk-go/commit/a0cca55aa423da09036b610565d21c835c71c1d3))
* one client certificate rule for the registry, BigQuery and RAG clients ([#2420](https://github.com/google/adk-go/issues/2420)) ([6a35a67](https://github.com/google/adk-go/commit/6a35a67a5b5c8653e8e1a7b096dd4c0d805b5e2c))
* **openaimodel:** drop tool calls cut off by the token limit ([#2580](https://github.com/google/adk-go/issues/2580)) ([436de10](https://github.com/google/adk-go/commit/436de10a60293dba5389cbe06d4101779fb55732)), closes [#2574](https://github.com/google/adk-go/issues/2574)
* **openaimodel:** keep $defs when enforcing strict schema on root $ref ([#2503](https://github.com/google/adk-go/issues/2503)) ([1ae6b19](https://github.com/google/adk-go/commit/1ae6b19998b4f29d831d5cac438a7d5248dd1795))
* **openaimodel:** reject streamed function call events without item_id ([#2483](https://github.com/google/adk-go/issues/2483)) ([0697df1](https://github.com/google/adk-go/commit/0697df183ce239b8f21e4253e220b4a454a40c72))
* **openaimodel:** split reasoning from candidate token usage ([#2511](https://github.com/google/adk-go/issues/2511)) ([8d66559](https://github.com/google/adk-go/commit/8d665595da656eb40ae0653eafe3026ef7b1673b))
* **openaimodel:** treat out-of-range token usage as unknown ([#2549](https://github.com/google/adk-go/issues/2549)) ([d8bedf4](https://github.com/google/adk-go/commit/d8bedf43026d03b441f02fc7765596f6dbc495a3))
* **parallelagent:** stop sibling branches when a sub-agent escalates ([#1781](https://github.com/google/adk-go/issues/1781)) ([3277eb6](https://github.com/google/adk-go/commit/3277eb6b835c3c466544f34f36edbb0dd0f56712))
* **preloadmemorytool:** exclude thought parts from memory queries ([#1852](https://github.com/google/adk-go/issues/1852)) ([366f608](https://github.com/google/adk-go/commit/366f608bfb7b88bd4eba232be0d87ee7c82c03c5))
* **runner:** skip nil parts in response events and input blob extraction ([#2322](https://github.com/google/adk-go/issues/2322)) ([e374e9e](https://github.com/google/adk-go/commit/e374e9e5f4468adcbd3804a24f967fa4b4a498a8))
* **runner:** start invocation spans before plugin callbacks ([#1898](https://github.com/google/adk-go/issues/1898)) ([3f5d74d](https://github.com/google/adk-go/commit/3f5d74d36e3f5c734904516bc83fd1b8556722dc))
* **sequentialagent:** complete live-session shutdown ([#1770](https://github.com/google/adk-go/issues/1770)) ([75163c6](https://github.com/google/adk-go/commit/75163c68a51cf435ad24070b109d1a80ba08315f))
* **session/vertexai:** skip nil parts when converting events for storage ([#2394](https://github.com/google/adk-go/issues/2394)) ([cfc650b](https://github.com/google/adk-go/commit/cfc650b00f63c989a2a5f5fb03c28a8cd60ceb2e)), closes [#2391](https://github.com/google/adk-go/issues/2391)
* **session:** apply persistent changes only after database commit ([#2305](https://github.com/google/adk-go/issues/2305)) ([f887982](https://github.com/google/adk-go/commit/f8879822a83fdbe07ef323e7d6eeb1de0f31637d))
* **skilltoolset:** accept a closing frontmatter separator at end of file ([#2581](https://github.com/google/adk-go/issues/2581)) ([5ed0f57](https://github.com/google/adk-go/commit/5ed0f57e987a03209febccf80575f3c768de261b)), closes [#2575](https://github.com/google/adk-go/issues/2575)
* **telemetry:** export OTLP metrics on explicit shutdown ([#2200](https://github.com/google/adk-go/issues/2200)) ([bd7f179](https://github.com/google/adk-go/commit/bd7f1798e965ec194770e78262afc77bf7111d41))
* **telemetry:** leave no span processor running when New fails ([#2318](https://github.com/google/adk-go/issues/2318)) ([aacc2fa](https://github.com/google/adk-go/commit/aacc2fa46f06651dcf561eed94123f9d460a96dd)), closes [#2317](https://github.com/google/adk-go/issues/2317)
* **telemetry:** set gen_ai.response.model on LLM spans ([#2519](https://github.com/google/adk-go/issues/2519)) ([364c298](https://github.com/google/adk-go/commit/364c298874008f84e7d57790371e657546c3fa34))
* **telemetry:** synchronize the test overrides and capture mode ([#2547](https://github.com/google/adk-go/issues/2547)) ([74d683f](https://github.com/google/adk-go/commit/74d683f8354e37084ddcecf30a074b5253b8ca5d))
* **workflow:** do not carry a consumed answer over to a node's next pause ([#2330](https://github.com/google/adk-go/issues/2330)) ([faab8f1](https://github.com/google/adk-go/commit/faab8f18001c35b8b4728bf0940e24114946ee5a))
* **workflow:** preserve array order in schema literal values ([#2465](https://github.com/google/adk-go/issues/2465)) ([e52983b](https://github.com/google/adk-go/commit/e52983b4b9d29d873e061e52e10ff391135feced)), closes [#2464](https://github.com/google/adk-go/issues/2464)


### Performance Improvements

* **gemini:** encode function tool schemas once instead of on every model call ([#2557](https://github.com/google/adk-go/issues/2557)) ([3514cc5](https://github.com/google/adk-go/commit/3514cc5fdd995dd52112ad03bcc175f6abfde4d9))
* **llminternal:** copy request contents and config in place instead of through reflection ([#2558](https://github.com/google/adk-go/issues/2558)) ([703d393](https://github.com/google/adk-go/commit/703d39324d50c790e11294312be32ce1084572c1))
* **session,server:** read the session's events once per turn ([#2542](https://github.com/google/adk-go/issues/2542)) ([38c66bd](https://github.com/google/adk-go/commit/38c66bd87525fb2a290cd0f4700ae0aab66a7f6a))
* **session/database:** index events by session in Get's read order ([#2531](https://github.com/google/adk-go/issues/2531)) ([e9f4dbf](https://github.com/google/adk-go/commit/e9f4dbf4ae0cf457f1b06c80d44c2af2db5591ce))
* **telemetry:** convert prompt content only for a listening logger or recording span ([#2559](https://github.com/google/adk-go/issues/2559)) ([43be03c](https://github.com/google/adk-go/commit/43be03cae29f0096ca3f4d8f494ab57d76cc6a09))


### Documentation

* where the quota project header comes from, the token endpoint a certificate moves user credentials to, the per-process certificate source cache, and the SecureConnect helper among the calls that ignore cancellation. Tests: debug-log and span pins, the token error type, an explicit-scope ADC row, and atomics for handler-written values. ([0cc3907](https://github.com/google/adk-go/commit/0cc3907bcf3af14264b96645f6f021b033a6752a))

## [2.8.0](https://github.com/google/adk-go/compare/v2.7.1...v2.8.0) (2026-11-16)


### ⚠ BREAKING CHANGES

* **configurable:** an absolute config_path is no longer accepted in workflow edge references, matching what #878 did for agent references. A reference reached through a link anywhere inside the config directory no longer loads either, for agent and workflow references alike, wherever that link points — this refuses config directories materialised entirely from symlinks (Kubernetes ConfigMaps and projected volumes, Bazel runfiles, Nix store paths); stage such a mount into a directory of real files (e.g. cp -rL) before pointing the agent at it.

### Features

* **artifact:** support artifact:// reference parts in the in-memory service ([#1164](https://github.com/google/adk-go/issues/1164)) ([640eb4f](https://github.com/google/adk-go/commit/640eb4f1ba8756a5086096f97ce4535b2628ebd0))
* **authhandler:** add the server side of the end-user OAuth2 consent flow ([#2143](https://github.com/google/adk-go/issues/2143)) ([249974d](https://github.com/google/adk-go/commit/249974dc15580f08d11629581641ad45a47f646e))
* **auth:** let tools ask the end user to sign in ([#2231](https://github.com/google/adk-go/issues/2231)) ([1523862](https://github.com/google/adk-go/commit/1523862f9f50cd298cbce092b7e882709ae0405d))
* **cli:** configure Agent Engine deployment environment ([#1981](https://github.com/google/adk-go/issues/1981)) ([c7087e3](https://github.com/google/adk-go/commit/c7087e3e44b23e3adeb2bbe1911ef57e239983cd))
* **client/agentengine:** stream-query client for Agent Runtime ([#1989](https://github.com/google/adk-go/issues/1989)) ([c585264](https://github.com/google/adk-go/commit/c5852645d0e8fedf124f687e59d986526a38216f))
* **exampletool:** add example providers and a Vertex AI Example Store provider ([#2157](https://github.com/google/adk-go/issues/2157)) ([5d03ab6](https://github.com/google/adk-go/commit/5d03ab689207e5638b2d3ca700d404b6417cf0f6))
* **mcptoolset:** add ToMCPTool to convert ADK tools into MCP tool definitions ([#2133](https://github.com/google/adk-go/issues/2133)) ([6d4199c](https://github.com/google/adk-go/commit/6d4199ce5bbd332c36170c2ec60d1ee10427d630))
* **mcptoolset:** add tool name prefixes ([#1821](https://github.com/google/adk-go/issues/1821)) ([8360e75](https://github.com/google/adk-go/commit/8360e75d5c4bdd8dbf587f12c057a292f8270d3e))
* **memory:** add events to memory incrementally and match adk-python search word rules ([#2278](https://github.com/google/adk-go/issues/2278)) ([9eb1e3b](https://github.com/google/adk-go/commit/9eb1e3b701f21612a15b6dc45cabacfec57c3ba0))
* **memory:** add Vertex AI RAG memory service ([#2130](https://github.com/google/adk-go/issues/2130)) ([c264bdc](https://github.com/google/adk-go/commit/c264bdc17b42f6ad458136007d8481ae4d0cb8cd))
* **plugin:** add OnAgentErrorCallback ([#2229](https://github.com/google/adk-go/issues/2229)) ([c232ad8](https://github.com/google/adk-go/commit/c232ad8381ab7de2ac562ba41e70a98b7bc64a9a))
* **session:** add RequestedAuthConfigs to event actions ([#2114](https://github.com/google/adk-go/issues/2114)) ([5de88a7](https://github.com/google/adk-go/commit/5de88a7f68301388c7a0287a6bc96dc577bab25c))
* **telemetry:** add a MeterProvider with OTLP and Google Cloud export ([#2042](https://github.com/google/adk-go/issues/2042)) ([ba5d42b](https://github.com/google/adk-go/commit/ba5d42b85b62ce99e6431d31fe77a92796c5bd04))
* **tool/bigquerytoolset:** add the BigQuery toolset with the dataset tools ([#2171](https://github.com/google/adk-go/issues/2171)) ([868b599](https://github.com/google/adk-go/commit/868b5993655f865d5aa6eee42a54f99aea0f8ecf))
* **tool/bigquerytoolset:** add the job tool ([#2206](https://github.com/google/adk-go/issues/2206)) ([e98671f](https://github.com/google/adk-go/commit/e98671f209a48424a0739cc3c3abec0fb0e880ec))
* **tool/bigquerytoolset:** add the table tools ([#2201](https://github.com/google/adk-go/issues/2201)) ([c4b057c](https://github.com/google/adk-go/commit/c4b057c5854f0061ee71be7ddc316f1e8ecbbb9b))
* **vertexairagtool:** support for VertexAI RAG Tool ([#2122](https://github.com/google/adk-go/issues/2122)) ([21920b1](https://github.com/google/adk-go/commit/21920b10701bee4fce1566636aa98efa747d6292))


### Bug Fixes

* **adka2a:** carry video metadata under adk_video_metadata ([#2303](https://github.com/google/adk-go/issues/2303)) ([5fd47b2](https://github.com/google/adk-go/commit/5fd47b21e9abc19a6c01ed1367191201991e3b4d))
* **adka2a:** convert empty A2A text parts instead of failing ([#2088](https://github.com/google/adk-go/issues/2088)) ([ee8d5ca](https://github.com/google/adk-go/commit/ee8d5ca44fe26532730ba1bbcf599c91247f58cc))
* **adka2a:** do not panic on a status update with no convertible parts ([#2276](https://github.com/google/adk-go/issues/2276)) ([ead2778](https://github.com/google/adk-go/commit/ead2778fab78a7733b8c4beb09b23410a5ad7694))
* **adka2a:** keep LLM agent instructions out of agent card skills ([#2110](https://github.com/google/adk-go/issues/2110)) ([1c35470](https://github.com/google/adk-go/commit/1c3547019cb4d661ce5f4b3cbff8af65e11eb6bb))
* **adka2a:** mark a finished A2A task as the final response ([#2102](https://github.com/google/adk-go/issues/2102)) ([d6bb1e8](https://github.com/google/adk-go/commit/d6bb1e8609fa2e3ef826f451b4708ef1a8740130))
* **adka2a:** refuse a cancel request without a task id ([#2284](https://github.com/google/adk-go/issues/2284)) ([5842992](https://github.com/google/adk-go/commit/58429928be440a4f4c5b3d508e1225d921109125))
* **adkrest:** answer [] from /run when a run yields no events ([#2090](https://github.com/google/adk-go/issues/2090)) ([0159a2e](https://github.com/google/adk-go/commit/0159a2e7ff83cbc07ec52d339d5dd4433fc80d47))
* **adkrest:** answer 500, not 404, when /run cannot read the session ([#2107](https://github.com/google/adk-go/issues/2107)) ([8ce8f01](https://github.com/google/adk-go/commit/8ce8f01ca5a628aa6e37cc4cd7c0525b92f7177f))
* **adkrest:** drop nil parts when serializing events and scanning the event graph  ([#2192](https://github.com/google/adk-go/issues/2192)) ([3193128](https://github.com/google/adk-go/commit/3193128beaaeafdda22fe4aa0de3c38f76e5dc3c))
* **adkrest:** include timestamp in REST Event model ([#1870](https://github.com/google/adk-go/issues/1870)) ([4db0bd9](https://github.com/google/adk-go/commit/4db0bd991b898861553cb804335012574b471034))
* **adkrest:** let AutoCreateSession reach /run and /run_sse ([#2106](https://github.com/google/adk-go/issues/2106)) ([f6da03a](https://github.com/google/adk-go/commit/f6da03ab78210ab24f4a63c192a37dfe385b2694))
* **adkrest:** preserve debug span attribute types ([#1988](https://github.com/google/adk-go/issues/1988)) ([c377836](https://github.com/google/adk-go/commit/c377836c419a1d1a17e9b054c9aad34de68cf2a7))
* **adkrest:** treat MaxConcurrentRuns&lt;=0 as unlimited in the Eventarc trigger ([#2191](https://github.com/google/adk-go/issues/2191)) ([2278f8f](https://github.com/google/adk-go/commit/2278f8f5bdc54510a26ccc7642ed448fa96b77ff))
* **agentengine:** preserve fractional seconds in event timestamp encoding ([#2199](https://github.com/google/adk-go/issues/2199)) ([c00807e](https://github.com/google/adk-go/commit/c00807e66bbd02e87fe612dcd680b1e735a71f2d))
* **agent:** list a multi-agent loader's agents in sorted order ([#2164](https://github.com/google/adk-go/issues/2164)) ([2e84254](https://github.com/google/adk-go/commit/2e842548d3ecf9542511534d0dd6aa1d6156b097))
* **agentregistry:** speak A2A 0.3 to 0.3 interfaces ([#2145](https://github.com/google/adk-go/issues/2145)) ([869020a](https://github.com/google/adk-go/commit/869020a1c3ba754790513f0371544e603ea3e238))
* **agent:** reject an empty agent name in agent.New ([#2124](https://github.com/google/adk-go/issues/2124)) ([d0c978b](https://github.com/google/adk-go/commit/d0c978b0ce4fe2068be977eb5fd90a0add2dd462)), closes [#2123](https://github.com/google/adk-go/issues/2123)
* **agenttool:** accept the input schema a workflow agent's declaration advertises ([#2069](https://github.com/google/adk-go/issues/2069)) ([31111f8](https://github.com/google/adk-go/commit/31111f89d1bb760109d29d427f9c7957f8553e10))
* **agenttool:** answer an empty sub-agent reply with {"result": ""} ([#2287](https://github.com/google/adk-go/issues/2287)) ([a8a9b93](https://github.com/google/adk-go/commit/a8a9b9367967753435f98452a9998e7c77672479))
* **agenttool:** report a sub-agent paused on an unresolved long-running call ([#1856](https://github.com/google/adk-go/issues/1856)) ([f25d142](https://github.com/google/adk-go/commit/f25d1424b20b0dfe22c582f73d6ef9d270aa63a0))
* **agenttool:** set SkipSummarization only after the input is valid ([#2049](https://github.com/google/adk-go/issues/2049)) ([4cc7ce5](https://github.com/google/adk-go/commit/4cc7ce5f4ba73c239ecabdf23b064036473f3c4f))
* **apigee:** send the model ID, not the apigee/ model string, to the proxy ([#2067](https://github.com/google/adk-go/issues/2067)) ([71b0761](https://github.com/google/adk-go/commit/71b0761f3b466408b11f571aba6882e0eb2c6226))
* **artifact:** copy parts in the in-memory service on save and load ([#1782](https://github.com/google/adk-go/issues/1782)) ([1b4f6ee](https://github.com/google/adk-go/commit/1b4f6ee0d0bf0a50dd429b223da917fa48b68ee4))
* **configurable:** apply config_path containment to workflow node refs ([#1299](https://github.com/google/adk-go/issues/1299)) ([7fd9f83](https://github.com/google/adk-go/commit/7fd9f83fc1a84c8a0d771e27c583581a7fbbea8c))
* **exampletool:** give Gemini models plain fences, not the tool_code ones ([#2072](https://github.com/google/adk-go/issues/2072)) ([5199d9f](https://github.com/google/adk-go/commit/5199d9fefc557ec4e3cd986764142583e594bcc8))
* **exampletool:** write example call arguments in a stable order ([#2073](https://github.com/google/adk-go/issues/2073)) ([e342d2f](https://github.com/google/adk-go/commit/e342d2f6c7493bdc373190518c726d5d5228359d))
* **functioncallmodifier:** leave content-less responses to the rest of the chain ([#2080](https://github.com/google/adk-go/issues/2080)) ([128135a](https://github.com/google/adk-go/commit/128135a82ba5c9af89e1ed381aa848ab2cbbb9b4))
* **functioncallmodifier:** modify a copy of each tool declaration ([#2081](https://github.com/google/adk-go/issues/2081)) ([f0af46d](https://github.com/google/adk-go/commit/f0af46d1f23711fe53b39a3cb8409fa2f27f5d6b))
* **functioncallmodifier:** skip nil parts in the after-model scan ([#2193](https://github.com/google/adk-go/issues/2193)) ([b08c5c2](https://github.com/google/adk-go/commit/b08c5c22904e6892104fdebae965e14c6e306bfc))
* **functiontool:** keep tool panics out of the model's function response ([#2120](https://github.com/google/adk-go/issues/2120)) ([e83ab5b](https://github.com/google/adk-go/commit/e83ab5b0ebbcd0b58cb86bd79a30bb03af952c72))
* **llmagent:** keep a node's parsed structured output on its event ([#2291](https://github.com/google/adk-go/issues/2291)) ([67fc01b](https://github.com/google/adk-go/commit/67fc01b1bbbe717b92a4cc58dc4d8fa0b886ee64))
* **llmagent:** return an error to the model when transfer_to_agent names an unknown agent ([#2161](https://github.com/google/adk-go/issues/2161)) ([c8fff67](https://github.com/google/adk-go/commit/c8fff670009d0f56266b6570d27e60024e4c976e))
* **llmagent:** write finish_task output to OutputKey for task agents ([#1977](https://github.com/google/adk-go/issues/1977)) ([8c2e2e2](https://github.com/google/adk-go/commit/8c2e2e2a4b293d2739f885822b304607ef2c6600))
* **llminternal:** accept a decoded value in the tool confirmation response wrapper ([#2103](https://github.com/google/adk-go/issues/2103)) ([0d95aed](https://github.com/google/adk-go/commit/0d95aed436c2f0b9bf0cefc6e5f694cddabf59d4))
* **llminternal:** answer unknown tool calls the way adk-python does ([#2316](https://github.com/google/adk-go/issues/2316)) ([a74c078](https://github.com/google/adk-go/commit/a74c078e7f31633bd5eb0921e6ee8e2515639e64))
* **llminternal:** carry Live API usage metadata on live responses ([#2215](https://github.com/google/adk-go/issues/2215)) ([f2dc5d3](https://github.com/google/adk-go/commit/f2dc5d3adc6d9af714c5bec47f6e8bd4b3f7b99b)), closes [#2212](https://github.com/google/adk-go/issues/2212)
* **llminternal:** do not rerun a confirmed tool on repeated approval ([#1865](https://github.com/google/adk-go/issues/1865)) ([550bb4c](https://github.com/google/adk-go/commit/550bb4c267a03d5306e6cf20260b65b5c26cabbf)), closes [#1752](https://github.com/google/adk-go/issues/1752)
* **llminternal:** do not start the current turn at a posted-back tool result ([#2083](https://github.com/google/adk-go/issues/2083)) ([e847ba7](https://github.com/google/adk-go/commit/e847ba7d5799168f00a35b8669664858dbe622bb))
* **llminternal:** drop internal artifact parts from live history replay ([#1765](https://github.com/google/adk-go/issues/1765)) ([22ff183](https://github.com/google/adk-go/commit/22ff18397dfe8de12858e3b9c8948a8cc3676fff))
* **llminternal:** drop nil parts in the streaming aggregator ([#2190](https://github.com/google/adk-go/issues/2190)) ([46ff99b](https://github.com/google/adk-go/commit/46ff99b8092edf3f33b5ab383e91d3cecfbd27c2))
* **llminternal:** drop thought signatures from live history ([#2261](https://github.com/google/adk-go/issues/2261)) ([4d4d4d1](https://github.com/google/adk-go/commit/4d4d4d1774da18d3e5d8d590b0b77a0e612189b4))
* **llminternal:** end the turn when a preprocessed tool response is final ([#2104](https://github.com/google/adk-go/issues/2104)) ([074b087](https://github.com/google/adk-go/commit/074b087948ec7f8d4f6a9708b0c84c3a4981b8c8))
* **llminternal:** give tool callbacks a copy of the call arguments ([#2313](https://github.com/google/adk-go/issues/2313)) ([e0cbfd3](https://github.com/google/adk-go/commit/e0cbfd30207d41e68bf0c1abeae566c3ca154490))
* **llminternal:** inject text artifacts loaded as inline data into instructions ([#2101](https://github.com/google/adk-go/issues/2101)) ([860c7da](https://github.com/google/adk-go/commit/860c7dac9877160bf51094202e0a66c7c15a0133))
* **llminternal:** keep a single_turn sub-agent's transcript out of the root agent's context ([#2128](https://github.com/google/adk-go/issues/2128)) ([ab78c5a](https://github.com/google/adk-go/commit/ab78c5aeda134836596e5c204cf8c0361e403e5f))
* **llminternal:** keep a streamed text chunk's thought signature on the merged part ([#2071](https://github.com/google/adk-go/issues/2071)) ([28201d6](https://github.com/google/adk-go/commit/28201d64d80c52602675851e94c9afd89b709321))
* **llminternal:** keep ModelVersion on the aggregated streaming response ([#2070](https://github.com/google/adk-go/issues/2070)) ([8be9129](https://github.com/google/adk-go/commit/8be9129edf02611366a8c58344046bba5ab25437))
* **llminternal:** keep Partial and UsageMetadata on after-model callback replacements ([#1763](https://github.com/google/adk-go/issues/1763)) ([6ae94e1](https://github.com/google/adk-go/commit/6ae94e12a3787f6c9cbbf75a2978d92263adad46))
* **llminternal:** keep responses that carry only grounding metadata ([#2310](https://github.com/google/adk-go/issues/2310)) ([fc6de07](https://github.com/google/adk-go/commit/fc6de07dbff56c1ff28dc04043d8edb3d766ba51))
* **llminternal:** keep streamed function-call and event ids stable ([#2308](https://github.com/google/adk-go/issues/2308)) ([3188db9](https://github.com/google/adk-go/commit/3188db983957caaae7f051bd04a9ac6592bb476b))
* **llminternal:** keep the resumption handle out of the caller's LiveRunConfig ([#2244](https://github.com/google/adk-go/issues/2244)) ([00313e5](https://github.com/google/adk-go/commit/00313e5fa344f46c09d984bfe5f4643fa4a220a5)), closes [#2243](https://github.com/google/adk-go/issues/2243)
* **llminternal:** look past transfer_to_agent hand-overs for the current turn's start ([#2248](https://github.com/google/adk-go/issues/2248)) ([8662085](https://github.com/google/adk-go/commit/866208570641e917b1da907b8405c90487b032be))
* **llminternal:** omit metadata-only foreign parts from context ([#1895](https://github.com/google/adk-go/issues/1895)) ([6caa3b8](https://github.com/google/adk-go/commit/6caa3b853ea4d179124f089daf6f39498dc93425))
* **llminternal:** resume tool confirmations only from adk_request_confirmation calls ([#2279](https://github.com/google/adk-go/issues/2279)) ([51e8fe4](https://github.com/google/adk-go/commit/51e8fe4c9e149f630ebe19ed5e8776b8fb3e745d))
* **llminternal:** send live tool responses through the sender goroutine ([#1903](https://github.com/google/adk-go/issues/1903)) ([33a587e](https://github.com/google/adk-go/commit/33a587e28f1b3e7ea31fa9639e8f8007bb72c1cd))
* **llminternal:** send LiveRunConfig realtime input, affective dialog and proactivity ([#2216](https://github.com/google/adk-go/issues/2216)) ([b5cec67](https://github.com/google/adk-go/commit/b5cec673ecb2b8bbaa94b99acaf1e1c02ef0bc86))
* **llminternal:** show the user's answer to another agent's call as context ([#2202](https://github.com/google/adk-go/issues/2202)) ([dba8afa](https://github.com/google/adk-go/commit/dba8afa2bc3a54e13731ac6d18592edcba4c7530))
* **llminternal:** skip live responses that carry nothing ([#2301](https://github.com/google/adk-go/issues/2301)) ([8cddb9d](https://github.com/google/adk-go/commit/8cddb9d453041b23e39e175930a335eb10ca2778))
* **llminternal:** skip nil pointers in live realtime input ([#1854](https://github.com/google/adk-go/issues/1854)) ([0d22357](https://github.com/google/adk-go/commit/0d2235729d782db815855da059d7a5fff819be5e))
* **llminternal:** stop sending Gemini 3.x Live audio and images as mediaChunks ([#2118](https://github.com/google/adk-go/issues/2118)) ([d8e4744](https://github.com/google/adk-go/commit/d8e47448e6d3f6ef1c54d42806c31e9ec563558d))
* **loadartifactstool:** return an error result for non-string names ([#2307](https://github.com/google/adk-go/issues/2307)) ([f1f0d2d](https://github.com/google/adk-go/commit/f1f0d2deb82170b9c746bfe741972efa789aae67))
* **mcptoolset:** let a CommandTransport reconnect ([#2115](https://github.com/google/adk-go/issues/2115)) ([1a84f04](https://github.com/google/adk-go/commit/1a84f04f7306889a9ad7a5c929b0374b9a8257fc))
* **model/gemini:** report a blocked prompt instead of failing with "empty response" ([#2068](https://github.com/google/adk-go/issues/2068)) ([15e9d4c](https://github.com/google/adk-go/commit/15e9d4cd406b240f1272720e397d15fd4a296976))
* **openaimodel:** refuse non-function Tool fields genai adds ([#1983](https://github.com/google/adk-go/issues/1983)) ([275e190](https://github.com/google/adk-go/commit/275e190e8c501b83dce6d77c22f69341cda44aa9)), closes [#1982](https://github.com/google/adk-go/issues/1982)
* **openaimodel:** retain terminal text after call ID fallback ([#1897](https://github.com/google/adk-go/issues/1897)) ([a1603c7](https://github.com/google/adk-go/commit/a1603c7f179af285b08ef4f03e757a6deb0630b9))
* **openaimodel:** send executable code parts as text ([#1956](https://github.com/google/adk-go/issues/1956)) ([ded357e](https://github.com/google/adk-go/commit/ded357e351dee44c023398a49d314aa326a59c94))
* **openaimodel:** trace recovered terminal conversion failures ([#2056](https://github.com/google/adk-go/issues/2056)) ([450b4a5](https://github.com/google/adk-go/commit/450b4a5424f3eaca5f022775c80593488eb41a45))
* **parallelagent:** keep the parent's isolation scope in each branch ([#2054](https://github.com/google/adk-go/issues/2054)) ([543edd3](https://github.com/google/adk-go/commit/543edd3d37c205f4a931489e3db1bbf3e5d76d0d))
* **plugin:** suppress cancellation causes in agent error callback ([#2260](https://github.com/google/adk-go/issues/2260)) ([e107821](https://github.com/google/adk-go/commit/e10782197d416b469184f55a41771d47648d087a)), closes [#2229](https://github.com/google/adk-go/issues/2229)
* **preloadmemorytool:** read all text parts from the query ([#2220](https://github.com/google/adk-go/issues/2220)) ([ff9e77c](https://github.com/google/adk-go/commit/ff9e77c562f466175907eafa22107b59c17e6cce)), closes [#1851](https://github.com/google/adk-go/issues/1851)
* **remoteagent:** resume tasks with mixed tool responses ([#2148](https://github.com/google/adk-go/issues/2148)) ([7c87fdf](https://github.com/google/adk-go/commit/7c87fdff09af9311e05d488190dedc1aaaa7bc30))
* **remoteagent:** return errors instead of error events ([#1740](https://github.com/google/adk-go/issues/1740)) ([4d841ab](https://github.com/google/adk-go/commit/4d841abaefa6c641395dac09956e8d8350435724))
* **retryandreflect:** drop invocation failure counts when the run ends ([#2024](https://github.com/google/adk-go/issues/2024)) ([7fafcbb](https://github.com/google/adk-go/commit/7fafcbbca3fa9bbc729ce7b080006f296f2930ab))
* **retryandreflect:** populate MaxRetries in retry-exceeded guidance template ([#2174](https://github.com/google/adk-go/issues/2174)) ([4417f2d](https://github.com/google/adk-go/commit/4417f2d4f924e04599b6a03f1475c1e642962840))
* **runner:** keep the original event's identity when a plugin replaces it ([#2306](https://github.com/google/adk-go/issues/2306)) ([d642dbf](https://github.com/google/adk-go/commit/d642dbfdb77fd4a288ae1627fc95712575a21ea4))
* **runner:** only auto-create a session when Get reports session.ErrNotFound ([#1899](https://github.com/google/adk-go/issues/1899)) ([ca7db16](https://github.com/google/adk-go/commit/ca7db168e51f05b7ab6b9930010250fcc27dff70))
* **runner:** propagate parent plugins to agenttool sub-runners ([#1777](https://github.com/google/adk-go/issues/1777)) ([24d33b3](https://github.com/google/adk-go/commit/24d33b3575044c1626a2506faa3d1acbf81d36b0))
* **runner:** refuse a user message that contains a function call ([#2302](https://github.com/google/adk-go/issues/2302)) ([10f8486](https://github.com/google/adk-go/commit/10f8486912925969add825eaca9752773a859bd4))
* **runner:** route a function response to the calling sub-agent under a workflow root ([#1808](https://github.com/google/adk-go/issues/1808)) ([dce89da](https://github.com/google/adk-go/commit/dce89da583637716a26a52712bc408e174a32173))
* **runner:** run OnEvent and AfterRun for a BeforeRun reply in RunLive ([#2105](https://github.com/google/adk-go/issues/2105)) ([dbaca47](https://github.com/google/adk-go/commit/dbaca475d108ac5da198b7fa80fce8b8aa7dd294))
* **runner:** stamp a timestamp on events agents yield without one ([#2091](https://github.com/google/adk-go/issues/2091)) ([2649b4a](https://github.com/google/adk-go/commit/2649b4ada76e025d84483df8cd0d05c068b1c152))
* **runner:** start a new invocation for answers spanning invocations ([#2312](https://github.com/google/adk-go/issues/2312)) ([0990f9e](https://github.com/google/adk-go/commit/0990f9e2cb9df71c579db6c9731efa403641fc51))
* **runner:** treat the inbound message as a user turn ([#1877](https://github.com/google/adk-go/issues/1877)) ([de7088b](https://github.com/google/adk-go/commit/de7088bf4aa5c9445adbc4e8b362c5c1927dde95))
* send {"result": null} when a tool returns nothing ([#2281](https://github.com/google/adk-go/issues/2281)) ([1ced38b](https://github.com/google/adk-go/commit/1ced38bab7a49998e32aa4524a2b7c04d312db09))
* **sequentialagent:** append the live completion instruction to an InstructionProvider ([#2079](https://github.com/google/adk-go/issues/2079)) ([dd39c80](https://github.com/google/adk-go/commit/dd39c80a1e3db243823cc71fbb78682a8d12690a))
* **sequentialagent:** return the sequential agent from FindAgent ([#2288](https://github.com/google/adk-go/issues/2288)) ([1d9ae5b](https://github.com/google/adk-go/commit/1d9ae5b9f48120ed188218bc44d74dba1517c1de))
* **sequentialagent:** stop RunLive on a sub-agent error, as Run does ([#2151](https://github.com/google/adk-go/issues/2151)) ([82b64f4](https://github.com/google/adk-go/commit/82b64f452060f3bdd0f6034521d4fa82a503f6fe))
* **session/database:** delete a session's events explicitly in Delete ([#1774](https://github.com/google/adk-go/issues/1774)) ([7af0f5f](https://github.com/google/adk-go/commit/7af0f5f06a545df1d59d0ee4e0c59063689dee9d))
* **session/database:** lock app and user state rows in Create ([#1930](https://github.com/google/adk-go/issues/1930)) ([2f3b2c2](https://github.com/google/adk-go/commit/2f3b2c2305e8e9ec62cafc13cd1c5f2d4959a7f6))
* **session/vertexai:** drop temp: keys from the initial state on Create ([#2100](https://github.com/google/adk-go/issues/2100)) ([0c109f7](https://github.com/google/adk-go/commit/0c109f7dad33815bcee4f101b7b724a1293d8823))
* **session:** count a final error event as a final response ([#2285](https://github.com/google/adk-go/issues/2285)) ([d9ecb34](https://github.com/google/adk-go/commit/d9ecb345cd902a22cd123b18761d1638f3fc4e63))
* **session:** define List order as last update time ascending ([#1919](https://github.com/google/adk-go/issues/1919)) ([8be7e25](https://github.com/google/adk-go/commit/8be7e250858a4f1ddd925d7d166c2695707e72b6))
* **session:** keep in-memory Get from returning events before After ([#2089](https://github.com/google/adk-go/issues/2089)) ([10395f0](https://github.com/google/adk-go/commit/10395f010ba1f992278ca368954f2e212ea362c2))
* **session:** skip nil parts in IsFinalResponse classification ([#2189](https://github.com/google/adk-go/issues/2189)) ([75ae920](https://github.com/google/adk-go/commit/75ae9208b8313bb1488c7394343d3d9f02d3716a))
* **skilltoolset:** list skills under "result" and trim SKILL.md instructions ([#2283](https://github.com/google/adk-go/issues/2283)) ([8ed375d](https://github.com/google/adk-go/commit/8ed375d1ca0760679aa8102131c34c1ea06e6daa))
* **telemetry:** leave gcp.project_id off the resource when no project is known ([#2082](https://github.com/google/adk-go/issues/2082)) ([9679009](https://github.com/google/adk-go/commit/967900997525ac42f580eb43436ef8148d69b764))
* **triggers:** use timer-and-select for context-aware retry backoff ([#2052](https://github.com/google/adk-go/issues/2052)) ([123fea9](https://github.com/google/adk-go/commit/123fea94f49d7387c915602e4386a1b7ecd27aca))
* **workflow:** accept a workflow with no edges ([#2286](https://github.com/google/adk-go/issues/2286)) ([6522e5b](https://github.com/google/adk-go/commit/6522e5b4e8112c38be32975220fced6cf3db7720))
* **workflowagents:** skip siblings when resuming a nested graph workflow ([#2188](https://github.com/google/adk-go/issues/2188)) ([51bc7ec](https://github.com/google/adk-go/commit/51bc7ec593e7ab86fde7cf303aaa1bbdd1a5b7eb))
* **workflow:** call the second use_as_output child a delegate in the error ([#2277](https://github.com/google/adk-go/issues/2277)) ([983d689](https://github.com/google/adk-go/commit/983d689e538280503a56e5b2e3304f98d3e49b76))
* **workflow:** honor UUID provider for input requests ([#1915](https://github.com/google/adk-go/issues/1915)) ([e261429](https://github.com/google/adk-go/commit/e2614290704ab16cda45d1fe0499e9e99f1002ff))
* **workflow:** honor UUID provider for tool node call IDs ([#2030](https://github.com/google/adk-go/issues/2030)) ([010b91e](https://github.com/google/adk-go/commit/010b91e9807ad6c5c8f73da84c0187a50fde0164))
* **workflowinternal:** reject a null finish_task result ([#1741](https://github.com/google/adk-go/issues/1741)) ([bec1602](https://github.com/google/adk-go/commit/bec16021456d633a75ef0c4af11073b03fbc3c20))
* **workflow:** pass a typed node's output schema to the model ([#2194](https://github.com/google/adk-go/issues/2194)) ([be529e7](https://github.com/google/adk-go/commit/be529e7ba8437855ea17f379a3e8fefb728c625a))
* **workflow:** return ctx.Err() instead of a partial ParallelWorker result ([#2146](https://github.com/google/adk-go/issues/2146)) ([dc44b8c](https://github.com/google/adk-go/commit/dc44b8c96d3c54b613e06f1f746b920500d363ef))


### Performance Improvements

* **llminternal:** use strings.Builder in streaming response aggregator ([#2051](https://github.com/google/adk-go/issues/2051)) ([ca21a26](https://github.com/google/adk-go/commit/ca21a26fb0021c922a4489e22ba7b380299ae64e))
* **remoteagent:** track builder per text part in artifact aggregation ([734a5a2](https://github.com/google/adk-go/commit/734a5a2ad63d2f58c41f05515db7147045dc4486))
* **remoteagent:** use strings.Builder for artifact aggregation ([#2050](https://github.com/google/adk-go/issues/2050)) ([734a5a2](https://github.com/google/adk-go/commit/734a5a2ad63d2f58c41f05515db7147045dc4486))


### Documentation

* explain how a merged commit links an issue in the release notes ([#2141](https://github.com/google/adk-go/issues/2141)) ([dd8330f](https://github.com/google/adk-go/commit/dd8330ffd3c0d08bcd56f56eb8569762995de2c8))

## [2.7.1](https://github.com/google/adk-go/compare/v2.7.0...v2.7.1) (2026-11-04)


### Bug Fixes

* **agentanalytics:** classify Write API errors and split oversized batches ([#2016](https://github.com/google/adk-go/issues/2016)) ([2466e97](https://github.com/google/adk-go/commit/2466e976ac371b8e2074315c70cbbdaf9b1f2498))
* **model/openaimodel:** refuse media in system and developer Responses messages ([#2025](https://github.com/google/adk-go/issues/2025)) ([40f132d](https://github.com/google/adk-go/commit/40f132d697752596c79d307c4ef2bfb70c55ad9c))
* **model/openaimodel:** refuse non-text payloads beside system instruction text ([#2113](https://github.com/google/adk-go/issues/2113)) ([fe99252](https://github.com/google/adk-go/commit/fe992528e7d1c7e9f648158d47957c241c569ff3)), closes [#2112](https://github.com/google/adk-go/issues/2112)
