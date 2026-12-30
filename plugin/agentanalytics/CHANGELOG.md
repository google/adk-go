# Changelog

## [1.0.0](https://github.com/google/adk-go/compare/plugin/agentanalytics/v0.1.0...plugin/agentanalytics/v1.0.0) (2026-12-30)


### ⚠ BREAKING CHANGES

* **agentanalytics:** ArrowSchema, SerializedArrowSchema, BatchProcessor, NewBatchProcessor, FormatContentParts and SmartTruncate are no longer exported, and DropStats, RetryConfig, GCSUploadRequest, ViewDefinition and Config can no longer be built with unkeyed literals outside the package.

### Features

* **agentanalytics:** add event provenance, context walkers, and callback stack helpers ([#2380](https://github.com/google/adk-go/issues/2380)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([0fe0615](https://github.com/google/adk-go/commit/0fe061559cb0101d2969da12d327b0424bee40d2))
* **agentanalytics:** add pre-built agent evaluation views (v_eval_session, v_eval_turn) ([#2175](https://github.com/google/adk-go/issues/2175)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([e15287f](https://github.com/google/adk-go/commit/e15287fae12bed0c9a561f78b6a3e62f27138c51))
* **agentanalytics:** add ToolResultClassifier hook and schema lifecycle callbacks ([#2180](https://github.com/google/adk-go/issues/2180)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([98275d2](https://github.com/google/adk-go/commit/98275d2f97cabfc3b71d4ef63050b6ac29c659fd))
* **agentanalytics:** require adk/v2 v2.9.0 and adopt plugin.FromContext ([#2758](https://github.com/google/adk-go/issues/2758)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([086cc11](https://github.com/google/adk-go/commit/086cc113b8cb7fab8f4fe5f285bfdbb0d899b2f8))
* **model:** add Capabilities() to model.LLM for output schema with tools ([#2492](https://github.com/google/adk-go/issues/2492)) ([@foxfrikses](https://github.com/foxfrikses)) ([eb2f354](https://github.com/google/adk-go/commit/eb2f3543f45debd5d8fb4b1e6ce2ae32824bb720))


### Bug Fixes

* **agentanalytics:** add retired-activation ledger and credit bounds ([#2389](https://github.com/google/adk-go/issues/2389)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([b4383d8](https://github.com/google/adk-go/commit/b4383d8e7670f67816a3badc5d589ee0bf5144cc))
* **agentanalytics:** align checkpoint gating, MCP isError tool results, and empty error messages ([#2047](https://github.com/google/adk-go/issues/2047)) ([#2178](https://github.com/google/adk-go/issues/2178)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([f423f02](https://github.com/google/adk-go/commit/f423f0299b5d64be0b3ff171c245cb2a1180839a))
* **agentanalytics:** assign possible owners to nearest lookalike member ([#2517](https://github.com/google/adk-go/issues/2517)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([c04a021](https://github.com/google/adk-go/commit/c04a0214091345c467e3353d416c0dc1f0ee394c))
* **agentanalytics:** cap response summary and function name summary length ([#2246](https://github.com/google/adk-go/issues/2246)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([f55660a](https://github.com/google/adk-go/commit/f55660a66749dd7ffc80a25f4ac6c64bdb890817))
* **agentanalytics:** exclude HITL requests from tool counts and loops ([#3231](https://github.com/google/adk-go/issues/3231)) ([@jabrailkhalil](https://github.com/jabrailkhalil)) ([ca97e7d](https://github.com/google/adk-go/commit/ca97e7d96849d76ee5459cce69d433e7a9f75e51))
* **agentanalytics:** harden Close/afterRun lifecycle and defer late-settled retirement ([#2375](https://github.com/google/adk-go/issues/2375)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([14daf2c](https://github.com/google/adk-go/commit/14daf2ccb7ba66170bc01bdbc3aa3fe8ccf514ca))
* **agentanalytics:** include failed tool responses in evaluation traces ([#3185](https://github.com/google/adk-go/issues/3185)) ([@jabrailkhalil](https://github.com/jabrailkhalil)) ([1c94a1d](https://github.com/google/adk-go/commit/1c94a1d3ca70a6550f7b4c0a4e3bb41775781f05)), refs [#2385](https://github.com/google/adk-go/issues/2385)
* **agentanalytics:** isolate BigQuery RowErrors and track RowErrorDrops ([#2376](https://github.com/google/adk-go/issues/2376)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([b019ecc](https://github.com/google/adk-go/commit/b019ecc3f628a97c5b64f930a0c5a43f6182a8ce))
* **agentanalytics:** keep a second worker under its launcher ([#2552](https://github.com/google/adk-go/issues/2552)) (wangshun) ([6b69042](https://github.com/google/adk-go/commit/6b69042c2a7a2835d5923d37323ba18e98fd649f))
* **agentanalytics:** mark truncated evaluation traces as not ready ([#3042](https://github.com/google/adk-go/issues/3042)) ([@jabrailkhalil](https://github.com/jabrailkhalil)) ([e21bf03](https://github.com/google/adk-go/commit/e21bf03320cf80c61c6b7b68d5a7d858a3a0ef94))
* **agentanalytics:** match an error-ended tool call to its own attempt ([#2377](https://github.com/google/adk-go/issues/2377)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([2924008](https://github.com/google/adk-go/commit/2924008fb6269ec37419ce31a182f16e8c043b90))
* **agentanalytics:** preserve retired late parent cancel cause and custom metadata truncation flag ([#2020](https://github.com/google/adk-go/issues/2020)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([ca197aa](https://github.com/google/adk-go/commit/ca197aaaa582e9c6d85da4559729a099a7c98907))
* **agentanalytics:** redact and bound code part labels in summaries ([#2332](https://github.com/google/adk-go/issues/2332)) ([@burrows99](https://github.com/burrows99)) ([cf55159](https://github.com/google/adk-go/commit/cf55159d2d7894e682fb006267910a8ded36ccb6)), refs [#2259](https://github.com/google/adk-go/issues/2259)
* **agentanalytics:** redact compound and state-prefixed sensitive keys ([#2250](https://github.com/google/adk-go/issues/2250)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([6e73acc](https://github.com/google/adk-go/commit/6e73accaf9b3b333d050b7a6889a3c7a2bc8431f))
* **agentanalytics:** redact credential-named types and guard omitzero in JSONFormatter ([#2249](https://github.com/google/adk-go/issues/2249)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([5b3d897](https://github.com/google/adk-go/commit/5b3d897b19898a31df19ab786ee85670e69e9a61))
* **agentanalytics:** require adk/v2 v2.8.0 and patched klauspost/compress ([#2477](https://github.com/google/adk-go/issues/2477)) ([@wojtas000](https://github.com/wojtas000)) ([f779980](https://github.com/google/adk-go/commit/f77998059feaaa053b64c3a650106067b452d162))
* **agentanalytics:** sanitize unsafe GCSPathPrefix values and cap GCS object names at 1,024 bytes ([#2018](https://github.com/google/adk-go/issues/2018)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([11f4e29](https://github.com/google/adk-go/commit/11f4e29f588ee0f08d2e372f76737412075460bf))
* **agentanalytics:** scope context walks to stdlib, ADK, and thin wrappers ([#2516](https://github.com/google/adk-go/issues/2516)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([b675bc9](https://github.com/google/adk-go/commit/b675bc97c7a4b62a424a0aad415ba79a770ab888))
* **agentanalytics:** scope lookalike parent resolution to active goroutine ([#2379](https://github.com/google/adk-go/issues/2379)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([6730502](https://github.com/google/adk-go/commit/673050266d9bf329f8cc46a93720ab27ba14ca46))
* **agentanalytics:** suppress recovered tool completions and log retryandreflect errors ([#2381](https://github.com/google/adk-go/issues/2381)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([b758093](https://github.com/google/adk-go/commit/b758093d84f3c9097f9e0d3d21d5d1461d764b4e))
* **deps:** bump Go to 1.26.11 and agentanalytics x/net to v0.62.0 ([#2717](https://github.com/google/adk-go/issues/2717)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([b15b94b](https://github.com/google/adk-go/commit/b15b94b7a6cbab5fdb47e215fdf6f889efbac0c7)), refs [#2716](https://github.com/google/adk-go/issues/2716)
* **deps:** bump Go to 1.26.12 and x/net to v0.64.0 ([#2940](https://github.com/google/adk-go/issues/2940)) ([@wolo-lab](https://github.com/wolo-lab)) ([f4ec5fd](https://github.com/google/adk-go/commit/f4ec5fd830ee242a98e9187c5c52058579b3221a))
* **deps:** bump gorilla/websocket past GO-2026-6278 ([#2567](https://github.com/google/adk-go/issues/2567)) ([@baptmont](https://github.com/baptmont)) ([881ee33](https://github.com/google/adk-go/commit/881ee33ad2c8edf91987f2268dcddd240b3059bc))
* **runner:** start invocation spans before plugin callbacks ([#1898](https://github.com/google/adk-go/issues/1898)) ([@ktsoator](https://github.com/ktsoator)) ([3f5d74d](https://github.com/google/adk-go/commit/3f5d74d36e3f5c734904516bc83fd1b8556722dc))
* **workflow:** do not carry a consumed answer over to a node's next pause ([#2330](https://github.com/google/adk-go/issues/2330)) ([@xmasdev](https://github.com/xmasdev)) ([faab8f1](https://github.com/google/adk-go/commit/faab8f18001c35b8b4728bf0940e24114946ee5a))
* **workflow:** serialize activations of the same node ([#2491](https://github.com/google/adk-go/issues/2491)) ([@baptmont](https://github.com/baptmont)) ([e787c3f](https://github.com/google/adk-go/commit/e787c3f2fbead8c0b47c18838d90b7cc5354add9))


### Code Refactoring

* **agentanalytics:** unexport internal transport/truncation helpers and guard struct literals for v1.0.0 ([#2181](https://github.com/google/adk-go/issues/2181)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([e09d5b8](https://github.com/google/adk-go/commit/e09d5b8804a10da3c7ba92510614a2ec92324639))


### Documentation

* **agentanalytics:** add package godoc documenting Go design and parity behavior ([#2176](https://github.com/google/adk-go/issues/2176)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([1edb057](https://github.com/google/adk-go/commit/1edb0572264d71b3ba3ab4e9bd24a979e267a96e))
* **agentanalytics:** add package README for plugin/agentanalytics ([#2720](https://github.com/google/adk-go/issues/2720)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([3bba275](https://github.com/google/adk-go/commit/3bba2754daebe937561b87c60f5aed79df428ba9))
* **agentanalytics:** add v1 compatibility and data contract ([#2755](https://github.com/google/adk-go/issues/2755)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([d325887](https://github.com/google/adk-go/commit/d325887a016e0cc2270cc2b4700b21da1170a281))
* **agentanalytics:** align OTel span and error callback docs with runner ([#2719](https://github.com/google/adk-go/issues/2719)) ([@haiyuan-eng-google](https://github.com/haiyuan-eng-google)) ([78f5517](https://github.com/google/adk-go/commit/78f551743110105eeaa25a60bfb11f5a8e27dd0e))
