# BigQuery Agent Analytics Plugin for ADK Go

[![Go Reference](https://pkg.go.dev/badge/google.golang.org/adk/plugin/agentanalytics.svg)](https://pkg.go.dev/google.golang.org/adk/plugin/agentanalytics)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](../../LICENSE)

Package `agentanalytics` provides the BigQuery Agent Analytics plugin for
[ADK Go](../../README.md). It captures agent invocations, sub-agent activations,
model requests and responses, tool executions, session state deltas, transfers,
human-in-the-loop (HITL) pauses and completions, A2A interactions, state
checkpoints, compactions, and workflow node events, and streams them
asynchronously to BigQuery through the BigQuery Storage Write API.

This package lives in its own Go module
(`google.golang.org/adk/plugin/agentanalytics`) so BigQuery and Apache Arrow
dependencies remain opt-in for `google.golang.org/adk/v2` users; the module
also declares `cloud.google.com/go/storage` directly for optional Cloud
Storage payload offloading.

## Requirements and Installation

See [go.mod](go.mod) for the minimum supported Go and
`google.golang.org/adk/v2` versions.

```bash
go get google.golang.org/adk/plugin/agentanalytics
```

This README documents the API on `main` (queued for the next release after
`v0.1.0`). The Quick Start below compiles against `v0.1.0`, while newer fields
such as `Config.CreateEvalViews` and `DropStats.RowErrorDrops` in later
examples target `main`.

## Quick Start

Ensure the destination BigQuery dataset (such as `"agent_analytics"`) already
exists -- the plugin creates the table inside that dataset, not the dataset
itself. Construct the plugin with `NewBigQueryAgentAnalyticsPlugin`, register
it in `runner.PluginConfig.Plugins`, and call `Close` on the returned plugin
(exposed as `closeAnalytics` below) during application shutdown so queued
events are flushed before exit:

```go
package example

import (
	"context"
	"log"

	"google.golang.org/adk/plugin/agentanalytics"
	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
)

func newRunnerWithAnalytics(ctx context.Context, rootAgent agent.Agent) (r *runner.Runner, closeAnalytics func() error, err error) {
	bqPlugin, err := agentanalytics.NewBigQueryAgentAnalyticsPlugin(
		ctx,
		"my-gcp-project",
		"agent_analytics",
		"agent_events",
	)
	if err != nil {
		return nil, nil, err
	}

	r, err = runner.New(runner.Config{
		AppName:        "my-app",
		Agent:          rootAgent,
		SessionService: session.InMemoryService(),
		PluginConfig: runner.PluginConfig{
			Plugins: []*plugin.Plugin{bqPlugin},
		},
	})
	if err != nil {
		if closeErr := bqPlugin.Close(); closeErr != nil {
			log.Printf("close analytics plugin: %v", closeErr)
		}
		return nil, nil, err
	}
	return r, bqPlugin.Close, nil
}
```

Register this plugin **before** any plugin whose callbacks return replacement
events, model responses, tool results, or agent content. ADK invokes plugin
callbacks in registration order and stops at the first non-nil replacement or
error, so an earlier short-circuiting plugin hides those callbacks from
analytics tracking.

### Custom Configuration

The zero value of `agentanalytics.Config` has `Enabled: false`, which constructs
a disabled no-op plugin. Always start custom configuration from
`agentanalytics.DefaultConfig()`. This snippet and the `DropStats` snippet below
are function-body fragments reusing the Quick Start imports and targeting `main`
(the upcoming release after `v0.1.0`):

```go
cfg := agentanalytics.DefaultConfig()
cfg.ProjectID = "my-gcp-project"
cfg.DatasetID = "agent_analytics"
cfg.TableName = "agent_events"
cfg.GCSBucketName = "my-agent-payloads"
cfg.ConnectionID = "us.my-bq-connection"
cfg.CreateEvalViews = true

bqPlugin, err := agentanalytics.NewBigQueryAgentAnalyticsPluginWithConfig(ctx, cfg)
if err != nil {
	return err
}
defer func() {
	if closeErr := bqPlugin.Close(); closeErr != nil {
		log.Printf("close analytics plugin: %v", closeErr)
	}
}()
```

To supply pre-configured clients -- or to pass a `nil` `*bigquery.Client` in
pre-provisioned append-only deployments without `bigquery.tables.get`
permission -- use `NewBigQueryAgentAnalyticsPluginWithClients`.

## Key Features

### 17-Column BigQuery Schema (`EventsSchema`, Version 2)

- **Automatic setup and additive upgrades:** On construction (when a non-nil
  `*bigquery.Client` is available), the plugin verifies or creates the
  destination BigQuery table inside the existing dataset using the 17-column
  `EventsSchema()` (`timestamp`, `event_id`, `event_type`, `agent`,
  `session_id`, `invocation_id`, `user_id`, `trace_id`, `span_id`,
  `parent_span_id`, `content`, `content_parts`, `attributes`, `latency_ms`,
  `status`, `error_message`, and `is_truncated`), or a smaller projection when
  `Config.PayloadColumnDenylist` omits optional columns. The
  `adk_schema_version="2"` (`SchemaVersion`) table label is set on table
  creation and additive schema upgrades (startup skips a label-only update when
  all columns already match). Passing a `nil` `*bigquery.Client` to
  `NewBigQueryAgentAnalyticsPluginWithClients` skips table setup and schema
  upgrades.
- **Partitioning and clustering:** Newly created tables are partitioned by UTC
  day on `timestamp` and clustered by `event_type`, `agent`, and `user_id` by
  default (`Config.ClusteringFields`).
- **Schema controls:** Existing tables receive additive column upgrades unless
  `Config.DisableSchemaUpgrade` is set. When `Config.DisableSchemaUpgrade` is
  true or a `nil` `*bigquery.Client` is passed to
  `NewBigQueryAgentAnalyticsPluginWithClients`, apply additive column upgrades
  to existing tables before upgrading to a release that writes new columns;
  otherwise BigQuery Storage Write API appends fail and drop rows. Optional
  payload columns (`content`, `content_parts`, `attributes`, `latency_ms`) can
  be omitted via `Config.PayloadColumnDenylist`. Startup status hooks are
  available through `Config.OnSchemaReady` and `Config.OnSchemaError`.

### Pre-Built Per-Event and Evaluation Views

- **25 per-event views:** By default, startup creates or replaces 25 per-event
  SQL views in the background using `Config.ViewPrefix` (default `"v"`, such as
  `v_llm_request`, `v_llm_response`, `v_tool_completed`, and
  `v_agent_response`). Set `Config.DisableCreateViews: true` to skip automatic
  startup creation.
- **Evaluation views:** Set `Config.CreateEvalViews: true` to create the two
  pre-built agent evaluation views (`v_eval_session` and `v_eval_turn`,
  following `Config.ViewPrefix`) for Vertex AI GenAI Evaluation trajectories
  and per-turn/per-session guardrail metrics.
- **Deployment helpers:** Inspect generated DDL with `Config.ViewDefinitions()`
  and `Config.EvalViewDefinitions()`, or run view creation synchronously at
  deploy time via `AsBigQueryAgentAnalyticsPlugin(p)` with `SyncViews(ctx)` and
  `SyncEvalViews(ctx)`.

### Automatic Sensitive-Key Redaction and Payload Shaping

- **Redaction on by default:** Automatic credential and sensitive-key redaction
  is enabled unless `Config.DisableSensitiveKeyRedaction` is set. It scrubs
  credential-like keys (case- and delimiter-insensitive, including compound
  suffixes), `"temp:"`-prefixed keys, URI and `Authorization` credentials,
  sensitive keys inside embedded JSON/text, `error_message`, and declared Go
  types whose type name matches a sensitive key. Separately, `STATE_DELTA`
  rows drop top-level `"temp:"` keys from `attributes.state_delta`
  unconditionally (even when redaction is disabled), while the session state
  snapshot (`attributes.session_metadata.state`) on the same row still follows
  ordinary redaction.
- **Truncation and formatting:** String payloads default to
  `Config.MaxContentLen` (`512000` runes); set
  `Config.CaptureFullMessageContent: true` (or `MaxContentLen: -1`) to lift
  length caps while keeping redaction active.
- **Filtering and extensibility:** Supports custom `Config.ContentFormatter`,
  `Config.EventAllowlist` / `Config.EventDenylist`,
  `Config.CustomMetadataAllowlist`, `Config.EnableOTelCorrelation`,
  `Config.FinalResponseToolNames`, and `Config.ToolResultClassifier`.

### Cloud Storage (`ObjectRef`) Offloading

- When content-parts logging is active (enabled by `DefaultConfig()` or
  `Config.LogMultiModalContent: true`, and not disabled by
  `Config.DisableMultiModalContent` or denying `"content_parts"` in
  `Config.PayloadColumnDenylist`), setting `Config.GCSBucketName` or a custom
  `Config.GCSOffloader` offloads inline binary blobs and text parts exceeding
  `Config.MaxInlineTextSize` (default 32 KiB) or `Config.MaxContentLen` at
  batch flush time.
- Offloaded parts are recorded as BigQuery `ObjectRef` entries in
  `content_parts` (with `Config.ConnectionID` as the authorizer when set).
  Upload parallelism, timeouts, and payload bytes reserved for pending Cloud
  Storage uploads are bounded by `Config.GCSMaxConcurrentUploads` (default 8),
  `Config.GCSUploadTimeout` (default 10s), and `Config.GCSMaxPendingUploadBytes`
  (default 256 MiB); when reserving bytes would exceed that limit, the part is
  not uploaded and falls back as if upload failed (keeping text parts inline).

### Delivery, `DropStats`, and `Close` Shutdown Semantics

- **Asynchronous batching and delivery:** Events are queued and flushed in
  batches (`BatchSize`: 100, `BatchFlushIntv`: 1s, `QueueMaxSize`: 10000) with
  automatic Write API request splitting, exponential retry backoff
  (`Config.RetryConfig`), conditional per-row `RowErrors` isolation (when
  `AppendRowsResponse.RowErrors` reports in-range rejections without
  `AppendResult` alongside a nil or `InvalidArgument` status, and not after an
  ambiguous send under `Config.ExactlyOnceDelivery`), and best-effort run-end
  flushing (opt out via `Config.DisableFlushOnRunEnd`). Enable
  `Config.ExactlyOnceDelivery` to write through a COMMITTED stream with
  explicit offsets.
- **Idempotent shutdown:** Calling `Close()` on the returned `*plugin.Plugin`
  is safe across concurrent and repeated calls. Shutdown runs once: it cancels
  and waits for any in-flight startup view creation (and `Config.OnSchemaReady`
  callback), waits for any in-flight background write (up to
  `Config.ShutdownTimeout`, default 10s), drains queued events with a fresh
  `ShutdownTimeout` write budget (plus up to half a `ShutdownTimeout` for
  queued Cloud Storage uploads), and closes owned clients, so flush and drain
  alone can block for up to roughly 2x `ShutdownTimeout` without Cloud Storage
  offloading and up to roughly 2.5x `ShutdownTimeout` with Cloud Storage
  offloading. It recovers cleanup-step panics as errors so later cleanup steps
  still run, and returns the cached error result on every call.
- **Pipeline observability:** Use `AsBigQueryAgentAnalyticsPlugin` before or
  after `Close()` to inspect cumulative `DropStats` (`QueueFullDrops`,
  `AppendFailureDrops`, `RowErrorDrops` on `main`, `FormatterFailureDrops`,
  `ShutdownDrops`, and `TotalDrops`):

```go
if analytics, ok := agentanalytics.AsBigQueryAgentAnalyticsPlugin(bqPlugin); ok {
	stats := analytics.DropStats()
	log.Printf("analytics drops: total=%d queue_full=%d append_fail=%d row_err=%d shutdown=%d formatter_fail=%d",
		stats.TotalDrops,
		stats.QueueFullDrops,
		stats.AppendFailureDrops,
		stats.RowErrorDrops,
		stats.ShutdownDrops,
		stats.FormatterFailureDrops,
	)
}
```

## Cross-Language Compatibility

This package writes to the same table schema version (`SchemaVersion` `"2"`,
recorded in the `adk_schema_version` table label, while per-row
`attributes.adk.schema_version` is `"1"`) and uses the same `event_type` names
as `adk-python`'s BigQuery Agent Analytics plugin so Go and Python agents can
share one events table. Key cross-language details to note:

- **OpenTelemetry invocation `parent_span_id` linkage:** When a run's callbacks
  start inside an active span from a configured OpenTelemetry `TracerProvider`
  (either a caller span or a runner-opened span), invocation-span rows inherit
  that `trace_id` and link `parent_span_id` to the enclosing OpenTelemetry span
  so separate invocations sharing one request span stay distinct. Because that
  enclosing span has no row in the BigQuery table, SQL root-row queries should
  not rely solely on `parent_span_id IS NULL`. In addition, upgrading
  `google.golang.org/adk/v2` past `v2.8.0` (#1898, queued for `v2.9.0`) with
  tracing configured causes `workflowagent.New` roots, legacy-schema
  (`otel_semconv_1_36`) runs, and `Runner.RunLive` to link invocation
  `parent_span_id` to the runner's enclosing span (instead of `NULL` or a
  caller span), so SQL queries filtering on `parent_span_id IS NULL` should be
  updated when upgrading.
- **Full behavioral-differences reference:** See [doc.go](doc.go) (also
  rendered on
  [pkg.go.dev](https://pkg.go.dev/google.golang.org/adk/plugin/agentanalytics))
  for the complete compatibility guide and intentional behavioral differences
  from `adk-python`, including streaming `LLM_RESPONSE` aggregation, inferred
  `AGENT_ERROR`/`INVOCATION_ERROR` rows, `function_call_id` correlation, Cloud
  Storage metadata details, and `DropStats` fields.

## Documentation and License

- [Go Package Reference (pkg.go.dev)](https://pkg.go.dev/google.golang.org/adk/plugin/agentanalytics)
- [Package Documentation and Compatibility Notes (doc.go)](doc.go)
- [ADK Documentation](https://google.github.io/adk-docs/)
- [ADK Go README](../../README.md)
- [Contributing Guide](../../CONTRIBUTING.md)

This module is licensed under the Apache 2.0 License -- see
[LICENSE](../../LICENSE) for details.
