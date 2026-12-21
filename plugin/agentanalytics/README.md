# BigQuery Agent Analytics Plugin for ADK Go

[![Go Reference](https://pkg.go.dev/badge/google.golang.org/adk/plugin/agentanalytics.svg)](https://pkg.go.dev/google.golang.org/adk/plugin/agentanalytics)

Package `agentanalytics` provides the BigQuery Agent Analytics plugin for
[ADK Go](../../README.md), streaming agent execution events asynchronously to
BigQuery via the BigQuery Storage Write API. It lives in its own Go module
(`google.golang.org/adk/plugin/agentanalytics`) so BigQuery and Apache Arrow
dependencies remain opt-in for `google.golang.org/adk/v2` users, while also
declaring `cloud.google.com/go/storage` directly for optional Cloud Storage
payload offloading. See [go.mod](go.mod) for minimum Go and
`google.golang.org/adk/v2` versions.

```bash
go get google.golang.org/adk/plugin/agentanalytics
```

## Quick Start

Ensure the destination BigQuery dataset (such as `"agent_analytics"`) already
exists -- the plugin creates the table inside that dataset, not the dataset
itself. Construct the plugin with `NewBigQueryAgentAnalyticsPlugin`, register
it in `runner.PluginConfig.Plugins`, and call `Close` on the returned plugin
(exposed as `closeAnalytics` below) during application shutdown:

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
		ctx, "my-gcp-project", "agent_analytics", "agent_events",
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

For custom settings, start from `DefaultConfig()` because the zero value of
`Config` has `Enabled: false` (a disabled no-op plugin). Calling `Close` on the
returned `*plugin.Plugin` is safe across repeated and concurrent calls: it
cancels and waits for any in-flight startup view creation, flushes queued
events before closing owned clients, and can block for a few
`ShutdownTimeout`s while draining writes and optional Cloud Storage uploads.

Since `google.golang.org/adk/v2` `v2.9.0` (#1898), when an OpenTelemetry
`TracerProvider` is configured, ADK Go opens a runner span before plugin
callbacks on top-level runs in the default schema (nested default-schema runs
add no runner span) and on every run in the legacy telemetry schema, so
invocation rows link `parent_span_id` to that enclosing span (or a caller span)
and SQL root-row queries should not rely solely on `parent_span_id IS NULL`.

## Documentation and License

- [BigQuery Agent Analytics Guide (adk-docs)](https://google.github.io/adk-docs/integrations/bigquery-agent-analytics/)
- [Package Reference (pkg.go.dev)](https://pkg.go.dev/google.golang.org/adk/plugin/agentanalytics)
- [Package Documentation and "Behavioral Differences from adk-python" (doc.go)](doc.go)
- [Contributing Guide](../../CONTRIBUTING.md)
- [Apache 2.0 License](../../LICENSE)
