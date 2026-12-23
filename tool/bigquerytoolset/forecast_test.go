// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package bigquerytoolset

import (
	"maps"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
)

func runForecast(t *testing.T, cfg Config, responses map[string]fakeResponse, args map[string]any) (*fakeBigQuery, map[string]any) {
	t.Helper()
	f := newFakeBigQuery(t, responses)
	cfg.ClientOptions = f.clientOptions()
	return f, run(t, toolByName(t, newTestToolset(t, cfg), "forecast"), args)
}

// sentQueries returns the SQL of each request, dry runs included.
func sentQueries(f *fakeBigQuery) []string {
	var queries []string
	for _, body := range f.requestBodies() {
		m := body.(map[string]any)
		if conf, ok := m["configuration"].(map[string]any); ok {
			m = conf["query"].(map[string]any)
		}
		queries = append(queries, m["query"].(string))
	}
	return queries
}

func TestForecast_Declaration(t *testing.T) {
	f := newFakeBigQuery(t, nil)
	decl := toolByName(t, newTestToolset(t, Config{ClientOptions: f.clientOptions()}), "forecast").Declaration()
	schema := roundTrip(t, decl.ParametersJsonSchema).(map[string]any)

	if diff := cmp.Diff([]any{"project_id", "history_data", "timestamp_col", "data_col"}, schema["required"]); diff != "" {
		t.Errorf("required mismatch (-want +got):\n%s", diff)
	}
	wantTypes := map[string]any{
		"project_id": "string", "history_data": "string", "timestamp_col": "string", "data_col": "string",
		"horizon": []any{"null", "integer"}, "id_cols": []any{"null", "array"},
	}
	gotTypes := map[string]any{}
	for name, p := range schema["properties"].(map[string]any) {
		gotTypes[name] = p.(map[string]any)["type"]
	}
	if diff := cmp.Diff(wantTypes, gotTypes); diff != "" {
		t.Errorf("property types mismatch (-want +got):\n%s", diff)
	}
	if want := "Run a BigQuery AI time series forecast using AI.FORECAST."; firstLine(decl.Description) != want {
		t.Errorf("description first line = %q, want %q", firstLine(decl.Description), want)
	}
	for _, arg := range []string{"credentials (Credentials)", "settings (BigQueryToolConfig)", "tool_context (ToolContext)"} {
		if strings.Contains(decl.Description, arg) {
			t.Errorf("description contains %q, which the Go tool does not have", arg)
		}
	}
}

// TestForecast_Requests checks both requests of a forecast on a table, which
// carry the forecast tool's own label and user agent.
func TestForecast_Requests(t *testing.T) {
	f, got := runForecast(t, Config{}, map[string]fakeResponse{
		dryRunPath:                      {body: selectDryRun},
		queryPath:                       {body: page(oneColumn("1"), "next")},
		resultsPath + "?pageToken=next": {body: page(oneColumn("2"), "")},
	}, map[string]any{"project_id": "p", "history_data": "p.d.sales", "timestamp_col": "day", "data_col": "total"})

	want := map[string]any{"status": "SUCCESS", "rows": []any{map[string]any{"n": float64(1)}, map[string]any{"n": float64(2)}}}
	if diff := cmp.Diff(want, roundTrip(t, got)); diff != "" {
		t.Errorf("Run() mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{dryRunPath, queryPath, resultsPath}, requestKeys(f)); diff != "" {
		t.Errorf("requests mismatch (-want +got):\n%s", diff)
	}
	const query = "SELECT * FROM AI.FORECAST(TABLE `p.d.sales`, data_col => 'total', timestamp_col => 'day', model => 'TimesFM 2.0', horizon => 10, confidence_level => 0.95)"
	bodies := f.requestBodies()
	popJobID(t, bodies[0])
	wantBodies := []any{
		map[string]any{
			"jobReference": map[string]any{"projectId": "p"},
			"configuration": map[string]any{
				"dryRun": true,
				"labels": map[string]any{"adk-bigquery-tool": "forecast"},
				"query":  map[string]any{"query": query, "useLegacySql": false},
			},
		},
		map[string]any{
			"query": query, "useLegacySql": false, "formatOptions": map[string]any{"useInt64Timestamp": true},
			"maxResults": float64(50), "labels": map[string]any{"adk-bigquery-tool": "forecast"},
		},
	}
	if diff := cmp.Diff(wantBodies, bodies[:2]); diff != "" {
		t.Errorf("request bodies mismatch (-want +got):\n%s", diff)
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, r := range f.requests {
		if ua := r.Header.Get("User-Agent"); !strings.HasSuffix(ua, " forecast") {
			t.Errorf("%s User-Agent = %q, want it to end with the tool name", r.URL.Path, ua)
		}
	}
}

func TestForecast_Query(t *testing.T) {
	const tail = "data_col => 'v', timestamp_col => 'ts', model => 'TimesFM 2.0', "
	tests := []struct {
		name    string
		history string
		args    map[string]any
		want    []string
	}{
		{
			name:    "horizon and one id column",
			history: "d.t",
			args:    map[string]any{"horizon": 3, "id_cols": []any{"store-id"}},
			want:    []string{"SELECT * FROM AI.FORECAST(TABLE `d.t`, " + tail + "id_cols => ['store-id'], horizon => 3, confidence_level => 0.95)"},
		},
		{
			name:    "several id columns",
			history: "d.t",
			args:    map[string]any{"id_cols": []any{"a", "b"}},
			want:    []string{"SELECT * FROM AI.FORECAST(TABLE `d.t`, " + tail + "id_cols => ['a', 'b'], horizon => 10, confidence_level => 0.95)"},
		},
		{
			name:    "null and empty optional arguments",
			history: "d.t",
			args:    map[string]any{"horizon": nil, "id_cols": []any{}},
			want:    []string{"SELECT * FROM AI.FORECAST(TABLE `d.t`, " + tail + "horizon => 10, confidence_level => 0.95)"},
		},
		{
			name:    "zero horizon is left to BigQuery to reject",
			history: "d.t",
			args:    map[string]any{"horizon": 0},
			want:    []string{"SELECT * FROM AI.FORECAST(TABLE `d.t`, " + tail + "horizon => 0, confidence_level => 0.95)"},
		},
		{
			name:    "table named like a query",
			history: "with_tax.selected",
			want:    []string{"SELECT * FROM AI.FORECAST(TABLE `with_tax.selected`, " + tail + "horizon => 10, confidence_level => 0.95)"},
		},
		{
			name:    "select ending in a comment",
			history: " select ts, v from d.t -- all",
			want: []string{
				" select ts, v from d.t -- all",
				"SELECT * FROM AI.FORECAST(( select ts, v from d.t -- all\n), " + tail + "horizon => 10, confidence_level => 0.95)",
			},
		},
		{
			name:    "select ending in a semicolon",
			history: "SELECT ts, v FROM d.t ;\n",
			want: []string{
				"SELECT ts, v FROM d.t",
				"SELECT * FROM AI.FORECAST((SELECT ts, v FROM d.t\n), " + tail + "horizon => 10, confidence_level => 0.95)",
			},
		},
		{
			name:    "with",
			history: "WITH x AS (SELECT 1) SELECT * FROM x",
			want: []string{
				"WITH x AS (SELECT 1) SELECT * FROM x",
				"SELECT * FROM AI.FORECAST((WITH x AS (SELECT 1) SELECT * FROM x\n), " + tail + "horizon => 10, confidence_level => 0.95)",
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			args := map[string]any{"project_id": "p", "history_data": tc.history, "timestamp_col": "ts", "data_col": "v"}
			maps.Copy(args, tc.args)
			// WriteModeAllowed has no dry run of the forecast itself.
			f, got := runForecast(t, Config{WriteMode: WriteModeAllowed}, map[string]fakeResponse{
				dryRunPath: {body: selectDryRun},
				queryPath:  {body: page(oneColumn("1"), "")},
			}, args)

			if got["status"] != "SUCCESS" {
				t.Fatalf("Run() = %v, want SUCCESS", got)
			}
			if diff := cmp.Diff(tc.want, sentQueries(f)); diff != "" {
				t.Errorf("queries mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestForecast_InvalidArguments checks that text that could change the query
// is refused before anything reaches BigQuery.
func TestForecast_InvalidArguments(t *testing.T) {
	tests := []struct {
		name string
		args map[string]any
		want string
	}{
		{name: "table", args: map[string]any{"history_data": "d.t`; DROP TABLE d.t"}, want: "Invalid BigQuery identifier: d.t`; DROP TABLE d.t"},
		{name: "empty table", args: map[string]any{"history_data": ""}, want: "Invalid BigQuery identifier: "},
		{name: "table with a newline", args: map[string]any{"history_data": "d.t\n"}, want: "Invalid BigQuery identifier: d.t\n"},
		{name: "data column", args: map[string]any{"data_col": "v'"}, want: "Invalid BigQuery identifier: v'"},
		{name: "data column with a dot", args: map[string]any{"data_col": "t.v"}, want: "Invalid BigQuery identifier: t.v"},
		{name: "timestamp column", args: map[string]any{"timestamp_col": "ts, 1"}, want: "Invalid BigQuery identifier: ts, 1"},
		{name: "id column", args: map[string]any{"id_cols": []any{"a", "b']"}}, want: "All elements in id_cols must be valid identifiers."},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			args := map[string]any{"project_id": "p", "history_data": "d.t", "timestamp_col": "ts", "data_col": "v"}
			maps.Copy(args, tc.args)
			f, got := runForecast(t, Config{}, nil, args)

			if diff := cmp.Diff(map[string]any{"status": "ERROR", "error_details": tc.want}, got); diff != "" {
				t.Errorf("Run() mismatch (-want +got):\n%s", diff)
			}
			if keys := requestKeys(f); len(keys) != 0 {
				t.Errorf("requests = %v, want none", keys)
			}
		})
	}
}

func TestForecast_InvalidSubquery(t *testing.T) {
	tests := []struct {
		name     string
		response fakeResponse
		want     string
	}{
		{name: "not a select", response: fakeResponse{body: insertDryRun}, want: "Subquery must be a SELECT statement."},
		{name: "rejected", response: fakeResponse{status: 400, body: `{"error":{"code":400,"message":"Syntax error"}}`}, want: "invalid subquery: "},
		{name: "table not found", response: fakeResponse{status: 404, body: `{"error":{"code":404,"message":"Not found"}}`}, want: "invalid subquery: "},
		{name: "access denied", response: fakeResponse{status: 403, body: `{"error":{"code":403,"message":"Access Denied"}}`}, want: "googleapi: Error 403: Access Denied"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			f, got := runForecast(t, Config{WriteMode: WriteModeAllowed}, map[string]fakeResponse{dryRunPath: tc.response},
				map[string]any{"project_id": "p", "history_data": "WITH x AS (SELECT 1) INSERT", "timestamp_col": "ts", "data_col": "v"})

			if details, _ := got["error_details"].(string); got["status"] != "ERROR" || !strings.HasPrefix(details, tc.want) {
				t.Errorf("Run() = %v, want an ERROR starting with %q", got, tc.want)
			}
			if diff := cmp.Diff([]string{dryRunPath}, requestKeys(f)); diff != "" {
				t.Errorf("requests mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestForecast_NonSelectIsRefused checks that the forecast itself is dry run
// in read-only mode, even after its subquery passed.
func TestForecast_NonSelectIsRefused(t *testing.T) {
	f, got := runForecast(t, Config{}, map[string]fakeResponse{
		dryRunPath: {bodyFor: func(body string) string {
			if strings.Contains(body, "AI.FORECAST") {
				return insertDryRun
			}
			return selectDryRun
		}},
	}, map[string]any{"project_id": "p", "history_data": "SELECT 1", "timestamp_col": "ts", "data_col": "v"})

	want := map[string]any{"status": "ERROR", "error_details": "Read-only mode only supports SELECT statements."}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Run() mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{dryRunPath, dryRunPath}, requestKeys(f)); diff != "" {
		t.Errorf("requests mismatch (-want +got):\n%s", diff)
	}
}

// TestForecast_ProtectedSession checks that every query, the subquery's dry
// run included, runs in the BigQuery session, whose temporary tables the
// subquery can then read.
func TestForecast_ProtectedSession(t *testing.T) {
	f, got := runForecast(t, Config{WriteMode: WriteModeProtected}, map[string]fakeResponse{
		dryRunPath: sessionDryRuns(selectDryRun),
		queryPath:  {body: page(oneColumn("1"), "")},
	}, map[string]any{"project_id": "p", "history_data": "SELECT * FROM temp", "timestamp_col": "ts", "data_col": "v"})

	if got["status"] != "SUCCESS" {
		t.Fatalf("Run() = %v, want SUCCESS", got)
	}
	bodies := f.requestBodies()
	if len(bodies) != 4 {
		t.Fatalf("%d requests, want 4: create the session, dry run the subquery, dry run and run the forecast", len(bodies))
	}
	labels := bodies[0].(map[string]any)["configuration"].(map[string]any)["labels"]
	if diff := cmp.Diff(map[string]any{"adk-bigquery-tool": "forecast"}, labels); diff != "" {
		t.Errorf("labels of the session's dry run mismatch (-want +got):\n%s", diff)
	}
	if ua := f.requests[0].Header.Get("User-Agent"); !strings.HasSuffix(ua, " forecast") {
		t.Errorf("User-Agent of the session's dry run = %q, want it to end with the tool name", ua)
	}
	for i, body := range bodies[1:] {
		m := body.(map[string]any)
		if conf, ok := m["configuration"].(map[string]any); ok {
			m = conf["query"].(map[string]any)
		}
		if m["connectionProperties"] == nil {
			t.Errorf("request %d has no session: %v", i+1, body)
		}
	}
}

func TestForecast_Project(t *testing.T) {
	args := func(project any) map[string]any {
		return map[string]any{"project_id": project, "history_data": "SELECT 1", "timestamp_col": "ts", "data_col": "v"}
	}
	responses := map[string]fakeResponse{dryRunPath: {body: selectDryRun}, queryPath: {body: page(oneColumn("1"), "")}}
	omitted := args(nil)
	delete(omitted, "project_id")
	for name, a := range map[string]map[string]any{"omitted": omitted, "null": args(nil), "given": args("p")} {
		cfg := Config{DefaultProjectID: "p"}
		if name == "given" {
			cfg.DefaultProjectID = "other"
		}
		if _, got := runForecast(t, cfg, responses, a); got["status"] != "SUCCESS" {
			t.Errorf("Run() with project_id %s = %v, want SUCCESS", name, got)
		}
	}

	f, got := runForecast(t, Config{ComputeProjectID: "compute"}, responses, args("p"))
	if details, _ := got["error_details"].(string); !strings.HasPrefix(details, "Cannot execute query in the project p,") {
		t.Errorf("Run() outside the compute project = %v, want it refused", got)
	}
	if keys := requestKeys(f); len(keys) != 0 {
		t.Errorf("requests = %v, want none", keys)
	}
}
