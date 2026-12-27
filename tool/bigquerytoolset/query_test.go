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
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/api/option"

	"google.golang.org/adk/v2/agent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/session"
)

const (
	selectDryRun = `{"kind":"bigquery#job","configuration":{"dryRun":true},"statistics":{"totalBytesProcessed":"10","query":{"statementType":"SELECT"}}}`
	insertDryRun = `{"statistics":{"query":{"statementType":"INSERT"}}}`

	dryRunPath  = "POST /bigquery/v2/projects/p/jobs"
	queryPath   = "POST /bigquery/v2/projects/p/queries"
	resultsPath = "GET /bigquery/v2/projects/p/queries/job1"
)

// oneColumn is a finished query result with an INT64 column n and the given
// rows.
func oneColumn(rows ...string) string {
	cells := make([]string, len(rows))
	for i, r := range rows {
		cells[i] = `{"f":[{"v":"` + r + `"}]}`
	}
	return `{"jobComplete":true,"jobReference":{"projectId":"p","jobId":"job1","location":"US"},"schema":{"fields":[{"name":"n","type":"INTEGER"}]},"rows":[` + strings.Join(cells, ",") + `]`
}

func page(rows, pageToken string) string {
	if pageToken != "" {
		return rows + `,"pageToken":"` + pageToken + `"}`
	}
	return rows + `}`
}

func runSQL(t *testing.T, cfg Config, responses map[string]fakeResponse, args map[string]any) (*fakeBigQuery, map[string]any) {
	t.Helper()
	f := newFakeBigQuery(t, responses)
	cfg.ClientOptions = f.clientOptions()
	ts := newTestToolset(t, cfg)
	return f, run(t, toolByName(t, ts, "execute_sql"), args)
}

func requestKeys(f *fakeBigQuery) []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	var keys []string
	for _, r := range f.requests {
		keys = append(keys, r.Method+" "+r.URL.Path)
	}
	return keys
}

func TestExecuteSQL_Declaration(t *testing.T) {
	f := newFakeBigQuery(t, nil)
	ts := newTestToolset(t, Config{ClientOptions: f.clientOptions()})

	decl := toolByName(t, ts, "execute_sql").Declaration()
	schema := declarationSchema(t, decl)

	if diff := cmp.Diff([]string{"project_id", "query"}, slices.Sorted(slices.Values(schema.Required))); diff != "" {
		t.Errorf("required mismatch (-want +got):\n%s", diff)
	}
	wantTypes := map[string]string{"project_id": "string", "query": "string", "dry_run": "boolean"}
	gotTypes := map[string]string{}
	for name, p := range schema.Properties {
		gotTypes[name] = string(p.Type)
	}
	if diff := cmp.Diff(wantTypes, gotTypes); diff != "" {
		t.Errorf("property types mismatch (-want +got):\n%s", diff)
	}
	if want := "Run a BigQuery or BigQuery ML SQL query in the project and return the result."; firstLine(decl.Description) != want {
		t.Errorf("description first line = %q, want %q", firstLine(decl.Description), want)
	}
	for _, arg := range []string{"credentials (Credentials)", "settings (BigQueryToolConfig)", "tool_context (ToolContext)", `"""`} {
		if strings.Contains(decl.Description, arg) {
			t.Errorf("description contains %q, which the Go tool does not have", arg)
		}
	}
	if strings.HasSuffix(decl.Description, "\n") {
		t.Errorf("description ends with a newline")
	}
}

// TestExecuteSQL_Select checks the two requests a read-only query makes, a
// dry run that finds the statement type and the query itself, and the result.
func TestExecuteSQL_Select(t *testing.T) {
	f, got := runSQL(t, Config{}, map[string]fakeResponse{
		dryRunPath: {body: selectDryRun},
		queryPath:  {body: page(oneColumn("1", "2"), "")},
	}, map[string]any{"project_id": "p", "query": "SELECT n FROM t"})

	want := map[string]any{"status": "SUCCESS", "rows": []any{map[string]any{"n": float64(1)}, map[string]any{"n": float64(2)}}}
	if diff := cmp.Diff(want, roundTrip(t, got)); diff != "" {
		t.Errorf("Run() mismatch (-want +got):\n%s", diff)
	}
	gotBodies := f.requestBodies()
	popJobID(t, gotBodies[0])
	wantBodies := []any{
		decodeJSON(t, `{
			"jobReference": {"projectId": "p"},
			"configuration": {"dryRun": true, "labels": {"adk-bigquery-tool": "execute_sql"}, "query": {"query": "SELECT n FROM t", "useLegacySql": false}}
		}`),
		decodeJSON(t, `{
			"query": "SELECT n FROM t", "useLegacySql": false, "formatOptions": {"useInt64Timestamp": true},
			"maxResults": 50, "labels": {"adk-bigquery-tool": "execute_sql"}
		}`),
	}
	if diff := cmp.Diff(wantBodies, gotBodies); diff != "" {
		t.Errorf("request bodies mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{dryRunPath, queryPath}, requestKeys(f)); diff != "" {
		t.Errorf("requests mismatch (-want +got):\n%s", diff)
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	for _, r := range f.requests {
		if got := r.Header.Get("Content-Type"); got != "application/json" {
			t.Errorf("%s Content-Type = %q, want application/json", r.URL.Path, got)
		}
	}
}

func TestExecuteSQL_EmptyResult(t *testing.T) {
	_, got := runSQL(t, Config{}, map[string]fakeResponse{
		dryRunPath: {body: selectDryRun},
		queryPath:  {body: `{"jobComplete":true,"jobReference":{"jobId":"job1"},"schema":{"fields":[{"name":"n","type":"INTEGER"}]},"totalRows":"0"}`},
	}, map[string]any{"project_id": "p", "query": "SELECT n FROM t WHERE false"})

	want := map[string]any{"status": "SUCCESS", "rows": []any{}}
	if diff := cmp.Diff(want, roundTrip(t, got)); diff != "" {
		t.Errorf("Run() mismatch (-want +got):\n%s", diff)
	}
}

// TestExecuteSQL_NonSelectIsRefused checks the read-only guard: a statement
// other than SELECT is refused after the dry run, with adk-python's message,
// and never runs.
func TestExecuteSQL_NonSelectIsRefused(t *testing.T) {
	for _, dryRun := range []bool{false, true} {
		f, got := runSQL(t, Config{}, map[string]fakeResponse{
			dryRunPath: {body: insertDryRun},
		}, map[string]any{"project_id": "p", "query": "INSERT INTO t VALUES (1)", "dry_run": dryRun})

		want := map[string]any{"status": "ERROR", "error_details": "Read-only mode only supports SELECT statements."}
		if diff := cmp.Diff(want, got); diff != "" {
			t.Errorf("dry_run=%v: Run() mismatch (-want +got):\n%s", dryRun, diff)
		}
		if diff := cmp.Diff([]string{dryRunPath}, requestKeys(f)); diff != "" {
			t.Errorf("dry_run=%v: requests mismatch (-want +got):\n%s", dryRun, diff)
		}
	}
}

// TestExecuteSQL_MissingStatementTypeIsRefused checks that a dry run that
// does not say the query is a SELECT counts as a write.
func TestExecuteSQL_MissingStatementTypeIsRefused(t *testing.T) {
	_, got := runSQL(t, Config{}, map[string]fakeResponse{
		dryRunPath: {body: `{}`},
	}, map[string]any{"project_id": "p", "query": "SELECT 1"})

	if got["status"] != "ERROR" {
		t.Errorf("Run() = %v, want an ERROR result", got)
	}
}

// TestExecuteSQL_DryRun checks that a dry run returns the dry run job as the
// REST API sent it, like adk-python's to_api_repr, and runs nothing.
func TestExecuteSQL_DryRun(t *testing.T) {
	f, got := runSQL(t, Config{}, map[string]fakeResponse{
		dryRunPath: {body: selectDryRun},
	}, map[string]any{"project_id": "p", "query": "SELECT 1", "dry_run": true})

	want := map[string]any{"status": "SUCCESS", "dry_run_info": decodeJSON(t, selectDryRun)}
	if diff := cmp.Diff(want, roundTrip(t, got)); diff != "" {
		t.Errorf("Run() mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{dryRunPath}, requestKeys(f)); diff != "" {
		t.Errorf("requests mismatch (-want +got):\n%s", diff)
	}
}

func TestExecuteSQL_DefaultProjectID(t *testing.T) {
	tests := []struct {
		name string
		args map[string]any
		want string
	}{
		{name: "omitted", args: map[string]any{"query": "SELECT 1", "dry_run": true}, want: "POST /bigquery/v2/projects/my-project/jobs"},
		{name: "null", args: map[string]any{"project_id": nil, "query": "SELECT 1", "dry_run": true}, want: "POST /bigquery/v2/projects/my-project/jobs"},
		{name: "overridden", args: map[string]any{"project_id": "other", "query": "SELECT 1", "dry_run": true}, want: "POST /bigquery/v2/projects/other/jobs"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			f, got := runSQL(t, Config{DefaultProjectID: "my-project"}, map[string]fakeResponse{
				"POST /bigquery/v2/projects/my-project/jobs": {body: selectDryRun},
				"POST /bigquery/v2/projects/other/jobs":      {body: selectDryRun},
			}, tc.args)

			if got["status"] != "SUCCESS" {
				t.Fatalf("Run() = %v, want SUCCESS", got)
			}
			if diff := cmp.Diff([]string{tc.want}, requestKeys(f)); diff != "" {
				t.Errorf("requests mismatch (-want +got):\n%s", diff)
			}
		})
	}

	f := newFakeBigQuery(t, nil)
	ts := newTestToolset(t, Config{ClientOptions: f.clientOptions(), DefaultProjectID: "my-project"})
	schema := declarationSchema(t, toolByName(t, ts, "execute_sql").Declaration())
	if diff := cmp.Diff([]string{"query"}, schema.Required); diff != "" {
		t.Errorf("required mismatch (-want +got):\n%s", diff)
	}
}

// TestExecuteSQL_ComputeProjectID checks the guardrail: a query in any other
// project fails with adk-python's message before reaching BigQuery.
func TestExecuteSQL_ComputeProjectID(t *testing.T) {
	f, got := runSQL(t, Config{ComputeProjectID: "compute"}, nil, map[string]any{"project_id": "p", "query": "SELECT 1"})

	want := map[string]any{"status": "ERROR", "error_details": "Cannot execute query in the project p, as the tool is restricted to execute queries only in the project compute."}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Run() mismatch (-want +got):\n%s", diff)
	}
	if keys := requestKeys(f); len(keys) != 0 {
		t.Errorf("requests = %v, want none", keys)
	}

	_, got = runSQL(t, Config{ComputeProjectID: "compute"}, map[string]fakeResponse{
		"POST /bigquery/v2/projects/compute/jobs": {body: selectDryRun},
	}, map[string]any{"project_id": "compute", "query": "SELECT 1", "dry_run": true})
	if got["status"] != "SUCCESS" {
		t.Errorf("Run() in the compute project = %v, want SUCCESS", got)
	}
}

// TestExecuteSQL_ConfigInRequests checks that each Config setting reaches
// the requests it belongs in, and only those.
func TestExecuteSQL_ConfigInRequests(t *testing.T) {
	labels := map[string]string{"team": "data"}
	cfg := Config{
		ApplicationName:    "my-agent",
		Location:           "EU",
		MaxQueryResultRows: 7,
		MaximumBytesBilled: 20 << 20,
		JobLabels:          labels,
	}
	f, _ := runSQL(t, cfg, map[string]fakeResponse{
		dryRunPath: {body: selectDryRun},
		queryPath:  {body: page(oneColumn("1"), "")},
	}, map[string]any{"project_id": "p", "query": "SELECT 1"})

	gotBodies := f.requestBodies()
	popJobID(t, gotBodies[0])
	wantLabels := `{"team": "data", "adk-bigquery-tool": "execute_sql", "adk-bigquery-application-name": "my-agent"}`
	wantBodies := []any{
		decodeJSON(t, `{
			"jobReference": {"projectId": "p", "location": "EU"},
			"configuration": {"dryRun": true, "labels": `+wantLabels+`, "query": {"query": "SELECT 1", "useLegacySql": false}}
		}`),
		decodeJSON(t, `{
			"query": "SELECT 1", "useLegacySql": false, "formatOptions": {"useInt64Timestamp": true},
			"maxResults": 7, "labels": `+wantLabels+`, "maximumBytesBilled": "20971520", "location": "EU"
		}`),
	}
	if diff := cmp.Diff(wantBodies, gotBodies); diff != "" {
		t.Errorf("request bodies mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff(map[string]string{"team": "data"}, labels); diff != "" {
		t.Errorf("Config.JobLabels changed (-want +got):\n%s", diff)
	}
}

// TestExecuteSQL_ApplicationNameLabel checks that ApplicationName is made a
// valid label value, since BigQuery rejects a job with an invalid one.
func TestExecuteSQL_ApplicationNameLabel(t *testing.T) {
	tests := []struct {
		name    string
		appName string
		want    string
	}{
		{name: "valid", appName: "my-agent_2", want: "my-agent_2"},
		{name: "uppercase and slash", appName: "MyAgent/1.0", want: "myagent_1_0"},
		{name: "long", appName: strings.Repeat("a", 70), want: strings.Repeat("a", 63)},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			f, _ := runSQL(t, Config{ApplicationName: tc.appName}, map[string]fakeResponse{
				dryRunPath: {body: selectDryRun},
				queryPath:  {body: page(oneColumn("1"), "")},
			}, map[string]any{"project_id": "p", "query": "SELECT 1"})

			bodies := f.requestBodies()
			if len(bodies) != 2 {
				t.Fatalf("got %d requests, want 2", len(bodies))
			}
			dryRun := bodies[0].(map[string]any)["configuration"].(map[string]any)["labels"].(map[string]any)
			query := bodies[1].(map[string]any)["labels"].(map[string]any)
			for name, labels := range map[string]map[string]any{"dry run": dryRun, "query": query} {
				if got := labels["adk-bigquery-application-name"]; got != tc.want {
					t.Errorf("%s application name label = %v, want %q", name, got, tc.want)
				}
			}
			if ua := f.lastRequest().UserAgent(); !strings.Contains(ua, " "+tc.appName) {
				t.Errorf("User-Agent = %q, want it to contain %q unchanged", ua, tc.appName)
			}
		})
	}
}

// popJobID removes the generated job id from a dry run request body and
// checks its form.
func popJobID(t *testing.T, body any) string {
	t.Helper()
	ref, _ := body.(map[string]any)["jobReference"].(map[string]any)
	id, _ := ref["jobId"].(string)
	if !regexp.MustCompile(`^adk_[A-Z2-7]{26}$`).MatchString(id) {
		t.Errorf("dry run jobId = %q, want adk_ and 26 random base32 characters", id)
	}
	delete(ref, "jobId")
	return id
}

// TestExecuteSQL_DryRunJobID checks that each dry run gets its own job id,
// since jobs.insert requires one and BigQuery rejects a reused id.
func TestExecuteSQL_DryRunJobID(t *testing.T) {
	f := newFakeBigQuery(t, map[string]fakeResponse{dryRunPath: {body: selectDryRun}})
	ts := newTestToolset(t, Config{ClientOptions: f.clientOptions()})
	for range 2 {
		run(t, toolByName(t, ts, "execute_sql"), map[string]any{"project_id": "p", "query": "SELECT 1", "dry_run": true})
	}

	bodies := f.requestBodies()
	if len(bodies) != 2 {
		t.Fatalf("got %d requests, want 2", len(bodies))
	}
	if first, second := popJobID(t, bodies[0]), popJobID(t, bodies[1]); first == second {
		t.Errorf("both dry runs used job id %q", first)
	}
}

// TestExecuteSQL_JobLabelsAreCopied checks that changing Config.JobLabels
// after New does not change the labels of later jobs.
func TestExecuteSQL_JobLabelsAreCopied(t *testing.T) {
	f := newFakeBigQuery(t, map[string]fakeResponse{dryRunPath: {body: selectDryRun}})
	labels := map[string]string{"team": "data"}
	ts := newTestToolset(t, Config{ClientOptions: f.clientOptions(), JobLabels: labels})
	labels["team"] = "changed"

	run(t, toolByName(t, ts, "execute_sql"), map[string]any{"project_id": "p", "query": "SELECT 1", "dry_run": true})

	body, _ := f.requestBodies()[0].(map[string]any)
	got := body["configuration"].(map[string]any)["labels"]
	want := map[string]any{"team": "data", "adk-bigquery-tool": "execute_sql"}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("labels mismatch (-want +got):\n%s", diff)
	}
}

// TestExecuteSQL_RowLimit checks MaxQueryResultRows across pages, and that
// result_is_likely_truncated is set only when rows were left out.
func TestExecuteSQL_RowLimit(t *testing.T) {
	tests := []struct {
		name          string
		responses     map[string]fakeResponse
		wantRows      []string
		wantTruncated bool
		wantResults   []string // maxResults of each results request
	}{
		{
			name:      "fewer rows than the limit",
			responses: map[string]fakeResponse{queryPath: {body: page(oneColumn("1"), "")}},
			wantRows:  []string{"1"},
		},
		{
			name:      "exactly the limit",
			responses: map[string]fakeResponse{queryPath: {body: page(oneColumn("1", "2"), "")}},
			wantRows:  []string{"1", "2"},
		},
		{
			name:          "limit reached with more pages",
			responses:     map[string]fakeResponse{queryPath: {body: page(oneColumn("1", "2"), "next")}},
			wantRows:      []string{"1", "2"},
			wantTruncated: true,
		},
		{
			name:          "page with more rows than the limit",
			responses:     map[string]fakeResponse{queryPath: {body: page(oneColumn("1", "2", "3"), "")}},
			wantRows:      []string{"1", "2"},
			wantTruncated: true,
		},
		{
			name: "rows from a second page",
			responses: map[string]fakeResponse{
				queryPath:                     {body: page(oneColumn("1"), "p2")},
				resultsPath + "?pageToken=p2": {body: `{"jobComplete":true,"schema":{"fields":[{"name":"n","type":"INTEGER"}]},"rows":[{"f":[{"v":"2"}]}]}`},
			},
			wantRows:    []string{"1", "2"},
			wantResults: []string{"1"},
		},
		{
			// Later pages need not repeat the job reference, so the next
			// request reuses the first one's.
			name: "pages without a job reference",
			responses: map[string]fakeResponse{
				queryPath:                     {body: page(oneColumn(), "p2")},
				resultsPath + "?pageToken=p2": {body: `{"jobComplete":true,"schema":{"fields":[{"name":"n","type":"INTEGER"}]},"rows":[{"f":[{"v":"1"}]}],"pageToken":"p3"}`},
				resultsPath + "?pageToken=p3": {body: `{"jobComplete":true,"schema":{"fields":[{"name":"n","type":"INTEGER"}]},"rows":[{"f":[{"v":"2"}]}]}`},
			},
			wantRows:    []string{"1", "2"},
			wantResults: []string{"2", "1"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tc.responses[dryRunPath] = fakeResponse{body: selectDryRun}
			f, got := runSQL(t, Config{MaxQueryResultRows: 2}, tc.responses, map[string]any{"project_id": "p", "query": "SELECT n FROM t"})

			rows := []any{}
			for _, r := range tc.wantRows {
				rows = append(rows, map[string]any{"n": decodeJSON(t, r)})
			}
			want := map[string]any{"status": "SUCCESS", "rows": rows}
			if tc.wantTruncated {
				want["result_is_likely_truncated"] = true
			}
			if diff := cmp.Diff(want, roundTrip(t, got)); diff != "" {
				t.Errorf("Run() mismatch (-want +got):\n%s", diff)
			}
			var gotResults []string
			f.mu.Lock()
			for _, r := range f.requests[2:] {
				gotResults = append(gotResults, r.URL.Query().Get("maxResults"))
				if loc := r.URL.Query().Get("location"); loc != "US" {
					t.Errorf("results request location = %q, want the job's location US", loc)
				}
				if r.URL.Query().Get("formatOptions.useInt64Timestamp") != "true" {
					t.Errorf("results request %q does not ask for integer timestamps", r.URL.RawQuery)
				}
			}
			f.mu.Unlock()
			if diff := cmp.Diff(tc.wantResults, gotResults); diff != "" {
				t.Errorf("results requests maxResults mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestExecuteSQL_WaitsForQuery checks that a query that has not finished
// when jobs.query returns is waited for with jobs.getQueryResults.
func TestExecuteSQL_WaitsForQuery(t *testing.T) {
	f, got := runSQL(t, Config{}, map[string]fakeResponse{
		dryRunPath:  {body: selectDryRun},
		queryPath:   {body: `{"jobComplete":false,"jobReference":{"projectId":"p","jobId":"job1","location":"US"}}`},
		resultsPath: {body: page(oneColumn("7"), "")},
	}, map[string]any{"project_id": "p", "query": "SELECT 7 AS n"})

	want := map[string]any{"status": "SUCCESS", "rows": []any{map[string]any{"n": float64(7)}}}
	if diff := cmp.Diff(want, roundTrip(t, got)); diff != "" {
		t.Errorf("Run() mismatch (-want +got):\n%s", diff)
	}
	if q := f.lastRequest().URL.Query(); q.Has("pageToken") || q.Get("maxResults") != "50" {
		t.Errorf("results request query = %q, want maxResults=50 and no page token", f.lastRequest().URL.RawQuery)
	}
}

// TestExecuteSQL_LocationFallback checks that fetching results falls back to
// Config.Location when BigQuery leaves the location out of the job reference.
func TestExecuteSQL_LocationFallback(t *testing.T) {
	f, _ := runSQL(t, Config{Location: "EU"}, map[string]fakeResponse{
		dryRunPath:  {body: selectDryRun},
		queryPath:   {body: `{"jobComplete":false,"jobReference":{"projectId":"p","jobId":"job1"}}`},
		resultsPath: {body: page(oneColumn("7"), "")},
	}, map[string]any{"project_id": "p", "query": "SELECT 7 AS n"})

	if got := f.lastRequest().URL.Query().Get("location"); got != "EU" {
		t.Errorf("results request location = %q, want EU", got)
	}
}

// TestExecuteSQL_LargeIntegers checks that integers float64 cannot hold reach
// the model exact, through the function tool's JSON round trip.
func TestExecuteSQL_LargeIntegers(t *testing.T) {
	_, got := runSQL(t, Config{}, map[string]fakeResponse{
		dryRunPath: {body: selectDryRun},
		queryPath: {body: `{"jobComplete":true,"schema":{"fields":[{"name":"id","type":"INT64"},{"name":"j","type":"JSON"}]},` +
			`"rows":[{"f":[{"v":"9007199254740993"},{"v":"{\"big\":12345678901234567891,\"small\":7}"}]}]}`},
	}, map[string]any{"project_id": "p", "query": "SELECT id, j FROM t"})

	want := map[string]any{"status": "SUCCESS", "rows": []any{map[string]any{
		"id": "9007199254740993",
		"j":  map[string]any{"big": "12345678901234567891", "small": float64(7)},
	}}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Run() mismatch (-want +got):\n%s", diff)
	}
}

func TestExecuteSQL_ResultErrors(t *testing.T) {
	tests := []struct {
		name      string
		responses map[string]fakeResponse
		want      string
	}{
		{
			name: "repeated page token",
			responses: map[string]fakeResponse{
				queryPath:                       {body: page(oneColumn(), "same")},
				resultsPath + "?pageToken=same": {body: page(oneColumn(), "same")},
			},
			want: "page token it had already returned",
		},
		{
			name: "results request fails",
			responses: map[string]fakeResponse{
				queryPath:   {body: `{"jobComplete":false,"jobReference":{"jobId":"job1"}}`},
				resultsPath: {status: http.StatusNotFound, body: `{"error":{"code":404,"message":"Not found: Job p:job1"}}`},
			},
			want: "Not found: Job p:job1",
		},
		{
			name: "query request fails",
			responses: map[string]fakeResponse{
				queryPath: {status: http.StatusBadRequest, body: `{"error":{"code":400,"message":"Query exceeded limit for bytes billed: 10485760.","errors":[{"reason":"bytesBilledLimitExceeded"}]}}`},
			},
			want: "Query exceeded limit for bytes billed: 10485760.",
		},
		{
			name:      "unfinished query without a job",
			responses: map[string]fakeResponse{queryPath: {body: `{"jobComplete":false}`}},
			want:      "did not return the query's job",
		},
		{
			name:      "row with too few cells",
			responses: map[string]fakeResponse{queryPath: {body: `{"jobComplete":true,"schema":{"fields":[{"name":"a","type":"STRING"},{"name":"b","type":"STRING"}]},"rows":[{"f":[{"v":"x"}]}]}`}},
			want:      "row of 1 cells for 2 columns",
		},
		{
			name:      "malformed integer",
			responses: map[string]fakeResponse{queryPath: {body: page(oneColumn("x"), "")}},
			want:      "column n",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tc.responses[dryRunPath] = fakeResponse{body: selectDryRun}
			_, got := runSQL(t, Config{}, tc.responses, map[string]any{"project_id": "p", "query": "SELECT 1"})

			if details, _ := got["error_details"].(string); got["status"] != "ERROR" || !strings.Contains(details, tc.want) {
				t.Errorf("Run() = %v, want an ERROR result mentioning %q", got, tc.want)
			}
		})
	}
}

// TestRowValues checks each column type against what adk-python's
// execute_sql returns for it.
func TestRowValues(t *testing.T) {
	tests := []struct {
		name  string
		field string
		cell  string
		want  string // JSON
	}{
		{name: "null", field: `{"type":"INTEGER"}`, cell: `null`, want: `null`},
		{name: "string", field: `{"type":"STRING"}`, cell: `"a\"b"`, want: `"a\"b"`},
		{name: "bool true", field: `{"type":"BOOLEAN"}`, cell: `"true"`, want: `true`},
		{name: "bool false", field: `{"type":"BOOL"}`, cell: `"false"`, want: `false`},
		{name: "bool t", field: `{"type":"BOOL"}`, cell: `"T"`, want: `true`},
		{name: "bool 1", field: `{"type":"BOOL"}`, cell: `"1"`, want: `true`},
		{name: "int64", field: `{"type":"INT64"}`, cell: `"-42"`, want: `-42`},
		{name: "int64 at 2^53", field: `{"type":"INT64"}`, cell: `"9007199254740992"`, want: `9007199254740992`},
		{name: "int64 at -2^53", field: `{"type":"INT64"}`, cell: `"-9007199254740992"`, want: `-9007199254740992`},
		{name: "int64 above 2^53", field: `{"type":"INT64"}`, cell: `"9007199254740993"`, want: `"9007199254740993"`},
		{name: "int64 below -2^53", field: `{"type":"INT64"}`, cell: `"-9007199254740993"`, want: `"-9007199254740993"`},
		{name: "int64 min", field: `{"type":"INT64"}`, cell: `"-9223372036854775808"`, want: `"-9223372036854775808"`},
		{name: "float", field: `{"type":"FLOAT"}`, cell: `"1.5"`, want: `1.5`},
		{name: "float NaN", field: `{"type":"FLOAT64"}`, cell: `"NaN"`, want: `"NaN"`},
		{name: "float infinity", field: `{"type":"FLOAT64"}`, cell: `"-Infinity"`, want: `"-Infinity"`},
		{name: "numeric", field: `{"type":"NUMERIC"}`, cell: `"123.450"`, want: `"123.450"`},
		{name: "bignumeric", field: `{"type":"BIGNUMERIC"}`, cell: `"1e-38"`, want: `"1e-38"`},
		{name: "bytes", field: `{"type":"BYTES"}`, cell: `"AAE="`, want: `"AAE="`},
		{name: "date", field: `{"type":"DATE"}`, cell: `"2024-01-02"`, want: `"2024-01-02"`},
		{name: "timestamp", field: `{"type":"TIMESTAMP"}`, cell: `"1704164645000000"`, want: `"2024-01-02 03:04:05+00:00"`},
		{name: "timestamp with micros", field: `{"type":"TIMESTAMP"}`, cell: `"1704164645000120"`, want: `"2024-01-02 03:04:05.000120+00:00"`},
		{name: "timestamp before 1970", field: `{"type":"TIMESTAMP"}`, cell: `"-1"`, want: `"1969-12-31 23:59:59.999999+00:00"`},
		{name: "datetime", field: `{"type":"DATETIME"}`, cell: `"2024-01-02T03:04:05"`, want: `"2024-01-02 03:04:05"`},
		{name: "datetime with short fraction", field: `{"type":"DATETIME"}`, cell: `"2024-01-02T03:04:05.5"`, want: `"2024-01-02 03:04:05.500000"`},
		{name: "datetime with zero fraction", field: `{"type":"DATETIME"}`, cell: `"2024-01-02T03:04:05.000000"`, want: `"2024-01-02 03:04:05"`},
		{name: "time", field: `{"type":"TIME"}`, cell: `"03:04:05"`, want: `"03:04:05"`},
		{name: "time with micros", field: `{"type":"TIME"}`, cell: `"03:04:05.000001"`, want: `"03:04:05.000001"`},
		{name: "json", field: `{"type":"JSON"}`, cell: `"{\"a\":[1,true,null],\"f\":1.5}"`, want: `{"a":[1,true,null],"f":1.5}`},
		{name: "repeated int64 above 2^53", field: `{"type":"INT64","mode":"REPEATED"}`, cell: `[{"v":"1"},{"v":"9007199254740993"}]`, want: `[1,"9007199254740993"]`},
		{name: "interval", field: `{"type":"INTERVAL"}`, cell: `"1-2 3 4:5:6"`, want: `"1-2 3 4:5:6"`},
		{name: "range", field: `{"type":"RANGE"}`, cell: `"[2024-01-01, UNBOUNDED)"`, want: `"[2024-01-01, UNBOUNDED)"`},
		{name: "geography", field: `{"type":"GEOGRAPHY"}`, cell: `"POINT(1 2)"`, want: `"POINT(1 2)"`},
		{name: "repeated", field: `{"type":"INTEGER","mode":"REPEATED"}`, cell: `[{"v":"1"},{"v":"2"}]`, want: `[1,2]`},
		{name: "empty repeated", field: `{"type":"INTEGER","mode":"REPEATED"}`, cell: `[]`, want: `[]`},
		{
			name:  "record",
			field: `{"type":"RECORD","fields":[{"name":"ts","type":"TIMESTAMP"},{"name":"tags","type":"STRING","mode":"REPEATED"}]}`,
			cell:  `{"f":[{"v":"0"},{"v":[{"v":"x"}]}]}`,
			want:  `{"ts":"1970-01-01 00:00:00+00:00","tags":["x"]}`,
		},
		{
			name:  "repeated struct",
			field: `{"type":"STRUCT","mode":"REPEATED","fields":[{"name":"n","type":"INT64"}]}`,
			cell:  `[{"v":{"f":[{"v":"1"}]}}]`,
			want:  `[{"n":1}]`,
		},
		{name: "null record", field: `{"type":"RECORD","fields":[{"name":"n","type":"INT64"}]}`, cell: `null`, want: `null`},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var f field
			if err := json.Unmarshal([]byte(tc.field), &f); err != nil {
				t.Fatal(err)
			}
			f.Name = "c"
			row := decodeJSON(t, `{"f":[{"v":`+tc.cell+`}]}`).(map[string]any)

			got, err := rowValues([]field{f}, row)
			if err != nil {
				t.Fatalf("rowValues() error = %v", err)
			}
			want := map[string]any{"c": decodeJSON(t, tc.want)}
			if diff := cmp.Diff(want, roundTrip(t, got)); diff != "" {
				t.Errorf("rowValues() mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestRowValues_JSONLargeIntegers checks that the integers in a JSON cell
// that float64 cannot hold become strings, and other numbers keep every
// digit.
func TestRowValues_JSONLargeIntegers(t *testing.T) {
	cell := `{"big":12345678901234567891,"id":9007199254740993,"max":9007199254740992,"f":0.1234567890123456789,"e":1e300,"a":[-9007199254740993,{"n":-9007199254740992}]}`
	row := map[string]any{"f": []any{map[string]any{"v": cell}}}

	got, err := rowValues([]field{{Name: "c", Type: "JSON"}}, row)
	if err != nil {
		t.Fatalf("rowValues() error = %v", err)
	}
	raw, err := json.Marshal(got)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	want := `{"c":{"a":["-9007199254740993",{"n":-9007199254740992}],"big":"12345678901234567891","e":1e300,"f":0.1234567890123456789,"id":"9007199254740993","max":9007199254740992}}`
	if string(raw) != want {
		t.Errorf("rowValues() = %s, want %s", raw, want)
	}
}

func TestRowValues_Errors(t *testing.T) {
	tests := []struct {
		name    string
		field   string
		cell    string
		wantErr string
	}{
		{name: "integer", field: `{"name":"c","type":"INTEGER"}`, cell: `"secret"`, wantErr: "column c: invalid INTEGER value"},
		{name: "float", field: `{"name":"c","type":"FLOAT"}`, cell: `"secret"`, wantErr: "column c: invalid FLOAT value"},
		{name: "timestamp", field: `{"name":"c","type":"TIMESTAMP"}`, cell: `"2024-01-02"`, wantErr: "column c: invalid TIMESTAMP value"},
		{name: "datetime", field: `{"name":"c","type":"DATETIME"}`, cell: `"secret"`, wantErr: "column c: invalid DATETIME value"},
		{name: "time", field: `{"name":"c","type":"TIME"}`, cell: `"secret"`, wantErr: "column c: invalid TIME value"},
		{name: "json", field: `{"name":"c","type":"JSON"}`, cell: `"{secret"`, wantErr: "column c: invalid JSON value"},
		{name: "non-string cell", field: `{"name":"c","type":"STRING"}`, cell: `1`, wantErr: "column c: BigQuery returned a float64 for a STRING value"},
		{name: "repeated item", field: `{"name":"c","type":"INTEGER","mode":"REPEATED"}`, cell: `[{"v":"secret"}]`, wantErr: "column c: invalid INTEGER value"},
		{name: "record field", field: `{"name":"c","type":"RECORD","fields":[{"name":"n","type":"INT64"}]}`, cell: `{"f":[{"v":"secret"}]}`, wantErr: "column c: column n: invalid INT64 value"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			var f field
			if err := json.Unmarshal([]byte(tc.field), &f); err != nil {
				t.Fatal(err)
			}
			row := decodeJSON(t, `{"f":[{"v":`+tc.cell+`}]}`).(map[string]any)

			got, err := rowValues([]field{f}, row)
			if err == nil {
				t.Fatalf("rowValues() = %v, want an error", got)
			}
			// The cell is customer data and must not reach the error.
			if err.Error() != tc.wantErr {
				t.Errorf("rowValues() error = %q, want %q", err, tc.wantErr)
			}
		})
	}
}

const testKMSKey = "projects/kp/locations/us/keyRings/r/cryptoKeys/k"

// ddlResult is the jobs.query response of a finished statement that returns
// no rows, such as DDL or DML.
const ddlResult = `{"jobComplete":true,"jobReference":{"projectId":"p","jobId":"job1"}}`

// TestExecuteSQL_WriteModeAllowed checks that any statement runs, with no
// dry run first, and that DDL returns no rows.
func TestExecuteSQL_WriteModeAllowed(t *testing.T) {
	f, got := runSQL(t, Config{WriteMode: WriteModeAllowed}, map[string]fakeResponse{
		queryPath: {body: ddlResult},
	}, map[string]any{"project_id": "p", "query": "DROP TABLE d.t"})

	want := map[string]any{"status": "SUCCESS", "rows": []any{}}
	if diff := cmp.Diff(want, roundTrip(t, got)); diff != "" {
		t.Errorf("Run() mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{queryPath}, requestKeys(f)); diff != "" {
		t.Errorf("requests mismatch (-want +got):\n%s", diff)
	}
	wantBody := decodeJSON(t, `{
		"query": "DROP TABLE d.t", "useLegacySql": false, "formatOptions": {"useInt64Timestamp": true},
		"maxResults": 50, "labels": {"adk-bigquery-tool": "execute_sql"}
	}`)
	if diff := cmp.Diff([]any{wantBody}, f.requestBodies()); diff != "" {
		t.Errorf("request bodies mismatch (-want +got):\n%s", diff)
	}
}

// TestExecuteSQL_WriteModeAllowedDryRun checks that a dry run of a write
// returns the dry run job and runs nothing.
func TestExecuteSQL_WriteModeAllowedDryRun(t *testing.T) {
	f, got := runSQL(t, Config{WriteMode: WriteModeAllowed}, map[string]fakeResponse{
		dryRunPath: {body: insertDryRun},
	}, map[string]any{"project_id": "p", "query": "INSERT INTO t VALUES (1)", "dry_run": true})

	want := map[string]any{"status": "SUCCESS", "dry_run_info": decodeJSON(t, insertDryRun)}
	if diff := cmp.Diff(want, roundTrip(t, got)); diff != "" {
		t.Errorf("Run() mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{dryRunPath}, requestKeys(f)); diff != "" {
		t.Errorf("requests mismatch (-want +got):\n%s", diff)
	}
}

// TestExecuteSQL_WriteModeBlockedIsDefault checks that WriteModeBlocked
// refuses a write like an unset WriteMode.
func TestExecuteSQL_WriteModeBlockedIsDefault(t *testing.T) {
	f, got := runSQL(t, Config{WriteMode: WriteModeBlocked}, map[string]fakeResponse{
		dryRunPath: {body: insertDryRun},
	}, map[string]any{"project_id": "p", "query": "INSERT INTO t VALUES (1)"})

	want := map[string]any{"status": "ERROR", "error_details": "Read-only mode only supports SELECT statements."}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("Run() mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{dryRunPath}, requestKeys(f)); diff != "" {
		t.Errorf("requests mismatch (-want +got):\n%s", diff)
	}
}

// TestExecuteSQL_WriteModeAllowedComputeProjectID checks that the compute
// project guardrail holds when writes are allowed.
func TestExecuteSQL_WriteModeAllowedComputeProjectID(t *testing.T) {
	f, got := runSQL(t, Config{WriteMode: WriteModeAllowed, ComputeProjectID: "compute"}, nil, map[string]any{"project_id": "p", "query": "DROP TABLE d.t"})

	if got["status"] != "ERROR" {
		t.Errorf("Run() = %v, want an ERROR result", got)
	}
	if keys := requestKeys(f); len(keys) != 0 {
		t.Errorf("requests = %v, want none", keys)
	}
}

// TestExecuteSQL_KMSKeyName checks that the key encrypts the results of a
// SELECT only, and that WriteModeAllowed dry runs a query to find out.
func TestExecuteSQL_KMSKeyName(t *testing.T) {
	encryption := map[string]any{"kmsKeyName": testKMSKey}
	tests := []struct {
		name         string
		mode         WriteMode
		dryRun       string
		wantRequests []string
		wantKey      any
	}{
		{name: "blocked select", mode: WriteModeBlocked, dryRun: selectDryRun, wantRequests: []string{dryRunPath, queryPath}, wantKey: encryption},
		{name: "allowed select", mode: WriteModeAllowed, dryRun: selectDryRun, wantRequests: []string{dryRunPath, queryPath}, wantKey: encryption},
		{name: "allowed insert", mode: WriteModeAllowed, dryRun: insertDryRun, wantRequests: []string{dryRunPath, queryPath}},
		{name: "allowed missing statement type", mode: WriteModeAllowed, dryRun: `{}`, wantRequests: []string{dryRunPath, queryPath}},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			f, got := runSQL(t, Config{WriteMode: tc.mode, KMSKeyName: testKMSKey}, map[string]fakeResponse{
				dryRunPath: {body: tc.dryRun},
				queryPath:  {body: ddlResult},
			}, map[string]any{"project_id": "p", "query": "q"})

			if got["status"] != "SUCCESS" {
				t.Fatalf("Run() = %v, want SUCCESS", got)
			}
			if diff := cmp.Diff(tc.wantRequests, requestKeys(f)); diff != "" {
				t.Errorf("requests mismatch (-want +got):\n%s", diff)
			}
			bodies := f.requestBodies()
			dryRunConfig := bodies[0].(map[string]any)["configuration"].(map[string]any)
			if _, ok := dryRunConfig["query"].(map[string]any)["destinationEncryptionConfiguration"]; ok {
				t.Errorf("dry run sets destinationEncryptionConfiguration")
			}
			gotKey := bodies[len(bodies)-1].(map[string]any)["destinationEncryptionConfiguration"]
			if diff := cmp.Diff(tc.wantKey, gotKey); diff != "" {
				t.Errorf("query destinationEncryptionConfiguration mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestExecuteSQL_WriteModeDescription checks that the description shows the
// model the statements it may run.
func TestExecuteSQL_WriteModeDescription(t *testing.T) {
	tests := []struct {
		mode WriteMode
		want string
	}{
		{mode: "", want: executeSQLDescription},
		{mode: WriteModeBlocked, want: executeSQLDescription},
		{mode: WriteModeAllowed, want: executeSQLWriteModeDescription},
		{mode: WriteModeProtected, want: executeSQLProtectedWriteModeDescription},
	}
	for _, tc := range tests {
		f := newFakeBigQuery(t, nil)
		ts := newTestToolset(t, Config{ClientOptions: f.clientOptions(), WriteMode: tc.mode})
		got := toolByName(t, ts, "execute_sql").Declaration().Description
		if got != strings.TrimRight(tc.want, "\n") {
			t.Errorf("WriteMode %q: description is not the one for that mode", tc.mode)
		}
	}
	if !strings.Contains(executeSQLWriteModeDescription, "CREATE TABLE") || strings.Contains(executeSQLDescription, "CREATE TABLE") {
		t.Errorf("only the write mode description should show a CREATE TABLE example")
	}
	if !strings.Contains(executeSQLProtectedWriteModeDescription, "CREATE TEMP TABLE") {
		t.Errorf("the protected write mode description should show a CREATE TEMP TABLE example")
	}
}

func TestNew_RejectsInvalidQueryConfig(t *testing.T) {
	tooMany := map[string]string{}
	for i := range 21 {
		tooMany[string(rune('a'+i))] = "v"
	}
	tests := []struct {
		name    string
		cfg     Config
		wantErr string
	}{
		{name: "default project outside the compute project", cfg: Config{DefaultProjectID: "a", ComputeProjectID: "b"}, wantErr: "ComputeProjectID"},
		{name: "negative row limit", cfg: Config{MaxQueryResultRows: -1}, wantErr: "MaxQueryResultRows"},
		{name: "bytes billed below the minimum", cfg: Config{MaximumBytesBilled: 10<<20 - 1}, wantErr: "MaximumBytesBilled"},
		{name: "negative bytes billed", cfg: Config{MaximumBytesBilled: -1}, wantErr: "MaximumBytesBilled"},
		{name: "too many labels", cfg: Config{JobLabels: tooMany}, wantErr: "JobLabels"},
		{name: "empty label key", cfg: Config{JobLabels: map[string]string{"": "v"}}, wantErr: "JobLabels"},
		{name: "reserved label key", cfg: Config{JobLabels: map[string]string{"adk-bigquery-tool": "v"}}, wantErr: "reserved"},
		{name: "uppercase label key", cfg: Config{JobLabels: map[string]string{"Team": "v"}}, wantErr: `key "Team"`},
		{name: "label key starting with a digit", cfg: Config{JobLabels: map[string]string{"1team": "v"}}, wantErr: `key "1team"`},
		{name: "label key starting with an underscore", cfg: Config{JobLabels: map[string]string{"_team": "v"}}, wantErr: `key "_team"`},
		{name: "label key starting with a non-ASCII digit", cfg: Config{JobLabels: map[string]string{"\u0663k": "v"}}, wantErr: "\u0663k"},
		{name: "label key with a modifier letter", cfg: Config{JobLabels: map[string]string{"\u30c1\u30fc\u30e0": "v"}}, wantErr: "\u30c1\u30fc\u30e0"},
		{name: "label key with a colon", cfg: Config{JobLabels: map[string]string{"team:": "v"}}, wantErr: `key "team:"`},
		{name: "label key too long", cfg: Config{JobLabels: map[string]string{"k" + strings.Repeat("a", 63): "v"}}, wantErr: "at most 63"},
		{name: "invalid label value", cfg: Config{JobLabels: map[string]string{"team": "Data/Eng"}}, wantErr: `value "Data/Eng"`},
		{name: "label value too long", cfg: Config{JobLabels: map[string]string{"team": strings.Repeat("a", 64)}}, wantErr: "at most 63"},
		{name: "unknown write mode", cfg: Config{WriteMode: "readonly"}, wantErr: "WriteMode"},
		{name: "uppercase write mode", cfg: Config{WriteMode: "ALLOWED"}, wantErr: "WriteMode"},
		{name: "kms key without the key", cfg: Config{KMSKeyName: "projects/p/locations/us/keyRings/r"}, wantErr: "KMSKeyName"},
		{name: "kms key with an empty segment", cfg: Config{KMSKeyName: "projects//locations/us/keyRings/r/cryptoKeys/k"}, wantErr: "KMSKeyName"},
		{name: "kms key with a trailing slash", cfg: Config{KMSKeyName: testKMSKey + "/"}, wantErr: "KMSKeyName"},
		{name: "kms key version", cfg: Config{KMSKeyName: testKMSKey + "/cryptoKeyVersions/1"}, wantErr: "KMSKeyName"},
		{name: "kms key with a prefix", cfg: Config{KMSKeyName: "x" + testKMSKey}, wantErr: "KMSKeyName"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := New(t.Context(), tc.cfg)
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("New() error = %v, want an error mentioning %q", err, tc.wantErr)
			}
		})
	}
}

func TestNew_AcceptsQueryConfigLimits(t *testing.T) {
	labels := map[string]string{
		"k" + strings.Repeat("a", 62): strings.Repeat("a", 63),
		"équipe":                      "données_1-x",
		"部署":                          "東京_2",
		"n":                           "\u0663",
		"empty":                       "",
	}
	for i := range 15 {
		labels[string(rune('a'+i))] = "v"
	}
	f := newFakeBigQuery(t, nil)
	newTestToolset(t, Config{
		ClientOptions:      f.clientOptions(),
		DefaultProjectID:   "p",
		ComputeProjectID:   "p",
		MaximumBytesBilled: 10 << 20,
		JobLabels:          labels,
		WriteMode:          WriteModeAllowed,
		KMSKeyName:         testKMSKey,
	})
}

const (
	testSessionID      = "sess1"
	testSessionDataset = "_anon"
)

// createdSession is the dry run that creates the BigQuery session id, whose
// temporary tables have ids starting with "_" + id + "_".
func createdSession(id string) string {
	return `{"configuration":{"query":{"destinationTable":{"projectId":"p","datasetId":"` + testSessionDataset + `","tableId":"_` + id + `_` + sessionTable + `"}}},"statistics":{"query":{"statementType":"CREATE_TABLE"},"sessionInfo":{"sessionId":"` + id + `"}}}`
}

// sessionDryRuns answers the dry run that creates a BigQuery session with
// testSessionID, and every other dry run with queryDryRun.
func sessionDryRuns(queryDryRun string) fakeResponse {
	return fakeResponse{bodyFor: func(body string) string {
		if strings.Contains(body, `"createSession":true`) {
			return createdSession(testSessionID)
		}
		return queryDryRun
	}}
}

// writeDryRun is the dry run of an INSERT into a table in project and dataset
// whose id has the prefix of testSessionID's temporary tables.
func writeDryRun(project, dataset string) string {
	return `{"configuration":{"query":{"destinationTable":{"projectId":"` + project + `","datasetId":"` + dataset + `","tableId":"_` + testSessionID + `_t"}}},"statistics":{"query":{"statementType":"INSERT"}}}`
}

// TestExecuteSQL_WriteModeProtectedSelect checks that a SELECT creates a
// BigQuery session, and that the dry run and the query run in it.
func TestExecuteSQL_WriteModeProtectedSelect(t *testing.T) {
	f, got := runSQL(t, Config{WriteMode: WriteModeProtected}, map[string]fakeResponse{
		dryRunPath: sessionDryRuns(selectDryRun),
		queryPath:  {body: page(oneColumn("1"), "")},
	}, map[string]any{"project_id": "p", "query": "SELECT 1 AS n"})

	want := map[string]any{"status": "SUCCESS", "rows": []any{map[string]any{"n": float64(1)}}}
	if diff := cmp.Diff(want, roundTrip(t, got)); diff != "" {
		t.Errorf("Run() mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{dryRunPath, dryRunPath, queryPath}, requestKeys(f)); diff != "" {
		t.Fatalf("requests mismatch (-want +got):\n%s", diff)
	}
	bodies := f.requestBodies()
	for i := range 2 {
		popJobID(t, bodies[i])
	}
	labels := `{"adk-bigquery-tool": "execute_sql"}`
	inSession := `[{"key": "session_id", "value": "sess1"}]`
	wantBodies := []any{
		decodeJSON(t, `{
			"jobReference": {"projectId": "p"},
			"configuration": {"dryRun": true, "labels": `+labels+`, "query": {"query": "CREATE TEMP TABLE adk_session (x INT64)", "useLegacySql": false, "createSession": true}}
		}`),
		decodeJSON(t, `{
			"jobReference": {"projectId": "p"},
			"configuration": {"dryRun": true, "labels": `+labels+`, "query": {"query": "SELECT 1 AS n", "useLegacySql": false, "connectionProperties": `+inSession+`}}
		}`),
		decodeJSON(t, `{
			"query": "SELECT 1 AS n", "useLegacySql": false, "formatOptions": {"useInt64Timestamp": true},
			"maxResults": 50, "labels": `+labels+`, "connectionProperties": `+inSession+`
		}`),
	}
	if diff := cmp.Diff(wantBodies, bodies); diff != "" {
		t.Errorf("request bodies mismatch (-want +got):\n%s", diff)
	}
}

// TestExecuteSQL_WriteModeProtectedWrites checks that a statement other than
// a SELECT runs only when its type is allowed and it writes to a temporary
// table of the session, and that a refused one is refused in a dry run too.
func TestExecuteSQL_WriteModeProtectedWrites(t *testing.T) {
	const refused = "Protected write mode only supports SELECT statements, or write operations in the anonymous dataset of a BigQuery session."
	inSession := writeDryRun("p", testSessionDataset)
	type testCase struct {
		name    string
		dryRun  string
		wantRun bool
	}
	tests := []testCase{
		{name: "other dataset", dryRun: writeDryRun("p", "d")},
		{name: "session dataset id in another project", dryRun: writeDryRun("other", testSessionDataset)},
		{name: "temp table of another session", dryRun: strings.Replace(inSession, "_sess1_t", "_sess2_t", 1)},
		{name: "table that is not temporary in the session dataset", dryRun: strings.Replace(inSession, "_sess1_t", "t", 1)},
		{name: "script without destination", dryRun: `{"statistics":{"query":{"statementType":"SCRIPT"}}}`},
		{name: "empty dry run", dryRun: `{}`},
		{name: "missing statement type", dryRun: strings.Replace(inSession, `"statementType":"INSERT"`, "", 1)},
	}
	for _, typ := range []string{
		"ALTER_MODEL", "ALTER_TABLE", "CREATE_MODEL", "CREATE_TABLE", "CREATE_TABLE_AS_SELECT", "DELETE",
		"DROP_MODEL", "DROP_TABLE", "INSERT", "MERGE", "TRUNCATE_TABLE", "UPDATE",
	} {
		tests = append(tests, testCase{name: typ, dryRun: strings.Replace(inSession, "INSERT", typ, 1), wantRun: true})
	}
	for _, typ := range []string{
		"CALL", "CREATE_EXTERNAL_TABLE", "CREATE_MATERIALIZED_VIEW", "CREATE_SNAPSHOT_TABLE", "EXPORT_DATA",
		"EXPORT_METADATA", "EXPORT_MODEL", "LOAD_DATA", "SCRIPT",
	} {
		tests = append(tests, testCase{name: typ, dryRun: strings.Replace(inSession, "INSERT", typ, 1)})
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			f, got := runSQL(t, Config{WriteMode: WriteModeProtected}, map[string]fakeResponse{
				dryRunPath: sessionDryRuns(tc.dryRun),
				queryPath:  {body: ddlResult},
			}, map[string]any{"project_id": "p", "query": "q"})

			want := map[string]any{"status": "ERROR", "error_details": refused}
			wantRequests := []string{dryRunPath, dryRunPath}
			if tc.wantRun {
				want = map[string]any{"status": "SUCCESS", "rows": []any{}}
				wantRequests = append(wantRequests, queryPath)
			}
			if diff := cmp.Diff(want, roundTrip(t, got)); diff != "" {
				t.Errorf("Run() mismatch (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(wantRequests, requestKeys(f)); diff != "" {
				t.Errorf("requests mismatch (-want +got):\n%s", diff)
			}
			if tc.wantRun {
				return
			}
			_, got = runSQL(t, Config{WriteMode: WriteModeProtected}, map[string]fakeResponse{
				dryRunPath: sessionDryRuns(tc.dryRun),
			}, map[string]any{"project_id": "p", "query": "q", "dry_run": true})
			if diff := cmp.Diff(want, roundTrip(t, got)); diff != "" {
				t.Errorf("Run() with dry_run mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestExecuteSQL_WriteModeProtectedDryRun checks that a dry run returns the
// dry run job made in the session and runs nothing.
func TestExecuteSQL_WriteModeProtectedDryRun(t *testing.T) {
	dryRun := writeDryRun("p", testSessionDataset)
	f, got := runSQL(t, Config{WriteMode: WriteModeProtected}, map[string]fakeResponse{
		dryRunPath: sessionDryRuns(dryRun),
	}, map[string]any{"project_id": "p", "query": "q", "dry_run": true})

	want := map[string]any{"status": "SUCCESS", "dry_run_info": decodeJSON(t, dryRun)}
	if diff := cmp.Diff(want, roundTrip(t, got)); diff != "" {
		t.Errorf("Run() mismatch (-want +got):\n%s", diff)
	}
	if diff := cmp.Diff([]string{dryRunPath, dryRunPath}, requestKeys(f)); diff != "" {
		t.Errorf("requests mismatch (-want +got):\n%s", diff)
	}
}

// TestExecuteSQL_WriteModeProtectedReusesSession checks that the calls of
// one ADK session in one project share a BigQuery session, and that another
// ADK session, user, app or project gets its own.
func TestExecuteSQL_WriteModeProtectedReusesSession(t *testing.T) {
	created := 0
	dryRuns := fakeResponse{bodyFor: func(body string) string {
		if strings.Contains(body, `"createSession":true`) {
			created++
			return createdSession("sess" + strconv.Itoa(created))
		}
		return selectDryRun
	}}
	f := newFakeBigQuery(t, map[string]fakeResponse{
		dryRunPath:                             dryRuns,
		"POST /bigquery/v2/projects/q/jobs":    dryRuns,
		queryPath:                              {body: ddlResult},
		"POST /bigquery/v2/projects/q/queries": {body: ddlResult},
	})
	tl := toolByName(t, newTestToolset(t, Config{ClientOptions: f.clientOptions(), WriteMode: WriteModeProtected}), "execute_sql")
	first := newSessionToolContext(t, "app", "user", "s1")
	calls := []struct {
		ctx       agent.Context
		project   string
		wantInSes string
	}{
		{ctx: first, project: "p", wantInSes: "sess1"},
		{ctx: first, project: "p", wantInSes: "sess1"},
		{ctx: newSessionToolContext(t, "app", "user", "s2"), project: "p", wantInSes: "sess2"},
		{ctx: first, project: "q", wantInSes: "sess3"},
		{ctx: newSessionToolContext(t, "app", "other", "s1"), project: "p", wantInSes: "sess4"},
		{ctx: newSessionToolContext(t, "other", "user", "s1"), project: "p", wantInSes: "sess5"},
		{ctx: first, project: "p", wantInSes: "sess1"},
	}
	for i, c := range calls {
		got, err := tl.Run(c.ctx, map[string]any{"project_id": c.project, "query": "SELECT 1"})
		if err != nil || got["status"] != "SUCCESS" {
			t.Fatalf("call %d: Run() = %v, %v, want SUCCESS", i, got, err)
		}
		bodies := f.requestBodies()
		props := bodies[len(bodies)-1].(map[string]any)["connectionProperties"]
		want := []any{map[string]any{"key": "session_id", "value": c.wantInSes}}
		if diff := cmp.Diff(want, props); diff != "" {
			t.Errorf("call %d: query connectionProperties mismatch (-want +got):\n%s", i, diff)
		}
	}
	if created != 5 {
		t.Errorf("created %d BigQuery sessions, want 5", created)
	}
}

// TestExecuteSQL_WriteModeProtectedConcurrentCalls checks that concurrent
// first calls of one ADK session all run in the same BigQuery session, one at
// a time, since BigQuery rejects concurrent queries in a session.
func TestExecuteSQL_WriteModeProtectedConcurrentCalls(t *testing.T) {
	var created, running atomic.Int32
	f := newFakeBigQuery(t, map[string]fakeResponse{
		dryRunPath: {bodyFor: func(body string) string {
			if strings.Contains(body, `"createSession":true`) {
				return createdSession("sess" + strconv.Itoa(int(created.Add(1))))
			}
			return selectDryRun
		}},
		queryPath: {bodyFor: func(string) string {
			if n := running.Add(1); n != 1 {
				t.Errorf("%d queries run in the session at once, want 1", n)
			}
			// Long enough for the other calls to overlap if nothing stops them.
			time.Sleep(10 * time.Millisecond)
			running.Add(-1)
			return ddlResult
		}},
	})
	tl := toolByName(t, newTestToolset(t, Config{ClientOptions: f.clientOptions(), WriteMode: WriteModeProtected}), "execute_sql")
	ctx := newToolContext(t, t.Context(), nil)
	const calls = 8
	var wg sync.WaitGroup
	for range calls {
		wg.Go(func() {
			if got, err := tl.Run(ctx, map[string]any{"project_id": "p", "query": "SELECT 1"}); err != nil || got["status"] != "SUCCESS" {
				t.Errorf("Run() = %v, %v, want SUCCESS", got, err)
			}
		})
	}
	wg.Wait()
	if got := created.Load(); got != 1 {
		t.Errorf("created %d BigQuery sessions, want 1", got)
	}
	inSession := 0
	sessions := map[any]bool{}
	for _, b := range f.requestBodies() {
		if props, ok := b.(map[string]any)["connectionProperties"]; ok {
			inSession++
			sessions[props.([]any)[0].(map[string]any)["value"]] = true
		}
	}
	if len(sessions) != 1 {
		t.Errorf("queries ran in BigQuery sessions %v, want one", sessions)
	}
	if inSession != calls {
		t.Errorf("%d queries ran in a session, want %d", inSession, calls)
	}
}

// TestExecuteSQL_WriteModeProtectedSessionErrors checks that a failure to
// create the session is returned to the model, runs nothing else, and is not
// remembered.
func TestExecuteSQL_WriteModeProtectedSessionErrors(t *testing.T) {
	tests := []struct {
		name    string
		resp    fakeResponse
		wantErr string
	}{
		{name: "api error", resp: fakeResponse{status: http.StatusForbidden, body: `{"error":{"code":403,"message":"Access Denied"}}`}, wantErr: "Access Denied"},
		{name: "no session id", resp: fakeResponse{body: strings.Replace(createdSession("sess1"), `"sessionId":"sess1"`, "", 1)}, wantErr: "did not return the session"},
		{name: "no project", resp: fakeResponse{body: strings.Replace(createdSession("sess1"), `"projectId":"p",`, "", 1)}, wantErr: "did not return the session"},
		{name: "no dataset", resp: fakeResponse{body: strings.Replace(createdSession("sess1"), `"datasetId":"_anon",`, "", 1)}, wantErr: "did not return the session"},
		{name: "no table prefix", resp: fakeResponse{body: strings.Replace(createdSession("sess1"), "_sess1_", "", 1)}, wantErr: "did not return the session"},
		{name: "another table", resp: fakeResponse{body: strings.Replace(createdSession("sess1"), sessionTable, "anon1", 1)}, wantErr: "did not return the session"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			f := newFakeBigQuery(t, map[string]fakeResponse{dryRunPath: tc.resp})
			tl := toolByName(t, newTestToolset(t, Config{ClientOptions: f.clientOptions(), WriteMode: WriteModeProtected}), "execute_sql")
			ctx := newToolContext(t, t.Context(), nil)
			for range 2 {
				got, err := tl.Run(ctx, map[string]any{"project_id": "p", "query": "SELECT 1"})
				if err != nil {
					t.Fatalf("Run() error = %v", err)
				}
				details, _ := got["error_details"].(string)
				if got["status"] != "ERROR" || !strings.Contains(details, tc.wantErr) {
					t.Errorf("Run() = %v, want an ERROR result containing %q", got, tc.wantErr)
				}
			}
			if diff := cmp.Diff([]string{dryRunPath, dryRunPath}, requestKeys(f)); diff != "" {
				t.Errorf("requests mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestExecuteSQL_WriteModeProtectedComputeProjectID checks that a query in
// a project the tool may not use creates no session.
func TestExecuteSQL_WriteModeProtectedComputeProjectID(t *testing.T) {
	f, got := runSQL(t, Config{WriteMode: WriteModeProtected, ComputeProjectID: "compute"}, nil, map[string]any{"project_id": "p", "query": "SELECT 1"})

	if got["status"] != "ERROR" {
		t.Errorf("Run() = %v, want an ERROR result", got)
	}
	if keys := requestKeys(f); len(keys) != 0 {
		t.Errorf("requests = %v, want none", keys)
	}
}

// TestExecuteSQL_WriteModeProtectedKMSKeyName checks that the key encrypts
// the results of a SELECT in the session, and not a write.
func TestExecuteSQL_WriteModeProtectedKMSKeyName(t *testing.T) {
	tests := []struct {
		name    string
		dryRun  string
		wantKey any
	}{
		{name: "select", dryRun: selectDryRun, wantKey: map[string]any{"kmsKeyName": testKMSKey}},
		{name: "write", dryRun: writeDryRun("p", testSessionDataset)},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			f, got := runSQL(t, Config{WriteMode: WriteModeProtected, KMSKeyName: testKMSKey}, map[string]fakeResponse{
				dryRunPath: sessionDryRuns(tc.dryRun),
				queryPath:  {body: ddlResult},
			}, map[string]any{"project_id": "p", "query": "q"})

			if got["status"] != "SUCCESS" {
				t.Fatalf("Run() = %v, want SUCCESS", got)
			}
			bodies := f.requestBodies()
			for i, b := range bodies[:2] {
				if _, ok := b.(map[string]any)["configuration"].(map[string]any)["query"].(map[string]any)["destinationEncryptionConfiguration"]; ok {
					t.Errorf("dry run %d sets destinationEncryptionConfiguration", i)
				}
			}
			gotKey := bodies[2].(map[string]any)["destinationEncryptionConfiguration"]
			if diff := cmp.Diff(tc.wantKey, gotKey); diff != "" {
				t.Errorf("query destinationEncryptionConfiguration mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// TestSessionCache checks that the oldest session is forgotten past
// maxRememberedSessions, and that a session added second for a key loses to
// the first.
func TestSessionCache(t *testing.T) {
	var c sessionCache
	key := func(i int) sessionKey {
		return sessionKey{app: "app", user: "user", session: strconv.Itoa(i), project: "p"}
	}
	first := &bqSession{id: "first"}
	if got := c.add(key(0), first); got != first {
		t.Errorf("add() = %v, want the session added", got)
	}
	if got := c.add(key(0), &bqSession{id: "second"}); got != first {
		t.Errorf("add() of a known key = %v, want the first session", got)
	}
	for i := 1; i <= maxRememberedSessions; i++ {
		c.add(key(i), &bqSession{id: strconv.Itoa(i)})
	}
	if got := c.get(key(0)); got != nil {
		t.Errorf("get() of the oldest key = %v, want nil after %d newer sessions", got, maxRememberedSessions)
	}
	for _, i := range []int{1, maxRememberedSessions} {
		if got := c.get(key(i)); got == nil || got.id != strconv.Itoa(i) {
			t.Errorf("get(key(%d)) = %v, want session %d", i, got, i)
		}
	}
	if len(c.sessions) != maxRememberedSessions || len(c.order) != maxRememberedSessions {
		t.Errorf("cache holds %d sessions and %d keys, want %d", len(c.sessions), len(c.order), maxRememberedSessions)
	}
}

// TestSessionCacheRecency checks that using a session keeps it from being
// evicted first.
func TestSessionCacheRecency(t *testing.T) {
	var c sessionCache
	key := func(i int) sessionKey {
		return sessionKey{app: "app", user: "user", session: strconv.Itoa(i), project: "p"}
	}
	for i := range maxRememberedSessions {
		c.add(key(i), &bqSession{id: strconv.Itoa(i)})
	}
	c.get(key(0))
	c.add(key(maxRememberedSessions), &bqSession{})
	if c.get(key(0)) == nil {
		t.Error("get() of a recently used key = nil, want its session")
	}
	if got := c.get(key(1)); got != nil {
		t.Errorf("get() of the least recently used key = %v, want nil", got)
	}
}

// TestSessionCacheExpiry checks that a session is forgotten before BigQuery
// ends it for being idle or old, and that only a query run in it, not a
// lookup, resets the idle time.
func TestSessionCacheExpiry(t *testing.T) {
	k := sessionKey{app: "app", user: "user", session: "s", project: "p"}
	tests := []struct {
		name  string
		steps []time.Duration
		// lookupOnly skips the touch after each lookup, as when the query
		// fails.
		lookupOnly bool
		want       bool
	}{
		{name: "used within idle limit", steps: []time.Duration{sessionIdleLimit - time.Minute}, want: true},
		{name: "idle too long", steps: []time.Duration{sessionIdleLimit}},
		{name: "each query resets idle time", steps: []time.Duration{sessionIdleLimit - time.Minute, sessionIdleLimit - time.Minute}, want: true},
		{name: "lookups do not reset idle time", steps: []time.Duration{sessionIdleLimit - time.Minute, time.Minute}, lookupOnly: true},
		{name: "too old despite use", steps: slices.Repeat([]time.Duration{20 * time.Hour}, 9)},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			now := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
			c := sessionCache{now: func() time.Time { return now }}
			c.add(k, &bqSession{id: "s"})
			var got *bqSession
			for _, d := range tc.steps {
				now = now.Add(d)
				got = c.get(k)
				if got != nil && !tc.lookupOnly {
					c.touch(k, got)
				}
			}
			if (got != nil) != tc.want {
				t.Errorf("get() = %v, want a session: %t", got, tc.want)
			}
			if !tc.want && (len(c.sessions) != 0 || len(c.order) != 0) {
				t.Errorf("cache holds %d sessions and %d keys after expiry, want none", len(c.sessions), len(c.order))
			}
		})
	}
}

// TestSessionCacheTouchReplaced checks that a query that ran in a session
// since replaced for its key does not reset the idle time of the new one.
func TestSessionCacheTouchReplaced(t *testing.T) {
	k := sessionKey{app: "app", user: "user", session: "s", project: "p"}
	now := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	c := sessionCache{now: func() time.Time { return now }}
	old := c.add(k, &bqSession{id: "old"})
	now = now.Add(sessionIdleLimit)
	c.get(k)
	c.add(k, &bqSession{id: "new"})
	now = now.Add(sessionIdleLimit - time.Minute)
	c.touch(k, old)
	now = now.Add(time.Minute)
	if got := c.get(k); got != nil {
		t.Errorf("get() = %v, want nil: touching the replaced session reset the new one", got)
	}
}

// TestExecuteSQL_WriteModeProtectedFailedQueryIdle checks that only a
// successful query keeps a BigQuery session from going idle, so one that
// BigQuery ended early is replaced after the idle limit.
func TestExecuteSQL_WriteModeProtectedFailedQueryIdle(t *testing.T) {
	for _, tc := range []struct {
		name        string
		query       string
		wantCreated int
	}{
		{name: "successful query", query: "SELECT 1", wantCreated: 1},
		{name: "failed query", query: "SELECT fail", wantCreated: 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			created := 0
			dryRuns := fakeResponse{bodyFor: func(body string) string {
				if strings.Contains(body, `"createSession":true`) {
					created++
					return createdSession("sess" + strconv.Itoa(created))
				}
				return selectDryRun
			}}
			queries := fakeResponse{bodyFor: func(body string) string {
				if strings.Contains(body, "fail") {
					return `{"jobComplete":false}`
				}
				return ddlResult
			}}
			f := newFakeBigQuery(t, map[string]fakeResponse{dryRunPath: dryRuns, queryPath: queries})
			cfg := Config{ClientOptions: f.clientOptions(), WriteMode: WriteModeProtected}
			c, err := newClient(t.Context(), cfg)
			if err != nil {
				t.Fatalf("newClient() error = %v", err)
			}
			now := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
			b := &bigQuery{client: c, maxRows: defaultMaxQueryResultRows, writeMode: WriteModeProtected, sessions: sessionCache{now: func() time.Time { return now }}}
			ctx := newToolContext(t, t.Context(), nil)

			if _, err := b.executeSQL(ctx, executeSQLArgs{ProjectID: "p", Query: "SELECT 1"}); err != nil {
				t.Fatalf("first executeSQL() error = %v", err)
			}
			now = now.Add(sessionIdleLimit - time.Minute)
			_, err = b.executeSQL(ctx, executeSQLArgs{ProjectID: "p", Query: tc.query})
			if (err != nil) != (tc.query != "SELECT 1") {
				t.Fatalf("second executeSQL() error = %v", err)
			}
			now = now.Add(time.Minute)
			if _, err := b.executeSQL(ctx, executeSQLArgs{ProjectID: "p", Query: "SELECT 1"}); err != nil {
				t.Fatalf("third executeSQL() error = %v", err)
			}
			if created != tc.wantCreated {
				t.Errorf("created %d BigQuery sessions, want %d", created, tc.wantCreated)
			}
		})
	}
}

// doneSignalContext closes waiting the first time Done is called. The cache
// checks ctx.Done only after joining a creation, so a test that waits on
// waiting knows the caller has joined.
type doneSignalContext struct {
	context.Context
	once    sync.Once
	waiting chan struct{}
}

func newDoneSignalContext(parent context.Context) *doneSignalContext {
	return &doneSignalContext{Context: parent, waiting: make(chan struct{})}
}

func (c *doneSignalContext) Done() <-chan struct{} {
	c.once.Do(func() { close(c.waiting) })
	return c.Context.Done()
}

// TestExecuteSQL_WriteModeProtectedConcurrentFirstCallsCreateOneSession checks
// that concurrent first execute_sql calls of one ADK session create one
// BigQuery session. The first create-session dry run waits for the second
// caller to join before returning.
func TestExecuteSQL_WriteModeProtectedConcurrentFirstCallsCreateOneSession(t *testing.T) {
	var created atomic.Int32
	started, release := make(chan struct{}), make(chan struct{})
	f := newFakeBigQuery(t, map[string]fakeResponse{
		dryRunPath: {bodyFor: func(body string) string {
			if !strings.Contains(body, `"createSession":true`) {
				return selectDryRun
			}
			n := created.Add(1)
			if n == 1 {
				close(started)
				<-release
			}
			return createdSession("sess" + strconv.Itoa(int(n)))
		}},
		queryPath: {body: ddlResult},
	})
	tl := toolByName(t, newTestToolset(t, Config{ClientOptions: f.clientOptions(), WriteMode: WriteModeProtected}), "execute_sql")

	// The first caller starts the creation; the second joins its cr.
	waiting := newDoneSignalContext(t.Context())
	first, second := sameSessionContexts(t, t.Context(), waiting)
	firstDone := make(chan struct {
		got map[string]any
		err error
	}, 1)
	go func() {
		got, err := tl.Run(first, map[string]any{"project_id": "p", "query": "SELECT 1"})
		firstDone <- struct {
			got map[string]any
			err error
		}{got, err}
	}()
	<-started
	secondDone := make(chan struct {
		got map[string]any
		err error
	}, 1)
	go func() {
		got, err := tl.Run(second, map[string]any{"project_id": "p", "query": "SELECT 1"})
		secondDone <- struct {
			got map[string]any
			err error
		}{got, err}
	}()
	<-waiting.waiting
	close(release)
	for _, done := range []chan struct {
		got map[string]any
		err error
	}{firstDone, secondDone} {
		got := <-done
		if got.err != nil || got.got["status"] != "SUCCESS" {
			t.Errorf("Run() = %v, %v, want SUCCESS", got.got, got.err)
		}
	}
	if got := created.Load(); got != 1 {
		t.Errorf("created %d BigQuery sessions for one ADK session, want 1", got)
	}
}

// newToolContextInSession returns a tool context in sess with caller context
// ctx.
func newToolContextInSession(t *testing.T, ctx context.Context, sess session.Session) agent.Context {
	t.Helper()
	invCtx := icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{Session: sess})
	return agent.NewToolContext(invCtx, "call-2", &session.EventActions{}, nil)
}

// sameSessionContexts returns two tool contexts in one new ADK session, one
// with context base and one with context other.
func sameSessionContexts(t *testing.T, base, other context.Context) (agent.Context, agent.Context) {
	t.Helper()
	created, err := session.InMemoryService().Create(base, &session.CreateRequest{AppName: "app", UserID: "user"})
	if err != nil {
		t.Fatalf("session Create() error = %v", err)
	}
	return newToolContextInSession(t, base, created.Session), newToolContextInSession(t, other, created.Session)
}

// TestExecuteSQL_WriteModeProtectedCanceledLeaderDoesNotFailWaiters checks
// that a live concurrent first caller still gets a session when the caller
// that started the creation is canceled.
func TestExecuteSQL_WriteModeProtectedCanceledLeaderDoesNotFailWaiters(t *testing.T) {
	var created atomic.Int32
	entered := make(chan struct{})
	release := make(chan struct{})
	f := newFakeBigQuery(t, map[string]fakeResponse{
		dryRunPath: {bodyFor: func(body string) string {
			if !strings.Contains(body, `"createSession":true`) {
				return selectDryRun
			}
			n := created.Add(1)
			if n == 1 {
				close(entered)
				<-release
			}
			return createdSession("sess" + strconv.Itoa(int(n)))
		}},
		queryPath: {body: ddlResult},
	})
	t.Cleanup(func() { close(release) })
	tl := toolByName(t, newTestToolset(t, Config{ClientOptions: f.clientOptions(), WriteMode: WriteModeProtected}), "execute_sql")

	leaderCtx, cancelLeader := context.WithCancel(t.Context())
	waiting := newDoneSignalContext(t.Context())
	leader, waiter := sameSessionContexts(t, leaderCtx, waiting)
	leaderErr := make(chan error, 1)
	go func() {
		_, err := tl.Run(leader, map[string]any{"project_id": "p", "query": "SELECT 1"})
		leaderErr <- err
	}()
	<-entered

	type runResult struct {
		got map[string]any
		err error
	}
	waiterDone := make(chan runResult, 1)
	go func() {
		got, err := tl.Run(waiter, map[string]any{"project_id": "p", "query": "SELECT 1"})
		waiterDone <- runResult{got, err}
	}()
	<-waiting.waiting
	cancelLeader()
	if err := <-leaderErr; !errors.Is(err, context.Canceled) {
		t.Fatalf("leader Run() error = %v, want context.Canceled", err)
	}
	got := <-waiterDone
	if got.err != nil || got.got["status"] != "SUCCESS" {
		t.Fatalf("waiter Run() = %v, %v, want SUCCESS", got.got, got.err)
	}
	if n := created.Load(); n != 2 {
		t.Errorf("created %d BigQuery sessions, want 2 (the canceled create and the retry)", n)
	}
}

// TestExecuteSQL_WriteModeProtectedCanceledWaiterReturnsPromptly checks that a
// waiter whose own context ends returns at once while the leader's creation
// carries on.
func TestExecuteSQL_WriteModeProtectedCanceledWaiterReturnsPromptly(t *testing.T) {
	var created atomic.Int32
	entered := make(chan struct{})
	release := make(chan struct{})
	f := newFakeBigQuery(t, map[string]fakeResponse{
		dryRunPath: {bodyFor: func(body string) string {
			if !strings.Contains(body, `"createSession":true`) {
				return selectDryRun
			}
			if created.Add(1) == 1 {
				close(entered)
				<-release
			}
			return createdSession("sess1")
		}},
		queryPath: {body: ddlResult},
	})
	tl := toolByName(t, newTestToolset(t, Config{ClientOptions: f.clientOptions(), WriteMode: WriteModeProtected}), "execute_sql")
	waiterCtx, cancelWaiter := context.WithCancel(t.Context())
	waiting := newDoneSignalContext(waiterCtx)
	leader, waiter := sameSessionContexts(t, t.Context(), waiting)
	type runResult struct {
		got map[string]any
		err error
	}
	var releaseOnce sync.Once
	releaseGate := func() { releaseOnce.Do(func() { close(release) }) }
	t.Cleanup(releaseGate)

	leaderDone := make(chan runResult, 1)
	go func() {
		got, err := tl.Run(leader, map[string]any{"project_id": "p", "query": "SELECT 1"})
		leaderDone <- runResult{got, err}
	}()
	<-entered

	waiterErr := make(chan error, 1)
	go func() {
		_, err := tl.Run(waiter, map[string]any{"project_id": "p", "query": "SELECT 1"})
		waiterErr <- err
	}()
	<-waiting.waiting
	cancelWaiter()
	select {
	case err := <-waiterErr:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("waiter Run() error = %v, want context.Canceled", err)
		}
	case <-time.After(time.Second):
		releaseGate()
		t.Fatal("waiter did not return after its context was canceled")
	}

	releaseGate()
	got := <-leaderDone
	if got.err != nil || got.got["status"] != "SUCCESS" {
		t.Fatalf("leader Run() = %v, %v, want SUCCESS", got.got, got.err)
	}
}

// panicOnceCreateTransport panics on the first request it sees, standing in
// for a caller-supplied transport that panics during session creation.
type panicOnceCreateTransport struct {
	calls atomic.Int32
	base  http.RoundTripper
}

func (t *panicOnceCreateTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if t.calls.Add(1) == 1 {
		panic("transport panic during createSession")
	}
	return t.base.RoundTrip(req)
}

// TestExecuteSQL_WriteModeProtectedPanicDuringCreationRecovered checks that a
// panic while creating a session is recovered by the tool call and does not
// stop the next call from creating a session.
func TestExecuteSQL_WriteModeProtectedPanicDuringCreationRecovered(t *testing.T) {
	f := newFakeBigQuery(t, map[string]fakeResponse{
		dryRunPath: sessionDryRuns(selectDryRun),
		queryPath:  {body: ddlResult},
	})
	transport := &panicOnceCreateTransport{base: http.DefaultTransport}
	ts := newTestToolset(t, Config{
		ClientOptions: []option.ClientOption{
			option.WithEndpoint(f.server.URL + "/bigquery/v2/"),
			option.WithoutAuthentication(),
			option.WithHTTPClient(&http.Client{Transport: transport}),
		},
		WriteMode: WriteModeProtected,
	})
	tl := toolByName(t, ts, "execute_sql")
	ctx := newToolContext(t, t.Context(), nil)

	_, err := tl.Run(ctx, map[string]any{"project_id": "p", "query": "SELECT 1"})
	if err == nil || !strings.Contains(err.Error(), "transport panic during createSession") {
		t.Fatalf("Run() error = %v, want the recovered transport panic", err)
	}
	got, err := tl.Run(ctx, map[string]any{"project_id": "p", "query": "SELECT 1"})
	if err != nil || got["status"] != "SUCCESS" {
		t.Fatalf("Run() after panic = %v, %v, want SUCCESS", got, err)
	}
}

// TestExecuteSQL_WriteModeProtectedFailedCreationSharedWithWaiters checks that
// a failed create is shared with the callers waiting on it rather than each
// one starting its own create.
func TestExecuteSQL_WriteModeProtectedFailedCreationSharedWithWaiters(t *testing.T) {
	var created atomic.Int32
	entered := make(chan struct{})
	release := make(chan struct{})
	var releaseOnce sync.Once
	releaseGate := func() { releaseOnce.Do(func() { close(release) }) }
	t.Cleanup(releaseGate)
	f := newFakeBigQuery(t, map[string]fakeResponse{
		dryRunPath: {status: http.StatusForbidden, bodyFor: func(body string) string {
			if !strings.Contains(body, `"createSession":true`) {
				return selectDryRun
			}
			if created.Add(1) == 1 {
				close(entered)
				<-release
			}
			return `{"error":{"code":403,"message":"access denied"}}`
		}},
		queryPath: {body: ddlResult},
	})
	tl := toolByName(t, newTestToolset(t, Config{ClientOptions: f.clientOptions(), WriteMode: WriteModeProtected}), "execute_sql")

	waiting := newDoneSignalContext(t.Context())
	leader, waiter := sameSessionContexts(t, t.Context(), waiting)
	type runResult struct {
		got map[string]any
		err error
	}
	leaderDone := make(chan runResult, 1)
	go func() {
		got, err := tl.Run(leader, map[string]any{"project_id": "p", "query": "SELECT 1"})
		leaderDone <- runResult{got, err}
	}()
	<-entered

	waiterDone := make(chan runResult, 1)
	go func() {
		got, err := tl.Run(waiter, map[string]any{"project_id": "p", "query": "SELECT 1"})
		waiterDone <- runResult{got, err}
	}()
	<-waiting.waiting
	releaseGate()

	for _, done := range []chan runResult{leaderDone, waiterDone} {
		got := <-done
		if got.err != nil || got.got["status"] != "ERROR" {
			t.Errorf("Run() = %v, %v, want an ERROR result", got.got, got.err)
		}
		if details, _ := got.got["error_details"].(string); !strings.Contains(details, "access denied") {
			t.Errorf("error_details = %q, want the create failure", details)
		}
	}
	if n := created.Load(); n != 1 {
		t.Errorf("created %d BigQuery sessions, want 1", n)
	}
}
