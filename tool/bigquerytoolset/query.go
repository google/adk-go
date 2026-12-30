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
	"crypto/rand"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"net/url"
	"strconv"
	"strings"

	"google.golang.org/api/googleapi"

	"google.golang.org/adk/v2/agent"
)

const executeSQLName = "execute_sql"

type executeSQLArgs struct {
	ProjectID string `json:"project_id"`
	Query     string `json:"query"`
	DryRun    bool   `json:"dry_run,omitempty"`
}

// sqlCall is a query to run for the tool named tool.
type sqlCall struct {
	tool      string
	projectID string
	query     string
	dryRun    bool
	// subquery is a query the model wrote that query embeds. It has to be a
	// SELECT on its own, so that it cannot close the expression it is in.
	subquery string
}

// executeSQL runs a query, as adk-python's execute_sql does. With
// WriteModeBlocked a dry run first finds the statement type, and anything but
// a SELECT is refused. With WriteModeProtected the dry run and the query run
// in the BigQuery session of the call's ADK session, and a statement that is
// not a SELECT is refused unless it writes to a temporary table or model of
// that session. With WriteModeAllowed the query runs without a dry run, unless
// a KMS key needs the statement type.
func (b *bigQuery) executeSQL(ctx agent.Context, args executeSQLArgs) (any, error) {
	return b.runSQL(ctx, sqlCall{tool: executeSQLName, projectID: args.ProjectID, query: args.Query, dryRun: args.DryRun})
}

// runSQL runs the query of any tool the way executeSQL describes.
func (b *bigQuery) runSQL(ctx agent.Context, call sqlCall) (any, error) {
	projectID := b.project(call.projectID)
	project, err := pathSegment("project_id", projectID)
	if err != nil {
		return nil, err
	}
	if b.computeProjectID != "" && projectID != b.computeProjectID {
		return errorDetails(fmt.Sprintf("Cannot execute query in the project %s, as the tool is restricted to execute queries only in the project %s.", projectID, b.computeProjectID)), nil
	}

	var session *bqSession
	if b.writeMode == WriteModeProtected {
		session, err = b.session(ctx, call.tool, project, projectID)
		if err != nil {
			return nil, err
		}
		session.mu.Lock()
		defer session.mu.Unlock()
	}
	if call.subquery != "" {
		job, err := b.dryRun(ctx, call.tool, project, projectID, call.subquery, session.queryOptions())
		if err != nil {
			if apiErr, ok := errors.AsType[*googleapi.Error](err); ok && (apiErr.Code == http.StatusBadRequest || apiErr.Code == http.StatusNotFound) {
				return nil, fmt.Errorf("invalid subquery: %w", err)
			}
			return nil, err
		}
		if statementType(job) != "SELECT" {
			return errorDetails("Subquery must be a SELECT statement."), nil
		}
	}
	var job map[string]any
	if b.writeMode != WriteModeAllowed || call.dryRun || b.kmsKeyName != "" {
		job, err = b.dryRun(ctx, call.tool, project, projectID, call.query, session.queryOptions())
		if err != nil {
			return nil, err
		}
		if statementType(job) != "SELECT" {
			switch {
			case session != nil && (!allowedInSession[statementType(job)] || !session.owns(destinationTable(job))):
				return errorDetails("Protected write mode only supports SELECT statements, or write operations in the anonymous dataset of a BigQuery session."), nil
			case b.writeMode == "" || b.writeMode == WriteModeBlocked:
				return errorDetails("Read-only mode only supports SELECT statements."), nil
			}
		}
		if call.dryRun {
			return map[string]any{"status": "SUCCESS", "dry_run_info": job}, nil
		}
	}

	// BigQuery rejects a job-level key for DDL, DML and scripts.
	var kmsKeyName string
	if statementType(job) == "SELECT" {
		kmsKeyName = b.kmsKeyName
	}
	rows, truncated, err := b.query(ctx, call.tool, project, call.query, kmsKeyName, session.queryOptions())
	if err != nil {
		return nil, err
	}
	if session != nil {
		b.sessions.touch(sessionKeyOf(ctx, projectID), session)
	}
	result := map[string]any{"status": "SUCCESS", "rows": rows}
	if truncated {
		result["result_is_likely_truncated"] = true
	}
	return result, nil
}

// allowedInSession are the statement types, besides SELECT, that protected
// write mode runs on the session's temporary tables and models. Others, such
// as scripts and exports, can reach outside the session.
var allowedInSession = map[string]bool{
	"ALTER_MODEL":            true,
	"ALTER_TABLE":            true,
	"CREATE_MODEL":           true,
	"CREATE_TABLE":           true,
	"CREATE_TABLE_AS_SELECT": true,
	"DELETE":                 true,
	"DROP_MODEL":             true,
	"DROP_TABLE":             true,
	"INSERT":                 true,
	"MERGE":                  true,
	"TRUNCATE_TABLE":         true,
	"UPDATE":                 true,
}

// jobLabels returns Config.JobLabels with the labels adk-python adds to
// attribute a job to the tool and the application.
func (b *bigQuery) jobLabels(toolName string) map[string]string {
	labels := maps.Clone(b.labels)
	if labels == nil {
		labels = map[string]string{}
	}
	labels[reservedLabelPrefix+"tool"] = toolName
	if b.applicationName != "" {
		labels[reservedLabelPrefix+"application-name"] = labelValue(b.applicationName)
	}
	return labels
}

// labelValue turns s, which Config validation keeps to ASCII, into a valid
// job label value: lowercase letters, digits, '_' and '-', at most 63
// characters. Other characters become '_'. BigQuery rejects the whole job
// for an invalid label value, so a name like "MyAgent/1.0" would otherwise
// fail every query.
func labelValue(s string) string {
	b := []byte(strings.ToLower(s))
	for i, c := range b {
		if (c < 'a' || c > 'z') && (c < '0' || c > '9') && c != '_' && c != '-' {
			b[i] = '_'
		}
	}
	if len(b) > maxLabelLen {
		b = b[:maxLabelLen]
	}
	return string(b)
}

// dryRun validates query without running it and returns the dry run job as
// the REST API sent it. options are added to the job's query configuration.
func (b *bigQuery) dryRun(ctx agent.Context, toolName, project, projectID, query string, options map[string]any) (map[string]any, error) {
	type jobReference struct {
		ProjectID string `json:"projectId"`
		JobID     string `json:"jobId"`
		Location  string `json:"location,omitempty"`
	}
	// jobs.insert lists jobId as required, and the BigQuery client libraries
	// adk-python uses always generate one.
	queryConfig := map[string]any{"query": query, "useLegacySql": false}
	maps.Copy(queryConfig, options)
	body := map[string]any{
		"jobReference": jobReference{ProjectID: projectID, JobID: "adk_" + rand.Text(), Location: b.location},
		"configuration": map[string]any{
			"dryRun": true,
			"labels": b.jobLabels(toolName),
			"query":  queryConfig,
		},
	}
	var job map[string]any
	if err := b.client.post(ctx, toolName, "projects/"+project+"/jobs", body, &job); err != nil {
		return nil, err
	}
	return job, nil
}

// statementType returns statistics.query.statementType of a job resource.
func statementType(job map[string]any) string {
	stats, _ := job["statistics"].(map[string]any)
	query, _ := stats["query"].(map[string]any)
	t, _ := query["statementType"].(string)
	return t
}

// queryResults is the part of a jobs.query or jobs.getQueryResults response
// the tool reads.
type queryResults struct {
	JobComplete  bool `json:"jobComplete"`
	JobReference struct {
		JobID    string `json:"jobId"`
		Location string `json:"location"`
	} `json:"jobReference"`
	Schema struct {
		Fields []field `json:"fields"`
	} `json:"schema"`
	Rows      []map[string]any `json:"rows"`
	TotalRows string           `json:"totalRows"`
	PageToken string           `json:"pageToken"`
}

// query runs query, waits for it to finish and returns up to b.maxRows rows,
// and whether rows were left out. adk-python instead flags every result that
// reaches the limit as likely truncated. Like adk-python's query_and_wait, it
// asks for timestamps as integer microseconds, which keeps their precision.
// A non-empty kmsKeyName encrypts the results with that key. options are
// added to the request.
func (b *bigQuery) query(ctx agent.Context, toolName, project, query, kmsKeyName string, options map[string]any) ([]map[string]any, bool, error) {
	body := map[string]any{
		"query":         query,
		"useLegacySql":  false,
		"formatOptions": map[string]any{"useInt64Timestamp": true},
		"maxResults":    b.maxRows,
		"labels":        b.jobLabels(toolName),
	}
	if b.maxBytesBilled != 0 {
		body["maximumBytesBilled"] = strconv.FormatInt(b.maxBytesBilled, 10)
	}
	if b.location != "" {
		body["location"] = b.location
	}
	if kmsKeyName != "" {
		body["destinationEncryptionConfiguration"] = map[string]any{"kmsKeyName": kmsKeyName}
	}
	maps.Copy(body, options)
	var res queryResults
	if err := b.client.post(ctx, toolName, "projects/"+project+"/queries", body, &res); err != nil {
		return nil, false, err
	}

	rows := []map[string]any{}
	seen := map[string]bool{}
	for {
		if res.JobComplete {
			for _, r := range res.Rows {
				if len(rows) == b.maxRows {
					return rows, true, nil
				}
				row, err := rowValues(res.Schema.Fields, r)
				if err != nil {
					return nil, false, err
				}
				rows = append(rows, row)
			}
			// BigQuery returns a page token only when more rows follow.
			if res.PageToken == "" {
				return rows, false, nil
			}
			if len(rows) == b.maxRows {
				return rows, true, nil
			}
			if seen[res.PageToken] {
				return nil, false, errors.New("BigQuery returned a page token it had already returned")
			}
			seen[res.PageToken] = true
		}
		next, err := b.queryResults(ctx, toolName, project, res, b.maxRows-len(rows))
		if err != nil {
			return nil, false, err
		}
		res = next
	}
}

// queryResults fetches the next page of results of the query prev belongs
// to, or, while the query runs, waits for its first page.
func (b *bigQuery) queryResults(ctx agent.Context, toolName, project string, prev queryResults, maxRows int) (queryResults, error) {
	job, err := pathSegment("job id", prev.JobReference.JobID)
	if err != nil {
		return queryResults{}, fmt.Errorf("BigQuery did not return the query's job: %w", err)
	}
	params := url.Values{
		"maxResults":                      {strconv.Itoa(maxRows)},
		"formatOptions.useInt64Timestamp": {"true"},
	}
	location := prev.JobReference.Location
	if location == "" {
		location = b.location
	}
	if location != "" {
		params.Set("location", location)
	}
	if prev.JobComplete {
		params.Set("pageToken", prev.PageToken)
	}
	var res queryResults
	if err := b.client.get(ctx, toolName, "projects/"+project+"/queries/"+job, params, &res); err != nil {
		return queryResults{}, err
	}
	// A page of a finished query need not repeat the job reference.
	if res.JobReference.JobID == "" {
		res.JobReference = prev.JobReference
	}
	return res, nil
}
