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
	"fmt"
	"regexp"
	"strings"

	"google.golang.org/adk/v2/agent"
)

const (
	forecastName = "forecast"

	forecastModel           = "TimesFM 2.0"
	forecastConfidenceLevel = 0.95
	defaultForecastHorizon  = 10
)

// GoogleSQL has no parameters for the names of tables and columns, so forecast
// puts only names of these forms into its query, as adk-python does.
var (
	tableIdentifier  = regexp.MustCompile(`^[A-Za-z0-9_.:-]+$`)
	columnIdentifier = regexp.MustCompile(`^[A-Za-z0-9_-]+$`)
)

type forecastArgs struct {
	ProjectID    string   `json:"project_id"`
	HistoryData  string   `json:"history_data"`
	TimestampCol string   `json:"timestamp_col"`
	DataCol      string   `json:"data_col"`
	Horizon      *int     `json:"horizon,omitempty"`
	IDCols       []string `json:"id_cols,omitempty"`
}

// forecast runs AI.FORECAST on a table or on the result of a query, as
// adk-python's forecast does.
func (b *bigQuery) forecast(ctx agent.Context, args forecastArgs) (any, error) {
	source, subquery, ok := dataSource(args.HistoryData)
	if !ok {
		return invalidIdentifier(args.HistoryData), nil
	}
	for _, col := range []string{args.DataCol, args.TimestampCol} {
		if !columnIdentifier.MatchString(col) {
			return invalidIdentifier(col), nil
		}
	}
	for _, col := range args.IDCols {
		if !columnIdentifier.MatchString(col) {
			return errorDetails("All elements in id_cols must be valid identifiers."), nil
		}
	}
	horizon := defaultForecastHorizon
	if args.Horizon != nil {
		horizon = *args.Horizon
	}

	options := []string{
		source,
		fmt.Sprintf("data_col => '%s'", args.DataCol),
		fmt.Sprintf("timestamp_col => '%s'", args.TimestampCol),
		fmt.Sprintf("model => '%s'", forecastModel),
	}
	if len(args.IDCols) > 0 {
		options = append(options, fmt.Sprintf("id_cols => ['%s']", strings.Join(args.IDCols, "', '")))
	}
	options = append(options,
		fmt.Sprintf("horizon => %d", horizon),
		fmt.Sprintf("confidence_level => %v", forecastConfidenceLevel),
	)
	return b.runSQL(ctx, sqlCall{
		tool:      forecastName,
		projectID: args.ProjectID,
		query:     "SELECT * FROM AI.FORECAST(" + strings.Join(options, ", ") + ")",
		subquery:  subquery,
	})
}

// dataSource returns the table argument that reads data, which is a table id
// or a query, and the query when it is one. adk-python looks for a query first,
// and so takes a table whose name starts with "select" or "with" for one.
func dataSource(data string) (source, subquery string, ok bool) {
	if tableIdentifier.MatchString(data) {
		return "TABLE `" + data + "`", "", true
	}
	upper := strings.ToUpper(strings.TrimSpace(data))
	if strings.HasPrefix(upper, "SELECT") || strings.HasPrefix(upper, "WITH") {
		// A semicolon is valid at the end of a query, but not inside the call.
		query := strings.TrimRight(data, "; \t\r\n")
		// The newline ends a comment on the query's last line.
		return "(" + query + "\n)", query, true
	}
	return "", "", false
}

func invalidIdentifier(name string) map[string]any {
	return errorDetails("Invalid BigQuery identifier: " + name)
}
