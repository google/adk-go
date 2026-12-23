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

// Package bigquerytoolset provides a [tool.Toolset] whose tools let an agent
// explore BigQuery: list the datasets in a project and the tables in a
// dataset, read the metadata of a dataset, a table or a job, run SQL queries,
// and forecast time series.
//
// The tools have the same names, arguments and results as adk-python's
// BigQueryToolset, so prompts and skills written for it work unchanged.
// By default execute_sql runs only SELECT statements, like adk-python's with
// its default WriteMode.BLOCKED; [Config.WriteMode] can allow writes. forecast
// runs a SELECT the same way, so what [Config] says about the queries and jobs
// of execute_sql applies to it too. The
// differences in results: get_job_info returns the
// job's creationTime, startTime and endTime statistics as the strings the REST
// API sends, where adk-python returns numbers; execute_sql returns some
// values adk-python turns into Python strings as the REST API sends them,
// converts each value inside a STRUCT or ARRAY on its own, where adk-python
// returns the whole STRUCT or ARRAY as one string when any value inside is
// not JSON, returns INT64 values and integers inside JSON values beyond 2^53
// in magnitude as decimal strings, where adk-python returns numbers, and sets
// result_is_likely_truncated only when rows were left out (see
// [Config.MaxQueryResultRows]). When
// BigQuery rejects a call, for example because a dataset does not exist, or
// an id argument is empty, the tool returns
// {"status": "ERROR", "error_details": "..."} to the model so it can correct
// the call. A canceled or expired context fails the tool call instead.
//
// By default the tools authenticate with Application Default Credentials:
//
//	bq, err := bigquerytoolset.New(ctx, bigquerytoolset.Config{
//		DefaultProjectID: "my-project",
//	})
//	if err != nil {
//		return err
//	}
//	agent, err := llmagent.New(llmagent.Config{
//		// ...
//		Toolsets: []tool.Toolset{bq},
//	})
//
// To expose only some of the tools, wrap the toolset with
// [tool.FilterToolset].
package bigquerytoolset
