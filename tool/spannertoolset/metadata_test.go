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

package spannertoolset

import (
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
)

var stringParam = map[string]any{"code": "STRING"}

func TestListTableNames(t *testing.T) {
	tests := []struct {
		name       string
		dialect    string
		args       map[string]any
		wantSQL    string
		wantParams map[string]any
	}{
		{
			name:       "GoogleSQL default schema",
			dialect:    "GOOGLE_STANDARD_SQL",
			args:       dbArgs,
			wantSQL:    "WHERE TABLE_SCHEMA = @schema AND SPANNER_STATE = 'COMMITTED'",
			wantParams: map[string]any{"schema": ""},
		},
		{
			name:       "GoogleSQL named schema",
			dialect:    "GOOGLE_STANDARD_SQL",
			args:       withArgs(map[string]any{"named_schema": "sales"}),
			wantSQL:    "WHERE TABLE_SCHEMA = @schema AND SPANNER_STATE = 'COMMITTED'",
			wantParams: map[string]any{"schema": "sales"},
		},
		{
			name:       "PostgreSQL default schema",
			dialect:    "POSTGRESQL",
			args:       dbArgs,
			wantSQL:    "WHERE TABLE_SCHEMA = $1",
			wantParams: map[string]any{"p1": "public"},
		},
		{
			name:       "PostgreSQL named schema",
			dialect:    "POSTGRESQL",
			args:       withArgs(map[string]any{"named_schema": "sales"}),
			wantSQL:    "WHERE TABLE_SCHEMA = $1",
			wantParams: map[string]any{"p1": "sales"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			f := newFakeSpanner(t, map[string]string{"INFORMATION_SCHEMA.TABLES": resultStream([]string{"TABLE_NAME"}, "STRING", "users", "orders")})
			f.dialect = tc.dialect
			ts := newTestToolset(t, Config{ClientOptions: f.clientOptions()})

			got := run(t, toolByName(t, ts, "spanner_list_table_names"), tc.args)

			want := map[string]any{"status": "SUCCESS", "results": []any{"users", "orders"}}
			if diff := cmp.Diff(want, got); diff != "" {
				t.Errorf("result mismatch (-want +got):\n%s", diff)
			}
			body := f.queryBodies()[0]
			if sql, _ := body["sql"].(string); !strings.Contains(sql, tc.wantSQL) {
				t.Errorf("sql = %q, want it to contain %q", sql, tc.wantSQL)
			}
			if diff := cmp.Diff(tc.wantParams, body["params"]); diff != "" {
				t.Errorf("params mismatch (-want +got):\n%s", diff)
			}
			for name := range tc.wantParams {
				if diff := cmp.Diff(stringParam, body["paramTypes"].(map[string]any)[name]); diff != "" {
					t.Errorf("param type of %s mismatch (-want +got):\n%s", name, diff)
				}
			}
			wantTxn := map[string]any{"singleUse": map[string]any{"readOnly": map[string]any{"strong": true}}}
			if diff := cmp.Diff(wantTxn, body["transaction"]); diff != "" {
				t.Errorf("transaction mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestListTableNames_Empty(t *testing.T) {
	f := newFakeSpanner(t, map[string]string{"INFORMATION_SCHEMA.TABLES": resultStream([]string{"TABLE_NAME"}, "STRING")})
	ts := newTestToolset(t, Config{ClientOptions: f.clientOptions()})
	got := roundTrip(t, run(t, toolByName(t, ts, "spanner_list_table_names"), dbArgs))
	want := map[string]any{"status": "SUCCESS", "results": []any{}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("result mismatch (-want +got):\n%s", diff)
	}
}
