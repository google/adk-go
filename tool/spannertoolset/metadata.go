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
	"cmp"

	"google.golang.org/adk/v2/agent"
)

type databaseArgs struct {
	ProjectID  string `json:"project_id"`
	InstanceID string `json:"instance_id"`
	DatabaseID string `json:"database_id"`
}

func (a databaseArgs) path() (string, error) {
	return databasePath(a.ProjectID, a.InstanceID, a.DatabaseID)
}

type listTableNamesArgs struct {
	databaseArgs
	NamedSchema string `json:"named_schema,omitempty"`
}

func (s *spanner) listTableNames(ctx agent.Context, args listTableNamesArgs) (any, error) {
	db, err := args.path()
	if err != nil {
		return nil, err
	}
	dialect, err := s.dialect(ctx, db)
	if err != nil {
		return nil, err
	}
	// adk-python's Database.list_tables, with the dialect's default schema
	// when none is named.
	var stmt statement
	if dialect == dialectPostgreSQL {
		stmt.SQL = "SELECT TABLE_NAME\nFROM INFORMATION_SCHEMA.TABLES\nWHERE TABLE_SCHEMA = $1\n"
		stmt.Params, stmt.ParamTypes = stringParams(map[string]string{"p1": cmp.Or(args.NamedSchema, "public")})
	} else {
		stmt.SQL = "SELECT TABLE_NAME\nFROM INFORMATION_SCHEMA.TABLES\nWHERE TABLE_SCHEMA = @schema AND SPANNER_STATE = 'COMMITTED'\n"
		stmt.Params, stmt.ParamTypes = stringParams(map[string]string{"schema": args.NamedSchema})
	}
	tables := []any{}
	err = s.withSession(ctx, db, func(ss *dbSession) error {
		rs, err := ss.query(ctx, stmt, singleUseReadOnly)
		if err != nil {
			return err
		}
		for _, row := range rs.rows {
			tables = append(tables, row[0])
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return success("results", tables), nil
}
