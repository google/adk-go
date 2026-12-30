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

// Package spannertoolset provides a [tool.Toolset] whose tools let an agent
// explore a Spanner database. It lists the tables of a database, in the
// GoogleSQL or the PostgreSQL dialect.
//
// The tools have the same names, arguments and results as adk-python's
// SpannerToolset, so prompts and skills written for them work unchanged. Every
// query runs in a strong read-only transaction.
//
// When Spanner rejects a call, for example because the database does not
// exist, or an argument is invalid, the tool returns
// {"status": "ERROR", "error_details": "..."} to the model so it can correct
// the call. A canceled or expired context fails the tool call instead.
//
// By default the tools authenticate with Application Default Credentials:
//
//	sp, err := spannertoolset.New(ctx, spannertoolset.Config{})
//	if err != nil {
//		return err
//	}
//	agent, err := llmagent.New(llmagent.Config{
//		// ...
//		Toolsets: []tool.Toolset{sp},
//	})
package spannertoolset
