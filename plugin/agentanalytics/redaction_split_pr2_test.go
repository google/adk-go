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

package agentanalytics

import "testing"

func TestRedactionPR2BareQuoteBoundaries(t *testing.T) {
	runInParallel(t)
	checkRedaction(t, []redactionCase{
		{
			"docker -e keeps the following option after the closing quote",
			`docker run -e 'DB_PASSWORD=abc' -e 'REGION=us' img`,
			`docker run -e 'DB_PASSWORD=[REDACTED] -e 'REGION=us' img`,
		},
		{
			"quoted assignment keeps the following field",
			`msg='token=abc' request_id='r17'`,
			`msg='token=[REDACTED] request_id='r17'`,
		},
		{
			"closed sh -c command keeps the shell && suffix",
			`sh -c 'export DB_PASSWORD=secret' && echo 'ok'`,
			`sh -c 'export DB_PASSWORD=[REDACTED] && echo 'ok'`,
		},
		{
			"closed multiline bash -c keeps the following field",
			"bash -c \"set -e\nexport DB_PASSWORD=secret\" request_id=\"r17\"",
			"bash -c \"set -e\nexport DB_PASSWORD=[REDACTED] request_id=\"r17\"",
		},
		{
			"JSON docker command keeps request_id",
			`{"cmd":"docker run -e \"DB_PASSWORD=abc\" img","request_id":"r17"}`,
			`{"cmd":"docker run -e \"DB_PASSWORD=[REDACTED] img","request_id":"r17"}`,
		},
		{
			"mid-word apostrophe does not pair with the next assignment",
			`password=O'Brien request_id='r17'`,
			`password=[REDACTED] request_id='r17'`,
		},
		{
			"contraction apostrophe does not pair with the next assignment",
			`password=can't_connect user='alice'`,
			`password=[REDACTED] user='alice'`,
		},
		{
			"bare prefix plus quoted value still redacts through the closing quote",
			`DB_PASSWORD=abc'S3CR3T V4LUE' run`,
			`DB_PASSWORD=[REDACTED] run`,
		},
	})
}

func TestRedactionPR2TempBoundaryRules(t *testing.T) {
	runInParallel(t)
	checkRedaction(t, []redactionCase{
		{"lowercase secret segment is masked", `save temp:token:hunterpass: timeout`, `save temp:token:[REDACTED]`},
		{"hyphenated lowercase secret segment is masked", `temp:password:correct-horse-battery: denied`, `temp:password:[REDACTED]`},
		{"quoted lowercase secret segment is masked", `parse "temp:token:hunterpass": not found`, `parse "temp:token:[REDACTED] found`},
		{"quoted-value equal delimiter masks the previous secret segment", `temp:token:hunterpass="denied"`, `temp:token="[REDACTED]"`},
		{"quoted lowercase secret segment with sibling", `b'temp:token:secret_token: ', '@x': 1`, `b'temp:token:'[REDACTED]'@x': 1`},
		{"digit-bearing temp segment is value material", `temp:cache:item1: S3CR3T`, `temp:cache:[REDACTED]`},
		{"camelCase temp segment is value material", `temp:cache:userId: "S3CR3T"`, `temp:cache:"[REDACTED]"`},
		{"user-prefixed digit temp segment is value material", `user:temp:cache:item2: SECRET123`, `user:temp:cache:[REDACTED]`},
		{"single-quoted prose temp chain masks through the value end", `'user:temp:cache:item': 'SECRET123'`, `'user:temp:cache:'[REDACTED]'`},
		{"quoted JSON temp key keeps its full spelling", `{"temp:cache:item1":"S3CR3T"}`, `{"temp:cache:item1":"[REDACTED]"}`},
		{"quoted JSON user temp key keeps its full spelling and sibling", `{"user:temp:cache:item":"SECRET123","request_id":"r17"}`, `{"request_id":"r17","user:temp:cache:item":"[REDACTED]"}`},
	})
}

func TestRedactionPR2ValidJSONEscapedPSQL(t *testing.T) {
	runInParallel(t)
	checkRedaction(t, []redactionCase{
		{
			"valid JSON psql error keeps request id and only masks the password",
			`{"error":"exec \"psql \\\"host=db password='S3CR3T'\\\"\": exit status 1","request_id":"r17"}`,
			`{"error":"exec \"psql \\\"host=db password='[REDACTED]'\\\"\": exit status 1","request_id":"r17"}`,
		},
	})
}
