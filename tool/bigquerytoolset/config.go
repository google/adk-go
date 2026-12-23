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
	"errors"
	"fmt"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"

	"google.golang.org/api/option"
)

// Config configures the BigQuery toolset. The zero value is valid: the tools
// authenticate with Application Default Credentials and the model names the
// project and dataset in every call.
type Config struct {
	// ClientOptions configure the connection to the BigQuery API, for example
	// [option.WithAuthCredentialsFile], [option.WithTokenSource] or
	// [option.WithEndpoint]. Without credentials among them, the tools use
	// Application Default Credentials with the BigQuery scope.
	//
	// When the client certificate is on under the rule
	// [google.golang.org/adk/v2/auth/gcp.NewClient] documents, the client
	// presents it, and GOOGLE_API_USE_MTLS_ENDPOINT's default, auto, selects
	// BigQuery's mTLS endpoint. The client is then built by the newer Google
	// auth library, which does not apply the deprecated
	// [option.ImpersonateCredentials]: the calls then run as the base
	// credentials, with no error. Pass [option.WithTokenSource] with a token
	// source from [google.golang.org/api/impersonate.CredentialsTokenSource]
	// instead, which is applied with the certificate on and off. An
	// [option.WithHTTPClient] is the caller's to configure: the toolset adds
	// neither the certificate nor that endpoint to it. The same holds outside
	// the googleapis.com universe.
	ClientOptions []option.ClientOption

	// ExternalAccessTokenKey, when set, is the session state key holding the
	// OAuth access token each call authenticates with, for an application that
	// obtains the end user's token itself. A call fails, and the model is told
	// so, when the state has no non-empty string under the key. New rejects
	// [option.WithAPIKey], [option.WithTokenSource], [option.WithCredentials],
	// [option.WithAuthCredentials], [option.WithAuthCredentialsFile] and
	// [option.WithAuthCredentialsJSON] alongside it. It cannot see inside an
	// [option.WithHTTPClient]: such a client must not authenticate requests
	// itself, or its credentials replace the end user's.
	ExternalAccessTokenKey string

	// ApplicationName is added to the user agent of BigQuery requests, so
	// BigQuery usage can be attributed to the agent. An [option.WithUserAgent]
	// in ClientOptions replaces the whole header, including this name. It must
	// not contain spaces or characters a request header cannot carry.
	// execute_sql and forecast also put it, adapted to label rules, in a job
	// label (see JobLabels).
	ApplicationName string

	// Location is the BigQuery location, such as "US" or "europe-west4", that
	// execute_sql and forecast run queries in and get_job_info looks jobs up
	// in. Unset, BigQuery picks the location of a query from the tables it
	// reads, and jobs outside the US and EU multi-regions are not found. With
	// WriteModeProtected, unset means BigQuery's default location instead
	// (see WriteModeProtected).
	Location string

	// ComputeProjectID, when set, is the only project execute_sql and
	// forecast run queries in, as a guardrail on where compute is billed. The
	// model still names the project, and a query in any other project fails.
	// DefaultProjectID, if also set, must be the same project.
	ComputeProjectID string

	// MaxQueryResultRows is the most rows execute_sql or forecast returns.
	// Zero means 50, adk-python's default. When rows are left out, the result
	// has result_is_likely_truncated set to true. adk-python also sets it when
	// a query returns exactly this many rows.
	MaxQueryResultRows int

	// MaximumBytesBilled, when set, limits the bytes a query run by
	// execute_sql or forecast can bill: BigQuery fails a query that would bill
	// more. It must be at least 10485760 (10 MiB), the least BigQuery bills for
	// a query.
	MaximumBytesBilled int64

	// JobLabels are added to the BigQuery jobs execute_sql and forecast create,
	// for tracking and monitoring. There can be at most 20, and keys starting
	// with "adk-bigquery-" are reserved for the labels the tools add
	// themselves: adk-bigquery-tool with the tool name, and
	// adk-bigquery-application-name with ApplicationName when it is set.
	// Keys and values must follow BigQuery's label rules, which New checks:
	// at most 63 characters, each a lowercase letter, a letter without case
	// (as in CJK), a number, '_' or '-', and keys start with a lowercase or
	// caseless letter. In its own label,
	// ApplicationName is lowercased, other characters become '_' and it is
	// cut to 63 characters: "MyAgent/1.0" becomes "myagent_1_0".
	JobLabels map[string]string

	// WriteMode is which statements execute_sql runs. Unset, it runs only
	// SELECT statements, as with WriteModeBlocked.
	WriteMode WriteMode

	// KMSKeyName, when set, is the Cloud KMS key execute_sql and forecast
	// encrypt query results with, for an organization policy such as
	// constraints/gcp.restrictNonCmekServices that requires customer-managed
	// keys. It has the form
	// projects/{project}/locations/{location}/keyRings/{key_ring}/cryptoKeys/{key},
	// the key must be in the location of the queried data, and the BigQuery
	// service agent of the project running the query needs the Cloud KMS
	// CryptoKey Encrypter/Decrypter role on it. The key applies only to
	// SELECT statements, because BigQuery rejects a job-level key for DDL,
	// DML and scripts. With WriteModeAllowed, setting it adds a dry run
	// before each query to find the statement type.
	KMSKeyName string

	// DefaultProjectID is the project the tools use when the model does not
	// name one. Setting it makes the project_id argument optional, so the
	// model no longer has to ask the user for a project. The model can still
	// name another project.
	DefaultProjectID string

	// DefaultDatasetID is the dataset the tools that take a dataset_id
	// argument use when the model does not name one. Setting it makes that
	// argument optional. The model can still name another dataset.
	DefaultDatasetID string
}

// WriteMode is which statements execute_sql runs, as adk-python's WriteMode.
type WriteMode string

const (
	// WriteModeBlocked runs only SELECT statements: a dry run finds the
	// statement type first, and anything else is refused. It is what an
	// unset WriteMode does.
	WriteModeBlocked WriteMode = "blocked"
	// WriteModeAllowed runs any statement, including DDL, DML and scripts
	// that create, change or delete tables and models.
	WriteModeAllowed WriteMode = "allowed"
	// WriteModeProtected runs SELECT statements, and statements that write
	// only to the temporary tables and models of a BigQuery session, such as
	// CREATE TEMP TABLE. Each ADK session gets its own BigQuery session in
	// each project. The toolset remembers the 1024 BigQuery sessions used
	// last, until BigQuery would end them for being idle or old, and only in
	// its own process: another replica starts a new BigQuery session, without
	// the temporary tables. Calls in one BigQuery session run one at a time. A
	// dry run in it finds where a statement writes, and one that writes
	// anywhere else, or is of another kind, such as a script, a CALL, or an
	// export or load, is refused.
	//
	// This is a guardrail in the client, not a substitute for least-privilege
	// IAM: BigQuery keeps the temporary tables of all sessions with the same
	// credentials in one hidden dataset, and a SELECT can read anything the
	// credentials can.
	//
	// A BigQuery session reads data in one location only: Location, or
	// BigQuery's default location when Location is unset, so set Location
	// when the data is elsewhere.
	WriteModeProtected WriteMode = "protected"
)

// kmsKeyNamePattern is the form of a Cloud KMS key resource name.
var kmsKeyNamePattern = regexp.MustCompile(`^projects/[^/]+/locations/[^/]+/keyRings/[^/]+/cryptoKeys/[^/]+$`)

const (
	defaultMaxQueryResultRows = 50

	// minMaximumBytesBilled is the least BigQuery bills for a query, so a
	// lower MaximumBytesBilled would fail every query.
	minMaximumBytesBilled = 10 << 20

	maxJobLabels        = 20
	reservedLabelPrefix = "adk-bigquery-"
)

func (c Config) validate() error {
	for _, r := range c.ApplicationName {
		if r <= ' ' || r > '~' {
			return errors.New("bigquerytoolset: Config.ApplicationName must contain only printable ASCII characters other than space")
		}
	}
	if c.DefaultProjectID != "" && c.ComputeProjectID != "" && c.DefaultProjectID != c.ComputeProjectID {
		return fmt.Errorf("bigquerytoolset: Config.DefaultProjectID %q differs from Config.ComputeProjectID %q, so execute_sql would default to a project it rejects; leave DefaultProjectID unset to let the model pick the data project", c.DefaultProjectID, c.ComputeProjectID)
	}
	if c.MaxQueryResultRows < 0 {
		return errors.New("bigquerytoolset: Config.MaxQueryResultRows must not be negative")
	}
	if c.MaximumBytesBilled != 0 && c.MaximumBytesBilled < minMaximumBytesBilled {
		return fmt.Errorf("bigquerytoolset: Config.MaximumBytesBilled must be at least %d, the least BigQuery bills for a query", minMaximumBytesBilled)
	}
	switch c.WriteMode {
	case "", WriteModeBlocked, WriteModeAllowed, WriteModeProtected:
	default:
		return fmt.Errorf("bigquerytoolset: Config.WriteMode %q is not %q, %q or %q", c.WriteMode, WriteModeBlocked, WriteModeAllowed, WriteModeProtected)
	}
	if c.KMSKeyName != "" && !kmsKeyNamePattern.MatchString(c.KMSKeyName) {
		return fmt.Errorf("bigquerytoolset: Config.KMSKeyName %q is not a Cloud KMS key resource name of the form projects/{project}/locations/{location}/keyRings/{key_ring}/cryptoKeys/{key}", c.KMSKeyName)
	}
	if len(c.JobLabels) > maxJobLabels {
		return fmt.Errorf("bigquerytoolset: Config.JobLabels has %d labels, more than the %d allowed", len(c.JobLabels), maxJobLabels)
	}
	for key, value := range c.JobLabels {
		if key == "" {
			return errors.New("bigquerytoolset: Config.JobLabels must not have an empty key")
		}
		if strings.HasPrefix(key, reservedLabelPrefix) {
			return fmt.Errorf("bigquerytoolset: Config.JobLabels key %q starts with %q, which is reserved for the labels the tools add", key, reservedLabelPrefix)
		}
		if first, _ := utf8.DecodeRuneInString(key); !labelLetter(first) || !validLabel(key) {
			return fmt.Errorf("bigquerytoolset: Config.JobLabels key %q must start with a lowercase or caseless letter and have at most %d characters, each a lowercase or caseless letter, a number, '_' or '-'", key, maxLabelLen)
		}
		if !validLabel(value) {
			return fmt.Errorf("bigquerytoolset: Config.JobLabels value %q of key %q must have at most %d characters, each a lowercase or caseless letter, a number, '_' or '-'", value, key, maxLabelLen)
		}
	}
	return nil
}

// maxLabelLen is the most characters a BigQuery label key or value can have.
const maxLabelLen = 63

// validLabel reports whether s follows BigQuery's rules for the characters
// and length of a label, [\p{Ll}\p{Lo}\p{N}_-]{0,63}: BigQuery rejects the
// whole job for an invalid label.
func validLabel(s string) bool {
	if utf8.RuneCountInString(s) > maxLabelLen {
		return false
	}
	for _, r := range s {
		if !labelLetter(r) && !unicode.IsNumber(r) && r != '_' && r != '-' {
			return false
		}
	}
	return true
}

// labelLetter reports whether r is a letter BigQuery allows in a label: a
// lowercase letter or one without case, as in CJK.
func labelLetter(r rune) bool {
	return unicode.In(r, unicode.Ll, unicode.Lo)
}
