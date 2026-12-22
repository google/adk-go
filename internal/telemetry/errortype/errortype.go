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

// Package errortype resolves and annotates low-cardinality OpenTelemetry
// error.type attributes across spans, logs, and metrics.
package errortype

import (
	"errors"
	"strconv"

	"go.opentelemetry.io/otel/attribute"
	semconv "go.opentelemetry.io/otel/semconv/v1.36.0"
	"google.golang.org/genai"
)

type typedError struct {
	err  error
	code string
}

func (e *typedError) Error() string { return e.err.Error() }
func (e *typedError) Unwrap() error { return e.err }

// With annotates err with a low-cardinality error.type code while preserving
// its message and unwrap chain.
func With(err error, code string) error {
	if err == nil || code == "" {
		return err
	}
	return &typedError{err: err, code: code}
}

// Attribute returns the semconv error.type attribute for err, preferring an
// explicit [With] annotation, then an API status code when err wraps a
// genai.APIError, else the Go error type name. Mirrors ADK Python:
// https://github.com/google/adk-python/blob/ed030cbf431ef6c12a2b3a75dcc7aff08378cb82/src/google/adk/telemetry/tracing.py#L183-L198
func Attribute(err error) attribute.KeyValue {
	if typed, ok := errors.AsType[*typedError](err); ok {
		return semconv.ErrorTypeKey.String(typed.code)
	}
	if apiErr, ok := errors.AsType[genai.APIError](err); ok {
		return semconv.ErrorTypeKey.String(strconv.Itoa(apiErr.Code))
	}
	return semconv.ErrorType(err)
}
