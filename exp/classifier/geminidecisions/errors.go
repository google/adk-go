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

package geminidecisions

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"reflect"
	"slices"
	"strings"

	"cloud.google.com/go/auth"
)

var (
	// ErrInvalidConfig is returned when [Config] or resolved Vertex AI settings
	// (such as project ID or non-Google BaseURL without explicit credentials)
	// are invalid, or when a nil or zero-value [Classifier] is called.
	ErrInvalidConfig = errors.New("geminidecisions: invalid configuration")
	// ErrMissingAPIKey is returned by [Classifier.Classify] on the Gemini
	// Developer API when Config.APIKey, GOOGLE_API_KEY, and GEMINI_API_KEY are
	// all unset or empty.
	ErrMissingAPIKey = errors.New("geminidecisions: missing API key")
	// ErrCredentials is returned on Vertex AI when loading Application Default
	// Credentials, minting an access token, or resolving credential project
	// metadata fails, or when credentials yield an empty token.
	ErrCredentials = errors.New("geminidecisions: credential error")
	// ErrAuthentication is returned for HTTP 401 and 403 responses.
	ErrAuthentication = errors.New("geminidecisions: authentication failed")
	// ErrBadRequest is returned for non-blocked HTTP 400 responses.
	ErrBadRequest = errors.New("geminidecisions: bad request")
	// ErrRateLimited is returned for HTTP 429 responses.
	ErrRateLimited = errors.New("geminidecisions: rate limited")
	// ErrAPIStatus is returned for any other non-2xx HTTP response (including 3xx).
	ErrAPIStatus = errors.New("geminidecisions: unexpected API status")
	// ErrMalformedResponse is returned when a 2xx response exceeds the size
	// limit, contains invalid JSON, or does not match the requested questions or
	// value bounds.
	ErrMalformedResponse = errors.New("geminidecisions: malformed API response")
)

// APIError represents a non-2xx HTTP response from the Gemini Decisions API.
//
// ErrorCode is set only on HTTP 400 responses that carry a string JSON
// error.code (Gemini Developer API); it is empty on Vertex AI 400 responses
// (numeric error.code) and on non-400 statuses. Error omits response bodies and
// request URLs.
type APIError struct {
	StatusCode int
	RequestID  string
	ErrorCode  string
	Err        error
}

// Error formats StatusCode, RequestID (when present), ErrorCode (when present),
// and Err without exposing response bodies or request URLs.
func (e *APIError) Error() string {
	var b strings.Builder
	fmt.Fprintf(&b, "geminidecisions: request failed with status %d", e.StatusCode)
	if e.RequestID != "" {
		fmt.Fprintf(&b, " [request_id=%s]", e.RequestID)
	}
	if e.ErrorCode != "" {
		fmt.Fprintf(&b, " [code=%s]", e.ErrorCode)
	}
	if e.Err != nil {
		fmt.Fprintf(&b, ": %s", strings.TrimPrefix(e.Err.Error(), "geminidecisions: "))
	}
	return b.String()
}

// Unwrap returns the sentinel error classifying StatusCode.
func (e *APIError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

func newStatusAPIError(statusCode int, headers http.Header) *APIError {
	var sentinel error
	switch statusCode {
	case http.StatusUnauthorized, http.StatusForbidden:
		sentinel = ErrAuthentication
	case http.StatusTooManyRequests:
		sentinel = ErrRateLimited
	default:
		sentinel = ErrAPIStatus
	}
	return &APIError{
		StatusCode: statusCode,
		RequestID:  extractRequestID(headers),
		Err:        sentinel,
	}
}

func extractRequestID(headers http.Header) string {
	if id := sanitizeHeaderID(headers.Get("X-Request-Id")); id != "" {
		return id
	}
	return sanitizeHeaderID(headers.Get("X-Goog-Request-Id"))
}

const (
	maxRequestIDLen = 128
	maxErrorCodeLen = 64
)

func sanitizeHeaderID(raw string) string {
	raw = strings.TrimSpace(raw)
	if raw == "" || len(raw) > maxRequestIDLen {
		return ""
	}
	for i := range len(raw) {
		c := raw[i]
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
			c == '-' || c == '_' || c == '.' || c == ':' {
			continue
		}
		return ""
	}
	return raw
}

func sanitizeErrorCode(raw string) string {
	raw = strings.TrimSpace(raw)
	if len(raw) > maxErrorCodeLen {
		return ""
	}
	for i := range len(raw) {
		c := raw[i]
		if (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
			c == '_' || c == '-' || c == '.' {
			continue
		}
		return ""
	}
	return raw
}

// extractStringErrorCode reads error.code from an HTTP 400 JSON payload when it
// is a string (Gemini Developer API). Non-JSON payloads and numeric codes
// return "".
func extractStringErrorCode(body []byte) string {
	var top struct {
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(body, &top); err != nil || len(top.Error) == 0 {
		return ""
	}
	var inner struct {
		Code any `json:"code"`
	}
	if err := json.Unmarshal(top.Error, &inner); err != nil {
		return ""
	}
	code, ok := inner.Code.(string)
	if !ok {
		return ""
	}
	return code
}

// sanitizeTransportError strips all *url.Error layers so the full request URL
// (including path and query string) does not appear in returned error strings.
func sanitizeTransportError(err error) error {
	var op string
	for {
		urlErr, ok := safeAs[*url.Error](err)
		if !ok {
			break
		}
		if urlErr == nil {
			err = errors.New("unknown transport error")
			break
		}
		if op == "" {
			op = urlErr.Op
		}
		if urlErr.Err == nil {
			err = errors.New("unknown transport error")
			break
		}
		err = urlErr.Err
	}
	if visitErrors(err, isNilPointerError) {
		err = errors.New("unknown transport error")
	}
	if op != "" {
		return fmt.Errorf("geminidecisions: transport error (%s): %w", op, err)
	}
	return fmt.Errorf("geminidecisions: transport error: %w", err)
}

// sanitizeAuthError wraps credential and token errors without calling
// (*auth.Error).Error() (which can embed raw response bodies) and without
// wrapping encoding/json errors or raw subpackage error bodies.
func sanitizeAuthError(ctx context.Context, err error) error {
	if ctxErr := ctx.Err(); ctxErr != nil {
		return ctxErr
	}
	if ae, ok := safeAs[*auth.Error](err); ok {
		if ae == nil {
			return fmt.Errorf("%w: token request failed", ErrCredentials)
		}
		var status int
		if ae.Response != nil {
			status = ae.Response.StatusCode
		}
		var code string
		if len(ae.Body) > 0 && len(ae.Body) <= maxErrorBytes {
			var payload struct {
				Error any `json:"error"`
			}
			if json.Unmarshal(ae.Body, &payload) == nil {
				if s, isStr := payload.Error.(string); isStr {
					code = sanitizeErrorCode(s)
				}
			}
		}
		switch {
		case status != 0 && code != "":
			return fmt.Errorf("%w: token request failed with status %d [code=%s]", ErrCredentials, status, code)
		case status != 0:
			return fmt.Errorf("%w: token request failed with status %d", ErrCredentials, status)
		case code != "":
			return fmt.Errorf("%w: token request failed [code=%s]", ErrCredentials, code)
		}
		return fmt.Errorf("%w: token request failed", ErrCredentials)
	}
	if urlErr, ok := safeAs[*url.Error](err); ok {
		if urlErr == nil {
			return fmt.Errorf("%w: failed to obtain credentials", ErrCredentials)
		}
		return fmt.Errorf("%w: %w", ErrCredentials, sanitizeTransportError(urlErr))
	}
	if safeIs(err, ErrCredentials) && !visitErrors(err, isNilPointerError) {
		return err
	}
	if safeIs(err, context.DeadlineExceeded) {
		return fmt.Errorf("%w: %w", ErrCredentials, context.DeadlineExceeded)
	}
	if safeIs(err, context.Canceled) {
		return fmt.Errorf("%w: %w", ErrCredentials, context.Canceled)
	}
	// Some auth/credentials subpackages embed raw HTTP bodies in plain
	// fmt.Errorf strings, so return a generic credential error here.
	return fmt.Errorf("%w: failed to obtain credentials", ErrCredentials)
}

func isNilPointerError(err error) bool {
	v := reflect.ValueOf(err)
	return v.Kind() == reflect.Pointer && v.IsNil()
}

// visitErrors walks err and its unwrapped causes in depth-first order without
// calling Unwrap or custom match methods on typed-nil pointer errors (such as
// (*url.Error)(nil) or (*auth.Error)(nil), whose Unwrap methods panic on nil).
func visitErrors(err error, fn func(error) bool) bool {
	if err == nil {
		return false
	}
	if fn(err) {
		return true
	}
	if isNilPointerError(err) {
		return false
	}
	switch x := err.(type) {
	case interface{ Unwrap() error }:
		return visitErrors(x.Unwrap(), fn)
	case interface{ Unwrap() []error }:
		return slices.ContainsFunc(x.Unwrap(), func(child error) bool {
			return visitErrors(child, fn)
		})
	}
	return false
}

func safeAs[T error](err error) (T, bool) {
	var matched T
	ok := visitErrors(err, func(cur error) bool {
		if v, isT := cur.(T); isT {
			matched = v
			return true
		}
		if isNilPointerError(cur) {
			return false
		}
		x, hasAs := cur.(interface{ As(any) bool })
		return hasAs && x.As(&matched)
	})
	return matched, ok
}

func safeIs(err, target error) bool {
	return visitErrors(err, func(cur error) bool {
		if reflect.TypeOf(cur).Comparable() && cur == target {
			return true
		}
		if isNilPointerError(cur) {
			return false
		}
		x, hasIs := cur.(interface{ Is(error) bool })
		return hasIs && x.Is(target)
	})
}
