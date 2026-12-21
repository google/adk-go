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
	"crypto/tls"
	"crypto/x509"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"reflect"
	"slices"
	"strings"
	"syscall"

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
	// Credentials (including when [Config.Timeout] expires during lookup),
	// minting an access token, or resolving credential project metadata fails,
	// or when credentials yield an empty token. It is also returned on either
	// backend when a caller-supplied [Config.HTTPClient] transport returns an
	// *auth.Error.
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

	errADCLookupPanicked = fmt.Errorf("%w: loading default credentials panicked", ErrCredentials)
	errUnknownTransport  = errors.New("unknown transport error")
	errInvalidRedirect   = errors.New("invalid redirect response")
	safeSentinels        = []error{
		context.DeadlineExceeded,
		context.Canceled,
		os.ErrDeadlineExceeded,
		io.EOF,
		io.ErrUnexpectedEOF,
		net.ErrClosed,
		http.ErrSchemeMismatch,
		http.ErrUseLastResponse,
	}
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
	if e == nil {
		return "<nil>"
	}
	var b strings.Builder
	fmt.Fprintf(&b, "geminidecisions: request failed with status %d", e.StatusCode)
	if e.RequestID != "" {
		fmt.Fprintf(&b, " [request_id=%s]", e.RequestID)
	}
	if e.ErrorCode != "" {
		fmt.Fprintf(&b, " [code=%s]", e.ErrorCode)
	}
	if e.Err != nil {
		if msg, ok := safeErrorString(e.Err); ok {
			fmt.Fprintf(&b, ": %s", strings.TrimPrefix(msg, "geminidecisions: "))
		} else {
			b.WriteString(": unknown error")
		}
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

const maxErrorVisits = 128

// sanitizeTransportError converts *auth.Error values via formatAuthError, strips
// *url.Error wrappers (keeping request URLs and query strings out of error
// text), and preserves only allowlisted stdlib transport errors so plain errors
// from auth/credentials subpackages cannot leak raw HTTP bodies.
func sanitizeTransportError(err error) error {
	if ae, ok := safeAs[*auth.Error](err); ok {
		return formatAuthError(ae)
	}
	op, inner := stripURLErrors(err)
	cause := extractSafeTransportError(inner, new(maxErrorVisits), make(map[errNode]struct{}))
	if cause == nil {
		cause = errUnknownTransport
	}
	if op != "" {
		return fmt.Errorf("geminidecisions: transport error (%s): %w", op, cause)
	}
	return fmt.Errorf("geminidecisions: transport error: %w", cause)
}

func stripURLErrors(err error) (string, error) {
	var op string
	for range maxErrorVisits {
		urlErr, ok := safeAs[*url.Error](err)
		if !ok {
			return op, err
		}
		if urlErr == nil {
			return op, nil
		}
		if op == "" {
			op = urlErr.Op
		}
		if urlErr.Err == nil {
			return op, nil
		}
		err = urlErr.Err
	}
	return op, nil
}

func formatAuthError(ae *auth.Error) error {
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

// sanitizeAuthError wraps credential and token errors without calling
// (*auth.Error).Error() (which can embed raw response bodies) and drops raw
// subpackage or metadata errors even when wrapped inside *url.Error.
func sanitizeAuthError(ctx context.Context, err error) error {
	if ctxErr := ctx.Err(); ctxErr != nil {
		return ctxErr
	}
	if ae, ok := safeAs[*auth.Error](err); ok {
		return formatAuthError(ae)
	}
	if err == ErrCredentials || err == errADCLookupPanicked {
		return err
	}
	_, inner := stripURLErrors(err)
	if cause := extractSafeTransportError(inner, new(maxErrorVisits), make(map[errNode]struct{})); cause != nil {
		return fmt.Errorf("%w: %w", ErrCredentials, cause)
	}
	// Some auth/credentials subpackages embed raw HTTP bodies in plain
	// fmt.Errorf strings, so return a generic credential error here.
	return fmt.Errorf("%w: failed to obtain credentials", ErrCredentials)
}

type errNode struct {
	typ reflect.Type
	ptr uintptr
}

func extractSafeTransportError(err error, budget *int, seen map[errNode]struct{}) error {
	if err == nil || *budget <= 0 {
		return nil
	}
	var matched error
	visitErrorsBudget(err, budget, seen, func(cur error) bool {
		if cur == nil || isNilPointerError(cur) {
			return false
		}
		for _, s := range safeSentinels {
			if cur == s {
				matched = s
				return true
			}
		}
		switch v := cur.(type) {
		case *net.OpError:
			if v.Err == nil {
				return false
			}
			if inner := extractSafeTransportError(v.Err, budget, seen); inner != nil {
				cp := *v
				cp.Err = inner
				if _, ok := safeErrorString(&cp); ok {
					matched = &cp
					return true
				}
			}
		case *os.SyscallError:
			if errno, ok := v.Err.(syscall.Errno); ok {
				matched = &os.SyscallError{Syscall: v.Syscall, Err: errno}
				return true
			}
		case *tls.CertificateVerificationError:
			if v.Err == nil {
				return false
			}
			if inner := extractSafeTransportError(v.Err, budget, seen); inner != nil {
				cp := *v
				cp.Err = inner
				if _, ok := safeErrorString(&cp); ok {
					matched = &cp
					return true
				}
			}
		case syscall.Errno, *net.DNSError, *net.AddrError, net.InvalidAddrError,
			net.UnknownNetworkError, tls.AlertError,
			x509.CertificateInvalidError, x509.HostnameError,
			x509.UnknownAuthorityError, x509.InsecureAlgorithmError,
			x509.UnhandledCriticalExtension:
			if _, ok := safeErrorString(v); ok {
				matched = v
				return true
			}
		default:
			if x, hasIs := cur.(interface{ Is(error) bool }); hasIs {
				for _, s := range safeSentinels {
					if safeIsCall(x, s) {
						matched = s
						return true
					}
				}
			}
			// net/http formats malformed Location headers with an unwrapped
			// fmt.Errorf (%v) before invoking CheckRedirect (relevant for adcHTTPClient).
			// Only inspect leaf errors so calling Error() cannot recurse through a
			// wrapper (such as errors.Join or fmt.Errorf) into a cyclic child error.
			if !hasUnwrap(cur) {
				if msg, ok := safeErrorString(cur); ok && strings.Contains(msg, "failed to parse Location header") {
					matched = errInvalidRedirect
					return true
				}
			}
		}
		return false
	})
	return matched
}

func safeErrorString(err error) (msg string, ok bool) {
	if err == nil {
		return "", false
	}
	defer func() {
		if recover() != nil {
			msg = ""
			ok = false
		}
	}()
	return err.Error(), true
}

func safeIsCall(x interface{ Is(error) bool }, target error) (matched bool) {
	defer func() {
		if recover() != nil {
			matched = false
		}
	}()
	return x.Is(target)
}

func isNilPointerError(err error) bool {
	v := reflect.ValueOf(err)
	return v.Kind() == reflect.Pointer && v.IsNil()
}

func hasUnwrap(err error) bool {
	switch err.(type) {
	case interface{ Unwrap() error }, interface{ Unwrap() []error }:
		return true
	}
	return false
}

// visitErrors walks err and its unwrapped causes iteratively in depth-first
// order up to maxErrorVisits nodes without calling Unwrap or custom match
// methods on typed-nil pointer errors (such as (*url.Error)(nil) or
// (*auth.Error)(nil), whose Unwrap methods panic on nil).
func visitErrors(err error, fn func(error) bool) bool {
	return visitErrorsBudget(err, new(maxErrorVisits), make(map[errNode]struct{}), fn)
}

func visitErrorsBudget(err error, budget *int, seen map[errNode]struct{}, fn func(error) bool) bool {
	if err == nil || *budget <= 0 {
		return false
	}
	stack := []error{err}
	for len(stack) > 0 && *budget > 0 {
		cur := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if cur == nil {
			continue
		}
		rv := reflect.ValueOf(cur)
		if rv.Kind() == reflect.Pointer && !rv.IsNil() {
			node := errNode{typ: rv.Type(), ptr: rv.Pointer()}
			if _, dup := seen[node]; dup {
				continue
			}
			seen[node] = struct{}{}
		}
		*budget--
		if fn(cur) {
			return true
		}
		if rv.Kind() == reflect.Pointer && rv.IsNil() {
			continue
		}
		switch x := cur.(type) {
		case interface{ Unwrap() error }:
			if next := x.Unwrap(); next != nil {
				stack = append(stack, next)
			}
		case interface{ Unwrap() []error }:
			for _, child := range slices.Backward(x.Unwrap()) {
				if child != nil {
					stack = append(stack, child)
				}
			}
		}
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
