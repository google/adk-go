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

package triggers

import (
	"context"
	"errors"
	"fmt"
	"iter"
	"strings"
	"testing"
	"time"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"google.golang.org/api/googleapi"
	"google.golang.org/genai"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model/anthropicmodel"
	"google.golang.org/adk/v2/session"
)

type namedError struct {
	name string
	err  error
}

// sentenceEnd is a variable so staticcheck does not flag the final period.
var sentenceEnd = "request failed with status 429."

// rateLimitErrors are rate-limit errors as they reach runAgentWithRetry. The
// genai, googleapi, anthropicmodel, gRPC and a2a rows use those packages'
// error types; the others copy the text other clients produce.
var rateLimitErrors = []namedError{
	{"genai value", genai.APIError{Code: 429, Message: "quota exceeded", Status: "RESOURCE_EXHAUSTED"}},
	{"genai pointer", &genai.APIError{Code: 429, Status: "429 Too Many Requests"}},
	{"genai wrapped", fmt.Errorf("failed to call model: %w", genai.APIError{Code: 429, Status: "RESOURCE_EXHAUSTED"})},
	{"googleapi with message", &googleapi.Error{Code: 429, Message: "rate limit exceeded"}},
	{"googleapi body only", &googleapi.Error{Code: 429, Body: "slow down"}},
	{"googleapi wrapped", fmt.Errorf("upload: %w", &googleapi.Error{Code: 429, Message: "quota"})},
	// buildAPIError gives a mid-stream rate_limit_error this same shape.
	{"anthropic", &anthropicmodel.APIError{StatusCode: 429, Type: "rate_limit_error", Message: "rate limited", Err: anthropicmodel.ErrRateLimited}},
	{"openai", errors.New("OpenAI API error: 429 Too Many Requests")},
	{"too many requests with attempt", errors.New("429 Too Many Requests (attempt 2)")},
	{"mcp sse", errors.New("failed to write: 429 Too Many Requests")},
	{"grpc proxy", status.Error(codes.Unavailable, "unexpected HTTP status code received from server: 429 (Too Many Requests)")},
	{"grpc resource exhausted", fmt.Errorf("session: %w", status.Error(codes.ResourceExhausted, "quota exceeded"))},
	{"a2a", a2a.NewError(a2a.ErrServerError, "unexpected HTTP status 429: slow down")},
	{"status code", errors.New("upload rag file failed with status code 429: quota")},
	{"status equals", errors.New("request failed: status=429")},
	{"status_code equals", errors.New("request failed: status_code=429")},
	{"statusCode colon", errors.New(`{"statusCode": 429}`)},
	{"status at sentence end", errors.New(sentenceEnd)},
	{"status before a sentence", errors.New("request failed with status 429. retry later")},
	{"status quoted", errors.New(`{"status": "429"}`)},
	{"json code", errors.New(`{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}}`)},
	{"rate limit reason phrase", errors.New("failed to write: 429 Rate Limit Exceeded")},
	{"http error", errors.New("HTTP error 429")},
	{"http colon", errors.New("HTTP: 429")},
	{"error colon after other words", errors.New("API error 429: slow down")},
	{"http code", errors.New("HTTP code 429")},
	{"auth token", errors.New("auth: cannot fetch token: 429\nResponse: rate limit exceeded")},
	{"metadata", errors.New("compute: Received 429 `rate limit exceeded`")},
	{"http", errors.New("upstream returned HTTP 429")},
	{"http version", errors.New("proxy said HTTP/1.1 429")},
	{"http 2", errors.New("proxy said HTTP/2 429")},
	{"joined with a non rate limit", errors.Join(genai.APIError{Code: 500, Status: "INTERNAL"}, genai.APIError{Code: 429, Status: "RESOURCE_EXHAUSTED"})},
	{"wrapper text", fmt.Errorf("status 429: %w", errors.New("rate limited"))},
	{"legacy test string", errors.New("429 ResourceExhausted")},
}

// unrelatedErrors contain "429" without being rate limits. The earlier
// substring check retried every one of them.
var unrelatedErrors = []namedError{
	{"token count", errors.New("invalid token count 4291")},
	{"large count", errors.New("input token count 14290 exceeds the maximum")},
	{"session id", errors.New("session 9f3a429c-2b1d-4c5e-8f60-1a2b3c4d5e6f already exists")},
	{"standalone count", errors.New("request has max 429 parts")},
	{"size", errors.New("parse error: 429 bytes left")},
	{"exit code", errors.New("tool exited with exit code 429")},
	{"decimal", errors.New("error: 429.5 out of range")},
	{"dash suffix", errors.New("validation error: 429-abc")},
	{"status dash suffix", errors.New("status: 429-abc")},
	{"status decimal", errors.New("status: 429.5")},
	{"http decimal", errors.New("HTTP/1.1 429.5")},
	{"http dash suffix", errors.New("HTTP/1.1 429-abc")},
	{"digit before too many requests", errors.New("1429 Too Many Requests")},
	{"word before status", errors.New("mystatus=429")},
	{"no separator", errors.New("workflow node status429 failed")},
	{"status then newline", errors.New("task status\n429 items remaining")},
	{"word before error", errors.New("myerror 429: x")},
	{"error then longer number", errors.New("model: Error 4291, bad")},
	{"error then digits", errors.New("limit exceeded: error 429,500 tokens")},
	{"line and column", errors.New("syntax error 429:15: unexpected EOF")},
	{"response code longer number", errors.New("got HTTP response code 4291")},
	{"word before http", errors.New("xhttp 429")},
	{"unquoted code", errors.New("exit code: 429")},
	{"received count", errors.New("received 429 bytes")},
	{"json code longer number", errors.New(`{"error": {"code": 4290}}`)},
	{"json code outside an error object", errors.New(`jsonrpc result: {"code": 429, "message": "invalid coupon"}`)},
	{"json code in a sibling object", errors.New(`{"error": {"message": "invalid coupon"}, "item": {"code": 429}}`)},
	{"json code after a null error", errors.New(`{"error": null, "result": {"code": 429}}`)},
	{"token error longer number", errors.New("auth: cannot fetch token: 4290")},
	{"metadata longer number", errors.New("compute: Received 4291 `x`")},
	{"word before received", errors.New("recompute: received 429")},
	{"http then newline", errors.New("HTTP\n429")},
	{"status colon then newline", errors.New("status:\n429")},
	{"unclosed quoted status", errors.New(`invalid workflow status "429 pending"`)},
	{"http in a uri", errors.New(`parse "http:429": invalid URI for request`)},
}

// otherErrors contain neither "429" nor "ResourceExhausted", so the earlier
// substring check never retried them, and neither may the new one.
var otherErrors = []namedError{
	{"lowercase resource exhausted", errors.New("resourceexhausted")},
	{"upper snake resource exhausted", errors.New("genai: Status: RESOURCE_EXHAUSTED")},
	{"too many requests word", errors.New("TooManyRequests")},
	{"openai rate limit code", errors.New("code rate_limit_exceeded")},
	{"service unavailable", errors.New("HTTP 503 Service Unavailable")},
	{"rate limit phrase", errors.New("upstream: Too Many Requests: rate limit exceeded")},
}

func TestIsResourceExhausted(t *testing.T) {
	for _, tt := range rateLimitErrors {
		t.Run("retry/"+tt.name, func(t *testing.T) {
			if !isResourceExhausted(tt.err) {
				t.Errorf("isResourceExhausted(%q) = false, want true", tt.err)
			}
		})
	}
	others := []namedError{
		{"nil", nil},
		{"canceled", context.Canceled},
		{"deadline", fmt.Errorf("run: %w", context.DeadlineExceeded)},
		{"anthropic overloaded", &anthropicmodel.APIError{StatusCode: 529, Type: "overloaded_error", Err: anthropicmodel.ErrOverloaded}},
	}
	for _, tt := range append(append(others, unrelatedErrors...), otherErrors...) {
		t.Run("no retry/"+tt.name, func(t *testing.T) {
			if isResourceExhausted(tt.err) {
				t.Errorf("isResourceExhausted(%v) = true, want false", tt.err)
			}
		})
	}
}

// TestIsResourceExhaustedNeverAddsARetry pins that the classifier only
// narrows the earlier substring check: every error it retries contains "429"
// or "ResourceExhausted", and stops matching once those are removed.
func TestIsResourceExhaustedNeverAddsARetry(t *testing.T) {
	for _, tt := range append(append(append([]namedError{}, rateLimitErrors...), unrelatedErrors...), otherErrors...) {
		t.Run(tt.name, func(t *testing.T) {
			if !isResourceExhausted(tt.err) {
				return
			}
			text := tt.err.Error()
			if !strings.Contains(text, "429") && !strings.Contains(text, "ResourceExhausted") {
				t.Errorf("isResourceExhausted(%q) = true, but the text has neither 429 nor ResourceExhausted", text)
			}
			stripped := strings.NewReplacer("429", "", "ResourceExhausted", "").Replace(text)
			if isResourceExhausted(errors.New(stripped)) {
				t.Errorf("isResourceExhausted(%q) = true with 429 and ResourceExhausted removed, want false", stripped)
			}
		})
	}
}

// TestRunAgentDoesNotRetryAnUnrelatedError pins the retry loop's side: an
// error that only contains the digits 429 fails after one run.
func TestRunAgentDoesNotRetryAnUnrelatedError(t *testing.T) {
	unrelated := errors.New("invalid token count 4291")
	runs := 0
	a, err := agent.New(agent.Config{
		Name: "test-agent",
		Run: func(agent.InvocationContext) iter.Seq2[*session.Event, error] {
			return func(yield func(*session.Event, error) bool) {
				runs++
				yield(nil, unrelated)
			}
		},
	})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}
	r := newRetriableRunner(ControllerConfig{
		SessionService: session.InMemoryService(),
		AgentLoader:    agent.NewSingleLoader(a),
		TriggerConfig:  TriggerConfig{MaxRetries: 3, BaseDelay: time.Millisecond, MaxDelay: time.Millisecond},
	})

	_, err = r.RunAgent(t.Context(), "test-agent", "user", "hi")
	if !errors.Is(err, unrelated) {
		t.Errorf("RunAgent() error = %v, want %v", err, unrelated)
	}
	if runs != 1 {
		t.Errorf("agent ran %d times, want 1 (no retry)", runs)
	}
}
