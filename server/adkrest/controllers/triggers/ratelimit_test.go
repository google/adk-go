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
	{"colon before reason phrase", errors.New("upstream: 429: Too Many Requests")},
	{"dash before reason phrase", errors.New("429 - Too Many Requests")},
	{"quota exceeded reason phrase", errors.New("failed to write: 429 Quota Exceeded")},
	{"slow down reason phrase", errors.New("429 Slow Down")},
	{"resource exhausted reason phrase", errors.New("429 Resource exhausted")},
	{"reason phrase then 429", errors.New("upstream: Too Many Requests (429)")},
	{"rate limited then 429", errors.New("rate limited (429)")},
	{"quota exceeded then 429", errors.New("quota exceeded: 429")},
	{"code after a colon", errors.New("upstream: code 429")},
	{"code at the start", errors.New("code=429")},
	{"http_code", errors.New("request failed: http_code=429")},
	{"httpCode json", errors.New(`{"httpCode": 429}`)},
	{"upper snake reason phrase", errors.New("upstream: 429 RESOURCE_EXHAUSTED")},
	// A token endpoint whose error code follows the status digits.
	{"slow_down reason phrase", errors.New("authhandler: token endpoint refused the code: 429 slow_down")},
	{"rate limit reached then 429", errors.New("upstream: Rate limit reached (429)")},
	{"rate-limited then 429", errors.New("rate-limited (429)")},
	{"slow down then 429", errors.New("upstream: Slow Down (429)")},
	{"too many requests in upper snake case", errors.New("upstream: 429 TOO_MANY_REQUESTS")},
	{"rate_limit reason phrase", errors.New("upstream: 429 rate_limit")},
	{"quota_exceeded reason phrase", errors.New("upstream: 429 quota_exceeded")},
	{"slowdown reason phrase", errors.New("upstream: 429 slowdown")},
	// The agentengine client prints a decoded error line with %v.
	{"message field in a printed map", errors.New("agentengine: remote error: map[code:RESOURCE_EXHAUSTED message:429 Too Many Requests]")},
	{"gateway reason phrase", errors.New("unexpected HTTP status: 429 Request Throttled")},
	{"rate limit in a printed map", errors.New("agentengine: remote error: map[message:429 Rate Limit Exceeded]")},
	{"parenthesized phrase in a printed map", errors.New("agentengine: remote error: map[message:429 (Too Many Requests)]")},
	{"rate limiting then 429", errors.New("rate limiting (429)")},
	{"rate limit exceeded then 429", errors.New("rate limit exceeded (429)")},
	{"resource exhausted then 429", errors.New("upstream: resource exhausted (429)")},
	{"slowdown then 429", errors.New("slowdown (429)")},
	{"dash before 429", errors.New("quota exceeded - 429")},
	{"comma before 429", errors.New("too many requests, 429")},
	{"bracketed 429", errors.New("quota exceeded [429]")},
	{"phrase then 429 then a sentence", errors.New("quota exceeded: 429; retry later")},
	{"phrase then 429 then a sentence end", errors.New("quota exceeded: 429. retry later")},
	// The openai Responses client quotes the server's message with %q.
	{"phrase then 429 in quotes", errors.New(`openai stream error: "quota exceeded: 429"`)},
	{"phrase then 429 then crlf", errors.New("quota exceeded: 429\r\nRetry-After: 5")},
	{"phrase then 429 then a colon", errors.New("quota exceeded: 429: retry after 5s")},
	{"phrase then 429 in parentheses", errors.New("request failed (quota exceeded: 429)")},
	{"response_status", errors.New("response_status=429")},
	{"http-status", errors.New("http-status=429")},
	{"error-code", errors.New("error-code=429")},
	{"code after a brace", errors.New("{code: 429}")},
	{"code after a semicolon", errors.New("request failed; code=429")},
	{"code equals after a comma", errors.New("request failed, code=429")},
	{"error code", errors.New("tool failed with error code 429")},
	{"error_code json", errors.New(`{"error_code": 429}`)},
	// agenttool's text for a sub-agent event that carries an error code.
	{"quoted code in parentheses", fmt.Errorf("error from sub-agent %q (code: %q, message: %q)", "sub", "429", "slow down")},
	// The agentengine client's text for a remote error line.
	{"code in a printed map", errors.New("agentengine: remote error: map[code:429 message:Resource exhausted]")},
	{"http_status", errors.New("request failed: http_status=429")},
	{"httpStatusCode json", errors.New(`{"httpStatusCode": 429}`)},
	{"status-code", errors.New("status-code=429")},
	{"response_code", errors.New("response_code=429")},
	{"response code colon", errors.New("response code: 429")},
	{"json code string", errors.New(`{"error": {"code": "429", "message": "Rate limit reached"}}`)},
	{"json code after a nested object", errors.New(`{"error": {"details": [{"reason": "rateLimitExceeded"}], "code": 429}}`)},
	{"json code after newlines", errors.New("{\"error\":\n  {\n    \"code\": 429}}")},
	// openai-go's text for an error frame in a stream, which agenttool's
	// streaming sub-agents can return.
	{"openai stream frame", errors.New(`received error while streaming: {"message":"Rate limit exceeded","type":"rate_limit_error","code":429}`)},
	{"openai stream frame string code", errors.New(`received error while streaming: {"message":"Rate limit reached","code":"429"}`)},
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
	{"status ratio", errors.New("progress status: 429/1000")},
	{"status percent", errors.New("status: 429%")},
	{"status duration", errors.New("timeout waiting for status: 429µs")},
	{"exit code after a semicolon", errors.New("tool failed; exit code 429")},
	{"rate limit then longer number", errors.New("rate limit 4290 requests per minute")},
	{"code longer number", errors.New("request failed, code=4290")},
	{"status then a thousands separator", errors.New("status: 429,500 items")},
	{"exit code then words", errors.New("exit_code429: rate limit must be positive")},
	{"version before 429", errors.New("v1.429: rate limit must be positive")},
	{"exit code joined to status", errors.New("exit codestatus=429")},
	{"word before message", errors.New("lookup xmessage:429 rate limit")},
	{"error code longer number", errors.New("error code 4291")},
	{"429 then another word", errors.New("request has 429 quota units left")},
	{"json code string longer number", errors.New(`{"error": {"code": "4290"}}`)},
	{"stream frame with a longer number", errors.New(`received error while streaming: {"code":4290}`)},
	{"word before rate limit", errors.New("corporate limit: 429 seats")},
	{"word before error code", errors.New("myerror code 429")},
	{"unclosed quoted code", errors.New(`invalid item (code: "429 pending")`)},
	{"code without a separator", errors.New("invalid item (code429)")},
	{"rate limit then a count", errors.New("rate limit 429 requests per minute")},
	{"rate limit colon then a count", errors.New("invalid config: rate limit: 429 tokens per minute")},
	{"quota exceeded then a size", errors.New("quota exceeded: 429 bytes over limit")},
	{"unclosed parenthesis", errors.New("open: Resource exhausted (429 file handles)")},
	{"unclosed bracket", errors.New("quota exceeded [429 items]")},
	{"exit status", errors.New("subcommand failed: exit status 429")},
	{"ssh exit status", errors.New("ssh: Process exited with status 429")},
	{"hyphenated exit status", errors.New("exit-status=429")},
	{"file and line", errors.New("config.yaml:429: rate limit must be positive")},
	{"namespaced json code", errors.New(`jsonrpc result: {"item:code": 429, "message": "invalid coupon"}`)},
	{"word ending in rate before limit", errors.New("pirate limit (429)")},
	{"rate limit then a number and words", errors.New("rate limit 429 per minute")},
	{"comma-namespaced json code", errors.New(`{"item,code": 429}`)},
	{"colon-namespaced code", errors.New("lookup item:code=429")},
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
