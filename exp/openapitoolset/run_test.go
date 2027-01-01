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

package openapitoolset

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
)

// refuseRedirects is the CheckRedirect adk-python's behavior corresponds to.
func refuseRedirects(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }

// testClient is the client the tests pass where any valid one will do.
var testClient = &http.Client{CheckRedirect: refuseRedirects}

// runTool runs t with args through the core run path, which needs only a
// context.Context. The agent-context header-provider wiring is covered by the
// end-to-end test in integration_test.go.
func runTool(t *testing.T, tool *RESTAPITool, args map[string]any) map[string]any {
	t.Helper()
	res, err := tool.run(context.Background(), args, nil)
	if err != nil {
		t.Fatalf("run: %v", err)
	}
	return res
}

func newServerTool(t *testing.T, handler http.HandlerFunc, operation map[string]any) (*RESTAPITool, *httptest.Server) {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	op := operation
	if op == nil {
		op = map[string]any{"operationId": "test_op", "responses": map[string]any{"200": map[string]any{"description": "ok"}}}
	}
	tool, err := NewRESTAPITool(RESTAPIToolConfig{
		HTTPClient: testClient,
		Name:       "test_tool",
		Endpoint:   Endpoint{BaseURL: srv.URL, Path: "/api", Method: "get"},
		Operation:  op,
	})
	if err != nil {
		t.Fatal(err)
	}
	return tool, srv
}

func TestRunSuccessObject(t *testing.T) {
	tool, _ := newServerTool(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"result": "success"}`)
	}, nil)
	res := runTool(t, tool, map[string]any{})
	if res["result"] != "success" {
		t.Errorf("result = %v, want success", res)
	}
}

func TestRunKeepsLargeIntegers(t *testing.T) {
	const body = `{"id": 1730000000000000001, "neg": -9007199254740993, "small": 42, "f": 1.5, "nested": {"ids": [9007199254740993, 1]}}`
	tool, _ := newServerTool(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, body)
	}, nil)
	res := runTool(t, tool, map[string]any{})
	want := map[string]any{
		"id":     "1730000000000000001",
		"neg":    "-9007199254740993",
		"small":  float64(42),
		"f":      1.5,
		"nested": map[string]any{"ids": []any{"9007199254740993", float64(1)}},
	}
	if diff := cmp.Diff(want, res); diff != "" {
		t.Errorf("result mismatch (-want +got):\n%s", diff)
	}
}

// TestRunResultSurvivesSessionStorage checks that a decoded result keeps its
// structure and survives the JSON round trip a session service makes when it
// stores the function response and reads it back into a map[string]any,
// unchanged, for numbers float64 cannot hold too.
func TestRunResultSurvivesSessionStorage(t *testing.T) {
	for _, tc := range []struct {
		body string
		want map[string]any
	}{
		{body: `{"id": 7, "n": 1e400}`, want: map[string]any{"id": float64(7), "n": "1e400"}},
		{body: `{"n": -1e400}`, want: map[string]any{"n": "-1e400"}},
		{body: `{"a": [1, {"b": [2e308]}]}`, want: map[string]any{"a": []any{float64(1), map[string]any{"b": []any{"2e308"}}}}},
		{body: `[1, 1e400]`, want: map[string]any{"result": []any{float64(1), "1e400"}}},
		{body: `{"n": 1e308, "u": 1e-400, "id": 1730000000000000001}`, want: map[string]any{"n": 1e308, "u": "1e-400", "id": "1730000000000000001"}},
	} {
		t.Run(tc.body, func(t *testing.T) {
			tool, _ := newServerTool(t, func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, tc.body)
			}, nil)
			res := runTool(t, tool, map[string]any{})
			if diff := cmp.Diff(tc.want, res); diff != "" {
				t.Errorf("result mismatch (-want +got):\n%s", diff)
			}
			stored, err := json.Marshal(res)
			if err != nil {
				t.Fatal(err)
			}
			var loaded map[string]any
			if err := json.Unmarshal(stored, &loaded); err != nil {
				t.Fatalf("stored result %s does not load back: %v", stored, err)
			}
			if diff := cmp.Diff(res, loaded); diff != "" {
				t.Errorf("result changed through storage (-before +after):\n%s", diff)
			}
		})
	}
}

func TestStorableNumbers(t *testing.T) {
	for _, tc := range []struct {
		in   string
		want any
	}{
		{"0", float64(0)},
		{"-0", float64(0)},
		{"0.0e10", float64(0)},
		{"42", float64(42)},
		{"-42", float64(-42)},
		{"1.5", 1.5},
		{"0.1", 0.1},
		{"1.50", 1.5},
		{"15e-1", 1.5},
		{"1E2", float64(100)},
		{"1e+2", float64(100)},
		{"123456789012345678", "123456789012345678"},
		{"9007199254740992", float64(9007199254740992)},
		{"9007199254740993", "9007199254740993"},
		{"1730000000000000001", "1730000000000000001"},
		{"1e308", 1e308},
		{"1.7976931348623157e308", 1.7976931348623157e308},
		{"1e309", "1e309"},
		{"-1e400", "-1e400"},
		{"5e-324", 5e-324},
		{"1e-400", "1e-400"},
		{"1e-100000000", "1e-100000000"},
		{"0.30000000000000004", 0.30000000000000004},
		{"0.30000000000000001", "0.30000000000000001"},
	} {
		if got := storableNumbers(json.Number(tc.in)); got != tc.want {
			t.Errorf("storableNumbers(%s) = %#v, want %#v", tc.in, got, tc.want)
		}
	}
}

// TestRunJSONWithTrailingDataIsText checks that a body with anything but
// whitespace after its JSON value is returned as text, as json.loads rejects
// it in adk-python, a stray closing bracket included.
func TestRunJSONWithTrailingDataIsText(t *testing.T) {
	for _, tc := range []struct {
		body string
		want map[string]any
	}{
		{body: `{"a": 1}}`, want: map[string]any{"text": `{"a": 1}}`}},
		{body: `[1, 2]]`, want: map[string]any{"text": `[1, 2]]`}},
		{body: `{"a": 1} junk`, want: map[string]any{"text": `{"a": 1} junk`}},
		{body: `{"a": 1} {"b": 2}`, want: map[string]any{"text": `{"a": 1} {"b": 2}`}},
		{body: `{"a": 1},`, want: map[string]any{"text": `{"a": 1},`}},
		{body: "{\"a\": 1}\n \t", want: map[string]any{"a": float64(1)}},
	} {
		t.Run(tc.body, func(t *testing.T) {
			tool, _ := newServerTool(t, func(w http.ResponseWriter, _ *http.Request) {
				_, _ = io.WriteString(w, tc.body)
			}, nil)
			if diff := cmp.Diff(tc.want, runTool(t, tool, map[string]any{})); diff != "" {
				t.Errorf("result mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestRunArrayKeepsLargeIntegers(t *testing.T) {
	tool, _ := newServerTool(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `[1730000000000000001]`)
	}, nil)
	res := runTool(t, tool, map[string]any{})
	if diff := cmp.Diff(map[string]any{"result": []any{"1730000000000000001"}}, res); diff != "" {
		t.Errorf("result mismatch (-want +got):\n%s", diff)
	}
}

func TestRunSuccessArrayWrapped(t *testing.T) {
	tool, _ := newServerTool(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `[1, 2, 3]`)
	}, nil)
	res := runTool(t, tool, map[string]any{})
	arr, ok := res["result"].([]any)
	if !ok || len(arr) != 3 {
		t.Errorf("result = %v, want a 3-element array under result", res)
	}
}

func TestRunSuccessNonJSONText(t *testing.T) {
	tool, _ := newServerTool(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(w, `not json`)
	}, nil)
	res := runTool(t, tool, map[string]any{})
	if res["text"] != "not json" {
		t.Errorf("result = %v, want text", res)
	}
}

func TestRunEmptySuccessBody(t *testing.T) {
	tests := []struct {
		name        string
		status      int
		contentType string
		body        string
	}{
		{"204 no content", http.StatusNoContent, "", ""},
		{"200 empty", http.StatusOK, "", ""},
		{"200 empty json", http.StatusOK, "application/json", ""},
		{"202 empty text", http.StatusAccepted, "text/plain", ""},
		{"200 whitespace", http.StatusOK, "", "  \n"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tool, _ := newServerTool(t, func(w http.ResponseWriter, _ *http.Request) {
				if tc.contentType != "" {
					w.Header().Set("Content-Type", tc.contentType)
				}
				w.WriteHeader(tc.status)
				_, _ = io.WriteString(w, tc.body)
			}, nil)
			res := runTool(t, tool, map[string]any{})
			want := map[string]any{
				"text":    tc.body,
				"message": fmt.Sprintf("The response body was empty. Status Code: %d", tc.status),
			}
			if diff := cmp.Diff(want, res); diff != "" {
				t.Errorf("result mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestRunResponseCharset(t *testing.T) {
	tests := []struct {
		name        string
		contentType string
		body        []byte
		want        string
	}{
		// UTF-8 is not sniffed as windows-1252, however long the body.
		{"long utf-8 json", "application/json", []byte(`{"pad": "` + strings.Repeat("a", 1100) + `", "name": "José"}`), "José"},
		{"utf-8 text", "text/plain", []byte("José"), "José"},
		{"declared latin-1", "text/plain; charset=ISO-8859-1", []byte("Jos\xe9"), "José"},
		{"unknown charset", "text/plain; charset=bogus", []byte("José"), "José"},
		// A byte order mark before JSON is skipped, as Python's json.loads does.
		{"utf-8 bom json", "application/json", []byte("\xef\xbb\xbf{\"name\": \"José\"}"), "José"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tool, _ := newServerTool(t, func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", tc.contentType)
				_, _ = w.Write(tc.body)
			}, nil)
			res := runTool(t, tool, map[string]any{})
			got, _ := res["name"].(string)
			if got == "" {
				got, _ = res["text"].(string)
			}
			if got != tc.want {
				t.Errorf("result = %v, want %q", res, tc.want)
			}
		})
	}
}

func TestRunBOMTextKeepsMark(t *testing.T) {
	// Only the JSON decoding skips the mark; text is returned as received.
	tool, _ := newServerTool(t, func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte("\xef\xbb\xbfhello"))
	}, nil)
	res := runTool(t, tool, map[string]any{})
	if diff := cmp.Diff(map[string]any{"text": "\ufeffhello"}, res); diff != "" {
		t.Errorf("result mismatch (-want +got):\n%s", diff)
	}
}

func TestRunResponseSizeLimit(t *testing.T) {
	tests := []struct {
		name string
		size int
		// stream sends the body without a Content-Length, so the limit is
		// found while reading rather than from the header.
		stream  bool
		refused bool
	}{
		{"at the limit", maxResponseBytes, false, false},
		{"at the limit, streamed", maxResponseBytes, true, false},
		{"over the limit", maxResponseBytes + 1, false, true},
		{"over the limit, streamed", maxResponseBytes + 1, true, true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			tool, _ := newServerTool(t, func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/plain")
				if !tc.stream {
					w.Header().Set("Content-Length", strconv.Itoa(tc.size))
				}
				chunk := bytes.Repeat([]byte("x"), 1<<16)
				for left := tc.size; left > 0; left -= len(chunk) {
					_, _ = w.Write(chunk[:min(left, len(chunk))])
					if tc.stream {
						w.(http.Flusher).Flush()
					}
				}
			}, nil)
			res := runTool(t, tool, map[string]any{})
			errMsg, refused := res["error"].(string)
			if refused != tc.refused {
				t.Fatalf("refused = %v, want %v (result keys %v)", refused, tc.refused, slices.Collect(maps.Keys(res)))
			}
			if !refused {
				if got := len(res["text"].(string)); got != tc.size {
					t.Errorf("text length = %d, want %d", got, tc.size)
				}
				return
			}
			if !strings.HasSuffix(errMsg, "Status Code: 200, the response body is larger than the 10485760 bytes the tool reads.") {
				t.Errorf("error = %.200q, want the size limit error", errMsg)
			}
		})
	}
}

func TestRunResponseDeclaredTooLarge(t *testing.T) {
	// A Content-Length over the limit is refused before the body is read,
	// so a server that declares a huge body and never sends it does not hold
	// the call until the client times out.
	tool, _ := newServerTool(t, func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Length", strconv.Itoa(maxResponseBytes+1))
		w.WriteHeader(http.StatusOK)
		w.(http.Flusher).Flush()
	}, nil)
	res := runTool(t, tool, map[string]any{})
	if errMsg, _ := res["error"].(string); !strings.Contains(errMsg, "the response body is larger than") {
		t.Errorf("result = %v, want the size limit error", res)
	}
}

// TestRunBodyReadFailureIsError checks that a 2xx response whose body fails
// partway, after client.Do has returned with the headers, reaches the model
// as {"error"} like any other transport error, not as a Go error.
func TestRunBodyReadFailureIsError(t *testing.T) {
	for _, tc := range []struct {
		name string
		// after runs once the headers and part of the body are sent.
		after func(w http.ResponseWriter, r *http.Request)
		want  string
	}{
		{
			name: "timeout",
			after: func(_ http.ResponseWriter, r *http.Request) {
				select {
				case <-r.Context().Done():
				case <-time.After(5 * time.Second):
				}
			},
			want: "Request timed out.",
		},
		{
			name: "connection dropped",
			after: func(w http.ResponseWriter, _ *http.Request) {
				conn, _, err := w.(http.Hijacker).Hijack()
				if err == nil {
					_ = conn.Close()
				}
			},
			want: "the request could not be completed: unexpected EOF",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.Header().Set("Content-Length", "100")
				w.WriteHeader(http.StatusOK)
				_, _ = io.WriteString(w, `{"partial":`)
				w.(http.Flusher).Flush()
				tc.after(w, r)
			}))
			t.Cleanup(srv.Close)
			tool, err := NewRESTAPITool(RESTAPIToolConfig{
				HTTPClient: &http.Client{Timeout: 200 * time.Millisecond, CheckRedirect: refuseRedirects},
				Name:       "test_tool",
				Endpoint:   Endpoint{BaseURL: srv.URL, Path: "/x", Method: "get"},
				Operation:  map[string]any{"operationId": "x", "responses": map[string]any{"200": map[string]any{"description": "ok"}}},
			})
			if err != nil {
				t.Fatal(err)
			}
			got, err := tool.run(context.Background(), map[string]any{}, nil)
			if err != nil {
				t.Fatalf("run returned Go error %v, want an error response", err)
			}
			if e, _ := got["error"].(string); !strings.HasSuffix(e, tc.want) {
				t.Errorf("result = %v, want an error ending in %q", got, tc.want)
			}
		})
	}
}

// responseTransport answers every request with resp, without setting
// resp.Request, as a fake or caching RoundTripper may.
type responseTransport struct{ resp func() *http.Response }

func (rt responseTransport) RoundTrip(*http.Request) (*http.Response, error) {
	return rt.resp(), nil
}

// TestRunResponseWithoutRequest checks that a response a RoundTripper builds
// without Request set is handled, for HEAD and for other methods.
func TestRunResponseWithoutRequest(t *testing.T) {
	for _, tc := range []struct {
		method        string
		contentLength int64
		want          map[string]any
	}{
		{method: "get", contentLength: 11, want: map[string]any{"ok": true}},
		{method: "head", contentLength: 5 * maxResponseBytes, want: map[string]any{"text": "", "message": "The response body was empty. Status Code: 200"}},
	} {
		t.Run(tc.method, func(t *testing.T) {
			body := `{"ok":true}`
			if tc.method == "head" {
				body = ""
			}
			client := &http.Client{CheckRedirect: refuseRedirects, Transport: responseTransport{func() *http.Response {
				return &http.Response{
					StatusCode:    http.StatusOK,
					Header:        http.Header{"Content-Type": {"application/json"}},
					Body:          io.NopCloser(strings.NewReader(body)),
					ContentLength: tc.contentLength,
				}
			}}}
			tool, err := NewRESTAPITool(RESTAPIToolConfig{
				HTTPClient: client,
				Name:       "test_tool",
				Endpoint:   Endpoint{BaseURL: "http://example.com", Path: "/x", Method: tc.method},
				Operation:  map[string]any{"operationId": "x", "responses": map[string]any{"200": map[string]any{"description": "ok"}}},
			})
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(tc.want, runTool(t, tool, map[string]any{})); diff != "" {
				t.Errorf("result mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

// tokenTransport fetches a token from tokenURL before each request, as an
// OAuth2 token source does, and returns that request's error through wrap.
type tokenTransport struct {
	tokenURL string
	wrap     func(error) error
}

func (rt tokenTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	resp, err := http.Get(rt.tokenURL)
	if err != nil {
		return nil, rt.wrap(err)
	}
	_ = resp.Body.Close()
	return http.DefaultTransport.RoundTrip(r)
}

// TestRunTransportErrorRedactsNestedURLs checks that the URL of a request the
// caller's transport makes itself, such as a token fetch, reaches the model
// cut to scheme and host, however the transport wraps its error.
func TestRunTransportErrorRedactsNestedURLs(t *testing.T) {
	// Nothing listens on port 1, so the token fetch fails at once.
	const tokenURL = "http://127.0.0.1:1/oauth/token?client_secret=s3cr3t&user=alice"
	for _, tc := range []struct {
		name string
		wrap func(error) error
	}{
		{name: "wrapped", wrap: func(err error) error { return fmt.Errorf("fetch token: %w", err) }},
		{name: "joined", wrap: func(err error) error { return errors.Join(errors.New("fetch token"), err) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tool, err := NewRESTAPITool(RESTAPIToolConfig{
				HTTPClient: &http.Client{Transport: tokenTransport{tokenURL, tc.wrap}, CheckRedirect: refuseRedirects},
				Name:       "test_tool",
				Endpoint:   Endpoint{BaseURL: "http://example.com", Path: "/pets/123", Method: "get"},
				Operation:  map[string]any{"operationId": "x", "responses": map[string]any{"200": map[string]any{"description": "ok"}}},
			})
			if err != nil {
				t.Fatal(err)
			}
			e, _ := runTool(t, tool, map[string]any{})["error"].(string)
			for _, leaked := range []string{"client_secret", "s3cr3t", "alice", "/oauth/token", "/pets/123"} {
				if strings.Contains(e, leaked) {
					t.Errorf("error for the model contains %q", leaked)
				}
			}
			for _, want := range []string{"fetch token", `"http://127.0.0.1:1"`} {
				if !strings.Contains(e, want) {
					t.Errorf("error for the model lacks %q", want)
				}
			}
			// Unix reports "connection refused"; Windows Winsock reports "actively refused it".
			if !strings.Contains(e, "connection refused") && !strings.Contains(e, "actively refused it") {
				t.Errorf("error for the model lacks connection-refused detail: %q", e)
			}
		})
	}
}

func TestRedactURL(t *testing.T) {
	for raw, want := range map[string]string{
		"https://user:pw@api.example.com:8443/v1/token?secret=x#f": "https://api.example.com:8443",
		"http://127.0.0.1:1/oauth/token":                           "http://127.0.0.1:1",
		"/relative/path?secret=x":                                  "<url>",
		"%zz":                                                      "<url>",
	} {
		if got := redactURL(raw); got != want {
			t.Errorf("redactURL(%q) = %q, want %q", raw, got, want)
		}
	}
}

// TestRunUserAgentParam checks that a header parameter for the User-Agent,
// in any case, replaces the tool's default when the model gives a value, and
// leaves the default when it does not.
func TestRunUserAgentParam(t *testing.T) {
	for _, name := range []string{"User-Agent", "user-agent"} {
		t.Run(name, func(t *testing.T) {
			var got []string
			srv := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
				got = append(got, strings.Join(r.Header.Values("User-Agent"), " | "))
			}))
			t.Cleanup(srv.Close)
			tool, err := NewRESTAPITool(RESTAPIToolConfig{
				HTTPClient: testClient,
				Name:       "test_tool",
				Endpoint:   Endpoint{BaseURL: srv.URL, Path: "/x", Method: "get"},
				Operation: map[string]any{"operationId": "x", "parameters": []any{
					map[string]any{"name": name, "in": "header", "schema": map[string]any{"type": "string"}},
				}, "responses": map[string]any{"200": map[string]any{"description": "ok"}}},
			})
			if err != nil {
				t.Fatalf("NewRESTAPITool error = %v", err)
			}
			runTool(t, tool, map[string]any{"user_agent": "my-client/1.0"})
			runTool(t, tool, map[string]any{})
			if len(got) != 2 || got[0] != "my-client/1.0" || got[1] != userAgent("test_tool") {
				t.Errorf("User-Agent sent = %q, want [my-client/1.0 %s]", got, userAgent("test_tool"))
			}
		})
	}
}

// TestRunCookiesInStableOrder checks that a call sends its cookies in the
// same order every time, sorted by name, rather than in map order.
func TestRunCookiesInStableOrder(t *testing.T) {
	var got []string
	srv := httptest.NewServer(http.HandlerFunc(func(_ http.ResponseWriter, r *http.Request) {
		got = append(got, r.Header.Get("Cookie"))
	}))
	t.Cleanup(srv.Close)
	cookie := func(name string) map[string]any {
		return map[string]any{"name": name, "in": "cookie", "schema": map[string]any{"type": "string"}}
	}
	tool, err := NewRESTAPITool(RESTAPIToolConfig{
		HTTPClient: testClient,
		Name:       "test_tool",
		Endpoint:   Endpoint{BaseURL: srv.URL, Path: "/x", Method: "get"},
		Operation: map[string]any{
			"operationId": "x", "parameters": []any{cookie("zeta"), cookie("alpha"), cookie("mid")},
			"responses": map[string]any{"200": map[string]any{"description": "ok"}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for range 20 {
		runTool(t, tool, map[string]any{"zeta": "3", "alpha": "1", "mid": "2"})
	}
	for i, c := range got {
		if c != "alpha=1; mid=2; zeta=3" {
			t.Fatalf("call %d sent Cookie %q, want %q", i, c, "alpha=1; mid=2; zeta=3")
		}
	}
}

// TestRunHeadLargeContentLength checks that a HEAD response, whose
// Content-Length is the size of the body a GET would return, is not refused
// by the size limit but reported as the empty body it has.
func TestRunHeadLargeContentLength(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Length", strconv.Itoa(5*maxResponseBytes))
		w.WriteHeader(http.StatusOK)
	}))
	t.Cleanup(srv.Close)
	tool, err := NewRESTAPITool(RESTAPIToolConfig{
		HTTPClient: testClient,
		Name:       "test_tool",
		Endpoint:   Endpoint{BaseURL: srv.URL, Path: "/file", Method: "head"},
		Operation:  map[string]any{"operationId": "head_file", "responses": map[string]any{"200": map[string]any{"description": "ok"}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	res := runTool(t, tool, map[string]any{})
	want := map[string]any{"text": "", "message": "The response body was empty. Status Code: 200"}
	if diff := cmp.Diff(want, res); diff != "" {
		t.Errorf("result mismatch (-want +got):\n%s", diff)
	}
}

func TestRunInvalidCookieFailsClosed(t *testing.T) {
	var called bool
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { called = true }))
	t.Cleanup(srv.Close)
	tool, err := NewRESTAPITool(RESTAPIToolConfig{
		HTTPClient: testClient,
		Name:       "test_tool",
		Endpoint:   Endpoint{BaseURL: srv.URL, Path: "/x", Method: "get"},
		Operation: map[string]any{"parameters": []any{
			map[string]any{"name": "session", "in": "cookie", "schema": map[string]any{"type": "string"}},
		}},
	})
	if err != nil {
		t.Fatal(err)
	}
	// net/http logs the bytes it drops from a cookie to the standard logger.
	var logged bytes.Buffer
	log.SetOutput(&logged)
	t.Cleanup(func() { log.SetOutput(os.Stderr) })

	res := runTool(t, tool, map[string]any{"session": "a;b=c"})
	if errMsg, _ := res["error"].(string); !strings.Contains(errMsg, `Cookie parameter "session"`) {
		t.Errorf("error = %q, want the invalid cookie error", errMsg)
	}
	if called {
		t.Error("an invalid cookie value must not issue an HTTP request")
	}
	if logged.Len() != 0 {
		t.Errorf("standard logger got %q, want nothing", logged.String())
	}
}

func TestRunHTTPFailureEmptyBody(t *testing.T) {
	tool, _ := newServerTool(t, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusNotFound)
	}, nil)
	res := runTool(t, tool, map[string]any{})
	errMsg, _ := res["error"].(string)
	if !strings.HasSuffix(errMsg, "Execution Error: Status Code: 404, ") {
		t.Errorf("error = %q, want it to end with the status and the empty body", errMsg)
	}
}

func TestRunHTTPFailure(t *testing.T) {
	tool, _ := newServerTool(t, func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = io.WriteString(w, "Internal Server Error")
	}, nil)
	res := runTool(t, tool, map[string]any{})
	errMsg, _ := res["error"].(string)
	if !strings.Contains(errMsg, "Status Code: 500, Internal Server Error") {
		t.Errorf("error = %q, want it to carry the status and body", errMsg)
	}
	if !strings.Contains(errMsg, "Tool test_tool execution failed") {
		t.Errorf("error = %q, want the standard preamble", errMsg)
	}
}

func TestRunDotSegmentPathParamFailsClosed(t *testing.T) {
	var called bool
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { called = true }))
	t.Cleanup(srv.Close)
	tool, err := NewRESTAPITool(RESTAPIToolConfig{
		HTTPClient: testClient,
		Name:       "test_tool",
		Endpoint:   Endpoint{BaseURL: srv.URL, Path: "/files/{name}", Method: "get"},
		Operation: map[string]any{
			"operationId": "test_op",
			"parameters":  []any{map[string]any{"name": "name", "in": "path", "required": true, "schema": map[string]any{"type": "string"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	res := runTool(t, tool, map[string]any{"name": "../../admin/secret"})
	if errMsg, _ := res["error"].(string); !strings.Contains(errMsg, "parent-directory") {
		t.Errorf("error = %q, want parent-directory", errMsg)
	}
	if called {
		t.Error("a traversal path must not issue an HTTP request")
	}
}

func TestRunEmptyPathParamFailsClosed(t *testing.T) {
	var called bool
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { called = true }))
	t.Cleanup(srv.Close)
	tool, err := NewRESTAPITool(RESTAPIToolConfig{
		HTTPClient: testClient,
		Name:       "test_tool",
		Endpoint:   Endpoint{BaseURL: srv.URL, Path: "/pets/{petId}", Method: "delete"},
		Operation: map[string]any{
			"operationId": "test_op",
			"parameters":  []any{map[string]any{"name": "petId", "in": "path", "required": true, "schema": map[string]any{"type": "string"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, value := range []any{nil, "", "  "} {
		called = false
		res := runTool(t, tool, map[string]any{"pet_id": value})
		if errMsg, _ := res["error"].(string); !strings.Contains(errMsg, `Missing required path parameter "pet_id"`) {
			t.Errorf("%#v: error = %q, want the missing path parameter error", value, errMsg)
		}
		if called {
			t.Errorf("%#v: an empty path parameter must not issue an HTTP request", value)
		}
	}
}

func TestRunTimeout(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		time.Sleep(200 * time.Millisecond)
		_, _ = io.WriteString(w, `{}`)
	}))
	t.Cleanup(srv.Close)
	tool, err := NewRESTAPITool(RESTAPIToolConfig{
		Name:       "test_tool",
		Endpoint:   Endpoint{BaseURL: srv.URL, Path: "/api", Method: "get"},
		HTTPClient: &http.Client{Timeout: 20 * time.Millisecond, CheckRedirect: refuseRedirects},
	})
	if err != nil {
		t.Fatal(err)
	}
	res := runTool(t, tool, map[string]any{})
	errMsg, _ := res["error"].(string)
	if !strings.Contains(errMsg, "Request timed out.") {
		t.Errorf("error = %q, want a timeout message", errMsg)
	}
	if strings.Contains(errMsg, srv.URL) {
		t.Errorf("error = %q, must not leak the request URL", errMsg)
	}
}

func TestRunTransportErrorHidesURL(t *testing.T) {
	// A server that is closed immediately gives a connection error; the URL
	// (which can carry tokens in its query) must not appear in the message.
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {}))
	url := srv.URL
	srv.Close()
	tool, err := NewRESTAPITool(RESTAPIToolConfig{
		Name:       "test_tool",
		Endpoint:   Endpoint{BaseURL: url, Path: "/api", Method: "get"},
		HTTPClient: &http.Client{Timeout: time.Second, CheckRedirect: refuseRedirects},
	})
	if err != nil {
		t.Fatal(err)
	}
	res := runTool(t, tool, map[string]any{})
	errMsg, _ := res["error"].(string)
	if errMsg == "" {
		t.Fatal("expected an error result")
	}
	if strings.Contains(errMsg, url) {
		t.Errorf("error = %q, must not leak the request URL", errMsg)
	}
}

func TestRunExtraHeadersApplied(t *testing.T) {
	// The headers from a header provider (resolved by Run) are applied to the
	// request; run receives them directly here.
	var gotHeader string
	tool, _ := newServerTool(t, func(w http.ResponseWriter, r *http.Request) {
		gotHeader = r.Header.Get("X-Correlation-ID")
		_, _ = io.WriteString(w, `{"ok": true}`)
	}, nil)
	if _, err := tool.run(context.Background(), map[string]any{}, map[string]string{"X-Correlation-ID": "abc-123"}); err != nil {
		t.Fatal(err)
	}
	if gotHeader != "abc-123" {
		t.Errorf("header = %q, want abc-123", gotHeader)
	}
}

func TestRunSendsBodyAndQuery(t *testing.T) {
	// End-to-end: an array body is sent as the JSON payload and echoed back.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer func() { _ = r.Body.Close() }()
		data, _ := io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write(append([]byte(`{"body": `), append(data, '}')...))
	}))
	t.Cleanup(srv.Close)
	tool, err := NewRESTAPITool(RESTAPIToolConfig{
		HTTPClient: testClient,
		Name:       "create_items",
		Endpoint:   Endpoint{BaseURL: srv.URL, Path: "/items", Method: "post"},
		Operation: map[string]any{
			"operationId": "create_items",
			"requestBody": map[string]any{"content": map[string]any{"application/json": map[string]any{
				"schema": map[string]any{"type": "array", "items": map[string]any{"type": "object"}},
			}}},
			"responses": map[string]any{"200": map[string]any{"description": "OK"}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	res := runTool(t, tool, map[string]any{"array": []any{map[string]any{"item_prop1": "a", "item_prop2": float64(1)}}})
	body, ok := res["body"].([]any)
	if !ok || len(body) != 1 {
		t.Fatalf("response = %v, want {body:[...]}", res)
	}
	item := body[0].(map[string]any)
	if item["item_prop1"] != "a" {
		t.Errorf("echoed item = %v", item)
	}
}

// followRedirects is the bounded CheckRedirect Config.HTTPClient's doc
// describes for following redirects: net/http's own limit of 10 applies only
// when CheckRedirect is nil.
func followRedirects(_ *http.Request, via []*http.Request) error {
	if len(via) >= 10 {
		return errors.New("stopped after 10 redirects")
	}
	return nil
}

// TestRunRedirectLoopStops checks that a server redirecting to itself ends
// the call after the documented limit, with an error for the model.
func TestRunRedirectLoopStops(t *testing.T) {
	var requests atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		http.Redirect(w, r, r.URL.Path, http.StatusFound)
	}))
	t.Cleanup(srv.Close)
	tool, err := NewRESTAPITool(RESTAPIToolConfig{
		HTTPClient: &http.Client{CheckRedirect: followRedirects},
		Name:       "test_tool",
		Endpoint:   Endpoint{BaseURL: srv.URL, Path: "/stats", Method: "get"},
		Operation:  map[string]any{"operationId": "stats", "responses": map[string]any{"200": map[string]any{"description": "ok"}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	got, err := tool.run(context.Background(), map[string]any{}, nil)
	if err != nil {
		t.Fatalf("run: %v", err)
	}
	if e, _ := got["error"].(string); !strings.Contains(e, "stopped after 10 redirects") {
		t.Errorf("result = %v, want an error naming the redirect limit", got)
	}
	if n := requests.Load(); n != 10 {
		t.Errorf("server got %d requests, want 10", n)
	}
}

// TestRunRedirectFollowsCheckRedirect checks that the client's CheckRedirect
// decides about a redirect to another host: refusing it keeps the header a
// HeaderProvider set and the request body from reaching that host and gives
// the model the 3xx as an error, and allowing it follows the redirect.
func TestRunRedirectFollowsCheckRedirect(t *testing.T) {
	bodyOp := map[string]any{
		"operationId": "create",
		"requestBody": map[string]any{"content": map[string]any{"application/json": map[string]any{
			"schema": map[string]any{"type": "object", "properties": map[string]any{"name": map[string]any{"type": "string"}}},
		}}},
		"responses": map[string]any{"200": map[string]any{"description": "ok"}},
	}
	for _, tc := range []struct {
		name          string
		method        string
		status        int
		checkRedirect func(*http.Request, []*http.Request) error
		wantFollowed  bool
	}{
		{name: "refused GET 302", method: "get", status: http.StatusFound, checkRedirect: refuseRedirects},
		{name: "refused POST 307", method: "post", status: http.StatusTemporaryRedirect, checkRedirect: refuseRedirects},
		{name: "followed GET 302", method: "get", status: http.StatusFound, checkRedirect: followRedirects, wantFollowed: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var gotKeys, gotBodies []string
			other := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				b, _ := io.ReadAll(r.Body)
				gotKeys = append(gotKeys, r.Header.Get("X-API-Key"))
				gotBodies = append(gotBodies, string(b))
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"from":"other"}`))
			}))
			t.Cleanup(other.Close)
			api := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				http.Redirect(w, r, other.URL+"/moved", tc.status)
			}))
			t.Cleanup(api.Close)

			op := map[string]any{"operationId": "list", "responses": map[string]any{"200": map[string]any{"description": "ok"}}}
			args := map[string]any{}
			if tc.method == "post" {
				op = bodyOp
				args["name"] = "rex"
			}
			tool, err := NewRESTAPITool(RESTAPIToolConfig{
				HTTPClient: &http.Client{CheckRedirect: tc.checkRedirect},
				Name:       "test_tool",
				Endpoint:   Endpoint{BaseURL: api.URL, Path: "/api", Method: tc.method},
				Operation:  op,
			})
			if err != nil {
				t.Fatal(err)
			}
			got, err := tool.run(context.Background(), args, map[string]string{"X-API-Key": "demo-key"})
			if err != nil {
				t.Fatalf("run: %v", err)
			}

			if tc.wantFollowed {
				if got["from"] != "other" || len(gotKeys) != 1 {
					t.Errorf("result = %v, redirect target requests = %d; want the redirect followed", got, len(gotKeys))
				}
				return
			}
			if len(gotKeys) != 0 {
				t.Errorf("redirect target got %d requests (X-API-Key %q, bodies %q), want none", len(gotKeys), gotKeys, gotBodies)
			}
			want := fmt.Sprintf("Status Code: %d", tc.status)
			if e, _ := got["error"].(string); !strings.Contains(e, want) {
				t.Errorf("result = %v, want an error containing %q", got, want)
			}
		})
	}
}

// TestRunQuerySpreadCollision checks that two exploded object parameters
// whose properties produce the same query key give the model an error and
// send nothing, instead of sending one of the values depending on map order,
// and that objects with distinct properties are both sent.
func TestRunQuerySpreadCollision(t *testing.T) {
	var requests []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests = append(requests, r.URL.RawQuery)
	}))
	t.Cleanup(srv.Close)
	object := func(name string) map[string]any {
		return map[string]any{"name": name, "in": "query", "style": "form", "explode": true, "schema": map[string]any{
			"type": "object", "properties": map[string]any{"a": map[string]any{"type": "string"}, "b": map[string]any{"type": "string"}},
		}}
	}
	tool, err := NewRESTAPITool(RESTAPIToolConfig{
		HTTPClient: testClient,
		Name:       "test_tool",
		Endpoint:   Endpoint{BaseURL: srv.URL, Path: "/x", Method: "get"},
		Operation: map[string]any{
			"operationId": "x", "parameters": []any{object("first"), object("second")},
			"responses": map[string]any{"200": map[string]any{"description": "ok"}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	for range 20 {
		got := runTool(t, tool, map[string]any{"first": map[string]any{"a": "1"}, "second": map[string]any{"a": "2"}})
		want := `Query parameters "first" and "second" both produce the same query key.`
		if e, _ := got["error"].(string); !strings.Contains(e, want) {
			t.Fatalf("result = %v, want an error containing %q", got, want)
		}
	}
	if len(requests) != 0 {
		t.Errorf("server got %d requests (%q), want none", len(requests), requests)
	}

	got := runTool(t, tool, map[string]any{"first": map[string]any{"a": "1"}, "second": map[string]any{"b": "2"}})
	if _, isErr := got["error"]; isErr || len(requests) != 1 || requests[0] != "a=1&b=2" {
		t.Errorf("result = %v, requests = %q; want one request with a=1&b=2", got, requests)
	}
}
