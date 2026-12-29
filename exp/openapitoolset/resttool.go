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
	"mime"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"

	"github.com/getkin/kin-openapi/openapi3"
	"golang.org/x/net/html/charset"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/toolutils"
)

// maxErrorBodyBytes caps how much of a non-2xx response body is read into the
// error returned to the model.
const maxErrorBodyBytes = 64 << 10

// maxResponseBytes caps how much of a 2xx response body a tool reads. A
// larger body is refused with an error the model sees, rather than held in
// memory and handed to the model, whose context could not take it anyway.
// adk-python reads the whole body.
const maxResponseBytes = 10 << 20

// Endpoint is where a REST API tool sends its request: Method to the URL
// BaseURL followed by Path. Path is the OpenAPI path template, whose {name}
// segments are filled in from the path parameters.
type Endpoint struct {
	BaseURL string
	Path    string
	Method  string
}

// RESTAPIToolConfig configures a [RESTAPITool] made from one OpenAPI
// operation on its own, without a spec around it.
type RESTAPIToolConfig struct {
	// Name is the tool's name. Only its first 60 characters are used, since
	// Gemini limits function names to 64. Required.
	Name        string
	Description string
	Endpoint    Endpoint
	// Operation is an OpenAPI Operation object as decoded from JSON. It is
	// used as given: references in it are not resolved, its operationId does
	// not name the tool, and its security requirement is not consulted. Nil
	// is an operation with no parameters and no request body.
	Operation map[string]any

	// HTTPClient sends the tool's request. Required. See [Config.HTTPClient].
	HTTPClient *http.Client
	// HeaderProvider adds headers to each request. See [Config.HeaderProvider].
	HeaderProvider func(agent.ReadonlyContext) (map[string]string, error)
}

// RESTAPITool is a tool for one operation of a REST API. Its declaration
// offers the operation's parameters and request body to the model as
// arguments, named as described in [New], and calling it sends the HTTP
// request and returns the decoded response.
//
// A RESTAPITool does not change after it is made and is safe for concurrent
// use.
type RESTAPITool struct {
	name        string
	description string
	endpoint    Endpoint
	params      []*apiParameter
	// body describes how the request body is sent, or nil when there is none.
	body *requestBodyInfo
	// parameters is the JSON schema of the arguments.
	parameters map[string]any
	// operation is the JSON of the Operation object the tool was made from.
	operation []byte

	client         *http.Client
	headerProvider func(agent.ReadonlyContext) (map[string]string, error)
}

// NewRESTAPITool returns a tool for the operation in cfg. It fails when
// cfg.Name, cfg.HTTPClient or its CheckRedirect is not set, or when the
// operation cannot be parsed: for example when the schema of a parameter, of
// the request body or of a property of an object body is the boolean false,
// which no argument could satisfy (a false schema nested deeper is kept), or
// when its argument schemas exceed the limits in the package documentation.
func NewRESTAPITool(cfg RESTAPIToolConfig) (*RESTAPITool, error) {
	if cfg.Name == "" {
		return nil, errors.New("openapitoolset: RESTAPIToolConfig.Name is required")
	}
	if err := checkHTTPClient("RESTAPIToolConfig", cfg.HTTPClient); err != nil {
		return nil, err
	}
	op := &openapi3.Operation{}
	if cfg.Operation != nil {
		b, err := json.Marshal(cfg.Operation)
		if err != nil {
			return nil, fmt.Errorf("openapitoolset: operation: %w", err)
		}
		if err := json.Unmarshal(b, op); err != nil {
			return nil, fmt.Errorf("openapitoolset: operation: %w", err)
		}
	}
	params, body, err := parseOperation(op, false, newSpecLimits())
	if err != nil {
		return nil, fmt.Errorf("openapitoolset: operation: %w", err)
	}
	operationID := op.OperationID
	opJSON, err := json.Marshal(op)
	if err != nil {
		return nil, fmt.Errorf("openapitoolset: operation: %w", err)
	}
	t := newRESTAPITool(truncate(cfg.Name, maxToolNameLength), cfg.Description, cfg.Endpoint, operationID, params, body)
	t.operation = opJSON
	t.client = cfg.HTTPClient
	t.headerProvider = cfg.HeaderProvider
	return t, nil
}

// checkHTTPClient reports a missing client or CheckRedirect for the config
// type named by config. See [Config.HTTPClient] for why CheckRedirect is
// required.
func checkHTTPClient(config string, c *http.Client) error {
	if c == nil {
		return fmt.Errorf("openapitoolset: %s.HTTPClient is required", config)
	}
	if c.CheckRedirect == nil {
		return fmt.Errorf("openapitoolset: %s.HTTPClient.CheckRedirect is required: return http.ErrUseLastResponse to refuse redirects, as adk-python does, or nil below a redirect limit to follow them", config)
	}
	return nil
}

func newRESTAPITool(name, description string, endpoint Endpoint, operationID string, params []*apiParameter, body *requestBodyInfo) *RESTAPITool {
	return &RESTAPITool{
		name:        name,
		description: description,
		endpoint:    endpoint,
		params:      params,
		body:        body,
		parameters:  parametersSchema(operationID, params),
	}
}

// withName returns a copy of t under another name.
func (t *RESTAPITool) withName(name string) *RESTAPITool {
	c := *t
	c.name = name
	return &c
}

// Name implements [tool.Tool].
func (t *RESTAPITool) Name() string {
	return t.name
}

// Description implements [tool.Tool].
func (t *RESTAPITool) Description() string {
	return t.description
}

// IsLongRunning implements [tool.Tool]. It returns false.
func (t *RESTAPITool) IsLongRunning() bool {
	return false
}

// Endpoint returns where the tool sends its request.
func (t *RESTAPITool) Endpoint() Endpoint {
	return t.endpoint
}

// Operation returns the OpenAPI Operation object the tool was made from, as
// decoded from JSON. For a tool of a [Toolset], the path's parameters are
// merged into it and an operationId derived from the path and method is
// filled in when the spec has none. Local references are left as the spec
// writes them, {"$ref": "#/..."} objects to resolve against the spec.
// adk-python inlines them by walking the raw document, which misses some
// references, rewrites a literal {"$ref": ...} inside an example or a
// default, and grows exponentially on schemas that reuse each other. For a
// tool made with [NewRESTAPITool] it is RESTAPIToolConfig.Operation as
// kin-openapi reads it. Each call returns a new map, which the caller may
// modify.
func (t *RESTAPITool) Operation() map[string]any {
	out := map[string]any{}
	if len(t.operation) > 0 {
		// t.operation was produced by json.Marshal, so it decodes.
		_ = json.Unmarshal(t.operation, &out)
	}
	return out
}

// Declaration returns the tool's function declaration. Its parameters are a
// JSON schema with one property per argument, listing the required ones, and
// titled after the operationId: {"properties": ..., "required": [...],
// "title": "<operationId>_Arguments", "type": "object"}.
func (t *RESTAPITool) Declaration() *genai.FunctionDeclaration {
	return &genai.FunctionDeclaration{
		Name:                 t.name,
		Description:          t.description,
		ParametersJsonSchema: t.parameters,
	}
}

// ProcessRequest adds the tool's declaration to req.
func (t *RESTAPITool) ProcessRequest(_ agent.Context, req *model.LLMRequest) error {
	return toolutils.PackTool(req, t)
}

// Run sends the HTTP request for the operation and returns its result.
//
// args are the tool-call arguments, keyed by the argument names in the
// declaration. A 2xx JSON object is returned as is; any other 2xx JSON value is
// wrapped as {"result": value}; a non-JSON 2xx body is returned as {"text":
// body}, and an empty one as {"text": body, "message": ...}. A JSON number is a
// float64 when one holds it without losing a digit, and otherwise a string of
// its digits as the response wrote them, such as "1730000000000000001" for an
// integer above 2^53 or "1e400" for one beyond the float64 range.
//
// These are reported as {"error": ...} rather than a Go error, so the model
// can read and react to them: an HTTP error status, a transport error, a
// timeout, a 2xx response body larger than 10 MiB, and arguments the request
// cannot be built from, such as a missing
// or empty path parameter, a path parameter with a "." or ".." segment, or a
// text body its declared charset cannot encode. A request that the tool's
// endpoint or operation does not allow to be built is a Go error, as
// adk-python raises it (rest_api_tool.py, call): an empty method, a path
// placeholder no parameter fills, a base URL that does not parse, or a form or
// multipart body whose schema is not an object. Redirects are followed as the
// configured client's CheckRedirect decides.
//
// The tool does not authenticate the request; the operation's security
// requirement is ignored.
func (t *RESTAPITool) Run(ctx agent.Context, args any) (map[string]any, error) {
	m, ok := args.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("openapitoolset: unexpected args type %T, want map[string]any", args)
	}
	var extraHeaders map[string]string
	if t.headerProvider != nil {
		headers, err := t.headerProvider(ctx)
		if err != nil {
			return nil, fmt.Errorf("openapitoolset: header provider for tool %q: %w", t.name, err)
		}
		extraHeaders = headers
	}
	return t.run(ctx, m, extraHeaders)
}

// run issues the HTTP request and maps the response. It is the core of Run,
// separated so it needs only a context.Context: Run resolves the header
// provider, which needs the agent context, and passes its headers here.
func (t *RESTAPITool) run(ctx context.Context, args map[string]any, extraHeaders map[string]string) (map[string]any, error) {
	prepared, err := t.prepareRequest(args)
	if err != nil {
		if invalid, ok := errors.AsType[*inputValidationError](err); ok {
			return t.errorResponse(invalid.Error()), nil
		}
		return nil, fmt.Errorf("openapitoolset: build request for tool %q: %w", t.name, err)
	}

	req, err := prepared.httpRequest(ctx)
	if err != nil {
		return nil, fmt.Errorf("openapitoolset: build request for tool %q: %w", t.name, err)
	}
	for k, v := range extraHeaders {
		req.Header.Set(k, v)
	}

	resp, err := t.client.Do(req)
	if err != nil {
		return t.errorResponse(requestErrorMessage(err)), nil
	}
	defer func() { _ = resp.Body.Close() }()
	return t.mapResponse(resp)
}

// requestErrorMessage turns a transport error into a message for the model
// without leaking a request URL. A timeout is named; any other error is
// reduced to its cause, with the URL of every request in it cut to its scheme
// and host.
func requestErrorMessage(err error) string {
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return "Request timed out."
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return "Request timed out."
	}
	// Strip the *url.Error wrapper, whose Error() prints the full request URL.
	msg := err.Error()
	if urlErr, ok := errors.AsType[*url.Error](err); ok {
		msg = urlErr.Err.Error()
	}
	// The cause can hold more *url.Errors, from requests the caller's
	// transport made itself: an OAuth2 token source fetching a token, say.
	// Their URLs, query and path included, would otherwise reach the model,
	// and a token request's query or path can carry a client secret or a user
	// ID. url.Error.Error() writes its URL with %q, so each is found by its
	// quoted form and replaced.
	for _, u := range urlErrors(err) {
		msg = strings.ReplaceAll(msg, strconv.Quote(u.URL), strconv.Quote(redactURL(u.URL)))
	}
	return "the request could not be completed: " + msg
}

// urlErrors returns every *url.Error in err's chain, following both
// Unwrap() error and Unwrap() []error.
func urlErrors(err error) []*url.Error {
	var found []*url.Error
	var walk func(error)
	walk = func(err error) {
		if err == nil {
			return
		}
		if u, ok := err.(*url.Error); ok {
			found = append(found, u)
		}
		switch x := err.(type) {
		case interface{ Unwrap() error }:
			walk(x.Unwrap())
		case interface{ Unwrap() []error }:
			for _, e := range x.Unwrap() {
				walk(e)
			}
		}
	}
	walk(err)
	return found
}

// redactURL returns raw's scheme and host, without its user info, path,
// query or fragment, or "<url>" when raw does not parse as an absolute URL.
func redactURL(raw string) string {
	u, err := url.Parse(raw)
	if err != nil || u.Scheme == "" || u.Host == "" {
		return "<url>"
	}
	return u.Scheme + "://" + u.Host
}

// readBody reads the body of resp, at most maxBytes of it when maxBytes is
// positive, and returns it as UTF-8 text. The body is decoded from the charset
// its Content-Type names, as httpx's Response.text does; one without a charset,
// or with one that is UTF-8 or unknown, is returned as it was sent. The label
// is looked up with the WHATWG mapping browsers use, which knows more labels
// than the IANA index request bodies are encoded with (see encodeRawBody) but
// reads "iso-8859-1" and "us-ascii" as windows-1252, where httpx reads them as
// Latin-1 and ASCII. The body is not sniffed for an encoding, which would
// misread UTF-8 JSON as windows-1252.
// An empty body is not an error.
func readBody(resp *http.Response, maxBytes int64) (body []byte, truncated bool, err error) {
	var r io.Reader = resp.Body
	if maxBytes > 0 {
		// One byte more than the limit tells a body of exactly maxBytes
		// from a longer one.
		r = io.LimitReader(r, maxBytes+1)
	}
	body, err = io.ReadAll(r)
	if err != nil {
		return nil, false, err
	}
	if maxBytes > 0 && int64(len(body)) > maxBytes {
		body, truncated = body[:maxBytes], true
	}
	_, params, _ := mime.ParseMediaType(resp.Header.Get("Content-Type"))
	label := strings.ToLower(strings.TrimSpace(params["charset"]))
	if label == "" || label == "utf-8" || label == "utf8" {
		return body, truncated, nil
	}
	enc, _ := charset.Lookup(label)
	if enc == nil {
		return body, truncated, nil
	}
	if decoded, err := enc.NewDecoder().Bytes(body); err == nil {
		return decoded, truncated, nil
	}
	return body, truncated, nil
}

// utf8BOM is the UTF-8 encoding of the byte order mark U+FEFF.
var utf8BOM = []byte("\xef\xbb\xbf")

// mapResponse turns an HTTP response into the tool's result.
func (t *RESTAPITool) mapResponse(resp *http.Response) (map[string]any, error) {
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		// An error body is cut at the cap rather than refused: its start is
		// what tells the model what went wrong.
		body, _, err := readBody(resp, maxErrorBodyBytes)
		if err != nil {
			return t.errorResponse(fmt.Sprintf("Status Code: %d, the response body could not be read", resp.StatusCode)), nil
		}
		return t.errorResponse(fmt.Sprintf("Status Code: %d, %s", resp.StatusCode, body)), nil
	}

	// A body over the limit is refused rather than cut: a cut JSON body does
	// not decode, and the model could not use one that size anyway. A
	// declared length over the limit is refused before anything is read,
	// except for HEAD, whose Content-Length is the size a GET would return
	// while its body is always empty. The method is the tool's own, since
	// resp.Request is nil when a RoundTripper builds the response itself.
	tooLarge := t.errorResponse(fmt.Sprintf(
		"Status Code: %d, the response body is larger than the %d bytes the tool reads.",
		resp.StatusCode, maxResponseBytes))
	if !strings.EqualFold(t.endpoint.Method, http.MethodHead) && resp.ContentLength > maxResponseBytes {
		return tooLarge, nil
	}
	body, truncated, err := readBody(resp, maxResponseBytes)
	if err != nil {
		// client.Do returns once the headers arrive, so a timeout or a
		// dropped connection while the body is read surfaces here, and is
		// the transport error the model sees as for one before the headers.
		return t.errorResponse(requestErrorMessage(err)), nil
	}
	if truncated {
		return tooLarge, nil
	}
	if len(bytes.TrimSpace(body)) == 0 {
		// The call succeeded, so the note goes under "message", never
		// "error", as in adk-python (rest_api_tool.py, call).
		return map[string]any{
			"text":    string(body),
			"message": fmt.Sprintf("The response body was empty. Status Code: %d", resp.StatusCode),
		}, nil
	}
	// Numbers are decoded as json.Number and then made storable by
	// storableNumbers, so an integer above 2^53, such as a 64-bit ID, reaches
	// the model exact rather than rounded through float64, as Python's int
	// keeps it in adk-python.
	//
	// A leading UTF-8 byte order mark is skipped: encoding/json rejects it,
	// while Python's json.loads, which adk-python's httpx response.json()
	// hands the raw bytes to, skips it, and RFC 8259 section 8.1 lets a parser
	// ignore one. A body that is not JSON keeps its mark in "text", as httpx's
	// response.text does.
	dec := json.NewDecoder(bytes.NewReader(bytes.TrimPrefix(body, utf8BOM)))
	dec.UseNumber()
	var decoded any
	decodeErr := dec.Decode(&decoded)
	if decodeErr == nil {
		// Anything but whitespace after the value is an error, including a
		// stray "}" or "]", which dec.More would take for the end of an
		// enclosing value.
		if _, err := dec.Token(); err != io.EOF {
			decodeErr = errors.New("data after the JSON value")
		}
	}
	if decodeErr != nil {
		// A 2xx body that is not JSON, or has data after the JSON value, is
		// handed back as text, as adk-python does: json.loads rejects
		// trailing data, while a Decoder would stop after the first value.
		return map[string]any{"text": string(body)}, nil
	}
	decoded = storableNumbers(decoded)
	if obj, ok := decoded.(map[string]any); ok {
		return obj, nil
	}
	// A non-object JSON value (array, string, number) is wrapped under
	// "result", the shape ADK uses for a tool result that is not a map.
	return map[string]any{"result": decoded}, nil
}

// storableNumbers replaces each json.Number in v, a value decoded with
// UseNumber, with a float64 when that holds the number without losing a
// digit, and otherwise with the number's digits as a string. It changes v's
// maps and slices in place and returns the result.
//
// A json.Number is not left in the result: a session service stores a
// function response as JSON and reads it back into float64s, so an integer
// above 2^53 would come back rounded, and a number beyond the float64 range,
// such as 1e400, makes the database service unable to load the session and
// the Vertex AI service refuse the event.
func storableNumbers(v any) any {
	switch x := v.(type) {
	case json.Number:
		if f, ok := exactFloat64(string(x)); ok {
			return f
		}
		return string(x)
	case map[string]any:
		for k, e := range x {
			x[k] = storableNumbers(e)
		}
	case []any:
		for i, e := range x {
			x[i] = storableNumbers(e)
		}
	}
	return v
}

// exactFloat64 returns s, a JSON number, as a float64 when the float64's
// shortest decimal form has the same digits and exponent, so that 0.1 and
// 1.5 qualify while 1730000000000000001, which rounds, 1e-400, which becomes
// 0, and 1e400, which overflows, do not. The digits are compared as text, as
// big.Rat would expand an exponent such as 1e-100000000 in full.
func exactFloat64(s string) (float64, bool) {
	f, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return 0, false
	}
	want, ok := decimalDigits(s)
	if !ok {
		return 0, false
	}
	got, ok := decimalDigits(strconv.FormatFloat(f, 'g', -1, 64))
	return f, ok && got == want
}

// decimalDigits returns s, a JSON number or a strconv 'g' formatting, in a
// canonical form: its sign, its significant digits without leading or
// trailing zeros, and the exponent of the last digit, so that "1.50" and
// "15e-1" give the same result. Every zero gives "0". ok is false when the
// exponent does not fit an int.
func decimalDigits(s string) (string, bool) {
	sign := ""
	if strings.HasPrefix(s, "-") {
		sign, s = "-", s[1:]
	}
	exp := 0
	if i := strings.IndexAny(s, "eE"); i >= 0 {
		e, err := strconv.Atoi(s[i+1:])
		if err != nil {
			return "", false
		}
		exp, s = e, s[:i]
	}
	if i := strings.IndexByte(s, '.'); i >= 0 {
		exp -= len(s) - i - 1
		s = s[:i] + s[i+1:]
	}
	s = strings.TrimLeft(s, "0")
	if s == "" {
		return "0", true
	}
	trimmed := strings.TrimRight(s, "0")
	exp += len(s) - len(trimmed)
	return sign + trimmed + "e" + strconv.Itoa(exp), true
}

// errorResponse formats a tool-execution error the model can read, with
// adk-python's wording (rest_api_tool.py _format_error_response).
func (t *RESTAPITool) errorResponse(message string) map[string]any {
	return map[string]any{
		"error": fmt.Sprintf(
			"Tool %s execution failed. Analyze this execution error and your inputs."+
				" Retry with adjustments if applicable. But make sure don't retry more"+
				" than 3 times. Execution Error: %s",
			t.name, message,
		),
	}
}

var _ tool.Tool = (*RESTAPITool)(nil)
