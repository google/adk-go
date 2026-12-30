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
	"fmt"
	"io"
	"maps"
	"mime"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"net/url"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"golang.org/x/text/encoding/ianaindex"

	"google.golang.org/adk/v2/internal/version"
)

// userAgent is the User-Agent a tool sends, naming ADK, its version and the
// tool, as adk-python's RestApiTool does.
func userAgent(toolName string) string {
	return fmt.Sprintf("%s (tool: %s)", version.TrackingHeader(nil), toolName)
}

// inputValidationError is a request that cannot be built from the tool-call
// arguments, such as a missing required path parameter or a traversal attempt.
// It is reported to the model as a tool error, not raised, so the model can
// correct its arguments. It is adk-python's InputValidationError.
type inputValidationError struct {
	msg string
}

func (e *inputValidationError) Error() string { return e.msg }

// preparedRequest is everything needed to issue one HTTP request, built from a
// tool's endpoint and the call arguments.
type preparedRequest struct {
	method  string // lowercase, as adk-python holds it
	url     string // base URL and path, without query or fragment
	query   url.Values
	headers map[string]string
	cookies map[string]string
	// body is the encoded request body, or nil for none. contentType is its
	// Content-Type; for multipart it carries the boundary the body was
	// written with.
	body        []byte
	contentType string
}

var pathPlaceholder = regexp.MustCompile(`\{([^}]+)\}`)

// prepareRequest builds the HTTP request for a call. It is adk-python's
// RestApiTool._prepare_request_params. args is not modified.
func (t *RESTAPITool) prepareRequest(args map[string]any) (*preparedRequest, error) {
	method := strings.ToLower(t.endpoint.Method)
	if method == "" {
		return nil, fmt.Errorf("operation method not found")
	}

	// Fill in required parameters that were not supplied but have a default.
	filled := make(map[string]any, len(args))
	maps.Copy(filled, args)
	for _, p := range t.params {
		if _, ok := filled[p.pyName]; ok {
			continue
		}
		if p.required {
			if def, ok := p.schema["default"]; ok && def != nil {
				filled[p.pyName] = def
			}
		}
	}

	pathParams := map[string]string{}
	query := url.Values{}
	spread := map[string]bool{}
	headers := map[string]string{"User-Agent": userAgent(t.name)}
	cookies := map[string]string{}

	// Parameters are applied in the operation's order, never in the
	// arguments' map order, so that a call always builds the same request.
	// An argument that is not a parameter is ignored.
	spreadBy := map[string]*apiParameter{}
	for _, p := range t.params {
		v, ok := filled[p.pyName]
		if !ok {
			continue
		}
		switch p.location {
		case "path":
			s, empty := paramStringForPath(v)
			if !empty {
				pathParams[p.originalName] = s
			}
		case "query":
			if v == nil {
				continue
			}
			otherNames := otherQueryNames(t.params, p)
			for _, entry := range serializeQueryParam(p, v) {
				switch {
				case entry.key == p.originalName:
					query[entry.key] = entry.values
					delete(spread, entry.key)
				case !otherNames[entry.key]:
					// Two exploded objects with a property of the same name
					// would each set the key. The key comes from the
					// model's value, so it is not named in the error.
					if other := spreadBy[entry.key]; other != nil && other != p {
						return nil, &inputValidationError{fmt.Sprintf(
							"Query parameters %q and %q both produce the same query key.", other.pyName, p.pyName)}
					}
					spreadBy[entry.key] = p
					query[entry.key] = entry.values
					spread[entry.key] = true
				}
			}
		case "header":
			if v != nil {
				headers[http.CanonicalHeaderKey(p.originalName)] = paramString(v)
			}
		case "cookie":
			if v != nil {
				s := paramString(v)
				if err := validCookieValue(s); err != nil {
					return nil, &inputValidationError{fmt.Sprintf(
						"Cookie parameter %q contains characters a cookie cannot carry.", p.pyName)}
				}
				cookies[p.originalName] = s
			}
		}
	}

	rawURL, err := t.buildURL(pathParams)
	if err != nil {
		return nil, err
	}
	rawURL, err = extractEmbeddedQuery(rawURL, query, spread)
	if err != nil {
		return nil, err
	}

	req := &preparedRequest{
		method:  method,
		url:     rawURL,
		query:   query,
		headers: headers,
		cookies: cookies,
	}
	if err := t.buildBody(req, filled); err != nil {
		return nil, err
	}
	return req, nil
}

// buildURL fills the path template with the encoded path parameters and
// prepends the base URL.
func (t *RESTAPITool) buildURL(pathParams map[string]string) (string, error) {
	base := strings.TrimSuffix(t.endpoint.BaseURL, "/")

	var buildErr error
	formatted := pathPlaceholder.ReplaceAllStringFunc(t.endpoint.Path, func(match string) string {
		name := match[1 : len(match)-1]
		raw, ok := pathParams[name]
		if !ok {
			if buildErr == nil {
				buildErr = t.missingPathParam(name)
			}
			return match
		}
		encoded, err := encodePathParam(name, raw)
		if err != nil && buildErr == nil {
			buildErr = err
		}
		return encoded
	})
	if buildErr != nil {
		return "", buildErr
	}
	return base + formatted, nil
}

// missingPathParam returns the error for a path placeholder with no value: the
// required-parameter error naming the argument when the placeholder is a
// declared path parameter, otherwise a plain error for an unmatched template.
func (t *RESTAPITool) missingPathParam(name string) error {
	for _, p := range t.params {
		if p.location == "path" && p.originalName == name {
			return &inputValidationError{fmt.Sprintf("Missing required path parameter %q.", p.pyName)}
		}
	}
	return fmt.Errorf("unmatched path placeholder %q", name)
}

// extractEmbeddedQuery moves a query string or fragment written into the path
// template itself into query, and returns the URL without them. A key already
// set explicitly wins, but one only placed there by an exploded object (in
// spread) is overridden. It is the "move embedded query params" step of
// adk-python's _prepare_request_params.
//
// Empty values in the fragment are dropped, so a bare label such as
// "#POST_files" does not reach the server as "?POST_files=", matching
// adk-python's parse_qs. Unlike adk-python, a blank key in the query string
// itself, such as "?flag" or "?a=", is kept: the spec author wrote it into
// the request URL.
func extractEmbeddedQuery(rawURL string, query url.Values, spread map[string]bool) (string, error) {
	parsed, err := url.Parse(rawURL)
	if err != nil {
		return "", fmt.Errorf("invalid request URL: %w", err)
	}
	parts := []struct {
		raw        string
		isFragment bool
	}{{parsed.RawQuery, false}, {parsed.Fragment, true}}
	for _, part := range parts {
		if part.raw == "" {
			continue
		}
		values, err := url.ParseQuery(part.raw)
		if err != nil {
			continue
		}
		for key, vals := range values {
			if part.isFragment {
				vals = slices.DeleteFunc(vals, func(v string) bool { return v == "" })
				if len(vals) == 0 {
					continue
				}
			}
			if _, set := query[key]; !set || spread[key] {
				query[key] = vals
				delete(spread, key)
			}
		}
	}
	parsed.RawQuery = ""
	parsed.Fragment = ""
	return parsed.String(), nil
}

// buildBody encodes the request body onto req from the body arguments.
func (t *RESTAPITool) buildBody(req *preparedRequest, args map[string]any) error {
	if t.body == nil {
		return nil
	}
	mediaType := t.body.mediaType

	var bodyData any
	if t.body.object {
		// An object body is sent as a map of all its body arguments.
		obj := map[string]any{}
		for _, p := range t.params {
			if p.location != "body" {
				continue
			}
			if v, ok := args[p.pyName]; ok {
				obj[p.originalName] = v
			}
		}
		bodyData = obj
	} else {
		// A single body argument carries the whole body; absent means none.
		for _, p := range t.params {
			if p.location != "body" {
				continue
			}
			if v, ok := args[p.pyName]; ok {
				bodyData = v
			}
			break
		}
		if bodyData == nil {
			return nil
		}
	}

	base, params := parseMediaType(mediaType)
	switch {
	case base == "application/json" || strings.HasSuffix(base, "+json"):
		encoded, err := json.Marshal(bodyData)
		if err != nil {
			return fmt.Errorf("encode JSON body: %w", err)
		}
		req.body = encoded
		req.contentType = mediaType
	case base == "application/x-www-form-urlencoded":
		form, err := t.formValues(bodyData)
		if err != nil {
			return err
		}
		req.body = []byte(form.Encode())
		req.contentType = mediaType
	case base == "multipart/form-data":
		body, contentType, err := t.multipartBody(bodyData)
		if err != nil {
			return err
		}
		req.body = body
		req.contentType = contentType
	case base == "application/octet-stream" || base == "text/plain":
		body, err := encodeRawBody(bodyData, params["charset"])
		if err != nil {
			return err
		}
		req.body = body
		req.contentType = mediaType
	default:
		// An unhandled media type still sets the declared Content-Type, as
		// adk-python does, but sends no body.
		req.contentType = mediaType
	}
	return nil
}

// httpRequest builds the net/http request. The method is sent uppercased, as
// servers expect on the wire, even though adk-python keeps it lowercase.
func (p *preparedRequest) httpRequest(ctx context.Context) (*http.Request, error) {
	var body io.Reader
	if p.body != nil {
		body = bytes.NewReader(p.body)
	}
	req, err := http.NewRequestWithContext(ctx, strings.ToUpper(p.method), p.url, body)
	if err != nil {
		return nil, err
	}
	if len(p.query) > 0 {
		req.URL.RawQuery = p.query.Encode()
	}
	for k, v := range p.headers {
		req.Header.Set(k, v)
	}
	if p.contentType != "" {
		req.Header.Set("Content-Type", p.contentType)
	}
	// Sorted, so that a call always sends its cookies in the same order.
	for _, k := range slices.Sorted(maps.Keys(p.cookies)) {
		req.AddCookie(&http.Cookie{Name: k, Value: p.cookies[k]})
	}
	return req, nil
}

// otherQueryNames is the set of spec names of the query parameters other than
// p, so an exploded object cannot inject another parameter's key.
func otherQueryNames(params []*apiParameter, p *apiParameter) map[string]bool {
	names := map[string]bool{}
	for _, other := range params {
		if other.location == "query" && other != p {
			names[other.originalName] = true
		}
	}
	return names
}

// queryEntry is one query key with its string values; several values repeat
// the key.
type queryEntry struct {
	key    string
	values []string
}

// serializeQueryParam applies a query parameter's OpenAPI style and explode to
// its value. It is adk-python's _serialize_query_param. An exploded object with
// declared properties and no additionalProperties drops undeclared keys.
func serializeQueryParam(p *apiParameter, value any) []queryEntry {
	name := p.originalName
	style := p.style
	if style == "" {
		style = "form"
	}
	explode := style == "form"
	if p.explode != nil {
		explode = *p.explode
	}

	switch v := value.(type) {
	case map[string]any:
		clean := nonNilMap(v)
		if len(clean) == 0 {
			return nil
		}
		keys := slices.Sorted(mapKeys(clean))
		if style == "deepObject" {
			entries := make([]queryEntry, 0, len(keys))
			for _, k := range keys {
				entries = append(entries, queryEntry{fmt.Sprintf("%s[%s]", name, k), []string{paramString(clean[k])}})
			}
			return entries
		}
		if explode {
			if declared := declaredProps(p.schema); declared != nil {
				var entries []queryEntry
				for _, k := range keys {
					if declared[k] {
						entries = append(entries, queryEntry{k, []string{paramString(clean[k])}})
					}
				}
				return entries
			}
			entries := make([]queryEntry, 0, len(keys))
			for _, k := range keys {
				entries = append(entries, queryEntry{k, []string{paramString(clean[k])}})
			}
			return entries
		}
		parts := make([]string, 0, len(keys))
		for _, k := range keys {
			parts = append(parts, fmt.Sprintf("%s,%s", k, paramString(clean[k])))
		}
		return []queryEntry{{name, []string{strings.Join(parts, ",")}}}
	case []any:
		clean := nonNilSlice(v)
		if len(clean) == 0 {
			return nil
		}
		if !explode {
			sep := ","
			switch style {
			case "spaceDelimited":
				sep = " "
			case "pipeDelimited":
				sep = "|"
			}
			parts := make([]string, len(clean))
			for i, item := range clean {
				parts[i] = paramString(item)
			}
			return []queryEntry{{name, []string{strings.Join(parts, sep)}}}
		}
		vals := make([]string, len(clean))
		for i, item := range clean {
			vals[i] = paramString(item)
		}
		return []queryEntry{{name, vals}}
	default:
		return []queryEntry{{name, []string{paramString(value)}}}
	}
}

// declaredProps returns the set of a schema's declared property names when it
// has properties and no additionalProperties, so undeclared keys are dropped;
// otherwise nil, meaning every key is kept.
func declaredProps(schema map[string]any) map[string]bool {
	props, ok := schema["properties"].(map[string]any)
	if !ok {
		return nil
	}
	if ap, ok := schema["additionalProperties"]; ok && ap != false {
		return nil
	}
	declared := make(map[string]bool, len(props))
	for k := range props {
		declared[k] = true
	}
	return declared
}

// paramStringForPath serializes a path parameter value with [paramString] and
// reports whether it is empty: nil, or a value that serializes to only
// whitespace. An empty value is left out of the path parameters, so that
// buildURL rejects it as a missing required parameter instead of sending
// /pets/None or /pets/ with the request's credentials, as adk-python does
// (rest_api_tool.py, _prepare_request_params). Whitespace only decides
// emptiness; a non-empty value is returned untrimmed, since " 7 " and "7"
// name different resources.
func paramStringForPath(v any) (s string, empty bool) {
	if v == nil {
		return "", true
	}
	s = paramString(v)
	if strings.TrimSpace(s) == "" {
		return "", true
	}
	return s, false
}

// validCookieValue returns an error unless net/http can send value as a cookie
// value as it is. net/http would drop a '"', ';', '\', control or non-ASCII
// byte without a word to the caller, logging it to the process-wide logger,
// and adk-python sends such a value raw, so that a ';' adds a cookie of the
// model's choosing; it is refused instead. A space or comma is allowed, and
// net/http quotes the value. The name is a fixed valid one, so only the value
// is checked.
func validCookieValue(value string) error {
	return (&http.Cookie{Name: "c", Value: value}).Valid()
}

// paramString serializes a path, header, cookie or query value for the wire. It
// is adk-python's _to_param_string: a boolean is its JSON spelling, a list or
// object is comma-joined (dropping nil entries), and anything else is its
// string form.
func paramString(v any) string {
	switch v := v.(type) {
	case nil:
		// Python str(None). Path, query, header, cookie and form values skip
		// nil before they get here, and so do nil items of a list or object.
		return "None"
	case bool:
		if v {
			return "true"
		}
		return "false"
	case string:
		return v
	case float64:
		return strconv.FormatFloat(v, 'f', -1, 64)
	case int:
		return strconv.Itoa(v)
	case int64:
		return strconv.FormatInt(v, 10)
	case json.Number:
		return v.String()
	case []any:
		parts := make([]string, 0, len(v))
		for _, item := range v {
			if item != nil {
				parts = append(parts, paramString(item))
			}
		}
		return strings.Join(parts, ",")
	case map[string]any:
		clean := nonNilMap(v)
		keys := slices.Sorted(mapKeys(clean))
		parts := make([]string, 0, len(keys))
		for _, k := range keys {
			parts = append(parts, fmt.Sprintf("%s,%s", k, paramString(clean[k])))
		}
		return strings.Join(parts, ",")
	}
	return fmt.Sprintf("%v", v)
}

// encodePathParam percent-encodes a path parameter and rejects RFC 3986
// dot-segments, so a value cannot introduce a query, fragment or new path
// segment. It is adk-python's _encode_path_param: every byte outside the
// unreserved set is encoded (so "/" becomes %2F), while "." stays literal, so
// "." and ".." segments are rejected first.
func encodePathParam(name, value string) (string, error) {
	for segment := range strings.SplitSeq(strings.ReplaceAll(value, `\`, "/"), "/") {
		if segment == "." || segment == ".." {
			return "", &inputValidationError{fmt.Sprintf(
				"Path parameter %q must not contain current-directory or parent-directory segments.", name)}
		}
	}
	return percentEncode(value), nil
}

// percentEncode encodes every byte except the RFC 3986 unreserved set
// (A-Z a-z 0-9 - . _ ~), matching Python's urllib.parse.quote(value, safe="").
func percentEncode(s string) string {
	const upperhex = "0123456789ABCDEF"
	var b strings.Builder
	for i := range len(s) {
		c := s[i]
		if c >= 'A' && c <= 'Z' || c >= 'a' && c <= 'z' || c >= '0' && c <= '9' ||
			c == '-' || c == '.' || c == '_' || c == '~' {
			b.WriteByte(c)
			continue
		}
		b.WriteByte('%')
		b.WriteByte(upperhex[c>>4])
		b.WriteByte(upperhex[c&0xf])
	}
	return b.String()
}

// formValues builds the fields of an application/x-www-form-urlencoded body
// from an object body. Each property is serialized as a query parameter of
// its encoding's style and explode would be (OpenAPI Encoding Object), so by
// default an array repeats its key (tags=a&tags=b), an object spreads into
// its properties, and an empty array or object is left out. A nil property
// is sent with an empty value, as adk-python's httpx does, rather than
// Python's "None".
func (t *RESTAPITool) formValues(bodyData any) (url.Values, error) {
	obj, ok := bodyData.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("form body must be an object, got %T", bodyData)
	}
	byName := map[string]*apiParameter{}
	for _, p := range t.params {
		if p.location == "body" {
			byName[p.originalName] = p
		}
	}
	form := url.Values{}
	for _, k := range slices.Sorted(mapKeys(obj)) {
		v := obj[k]
		if v == nil {
			form.Add(k, "")
			continue
		}
		p := byName[k]
		if p == nil {
			p = &apiParameter{originalName: k}
		}
		for _, entry := range serializeQueryParam(p, v) {
			// An exploded object must not write another property's field.
			if entry.key != k && byName[entry.key] != nil {
				continue
			}
			form[entry.key] = append(form[entry.key], entry.values...)
		}
	}
	return form, nil
}

// multipartBody writes an object body as multipart/form-data and returns the
// body and its Content-Type (which carries the boundary). A file is sent as
// one, an object as JSON, an array as one part per item, and anything else as
// a plain field. An array or object whose encoding sets explode to false is
// one plain field, joined with commas, unless it holds files.
func (t *RESTAPITool) multipartBody(bodyData any) ([]byte, string, error) {
	obj, ok := bodyData.(map[string]any)
	if !ok {
		return nil, "", fmt.Errorf("multipart body must be an object, got %T", bodyData)
	}
	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	for _, k := range slices.Sorted(mapKeys(obj)) {
		file := t.isFileProperty(k)
		encoding := t.body.encoding[k]
		values := []any{obj[k]}
		items, isArray := obj[k].([]any)
		_, isObject := obj[k].(map[string]any)
		switch {
		case (isArray || isObject) && !file && encoding != nil && encoding.Explode != nil && !*encoding.Explode:
			values[0] = paramString(obj[k])
		case isArray:
			values = nonNilSlice(items)
		}
		for _, v := range values {
			if err := writePart(w, k, v, file && v != nil); err != nil {
				return nil, "", fmt.Errorf("write multipart field: %w", err)
			}
		}
	}
	if err := w.Close(); err != nil {
		return nil, "", fmt.Errorf("close multipart writer: %w", err)
	}
	return buf.Bytes(), w.FormDataContentType(), nil
}

// writePart writes one part of a multipart body. A file has the name "upload"
// that adk-python's httpx gives it.
func writePart(w *multipart.Writer, name string, v any, file bool) error {
	content := rawBody(v)
	var part io.Writer
	var err error
	switch v.(type) {
	case map[string]any, []any:
		if content, err = json.Marshal(v); err != nil {
			return err
		}
		// FileContentDisposition escapes the name of the field.
		disposition := strings.TrimSuffix(multipart.FileContentDisposition(name, ""), `; filename=""`)
		part, err = w.CreatePart(textproto.MIMEHeader{
			"Content-Disposition": {disposition},
			"Content-Type":        {"application/json"},
		})
	default:
		if file {
			part, err = w.CreateFormFile(name, "upload")
		} else {
			part, err = w.CreateFormField(name)
		}
	}
	if err != nil {
		return err
	}
	_, err = part.Write(content)
	return err
}

// isFileProperty reports whether the body property called name is a file or a
// list of files.
func (t *RESTAPITool) isFileProperty(name string) bool {
	var declared []any
	walkSchema(t.body.schema, func(s map[string]any) {
		props, _ := s["properties"].(map[string]any)
		declared = append(declared, props[name])
	})
	return isFile(map[string]any{"allOf": declared})
}

// isFile reports whether schema describes a file or a list of files. One that
// also allows text or a number, such as a file or its URL, does not. A file
// has the format binary or, in OpenAPI 3.1, a contentMediaType without a type,
// format or contentEncoding. FastAPI 0.129.1 to 0.165.0 writes one as a string
// with the contentMediaType application/octet-stream.
func isFile(schema map[string]any) bool {
	file, scalar := false, false
	walkSchema(schema, func(s map[string]any) {
		mediaType := s["contentMediaType"]
		if s["format"] == "binary" || mediaType != nil && s["format"] == nil && s["contentEncoding"] == nil &&
			(s["type"] == nil || mediaType == "application/octet-stream") {
			file = true
			return
		}
		types, ok := s["type"].([]any)
		if !ok {
			types = []any{s["type"]}
		}
		for _, typ := range types {
			switch typ {
			case "string", "integer", "number", "boolean":
				scalar = true
			}
		}
	})
	return file && !scalar
}

// walkSchema calls visit for schema, for its items and for the schemas it is
// composed of, at any depth.
func walkSchema(schema map[string]any, visit func(map[string]any)) {
	visit(schema)
	for _, keyword := range []string{"items", "allOf", "anyOf", "oneOf"} {
		members, ok := schema[keyword].([]any)
		if !ok {
			members = []any{schema[keyword]}
		}
		for _, m := range members {
			if m, ok := m.(map[string]any); ok {
				walkSchema(m, visit)
			}
		}
	}
}

// parseMediaType returns the base type of a media type, lowercased and
// without its parameters, and the parameters. Matching on the base type lets
// "application/json; charset=utf-8" or "Application/JSON" be encoded as JSON,
// as in adk-python, which strips and lowercases the part before ";". A media
// type whose parameters mime cannot parse still has its base type.
func parseMediaType(mediaType string) (string, map[string]string) {
	base, params, err := mime.ParseMediaType(mediaType)
	if err != nil && base == "" {
		base, _, _ = strings.Cut(mediaType, ";")
		base = strings.ToLower(strings.TrimSpace(base))
	}
	return base, params
}

// encodeRawBody returns a text/plain or application/octet-stream body. A
// string is encoded in the charset the media type names, as adk-python does
// with str.encode, and is an input validation error when the charset is
// unknown or cannot represent it; without a charset, or for UTF-8, it is sent
// as is. Charsets are looked up by their IANA names, as Python's codecs read
// them, so "iso-8859-1" is Latin-1. Responses are decoded with the WHATWG
// mapping browsers use instead (see readBody), which reads "iso-8859-1" as
// windows-1252: the two differ only in 0x80-0x9F, which Latin-1 text rarely
// uses, and the WHATWG mapping knows more labels.
func encodeRawBody(v any, charsetLabel string) ([]byte, error) {
	s, ok := v.(string)
	label := strings.ToLower(strings.TrimSpace(charsetLabel))
	if !ok || label == "" || label == "utf-8" || label == "utf8" {
		return rawBody(v), nil
	}
	invalid := &inputValidationError{fmt.Sprintf("Request body cannot be encoded as %q.", charsetLabel)}
	enc, err := ianaindex.IANA.Encoding(label)
	if err != nil || enc == nil {
		return nil, invalid
	}
	b, err := enc.NewEncoder().Bytes([]byte(s))
	if err != nil {
		return nil, invalid
	}
	return b, nil
}

// rawBody returns the bytes of a scalar body value.
func rawBody(v any) []byte {
	switch v := v.(type) {
	case nil:
		return nil
	case []byte:
		return v
	case string:
		return []byte(v)
	}
	return []byte(paramString(v))
}

func nonNilMap(m map[string]any) map[string]any {
	out := make(map[string]any, len(m))
	for k, v := range m {
		if v != nil {
			out[k] = v
		}
	}
	return out
}

func nonNilSlice(s []any) []any {
	out := make([]any, 0, len(s))
	for _, v := range s {
		if v != nil {
			out = append(out, v)
		}
	}
	return out
}

func mapKeys(m map[string]any) func(func(string) bool) {
	return func(yield func(string) bool) {
		for k := range m {
			if !yield(k) {
				return
			}
		}
	}
}
